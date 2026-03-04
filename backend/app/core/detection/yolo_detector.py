#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8物体检测器
集成到体育解说AI项目中
"""
import torch
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import logging
from sqlalchemy.orm import Session
from dataclasses import dataclass
from ultralytics import YOLO

# ✅ 关键修改：导入时使用别名
from ...models.video_models import DetectionResult as DBDetectionResult
from ...models.video_models import VideoFrame

# 导入新创建的服务和转换器
from .data_converter import DetectionDataConverter
from .storage_service import DetectionStorageService

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

@dataclass
class DetectionResult:
    """单次检测结果的数据类"""
    #YOLOv8的原始输出很复杂，把它封装成整齐的数据结构
    frame_id: int
    frame_time: float  # 时间戳（秒）
    detections: List[Dict[str, Any]]  # 每个检测物体的信息
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，方便JSON序列化"""
        return {
            "frame_id": self.frame_id,
            "frame_time": self.frame_time,
            "detection_count": len(self.detections),
            "detections": self.detections
        }


class ObjectDetector:
    """YOLOv8物体检测器封装类"""
    
    def __init__(self, 
                 model_path: str = "backend/app/core/detection/yolov8m.pt", 
                 device: Optional[str] = None,
                 db_session: Optional[Session] = None):  # ✅ 添加db_session参数
        """
        初始化检测器
        
        Args:
            model_path: YOLOv8模型路径
            device: 计算设备 ('mps', 'cpu', 'cuda')，如果为None则自动选择
        """
        logger.info(f"初始化ObjectDetector，模型: {model_path}")
        
        # 自动选择设备
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
                logger.info("✅ 检测到Apple Silicon MPS GPU，使用MPS加速")
            elif torch.cuda.is_available():
                device = "cuda"
                logger.info("✅ 检测到NVIDIA GPU，使用CUDA加速")
            else:
                device = "cpu"
                logger.info("⚠️  未检测到GPU，使用CPU")
        
        self.device = device
        
        # 加载模型
        try:
            self.model = YOLO(model_path)
            logger.info(f"✅ YOLOv8模型加载成功: {model_path}")
            logger.info(f"   设备: {device}")
            logger.info(f"   支持类别数: {len(self.model.names)}")
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            raise
                
        # 初始化数据转换器和存储服务
        self.data_converter = DetectionDataConverter()
        self.storage_service = DetectionStorageService(db=db_session)
        logger.info("✅ 数据库存储服务初始化完成")
    
    def get_basketball_classes(self) -> Dict[int, str]:
        """获取篮球相关检测类别"""
        basketball_classes = {}
        for class_id, class_name in self.model.names.items():
            if class_id in [0, 32]:  # person, sports ball
                basketball_classes[class_id] = class_name
        return basketball_classes
    
    def detect_frame(self, frame: np.ndarray, frame_id: int = 0, 
                    confidence_threshold: float = 0.5) -> DetectionResult:
        """
        检测单帧图像
        
        Args:
            frame: 输入图像 (H, W, C)，BGR格式
            frame_id: 帧ID
            confidence_threshold: 置信度阈值
            
        Returns:
            DetectionResult对象
        """
        import time
        start_time = time.time()
        
        # 运行推理
        results = self.model.predict(
            frame,
            device=self.device,
            conf=confidence_threshold,
            verbose=False  # 不显示进度
        )
        
        inference_time = time.time() - start_time
        
        # 解析结果
        detections = []
        if results and len(results) > 0:
            result = results[0]
            
            if result.boxes is not None:
                boxes = result.boxes
                
                for i in range(len(boxes)):
                    box = boxes[i]
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    # 边界框坐标 [x1, y1, x2, y2]
                    bbox = box.xyxy[0].cpu().numpy().tolist()
                    
                    detection = {
                        "class_id": class_id,
                        "class_name": self.model.names.get(class_id, f"unknown_{class_id}"),
                        "confidence": confidence,
                        "bbox": bbox,  # [x1, y1, x2, y2]
                        "center_x": (bbox[0] + bbox[2]) / 2,
                        "center_y": (bbox[1] + bbox[3]) / 2,
                        "width": bbox[2] - bbox[0],
                        "height": bbox[3] - bbox[1]
                    }
                    
                    detections.append(detection)
        
        # 创建结果对象
        result_obj = DetectionResult(
            frame_id=frame_id,
            frame_time=inference_time,
            detections=detections
        )
        
        logger.debug(f"帧 {frame_id}: 检测到 {len(detections)} 个物体，耗时 {inference_time:.3f}s")
        
        return result_obj
    
    def detect_batch(self, frames: List[np.ndarray], frame_ids: Optional[List[int]] = None,
                    confidence_threshold: float = 0.5) -> List[DetectionResult]:
        """
        批量检测多帧图像
        
        Args:
            frames: 帧列表，每帧为(H, W, C)的BGR图像
            frame_ids: 帧ID列表（可选）
            confidence_threshold: 置信度阈值
            
        Returns:
            DetectionResult对象列表
        """
        import time
        start_time = time.time()
        
        if frame_ids is None:
            frame_ids = list(range(len(frames)))
        
        if len(frames) != len(frame_ids):
            raise ValueError(f"帧数({len(frames)})与ID数({len(frame_ids)})不匹配")
        
        # 批量推理
        results = self.model.predict(
            frames,  # 批量输入
            device=self.device,
            conf=confidence_threshold,
            verbose=False
        )
        
        inference_time = time.time() - start_time
        
        # 为每帧创建DetectionResult
        detection_results = []
        
        for i, (frame, frame_id, result) in enumerate(zip(frames, frame_ids, results)):
            detections = []
            
            if result.boxes is not None:
                boxes = result.boxes
                
                for j in range(len(boxes)):
                    box = boxes[j]
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    # 边界框坐标 [x1, y1, x2, y2]
                    bbox = box.xyxy[0].cpu().numpy().tolist()
                    
                    detection = {
                        "class_id": class_id,
                        "class_name": self.model.names.get(class_id, f"unknown_{class_id}"),
                        "confidence": confidence,
                        "bbox": bbox,  # [x1, y1, x2, y2]
                        "center_x": (bbox[0] + bbox[2]) / 2,
                        "center_y": (bbox[1] + bbox[3]) / 2,
                        "width": bbox[2] - bbox[0],
                        "height": bbox[3] - bbox[1]
                    }
                    detections.append(detection)
            
            # 创建DetectionResult对象
            detection_result = DetectionResult(
                frame_id=frame_id,
                frame_time=i * 0.033,  # 假设30fps，每帧约0.033秒
                detections=detections
            )
            detection_results.append(detection_result)
        
        avg_time = inference_time / len(frames)
        print(f"🔍 批量检测 {len(frames)} 帧，平均 {avg_time*1000:.1f}ms/帧")
        
        return detection_results

    def visualize_detections(
        self, 
        frame: np.ndarray, 
        detection_result: DetectionResult,
        show_labels: bool = True,
        show_conf: bool = True
    ) -> np.ndarray:
        """
        在图像上绘制检测框和标签
        将检测结果可视化
        Args:
            frame: 原始图像 (BGR格式)
            detection_result: 检测结果
            show_labels: 是否显示类别标签
            show_conf: 是否显示置信度
            
        Returns:
            带检测框的标注图像
        """
        import cv2
        
        # 创建图像的副本
        annotated_frame = frame.copy()
        
        # 如果没有检测结果，返回原图
        if not detection_result or not detection_result.detections:
            return annotated_frame
        
        # 定义颜色映射
        color_map = {
            0: (0, 255, 0),      # person - 绿色
            32: (0, 165, 255),   # sports ball - 橙色
        }
        
        for detection in detection_result.detections:
            # 获取边界框坐标
            x1, y1, x2, y2 = map(int, detection["bbox"])
            class_id = detection["class_id"]
            class_name = detection["class_name"]
            confidence = detection["confidence"]
            
            # 选择颜色，如果没有定义则随机颜色
            color = color_map.get(class_id, (255, 0, 0))
            
            # 绘制边界框
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                color,
                thickness=2
            )
            
            # 准备标签文本
            label = class_name
            if show_conf:
                label += f" {confidence:.2f}"
            
            # 计算标签背景位置
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            # 绘制标签背景
            cv2.rectangle(
                annotated_frame,
                (x1, y1 - label_height - 5),
                (x1 + label_width, y1),
                color,
                thickness=cv2.FILLED
            )
            
            # 绘制标签文本
            if show_labels:
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),  # 白色文字
                    1,
                    cv2.LINE_AA
                )
            
            # 如果检测到篮球，绘制中心点
            if class_id == 32:  # sports ball
                center_x = int(detection["center_x"])
                center_y = int(detection["center_y"])
                
                # 绘制中心点
                cv2.circle(
                    annotated_frame,
                    (center_x, center_y),
                    radius=3,
                    color=(0, 0, 255),  # 红色
                    thickness=-1
                )
        
        # 添加检测统计信息
        stats_text = f"Detections: {len(detection_result.detections)}"
        cv2.putText(
            annotated_frame,
            stats_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),  # 白色文字
            2,
            cv2.LINE_AA
        )
        
        # 添加设备信息
        device_text = f"Device: {self.device}"
        cv2.putText(
            annotated_frame,
            device_text,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),  # 浅灰色文字
            1,
            cv2.LINE_AA
        )
        
        return annotated_frame
    
        def detect_and_store_frame(
        self, 
        frame: np.ndarray, 
        frame_id: int = 0,
        db_frame_id: Optional[int] = None,
        confidence_threshold: float = 0.5,
        save_to_db: bool = True
    ) -> Tuple[DetectionResult, List[DBDetectionResult]]:
            """
        检测单帧图像并保存结果到数据库
        
        Args:
            frame: 输入图像 (H, W, C)，BGR格式
            frame_id: 逻辑帧ID（用于跟踪）
            db_frame_id: 数据库中的video_frames表记录ID
            confidence_threshold: 置信度阈值
            save_to_db: 是否保存到数据库
            
        Returns:
            Tuple[检测结果对象, 数据库记录列表]
            """
        # 1. 运行检测
        frame_result = self.detect_frame(frame, frame_id, confidence_threshold)
        
        db_records = []
        
        # 2. 如果需要保存到数据库且有数据库帧ID
        if save_to_db and db_frame_id is not None:
            try:
                # 获取图像尺寸
                frame_height, frame_width = frame.shape[:2]
                
                # 将YOLO结果转换为数据库格式
                db_detections_data = self.data_converter.convert_yolo_to_db_format(
                    [self.model.predict(
                        frame,
                        device=self.device,
                        conf=confidence_threshold,
                        verbose=False
                    )],
                    [db_frame_id],
                    frame_width,
                    frame_height
                )
                
                # 保存到数据库
                if db_detections_data:
                    db_records = self.storage_service.save_detections_for_frame(
                        db_frame_id, 
                        db_detections_data
                    )
                    
                    logger.info(f"💾 帧 {frame_id} (DB ID: {db_frame_id}) "
                               f"保存了 {len(db_records)} 个检测结果到数据库")
                
            except Exception as e:
                logger.error(f"❌ 保存检测结果到数据库失败: {e}")
                # 不抛出异常，保持检测功能可用
                logger.warning("⚠️  数据库保存失败，但检测结果仍返回")
        
        return frame_result, db_records
    
    def detect_and_store_video_frames(self,
        frames: List[np.ndarray],
        frame_ids: List[int],
        db_frame_ids: Optional[List[int]] = None,
        confidence_threshold: float = 0.5,
        batch_size: int = 10
    ) -> List[Tuple[DetectionResult, List[DBDetectionResult]]]:
        """
        批量检测视频帧并保存结果到数据库
        
        Args:
            frames: 帧图像列表
            frame_ids: 逻辑帧ID列表
            db_frame_ids: 数据库帧ID列表
            confidence_threshold: 置信度阈值
            batch_size: 批量处理大小
            
        Returns:
            每帧的检测结果和数据库记录列表
        """
        results = []
        
        # 如果没有提供数据库帧ID，则只检测不保存
        save_to_db = db_frame_ids is not None
        
        # 批量处理
        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i:i+batch_size]
            batch_frame_ids = frame_ids[i:i+batch_size]
            batch_db_frame_ids = db_frame_ids[i:i+batch_size] if save_to_db else [None] * len(batch_frames)
            
            logger.info(f"🔍 处理批次 {i//batch_size + 1}/{(len(frames)+batch_size-1)//batch_size} "
                       f"({len(batch_frames)} 帧)")
            
            for j, (frame, frame_id, db_frame_id) in enumerate(
                zip(batch_frames, batch_frame_ids, batch_db_frame_ids)
            ):
                frame_result, db_records = self.detect_and_store_frame(
                    frame=frame,
                    frame_id=frame_id,
                    db_frame_id=db_frame_id,
                    confidence_threshold=confidence_threshold,
                    save_to_db=save_to_db
                )
                
                results.append((frame_result, db_records))
                
                # 显示进度
                if (j + 1) % 5 == 0 or (j + 1) == len(batch_frames):
                    logger.debug(f"   进度: {j+1}/{len(batch_frames)} 帧完成")
        
        logger.info(f"✅ 批量检测完成，共处理 {len(frames)} 帧")
        return results
    
    def get_detection_stats(self, frame_id: int) -> Dict[str, Any]:
        """
        获取指定帧的检测统计信息
        
        Args:
            frame_id: 数据库中的帧ID
            
        Returns:
            统计信息字典
        """
        try:
            # 查询该帧的所有检测结果
            detections = self.storage_service.get_detections_by_frame(frame_id)
            
            stats = {
                "frame_id": frame_id,
                "total_detections": len(detections),
                "detections_by_class": {},
                "avg_confidence": 0.0,
                "player_count": 0,
                "ball_count": 0,
                "detection_list": []
            }
            
            if detections:
                # 按类别统计
                class_counts = {}
                total_confidence = 0.0
                
                for detection in detections:
                    # 按类别计数
                    class_name = detection.object_class
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                    
                    # 累计置信度
                    total_confidence += detection.confidence
                    
                    # 统计球员和篮球
                    if detection.is_player:
                        stats["player_count"] += 1
                    if detection.is_ball:
                        stats["ball_count"] += 1
                    
                    # 添加到详细列表
                    stats["detection_list"].append({
                        "id": detection.id,
                        "class": detection.object_class,
                        "confidence": detection.confidence,
                        "bbox": {
                            "x_min": detection.x_min,
                            "y_min": detection.y_min,
                            "x_max": detection.x_max,
                            "y_max": detection.y_max
                        },
                        "is_player": detection.is_player,
                        "is_ball": detection.is_ball
                    })
                
                stats["detections_by_class"] = class_counts
                stats["avg_confidence"] = total_confidence / len(detections)
            
            return stats
            
        except Exception as e:
            logger.error(f"❌ 获取检测统计失败: {e}")
            return {"error": str(e)}
    
    def test_detection(self) -> bool:
        """运行简单的自检"""
        try:
            # 创建测试图像
            test_frame = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            
            result = self.detect_frame(test_frame, frame_id=999)
            
            logger.info(f"✅ 自检通过!")
            logger.info(f"   设备: {self.device}")
            logger.info(f"   测试帧推理: {result.frame_time:.3f}s")
            
            # 显示篮球相关类别
            bb_classes = self.get_basketball_classes()
            if bb_classes:
                logger.info("   篮球相关类别:")
                for class_id, class_name in bb_classes.items():
                    logger.info(f"     🏀 {class_id}: {class_name}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ 自检失败: {e}")
            return False


    def cleanup(self):
        """清理YOLO检测器资源"""
        print("  🧹 YOLODetector: 清理中...")
        if hasattr(self, 'model'):
            self.model = None
        if hasattr(self, 'device'):
            self.device = None
        import gc
        gc.collect()
        # 清理MPS缓存
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except:
            pass
        print("  ✅ YOLODetector: 已清理")


if __name__ == "__main__":
    """直接运行时的简单测试"""
    import sys
    logging.basicConfig(level=logging.INFO)
    
    print("🧪 ObjectDetector 类测试")
    print("=" * 50)
    
    try:
        # 创建检测器
        detector = ObjectDetector()
        
        # 运行自检
        success = detector.test_detection()
        
        if success:
            print("\n✅ ObjectDetector 类创建成功！")
            print("🎯 明天将集成到VideoProcessor中")
        else:
            print("\n❌ 测试失败")
            sys.exit(1)


            
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        sys.exit(1)
