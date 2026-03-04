"""
视频处理器 - 负责视频文件的读取、帧提取和基础处理
"""
from ..detection.yolo_detector import ObjectDetector, DetectionResult
import cv2
import os
import time 
from pathlib import Path
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
from ..tracking.tracking_storage_service import TrackingStorageService
from ..tracking.tracking_models import FrameTrackingResult, VideoTrackingResult, TrackedObject
# 添加轨迹分析相关导入
try:
    from ..trajectory.trajectory_analyzer import TrajectoryAnalyzer
    from ..trajectory.visualization.visualizer import TrajectoryVisualizer
    from ..trajectory.trajectory_storage import TrajectoryStorageService
    TRAJECTORY_TOOLS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"无法导入轨迹分析工具: {e}")
    TrajectoryAnalyzer = None
    TrajectoryVisualizer = None
    TrajectoryStorageService = None
    TRAJECTORY_TOOLS_AVAILABLE = False

try:
    from ..trajectory.trajectory_models import (
        TrajectoryPoint,
        PlayerTrajectory,
        TrajectoryAnalysis,
        CourtZones
    )
    TRAJECTORY_MODELS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"无法导入轨迹模型: {e}")
    # 创建虚拟类
    class TrajectoryPoint: pass
    class PlayerTrajectory: pass
    class TrajectoryAnalysis: pass
    class CourtZones: pass
    TRAJECTORY_MODELS_AVAILABLE = False
TRAJECTORY_AVAILABLE = TRAJECTORY_TOOLS_AVAILABLE  # 兼容性别名
try:
    from app.models.video_models import VideoAnalysis
except ImportError:
    logger.warning("无法导入VideoAnalysis模型，某些功能可能受限")

class VideoProcessor:
    """视频处理核心类"""
    def __init__(
        self, 
        use_detection: bool = True, 
        use_tracking: bool = False,
        use_trajectory_analysis: bool = False,  # 新增参数
        trajectory_visualization: bool = False  # 新增参数
    ):
        """
        初始化视频处理器
        
        Args:
            use_detection: 是否启用目标检测
            use_tracking: 是否启用目标跟踪
            use_trajectory_analysis: 是否启用轨迹分析
            trajectory_visualization: 是否启用轨迹可视化
        """
        self.use_detection = use_detection
        self.use_tracking = use_tracking
        self.use_trajectory_analysis = use_trajectory_analysis
        self.trajectory_visualization = trajectory_visualization
        
        # 初始化检测器
        self.detector = None
        if use_detection:
            try:
                self.detector = ObjectDetector()
                logger.info("目标检测器初始化成功")
            except Exception as e:
                logger.error(f"目标检测器初始化失败: {e}")
                self.use_detection = False
        
        # 初始化跟踪器
        self.tracker = None
        if use_tracking:
            try:
                self.tracker = BasketballTracker()
                logger.info("篮球跟踪器初始化成功")
            except Exception as e:
                logger.error(f"篮球跟踪器初始化失败: {e}")
                self.use_tracking = False
        
        # 初始化轨迹分析器
        self.trajectory_analyzer = None
        self.trajectory_visualizer = None
        if use_trajectory_analysis and TrajectoryAnalyzer is not None:
            try:
                self.trajectory_analyzer = TrajectoryAnalyzer()
                logger.info("轨迹分析器初始化成功")
                
                if trajectory_visualization:
                    self.trajectory_visualizer = TrajectoryVisualizer()
                    logger.info("轨迹可视化器初始化成功")
            except Exception as e:
                logger.error(f"轨迹分析器初始化失败: {e}")
                self.use_trajectory_analysis = False
        
        # 初始化存储服务
        self.tracking_storage_service = None
        if use_tracking:
            try:
                self.tracking_storage_service = TrackingStorageService()
                logger.info("跟踪存储服务初始化成功")
            except Exception as e:
                logger.error(f"跟踪存储服务初始化失败: {e}")
        
        logger.info(f"VideoProcessor初始化完成 - 检测: {use_detection}, 跟踪: {use_tracking}, "
                   f"轨迹分析: {use_trajectory_analysis}, 可视化: {trajectory_visualization}")
    
    def get_video_info(self, video_path: str) -> Dict:
        """
        获取视频的基本信息
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            包含视频信息的字典
            
        Raises:
            FileNotFoundError: 如果视频文件不存在
            ValueError: 如果无法读取视频
        """
        # 检查文件是否存在
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        # 使用OpenCV打开视频
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        try:
            # 获取视频属性
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # 计算时长（秒）
            duration = total_frames / fps if fps > 0 else 0
            
            # 获取文件大小
            file_size = os.path.getsize(video_path)
            
            info = {
                "file_path": video_path,
                "file_size_mb": round(file_size / (1024 * 1024), 2),
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "total_frames": total_frames,
                "duration_seconds": round(duration, 2),
                "duration_formatted": f"{int(duration // 60)}分{int(duration % 60)}秒",
                "resolution": f"{width}x{height}",
                "codec": "待检测"
            }
            
            logger.info(f"视频信息获取成功: {os.path.basename(video_path)}")
            logger.info(f"  分辨率: {info['resolution']}, 时长: {info['duration_formatted']}")
            logger.info(f"  帧率: {info['fps']} fps, 总帧数: {info['total_frames']}")
            
            return info
            
        except Exception as e:
            logger.error(f"获取视频信息时出错: {e}")
            raise
        finally:
            # 释放视频捕获对象
            cap.release()
    
    def load_video(self, video_path: str) -> cv2.VideoCapture:
        """
        加载视频文件并返回VideoCapture对象
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            OpenCV VideoCapture对象
            
        Raises:
            FileNotFoundError: 如果视频文件不存在
            ValueError: 如果无法打开视频
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        logger.info(f"视频加载成功: {os.path.basename(video_path)}")
        return cap
    def extract_frames(
        self, 
        video_path: str, 
        output_dir: str = None,
        interval: int = 30,
        max_frames: int = 100
    ) -> List[Dict[str, any]]:
        """
        从视频中提取关键帧
        
        Args:
            video_path: 视频文件路径
            output_dir: 输出目录（如果为None，则自动创建）
            interval: 帧间隔（每多少帧提取一帧）
            max_frames: 最大提取帧数
            
        Returns:
            包含帧信息的字典列表
            
        Raises:
            FileNotFoundError: 如果视频文件不存在
            ValueError: 如果无法处理视频
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        # 设置输出目录
        if output_dir is None:
            video_name = Path(video_path).stem
            output_dir = os.path.join("data", "processed", f"frames_{video_name}")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"开始提取帧: {os.path.basename(video_path)}")
        logger.info(f"  输出目录: {output_dir}")
        logger.info(f"  帧间隔: {interval}, 最大帧数: {max_frames}")
        
        cap = None
        try:
            # 加载视频
            cap = self.load_video(video_path)
            
            # 获取视频信息
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                raise ValueError("视频没有帧数据")
            
            logger.info(f"  视频总帧数: {total_frames}, 帧率: {fps:.2f}")
            
            extracted_frames = []
            frame_count = 0
            saved_count = 0
            
            for frame_idx in range(0, total_frames, interval):
                if saved_count >= max_frames:
                    logger.info(f"  已达到最大帧数限制: {max_frames}")
                    break
                
                # 设置到指定帧
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                
                # 读取帧
                ret, frame = cap.read()
                if not ret:
                    logger.warning(f"  无法读取帧 {frame_idx}")
                    continue
                
                # 调整帧大小（优化处理速度）
                height, width = frame.shape[:2]
                if width > 1280:  # 如果宽度超过1280，等比例缩小
                    scale = 1280 / width
                    new_width = 1280
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                # 生成文件名
                timestamp = frame_idx / fps if fps > 0 else 0
                filename = f"frame_{frame_idx:06d}_{timestamp:.2f}s.jpg"
                filepath = os.path.join(output_dir, filename)
                
                # 保存帧
                save_success = cv2.imwrite(filepath, frame)
                
                if save_success:
                    frame_info = {
                        "frame_index": frame_idx,
                        "timestamp": round(timestamp, 2),
                        "filepath": filepath,
                        "filename": filename,
                        "width": frame.shape[1],
                        "height": frame.shape[0],
                        "channels": frame.shape[2] if len(frame.shape) > 2 else 1
                    }
                    extracted_frames.append(frame_info)
                    saved_count += 1
                    
                    # 每10帧显示一次进度
                    if saved_count % 10 == 0:
                        progress = (frame_idx / total_frames) * 100
                        logger.info(f"  进度: {progress:.1f}%, 已保存: {saved_count}帧")
                
                frame_count += 1
            
            logger.info(f"✅ 帧提取完成: 共提取 {saved_count} 帧")
            logger.info(f"  保存到: {output_dir}")
            
            return extracted_frames
            
        except Exception as e:
            logger.error(f"❌ 提取帧失败: {e}")
            raise
        finally:
            if cap is not None:
                cap.release()
    
    def save_frame(self, frame: np.ndarray, output_path: str) -> bool:
        """
        保存帧为图片
        
        Args:
            frame: 图像帧（numpy数组）
            output_path: 输出文件路径
            
        Returns:
            保存是否成功
        """
        try:
            # 确保输出目录存在
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            # 保存图像
            success = cv2.imwrite(output_path, frame)
            
            if success:
                logger.info(f"✅ 帧保存成功: {output_path}")
            else:
                logger.error(f"❌ 帧保存失败: {output_path}")
            
            return success
            
        except Exception as e:
            logger.error(f"❌ 保存帧时出错: {e}")
            return False
        
    def detect_objects_in_frame(
        self, 
        frame: np.ndarray,
        confidence_threshold: float = 0.5,
        save_result: bool = False,
        output_path: Optional[str] = None
    ) -> Optional[DetectionResult]:
        """
        检测单帧图像中的对象
        
        Args:
            frame: 输入的图像帧（BGR格式）
            confidence_threshold: 置信度阈值
            save_result: 是否保存带检测框的图像
            output_path: 保存路径（如果save_result为True）
            
        Returns:
            DetectionResult对象或None（如果检测失败）
            
        Raises:
            ValueError: 如果没有检测器可用或帧为空
        """
        # 检查检测器是否可用
        if self.detector is None:
            logger.warning("⚠️ 目标检测器未启用，跳过检测")
            return None
        
        # 检查帧是否有效
        if frame is None or frame.size == 0:
            raise ValueError("输入帧为空或无效")
        
        try:
            # 调用ObjectDetector进行检测
            detection_result = self.detector.detect_frame(
                frame=frame,
                confidence_threshold=confidence_threshold
            )
            
            if detection_result and detection_result.detections:
                logger.debug(f"✅ 检测到 {len(detection_result.detections)} 个对象")
                
                # 如果需要保存带检测框的图像
                if save_result and output_path:
                    # 使用detector的可视化方法
                    annotated_frame = self.detector.visualize_detections(
                        frame=frame,
                        detection_result=detection_result
                    )
                    cv2.imwrite(output_path, annotated_frame)
                    logger.info(f"✅ 检测结果保存到: {output_path}")
            
            return detection_result
            
        except Exception as e:
            logger.error(f"❌ 帧检测失败: {e}")
            return None
    
        def detect_and_store_objects_in_frame(self,
        frame: np.ndarray,
        frame_index: int,
        db_frame_id: Optional[int] = None,
        task_id: Optional[int] = None,
        confidence_threshold: float = 0.5
    ) -> Tuple[Dict[str, Any], List[Any]]:
            """
        检测帧中的对象并保存结果到数据库
        
        参数:
            frame: 视频帧 (BGR格式)
            frame_index: 帧索引
            db_frame_id: video_frames表中的记录ID
            task_id: 视频任务ID
            confidence_threshold: 检测置信度阈值
            
        返回:
            Tuple[检测结果字典, 数据库记录列表]
            """
        if self.detector is None:
            self.logger.warning("⚠️ 检测器未初始化，正在初始化...")
            self.initialize_detector()
        
        try:
            # 使用新的检测和存储方法
            frame_result, db_records = self.detector.detect_and_store_frame(
                frame=frame,
                frame_id=frame_index,
                db_frame_id=db_frame_id,
                confidence_threshold=confidence_threshold,
                save_to_db=(db_frame_id is not None)
            )
            
            # 转换为字典格式
            result_dict = frame_result.to_dict()
            
            # 添加任务ID信息
            if task_id is not None:
                result_dict["task_id"] = task_id
            
            self.logger.info(f"✅ 帧 {frame_index} 检测完成: "
                           f"{len(result_dict['detections'])} 个对象, "
                           f"保存到DB: {len(db_records)} 条记录")
            
            return result_dict, db_records
            
        except Exception as e:
            self.logger.error(f"❌ 检测并存储帧 {frame_index} 失败: {e}")
            return {"error": str(e), "frame_index": frame_index}, []
    
    
    def detect_and_store_objects_in_video(
        self,
        video_path: str,
        task_id: int,
        frames_to_process: Optional[List[int]] = None,
        confidence_threshold: float = 0.5,
        save_every_n_frames: int = 1,
        update_task_progress: bool = True
    ) -> Dict[str, Any]:
        """
        检测视频中的对象并批量保存结果到数据库
        
        参数:
            video_path: 视频文件路径
            task_id: 视频任务ID
            frames_to_process: 要处理的帧索引列表，None表示处理所有帧
            confidence_threshold: 检测置信度阈值
            save_every_n_frames: 每N帧保存一次（性能优化）
            update_task_progress: 是否更新任务进度
            
        返回:
            处理结果统计
        """
        from ...models.video_models import VideoAnalysis, VideoFrame
        from ...core.database.session import get_db
        
        self.logger.info(f"🎬 开始视频对象检测和存储: {video_path}")
        self.logger.info(f"📊 任务ID: {task_id}, 置信度阈值: {confidence_threshold}")
        
        if self.detector is None:
            self.initialize_detector()
        
        # 获取数据库会话
        db = next(get_db())
        
        # 获取视频信息
        video_info = self.get_video_info(video_path)
        if not video_info:
            return {"error": "无法获取视频信息", "task_id": task_id}
        
        # 更新任务状态为处理中
        if update_task_progress:
            try:
                task = db.query(VideoAnalysis).filter(VideoAnalysis.id == task_id).first()
                if task:
                    task.processing_stage = "object_detection"
                    task.progress = 0.1  # 10% 开始检测
                    db.commit()
            except Exception as e:
                self.logger.warning(f"⚠️ 更新任务状态失败: {e}")
        
        # 加载视频
        video_frames = self.load_video(video_path)
        if video_frames is None or len(video_frames) == 0:
            return {"error": "无法加载视频帧", "task_id": task_id}
        
        # 确定要处理的帧
        total_frames = len(video_frames)
        if frames_to_process is None:
            frames_to_process = list(range(0, total_frames, save_every_n_frames))
        
        frames_to_process_count = len(frames_to_process)
        self.logger.info(f"📈 总共 {total_frames} 帧，将处理 {frames_to_process_count} 帧")
        
        # 获取或创建VideoFrame记录
        db_frame_records = {}
        try:
            # 查询数据库中已存在的帧记录
            existing_frames = db.query(VideoFrame)\
                .filter(VideoFrame.task_id == task_id)\
                .all()
            
            # 创建映射：frame_index -> db_frame_id
            for frame_record in existing_frames:
                db_frame_records[frame_record.frame_index] = frame_record.id
            
            self.logger.info(f"📋 找到 {len(existing_frames)} 个现有的帧记录")
            
        except Exception as e:
            self.logger.error(f"❌ 查询帧记录失败: {e}")
            return {"error": f"数据库查询失败: {str(e)}", "task_id": task_id}
        
        # 处理每一帧
        results_summary = {
            "task_id": task_id,
            "total_frames_processed": 0,
            "total_detections": 0,
            "frames_with_detections": 0,
            "detections_by_class": {},
            "db_records_saved": 0,
            "errors": [],
            "processing_time": 0.0
        }
        
        import time
        start_time = time.time()
        
        # 批量处理
        batch_size = max(1, min(frames_to_process_count, self.batch_size if hasattr(self, "batch_size") else 10))
        frames_processed = 0
        
        for batch_start in range(0, frames_to_process_count, batch_size):
            batch_indices = frames_to_process[batch_start:batch_start + batch_size]
            
            # 准备批量数据
            batch_frames = []
            batch_frame_indices = []
            batch_db_frame_ids = []
            
            for frame_index in batch_indices:
                if frame_index < total_frames:
                    # 获取帧图像
                    frame = video_frames[frame_index]
                    batch_frames.append(frame)
                    batch_frame_indices.append(frame_index)
                    
                    # 获取数据库帧ID，如果没有则创建
                    if frame_index in db_frame_records:
                        batch_db_frame_ids.append(db_frame_records[frame_index])
                    else:
                        try:
                            # 创建新的VideoFrame记录
                            frame_record = VideoFrame(
                                task_id=task_id,
                                analysis_id=analysis_id,
                                frame_index=frame_index,
                                timestamp=frame_index / video_info["fps"],
                                width=video_info["width"],
                                height=video_info["height"],
                                frame_path=f"frame_{frame_index:06d}.jpg",
                                has_detections=False  # 将在检测后更新
                            )
                            db.add(frame_record)
                            db.commit()
                            db.refresh(frame_record)
                            
                            db_frame_records[frame_index] = frame_record.id
                            batch_db_frame_ids.append(frame_record.id)
                            
                        except Exception as e:
                            self.logger.error(f"❌ 创建帧记录 {frame_index} 失败: {e}")
                            batch_db_frame_ids.append(None)
            
            # 批量检测和存储
            if batch_frames:
                try:
                    batch_results = self.detector.detect_and_store_video_frames(
                        frames=batch_frames,
                        frame_ids=batch_frame_indices,
                        db_frame_ids=batch_db_frame_ids,
                        confidence_threshold=confidence_threshold,
                        batch_size=batch_size
                    )
                    
                    # 处理结果
                    for i, (frame_result, db_records) in enumerate(batch_results):
                        frame_index = batch_frame_indices[i]
                        frames_processed += 1
                        
                        # 更新统计
                        detections_count = len(frame_result.detections)
                        results_summary["total_detections"] += detections_count
                        results_summary["db_records_saved"] += len(db_records)
                        
                        if detections_count > 0:
                            results_summary["frames_with_detections"] += 1
                            
                            # 按类别统计
                            for detection in frame_result.detections:
                                class_name = detection["class_name"]
                                results_summary["detections_by_class"][class_name] = \
                                    results_summary["detections_by_class"].get(class_name, 0) + 1
                        
                        # 更新进度
                        if update_task_progress and frames_processed % 5 == 0:
                            progress = 0.1 + 0.8 * (frames_processed / frames_to_process_count)
                            try:
                                task = db.query(VideoAnalysis).filter(VideoAnalysis.id == task_id).first()
                                if task:
                                    task.progress = min(0.9, progress)
                                    task.processing_stage = f"object_detection ({frames_processed}/{frames_to_process_count})"
                                    db.commit()
                            except Exception as e:
                                self.logger.warning(f"⚠️ 更新进度失败: {e}")
                
                except Exception as e:
                    error_msg = f"批量处理失败: {str(e)}"
                    self.logger.error(f"❌ {error_msg}")
                    results_summary["errors"].append(error_msg)
            
            # 显示进度
            progress_percent = (batch_start + len(batch_indices)) / frames_to_process_count * 100
            self.logger.info(f"📊 进度: {progress_percent:.1f}% "
                           f"({batch_start + len(batch_indices)}/{frames_to_process_count} 帧)")
        
        # 计算总时间
        processing_time = time.time() - start_time
        results_summary["processing_time"] = processing_time
        results_summary["total_frames_processed"] = frames_processed
        
        # 更新最终任务状态
        if update_task_progress:
            try:
                task = db.query(VideoAnalysis).filter(VideoAnalysis.id == task_id).first()
                if task:
                    task.progress = 0.9  # 检测完成，90%
                    task.processing_stage = "object_detection_completed"
                    
                    # 保存检测统计
                    task.detection_stats = {
                        "frames_processed": frames_processed,
                        "total_detections": results_summary["total_detections"],
                        "processing_time": processing_time,
                        "fps": frames_processed / processing_time if processing_time > 0 else 0
                    }
                    
                    db.commit()
            except Exception as e:
                self.logger.warning(f"⚠️ 更新最终任务状态失败: {e}")
        
        self.logger.info(f"✅ 视频检测和存储完成!")
        self.logger.info(f"   处理帧数: {frames_processed}")
        self.logger.info(f"   总检测数: {results_summary['total_detections']}")
        self.logger.info(f"   数据库记录: {results_summary['db_records_saved']}")
        self.logger.info(f"   处理时间: {processing_time:.2f}s")
        self.logger.info(f"   速度: {frames_processed/processing_time:.1f} FPS")
        
        return results_summary

    def process_video_with_tracking(
        self,
        video_path: str,
        task_id: int,
        analysis_id: Optional[int] = None,
        interval: int = 30,
        max_frames: int = 50,
        confidence_threshold: float = 0.5,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        处理视频并执行目标检测与跟踪（完整流程）
        
        Args:
            video_path: 视频文件路径
            task_id: 视频任务ID（用于数据库关联）
            analysis_id: 视频分析ID（必填，不能为NULL）
            interval: 处理间隔（每多少帧处理一次）
            max_frames: 最大处理帧数
            confidence_threshold: 置信度阈值
            output_dir: 输出目录（保存带检测框和跟踪ID的帧）
            
        Returns:
            包含处理结果的字典
            
        Raises:
            ValueError: 如果检测器或跟踪器未启用
        """
        # 检查检测器和跟踪器
        if self.detector is None:
            raise ValueError("目标检测器未启用，请先启用检测功能")
        if self.tracker is None:
            raise ValueError("目标跟踪器未启用，请先启用跟踪功能")
        
        logger.info("🚀 开始视频处理（检测 + 跟踪）")
        logger.info(f"  视频: {os.path.basename(video_path)}")
        logger.info(f"  任务ID: {task_id}")
        logger.info(f"  分析ID: {analysis_id}")
        logger.info(f"  处理间隔: {interval}帧, 最大帧数: {max_frames}")
        
        # 创建输出目录
        if output_dir is None:
            video_name = Path(video_path).stem
            output_dir = os.path.join("data", "processed", f"tracking_{video_name}")
        os.makedirs(output_dir, exist_ok=True)
        
        cap = None
        all_results = {
            "video_task_id": task_id,
            "analysis_id": analysis_id,
            "video_path": video_path,
            "total_frames": 0,
            "processed_frames": 0,
            "detected_objects": 0,
            "tracked_objects": 0,
            "tracking_results": [],
            "output_dir": output_dir,
            "start_time": time.time()
        }
        frame_id_map = {}  # frame_idx -> db_frame_id
        try:
            # 加载视频
            cap = self.load_video(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_info = {
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": fps if fps > 0 else 30.0
            }
            if total_frames == 0:
                raise ValueError("视频没有帧数据")
            
            all_results["total_frames"] = total_frames
            all_results["fps"] = fps
            
            logger.info(f"  视频总帧数: {total_frames}, 帧率: {fps:.2f}")
            
            # 存储视频级别的跟踪结果
            video_tracking_results = []
            
            # 逐帧处理
            processed_count = 0
            frame_batch = []
            frame_indices = []
            
            # 导入数据库模块（局部导入避免循环依赖）
            try:
                from ...core.database.session import get_db
                from ...models.video_models import VideoFrame
                
                # 创建数据库会话
                db_gen = get_db()
                db = next(db_gen)
                
                # 为每个将要处理的帧创建数据库记录
                logger.info("📊 准备创建数据库帧记录...")
                
            except Exception as e:
                logger.warning(f"⚠️  无法初始化数据库连接: {e}")
                db = None

            for frame_idx in range(0, total_frames, interval):
                if processed_count >= max_frames:
                    logger.info(f"  已达到最大处理帧数: {max_frames}")
                    break
                
                # 设置到指定帧
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                
                # 读取帧
                ret, frame = cap.read()
                if not ret:
                    logger.warning(f"  无法读取帧 {frame_idx}")
                    continue
                
                # 调整帧大小（优化处理速度）
                height, width = frame.shape[:2]
                if width > 1280:
                    scale = 1280 / width
                    new_width = 1280
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                # 存储帧和索引
                frame_batch.append(frame)
                frame_indices.append(frame_idx)
                processed_count += 1
                
                # 每处理10帧显示一次进度
                if processed_count % 10 == 0:
                    progress = (frame_idx / total_frames) * 100
                    logger.info(f"  进度: {progress:.1f}%, 已处理: {processed_count}帧")
            
            logger.info(f"✅ 视频加载完成，共 {processed_count} 帧待处理")
            
            # 创建数据库帧记录（如果有数据库连接）
            if db is not None:
                try:
                    logger.info(f"📊 创建数据库帧记录 ({len(frame_indices)} 帧)...")
                    for frame_idx in frame_indices:
                        # 检查是否已存在
                        existing_frame = db.query(VideoFrame).filter(
                            VideoFrame.task_id == task_id,
                            VideoFrame.frame_index == frame_idx
                        ).first()
                        
                        if existing_frame:
                            frame_id_map[frame_idx] = existing_frame.id
                            logger.debug(f"    使用现有帧记录: {frame_idx} -> ID {existing_frame.id}")
                        else:
                            # 创建新记录 - ✅ 使用传入的analysis_id
                            frame_record = VideoFrame(
                                task_id=task_id,
                                analysis_id=analysis_id,  # ✅ 关键修复：使用传入的analysis_id
                                frame_index=frame_idx,
                                frame_number=frame_idx,
                                timestamp=frame_idx / video_info["fps"],
                                frame_path=f"frame_{frame_idx:06d}.jpg",
                                is_keyframe=False,
                                frame_type="normal",
                                width=video_info["width"],
                                height=video_info["height"],
                                has_detections=False
                            )
                            db.add(frame_record)
                            db.commit()
                            db.refresh(frame_record)
                            frame_id_map[frame_idx] = frame_record.id
                            logger.info(f"    创建帧记录: {frame_idx} -> ID {frame_record.id}")
                    
                    logger.info(f"✅ 创建了 {len(frame_id_map)} 个帧记录")
                except Exception as e:
                    logger.warning(f"⚠️  创建数据库帧记录失败，将使用帧索引作为ID: {e}")
                    # 如果失败，使用帧索引作为映射
                    for frame_idx in frame_indices:
                        frame_id_map[frame_idx] = frame_idx
                    if db:
                        db.rollback()
            else:
                # 没有数据库连接，使用帧索引作为映射
                logger.info("📝 无数据库连接，使用帧索引作为ID")
                for frame_idx in frame_indices:
                    frame_id_map[frame_idx] = frame_idx

            # 批量处理所有帧
            if processed_count > 0:
                logger.info("🎯 开始批量检测和跟踪...")
                
                # ========== 并行优化：GPU批量检测 + CPU并行跟踪 ==========
                
                # 1. GPU批量检测（一次性检测所有帧）
                logger.info(f"🔍 GPU批量检测 {len(frame_batch)} 帧...")
                try:
                    batch_results = self.detector.detect_batch(
                        frames=frame_batch,
                        frame_ids=frame_indices,
                        confidence_threshold=confidence_threshold
                    )
                    logger.info(f"✅ 批量检测完成")
                except Exception as e:
                    logger.error(f"❌ 批量检测失败，回退到逐帧检测: {e}")
                    # 回退到原逻辑
                    batch_results = []
                    for i, (frame, frame_idx) in enumerate(zip(frame_batch, frame_indices)):
                        result = self.detector.detect_frame(
                            frame, 
                            frame_id=frame_idx,
                            confidence_threshold=confidence_threshold
                        )
                        batch_results.append(result)
                
                # 2. CPU并行跟踪（使用ThreadPoolExecutor）
                logger.info("🏃 CPU并行跟踪处理...")
                import concurrent.futures
                from concurrent.futures import ThreadPoolExecutor
                
                # 准备跟踪任务
                track_tasks = []
                for i, (frame, frame_idx, detection_result) in enumerate(zip(frame_batch, frame_indices, batch_results)):
                    # ✅ 1. 先初始化空列表
                    dets_for_tracking = []
                    
                    # ✅ 2. 如果有检测结果，才转换
                    if detection_result and detection_result.detections:
                        all_results["detected_objects"] += len(detection_result.detections)
                        
                        for det in detection_result.detections:
                            if det['confidence'] >= confidence_threshold:
                                if det['class_id'] in [0, 32]:
                                    dets_for_tracking.append({
                                        'bbox': [float(det['bbox'][0]), float(det['bbox'][1]), 
                                                float(det['bbox'][2]), float(det['bbox'][3])],
                                        'confidence': float(det['confidence']),
                                        'class_id': det['class_id'],
                                        'class_name': det['class_name']
                                    })
                    
                    # ✅ 3. 无论是否有检测结果，都添加任务（空列表也添加）
                    track_tasks.append((i, frame, frame_idx, dets_for_tracking))
                
                # 并行执行跟踪
                video_tracking_results = {}  # ✅ 改为字典，键是task_idx                

                # 使用线程池并行执行
                with ThreadPoolExecutor(max_workers=4) as executor:
                    future_to_task = {}
                    for task in track_tasks:
                        task_idx, frame, frame_idx, dets_for_tracking = task
                        future = executor.submit(
                            self.tracker.update,
                            dets_for_tracking,
                            frame,
                            frame_idx
                        )
                        future_to_task[future] = task
                    
                    for future in concurrent.futures.as_completed(future_to_task):
                        task = future_to_task[future]
                        try:
                            tracked_objects = future.result()
                            
                            if tracked_objects:
                                # 获取任务信息
                                task_idx, frame, frame_idx, dets = task
                                
                                # 创建 FrameTrackingResult 对象
                                from ..tracking.tracking_models import FrameTrackingResult, TrackedObject
                                
                                result_obj = FrameTrackingResult(
                                    frame_number=frame_idx,
                                    timestamp=frame_idx / fps if fps > 0 else 0,
                                    tracked_objects=[]
                                )
                                
                                # 转换跟踪结果
                                for obj in tracked_objects:
                                    # 从 obj.last_detection 获取边界框
                                    last_det = obj.last_detection
                                    if last_det and last_det.data:
                                        bbox = last_det.data.get('bbox', [0, 0, 0, 0])
                                        class_id = last_det.label
                                        confidence = last_det.scores[0] if last_det.scores is not None else 0.5
                                        class_name = last_det.data.get('class_name', 'unknown')
                                    else:
                                        continue
                                    
                                    # 计算中心点
                                    center_x = (bbox[0] + bbox[2]) / 2
                                    center_y = (bbox[1] + bbox[3]) / 2
                                    
                                    tracked_obj = TrackedObject(
                                        track_id=obj.id,
                                        object_class=class_name,
                                        class_id=class_id,
                                        confidence=confidence,
                                        bbox=tuple(bbox),
                                        center=(center_x, center_y),
                                        velocity=[0, 0],
                                        age=1,
                                        is_player=(class_id == 0)
                                    )
                                    result_obj.tracked_objects.append(tracked_obj)
                                
                                video_tracking_results[task_idx] = result_obj
                                all_results["tracked_objects"] += len(result_obj.tracked_objects)
                                
                        except Exception as e:
                            logger.error(f"跟踪任务执行失败: {e}")
                
                logger.info(f"✅ 并行跟踪完成，跟踪到 {all_results['tracked_objects']} 个对象")
                
                # 3. 并行保存结果（数据库 + 可视化）
                logger.info("💾 并行保存结果...")
                save_tasks = []
                
                for i, (frame, frame_idx, tracking_result) in enumerate(zip(frame_batch, frame_indices, video_tracking_results.values())):
                    if tracking_result is not None:
                        save_tasks.append((i, frame, frame_idx, tracking_result))
                
                def save_frame_results(task):
                    """保存单帧结果"""
                    task_idx, frame, frame_idx, tracking_result = task
                    
                    try:
                        # 保存到数据库
                        if self.tracking_storage_service:
                            db_results = self.tracking_storage_service.save_frame_tracking_result(
                                frame_id=frame_id_map.get(frame_idx, frame_idx),
                                frame_result=tracking_result
                            )
                        
                        # 可视化保存
                        output_filename = f"frame_{frame_idx:06d}_tracking.jpg"
                        output_path = os.path.join(output_dir, output_filename)
                        self._save_frame_with_tracking(frame, tracking_result, output_path)
                        
                        return True
                    except Exception as e:
                        logger.warning(f"帧 {frame_idx} 保存失败: {e}")
                        return False
                
                # 并行保存
                with ThreadPoolExecutor(max_workers=2) as executor:
                    save_futures = [executor.submit(save_frame_results, task) for task in save_tasks]
                    save_success = sum(1 for f in save_futures if f.result() is True)
                
                logger.info(f"💾 保存完成: {save_success}/{len(save_tasks)} 帧成功")
                # ========== 并行优化结束 ==========
            
            # 创建视频级别的跟踪总结
            if video_tracking_results:
                # 提取所有唯一的跟踪ID
                track_ids = []
                for frame_result in video_tracking_results.values():
                    if frame_result and hasattr(frame_result, 'tracked_objects'):
                        for obj in frame_result.tracked_objects:
                            if obj.track_id not in track_ids:
                                track_ids.append(obj.track_id)
                logger.info(f"  发现唯一跟踪ID: {len(track_ids)} 个")
                
                video_tracking_summary = VideoTrackingResult(
                    video_id=str(task_id),
                    total_frames=processed_count,
                    frame_results=list(video_tracking_results.values()),
                    track_ids=track_ids
                )
                
                # 保存视频级别的跟踪总结
                try:
                    if self.tracking_storage_service:
                        track_summary = self.tracking_storage_service.save_video_tracking_result(
                            video_task_id=task_id,
                            video_result=video_tracking_summary
                        )
                        # 如果track_summary是字典，使用get方法
                        if isinstance(track_summary, dict):
                            summary_id = track_summary.get('id')
                            logger.info(f"✅ 视频跟踪总结已保存，总结ID: {summary_id}")
                            all_results["track_summary_id"] = summary_id
                        else:
                            # 如果是对象，使用.id
                            logger.info(f"✅ 视频跟踪总结已保存，总结ID: {track_summary.id}")
                            all_results["track_summary_id"] = track_summary.id
                except Exception as e:
                    logger.error(f"保存视频跟踪总结时出错: {e}")
            
            all_results["processed_frames"] = processed_count
            all_results["end_time"] = time.time()
            all_results["processing_time"] = all_results["end_time"] - all_results["start_time"]
            
            logger.info(f"🎉 视频处理完成！")
            logger.info(f"  总处理时间: {all_results['processing_time']:.2f} 秒")
            logger.info(f"  平均速度: {processed_count / all_results['processing_time']:.2f} FPS")
            
            return all_results
            
        except Exception as e:
            logger.error(f"❌ 视频处理失败: {e}")
            raise
        finally:
            if cap is not None:
                cap.release()
                logger.debug("视频资源已释放")

    def _save_frame_with_tracking(
        self, 
        frame: np.ndarray, 
        frame_tracking_result: 'FrameTrackingResult',
        output_path: str
    ) -> bool:
        """
        保存带跟踪框和ID的可视化帧
        
        Args:
            frame: 原始帧图像
            frame_tracking_result: 帧跟踪结果
            output_path: 输出路径
            
        Returns:
            是否保存成功
        """
        try:
            # 复制帧以避免修改原始数据
            visualized_frame = frame.copy()
            
            # 为每个跟踪对象绘制框和ID
            for tracked_obj in frame_tracking_result.tracked_objects:
                bbox = tracked_obj.bbox  # [x1, y1, x2, y2]
                
                # 确保边界框坐标是整数
                x1, y1, x2, y2 = map(int, bbox)
                
                # 检查边界框是否有效
                if x1 >= x2 or y1 >= y2:
                    continue
                
                # 根据对象类型选择颜色
                if tracked_obj.class_id == 0:  # 球员
                    color = (0, 255, 0)  # 绿色
                    label = f"Player {tracked_obj.track_id}"
                elif tracked_obj.class_id == 32:  # 篮球
                    color = (0, 165, 255)  # 橙色
                    label = f"Ball {tracked_obj.track_id}"
                else:
                    color = (255, 255, 0)  # 青色
                    label = f"Obj {tracked_obj.class_id}-{tracked_obj.track_id}"
                
                # 绘制边界框
                cv2.rectangle(
                    visualized_frame, 
                    (x1, y1), 
                    (x2, y2), 
                    color, 
                    2
                )
                
                # 绘制标签背景
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(
                    visualized_frame,
                    (x1, y1 - label_size[1] - 10),
                    (x1 + label_size[0] + 10, y1),
                    color,
                    -1  # 填充
                )
                
                # 绘制标签文字
                cv2.putText(
                    visualized_frame,
                    label,
                    (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),  # 黑色文字
                    2
                )
                
                # 绘制轨迹点（如果有）
                if hasattr(tracked_obj, 'trail') and tracked_obj.trail:
                    trail_points = []
                    for point in tracked_obj.trail[-10:]:  # 只显示最近10个点
                        if len(point) >= 2:
                            trail_points.append((int(point[0]), int(point[1])))
                    
                    # 绘制轨迹线
                    if len(trail_points) >= 2:
                        for i in range(1, len(trail_points)):
                            cv2.line(
                                visualized_frame,
                                trail_points[i-1],
                                trail_points[i],
                                color,
                                1,
                                cv2.LINE_AA
                            )
            
            # 添加帧信息
            info_text = f"Frame: {frame_tracking_result.frame_number} | Objects: {len(frame_tracking_result.tracked_objects)}"
            cv2.putText(
                visualized_frame,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),  # 白色
                2
            )
            
            # 保存帧
            success = cv2.imwrite(output_path, visualized_frame)
            
            if success:
                logger.debug(f"可视化帧已保存: {output_path}")
            else:
                logger.warning(f"无法保存可视化帧: {output_path}")
            
            return success
            
        except Exception as e:
            logger.error(f"保存可视化帧时出错: {e}")
            return False

    def _visualize_trajectories(
        self,
        video_path: str,
        player_trajectories: List["PlayerTrajectory"],
        trajectory_analysis: "TrajectoryAnalysis",
        output_dir: Path,
        frame_shape: Tuple[int, int]
    ):
        """
        轨迹可视化处理
        
        Args:
            video_path: 视频文件路径
            player_trajectories: 球员轨迹列表
            trajectory_analysis: 轨迹分析结果
            output_dir: 输出目录
            frame_shape: 帧尺寸 (宽度, 高度)
        """
        try:
            logger.info("执行轨迹可视化...")
            
            # 创建可视化输出目录
            vis_output_dir = output_dir / "trajectory_visualization"
            vis_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 1. 加载视频
            video_cap = self.load_video(video_path)
            if not video_cap or not video_cap.isOpened():
                logger.error("无法加载视频进行可视化")
                return
            
            # 2. 创建轨迹摘要图像
            summary_image = self.trajectory_visualizer.create_analysis_summary_image(
                trajectory_analysis, 
                frame_shape=(800, 600)
            )
            
            summary_path = vis_output_dir / "trajectory_summary.png"
            self.trajectory_visualizer.save_visualization(summary_image, str(summary_path))
            logger.info(f"轨迹摘要图像已保存: {summary_path}")
            
            # 3. 处理关键帧可视化
            frame_count = 0
            saved_frame_count = 0
            max_frames_to_process = 100  # 限制处理的帧数，避免处理时间过长
            
            while video_cap.isOpened() and saved_frame_count < max_frames_to_process:
                ret, frame = video_cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # 每10帧处理一帧，避免太多
                if frame_count % 10 != 0:
                    continue
                
                # 应用不同的可视化效果
                frame_with_trajectory = self.trajectory_visualizer.draw_trajectories_on_frame(
                    frame.copy(), 
                    player_trajectories, 
                    frame_count,
                    frame_shape
                )
                
                frame_with_heatmap = self.trajectory_visualizer.draw_heatmap_on_frame(
                    frame.copy(),
                    player_trajectories,
                    frame_shape
                )
                
                frame_with_vectors = self.trajectory_visualizer.draw_velocity_vectors(
                    frame.copy(),
                    player_trajectories,
                    frame_count,
                    frame_shape
                )
                
                frame_with_court = self.trajectory_visualizer.draw_court_overlay(
                    frame.copy(),
                    frame_shape
                )
                
                # 保存可视化结果
                if frame_with_trajectory is not None:
                    trajectory_path = vis_output_dir / f"frame_{frame_count:04d}_trajectory.jpg"
                    self.trajectory_visualizer.save_visualization(frame_with_trajectory, str(trajectory_path))
                
                if frame_with_heatmap is not None:
                    heatmap_path = vis_output_dir / f"frame_{frame_count:04d}_heatmap.jpg"
                    self.trajectory_visualizer.save_visualization(frame_with_heatmap, str(heatmap_path))
                
                if frame_with_vectors is not None:
                    vectors_path = vis_output_dir / f"frame_{frame_count:04d}_vectors.jpg"
                    self.trajectory_visualizer.save_visualization(frame_with_vectors, str(vectors_path))
                
                if frame_with_court is not None:
                    court_path = vis_output_dir / f"frame_{frame_count:04d}_court.jpg"
                    self.trajectory_visualizer.save_visualization(frame_with_court, str(court_path))
                
                saved_frame_count += 1
                
                if saved_frame_count % 10 == 0:
                    logger.info(f"已处理 {saved_frame_count} 帧进行可视化")
            
            # 4. 创建组合可视化（可选）
            if saved_frame_count > 0:
                self._create_composite_visualization(vis_output_dir, saved_frame_count)
            
            video_cap.release()
            logger.info(f"轨迹可视化完成，保存到: {vis_output_dir}")
            
        except Exception as e:
            logger.error(f"轨迹可视化失败: {e}")
    
    def _create_composite_visualization(self, output_dir: Path, frame_count: int):
        """
        创建组合可视化图像（将多个可视化效果合并）
        
        Args:
            output_dir: 输出目录
            frame_count: 处理的帧数
        """
        try:
            # 这里可以添加代码来创建组合可视化
            # 例如：将轨迹、热力图、速度矢量合并到一个图像中
            logger.info(f"可以在此处扩展组合可视化功能，处理了 {frame_count} 帧")
            
            # 创建简单的README文件说明可视化结果
            readme_path = output_dir / "README.md"
            with open(readme_path, 'w', encoding='utf-8') as f:
                f.write("# 轨迹可视化结果\n\n")
                f.write("本目录包含以下可视化效果：\n\n")
                f.write("1. **轨迹线** (`*_trajectory.jpg`): 显示球员移动轨迹\n")
                f.write("2. **热力图** (`*_heatmap.jpg`): 显示球员活动密度\n")
                f.write("3. **速度矢量** (`*_vectors.jpg`): 显示球员移动方向和速度\n")
                f.write("4. **篮球场覆盖** (`*_court.jpg`): 显示篮球场标记\n")
                f.write("5. **轨迹摘要** (`trajectory_summary.png`): 统计分析结果\n\n")
                f.write(f"共处理了 {frame_count} 个关键帧。\n")
            
            logger.info(f"创建了可视化说明文件: {readme_path}")
            
        except Exception as e:
            logger.error(f"创建组合可视化失败: {e}")
    def detect_objects_in_video(
        self,
        video_path: str,
        interval: int = 30,
        max_frames: int = 20,
        confidence_threshold: float = 0.5,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        检测视频中的对象（逐帧）
        
        Args:
            video_path: 视频文件路径
            interval: 检测间隔（每多少帧检测一次）
            max_frames: 最大检测帧数
            confidence_threshold: 置信度阈值
            output_dir: 输出目录（保存带检测框的帧）
            
        Returns:
            包含检测结果的字典
        """
        if self.detector is None:
            raise ValueError("目标检测器未启用，请先初始化检测器")
        
        logger.info(f"🎬 开始视频对象检测: {os.path.basename(video_path)}")
        logger.info(f"  间隔: {interval}帧, 最大帧数: {max_frames}")
        
        # 创建输出目录
        if output_dir is None:
            video_name = Path(video_path).stem
            output_dir = os.path.join("data", "processed", f"detections_{video_name}")
        os.makedirs(output_dir, exist_ok=True)
        
        cap = None
        try:
            # 加载视频
            cap = self.load_video(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                raise ValueError("视频没有帧数据")
            
            logger.info(f"  视频总帧数: {total_frames}, 帧率: {fps:.2f}")
            
            # 存储所有检测结果
            all_detections = []
            detected_count = 0
            processed_count = 0
            
            for frame_idx in range(0, total_frames, interval):
                if processed_count >= max_frames:
                    logger.info(f"  已达到最大检测帧数: {max_frames}")
                    break
                
                # 设置到指定帧
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                
                # 读取帧
                ret, frame = cap.read()
                if not ret:
                    logger.warning(f"  无法读取帧 {frame_idx}")
                    continue
                
                # 调整帧大小（优化处理速度）
                height, width = frame.shape[:2]
                if width > 1280:
                    scale = 1280 / width
                    new_width = 1280
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                # 生成输出文件名
                timestamp = frame_idx / fps if fps > 0 else 0
                base_filename = f"detection_{frame_idx:06d}_{timestamp:.2f}s"
                
                # 检测对象
                                # 检测对象
                detection_result = self.detect_objects_in_frame(
                    frame=frame,
                    confidence_threshold=confidence_threshold,
                    save_result=True,
                    output_path=os.path.join(output_dir, f"{base_filename}.jpg")
                )
                
                # 保存检测结果
                if detection_result and detection_result.detections:
                    # 提取篮球相关的检测结果
                    basketball_detections = []
                    for detection in detection_result.detections:
                        if detection["class_name"] == "sports ball":  # 注意：detection是字典
                            basketball_detections.append(detection)
                    
                    frame_info = {
                        "frame_index": frame_idx,
                        "timestamp": round(timestamp, 2),
                        "detection_count": len(detection_result.detections),
                        "basketball_count": len(basketball_detections),
                        "detections": [
                            {
                                "class_name": d["class_name"],  # 注意：d是字典
                                "confidence": float(d["confidence"]),
                                "bbox": {
                                    "x1": int(d["bbox"][0]),
                                    "y1": int(d["bbox"][1]),
                                    "x2": int(d["bbox"][2]),
                                    "y2": int(d["bbox"][3])
                                }
                            }
                            for d in detection_result.detections
                        ],
                        "image_path": os.path.join(output_dir, f"{base_filename}.jpg")
                    }
                    all_detections.append(frame_info)
                
                processed_count += 1
                
                # 显示进度
                if processed_count % 5 == 0:
                    progress = (frame_idx / total_frames) * 100
                    logger.info(f"  进度: {progress:.1f}%, 已处理: {processed_count}帧, 检测到: {detected_count}帧")
            
            # 汇总统计
            total_objects = sum(len(f["detections"]) for f in all_detections)
            total_basketballs = sum(f["basketball_count"] for f in all_detections)
            
            logger.info(f"✅ 视频检测完成！")
            logger.info(f"  处理帧数: {processed_count}")
            logger.info(f"  成功检测帧数: {detected_count}")
            logger.info(f"  检测到对象总数: {total_objects}")
            logger.info(f"  检测到篮球数: {total_basketballs}")
            logger.info(f"  结果保存到: {output_dir}")
            
            return {
                "video_path": video_path,
                "total_frames_processed": processed_count,
                "frames_with_detections": detected_count,
                "total_objects_detected": total_objects,
                "basketballs_detected": total_basketballs,
                "detection_frames": all_detections,
                "output_dir": output_dir,
                "detector_device": self.detector.device,
                "confidence_threshold": confidence_threshold
            }
            
        except Exception as e:
            logger.error(f"❌ 视频检测失败: {e}")
            raise
        finally:
            if cap is not None:
                cap.release()

    def test_tracking_integration(self, video_path: Optional[str] = None):
        """
        测试跟踪器集成
        
        Args:
            video_path: 测试视频路径（可选）
        """
        logger.info("🧪 开始跟踪集成测试...")
        
        # 如果没有提供视频路径，使用默认测试视频
        if video_path is None:
            video_path = os.path.join("data", "videos", "test_basketball.mp4")
        
        # 检查视频文件是否存在
        if not os.path.exists(video_path):
            logger.error(f"❌ 测试视频不存在: {video_path}")
            logger.info("请先确保测试视频文件存在")
            return False
        
        try:
            # 1. 初始化带跟踪的视频处理器
            logger.info("1. 初始化视频处理器（启用检测和跟踪）...")
            processor = VideoProcessor(use_detection=True, use_tracking=True)
            
            # 检查跟踪器是否成功初始化
            if processor.tracker is None:
                logger.error("❌ 跟踪器初始化失败")
                return False
            
            logger.info("✅ 视频处理器初始化成功")
            
            # 2. 获取视频信息
            logger.info("2. 获取视频信息...")
            video_info = processor.get_video_info(video_path)
            logger.info(f"   视频信息: {video_info['resolution']}, {video_info['duration_formatted']}")
            
            # 3. 运行处理流程（使用虚拟任务ID 999）
            logger.info("3. 运行视频处理（检测+跟踪）...")
            logger.info("   （使用虚拟任务ID 999 进行测试）")
            
            results = processor.process_video_with_tracking(
                video_path=video_path,
                video_task_id=999,  # 测试用的虚拟ID
                interval=30,  # 每30帧处理一次
                max_frames=20,  # 最多处理20帧
                confidence_threshold=0.5,
                output_dir=os.path.join("data", "processed", "tracking_test")
            )
            
            # 4. 输出结果
            logger.info("4. 处理结果:")
            logger.info(f"   处理帧数: {results['processed_frames']}")
            logger.info(f"   检测到对象: {results['detected_objects']}")
            logger.info(f"   跟踪到对象: {results['tracked_objects']}")
            logger.info(f"   处理时间: {results['processing_time']:.2f}秒")
            logger.info(f"   处理速度: {results['processed_frames'] / results['processing_time']:.2f} FPS")
            
            # 5. 检查输出文件
            output_dir = results.get('output_dir', '')
            if os.path.exists(output_dir):
                jpg_files = [f for f in os.listdir(output_dir) if f.endswith('.jpg')]
                logger.info(f"   生成的可视化文件: {len(jpg_files)}个")
                
                if jpg_files:
                    logger.info(f"   示例文件: {jpg_files[0]}")
            
            logger.info("✅ 跟踪集成测试完成！")
            return True
            
        except Exception as e:
            logger.error(f"❌ 跟踪集成测试失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
        
    def test_trajectory_analysis(self, video_path: Optional[str] = None):
        """
        测试轨迹分析功能
        
        Args:
            video_path: 视频文件路径，如果为None则使用默认测试视频
        """
        if not TRAJECTORY_AVAILABLE:
            logger.error("轨迹分析模块不可用，请检查导入")
            return
        
        # 设置测试视频路径
        if video_path is None:
            video_path = self.test_video_path
            if not os.path.exists(video_path):
                logger.error(f"测试视频不存在: {video_path}")
                return
        
        logger.info(f"开始测试轨迹分析功能，视频: {video_path}")
        
        # 创建带有轨迹分析的VideoProcessor
        processor = VideoProcessor(
            use_detection=True,
            use_tracking=True,
            use_trajectory_analysis=True,
            trajectory_visualization=True
        )
        
        # 设置输出目录
        output_dir = Path("data/output/trajectory_test")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 执行带轨迹分析的视频处理
            results = processor.process_video_with_tracking(
                video_path=video_path,
                output_dir=output_dir,
                max_frames=100,  # 限制帧数以加快测试
                save_visualization=True
            )
            
            logger.info(f"轨迹分析测试完成，结果保存到: {output_dir}")
            
            # 检查输出文件
            vis_dir = output_dir / "trajectory_visualization"
            if vis_dir.exists():
                files = list(vis_dir.glob("*.jpg")) + list(vis_dir.glob("*.png"))
                logger.info(f"生成了 {len(files)} 个可视化文件")
                
                for file in files[:5]:  # 只显示前5个文件
                    logger.info(f"  - {file.name}")
                
                if len(files) > 5:
                    logger.info(f"  ... 和其他 {len(files)-5} 个文件")
            
            return results
            
        except Exception as e:
            logger.error(f"轨迹分析测试失败: {e}")
            import traceback
            traceback.print_exc()
            return None    
        
    def cleanup(self):
        """
        清理内存资源
        """
        logger.info("🧹 清理视频处理器内存资源...")
        
        # 清理检测器
        if self.detector is not None:
            if hasattr(self.detector, 'cleanup'):
                self.detector.cleanup()
            self.detector = None
        
        # 清理跟踪器
        if self.tracker is not None:
            if hasattr(self.tracker, 'cleanup'):
                self.tracker.cleanup()
            self.tracker = None
        
        # 清理轨迹分析器
        if self.trajectory_analyzer is not None:
            if hasattr(self.trajectory_analyzer, 'cleanup'):
                self.trajectory_analyzer.cleanup()
            self.trajectory_analyzer = None
        
        # 清理轨迹可视化器
        if self.trajectory_visualizer is not None:
            if hasattr(self.trajectory_visualizer, 'cleanup'):
                self.trajectory_visualizer.cleanup()
            self.trajectory_visualizer = None
        
        # 清理存储服务
        if self.tracking_storage_service is not None:
            if hasattr(self.tracking_storage_service, 'cleanup'):
                self.tracking_storage_service.cleanup()
            self.tracking_storage_service = None
        
        # 强制垃圾回收
        import gc
        gc.collect()
        
        logger.info("✅ 视频处理器内存清理完成")
def test_basic_functionality():
    """测试基本功能"""
    print("✅ 视频处理器模块导入成功！")
    processor = VideoProcessor()
    print("✅ VideoProcessor类实例化成功！")
    
    # 测试OpenCV
    print("🧪 测试OpenCV功能...")
    try:
        # 创建一个简单的测试图像
        test_image = cv2.imread("non_existent.jpg")  # 应该返回None
        print("✅ OpenCV导入正常")
        
        # 检查OpenCV版本
        print(f"📦 OpenCV版本: {cv2.__version__}")
        
    except Exception as e:
        print(f"❌ OpenCV测试失败: {e}")
    
    return processor


if __name__ == "__main__":
    # 当直接运行这个文件时进行测试
    processor = test_basic_functionality()
    print("\n🎉 视频处理器基础测试完成！")
    print("下一步：找一个测试视频放到 data/test_videos/ 目录")
