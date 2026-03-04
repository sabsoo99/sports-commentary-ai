"""
增强版视频处理器 - 集成完整的AI流水线
包括：YOLOv8检测 + DeepSORT跟踪 + 动作识别 + T5解说生成
支持视频序列处理（EnhancedBasketballLSTM需要序列输入）
"""
import os
import sys
import time
import importlib.util
from typing import Dict, List, Any, Optional, Tuple
import torch
import numpy as np
from pathlib import Path
import logging
from concurrent.futures import ThreadPoolExecutor
import threading
import queue
from app.core.processors.parallel_action_processor import ParallelActionRecognizer, ActionBatch
# 导入父类
try:
    # 尝试绝对导入
    from backend.app.core.processors.video_processor import VideoProcessor
except ImportError:
    # 如果失败，使用相对导入
    from .video_processor import VideoProcessor
# 设置日志
logger = logging.getLogger(__name__)
class EnhancedVideoProcessor(VideoProcessor):
    """增强版视频处理器 - 集成完整的AI流水线"""
# backend/app/core/processors/enhanced_video_processor.py
# 修改 __init__ - 禁止父类自动加载检测器
    def __init__(
        self,
        batch_size: int = 10,
        use_detection: bool = True,
        use_tracking: bool = True,
        use_action_recognition: bool = True,
        use_nlp_generation: bool = True,
        use_trajectory_analysis: bool = False,
        sequence_length: int = 8
    ):
        """初始化增强视频处理器"""
        super().__init__(
            use_detection=use_detection,
            use_tracking=use_tracking,
            use_trajectory_analysis=use_trajectory_analysis
        )
        # ✅ batch_size配置
        self.batch_size = batch_size
        self._batch_size = batch_size  # 兼容父类
        # AI模块标志
        self.use_action_recognition = use_action_recognition
        self.use_nlp_generation = use_nlp_generation
        self.sequence_length = sequence_length
        # 延迟加载标志
        self._user_use_detection = use_detection
        self._user_use_tracking = use_tracking
        self._ai_loaded = False
        self._detection_loaded = False
        self._tracking_loaded = False
        # 并行动作识别队列
        self.action_queue = queue.Queue()
        self.action_results = {}
        self.action_running = False
        # 并行动作识别相关
        self.parallel_action_recognizer = None
        self.action_recognition_results = []
        self.device = getattr(self, 'device_type', 'mps')
        # 解说器
        self.sports_commentator = None
        self.batch_size = self.batch_size if hasattr(self, "batch_size") else 10
        self._batch_size = self.batch_size
    def start_action_processor(self):
        """启动独立动作识别线程"""
        self.action_running = True
        self.action_thread = threading.Thread(target=self._action_worker, daemon=True)
        self.action_thread.start()
        print("✅ 动作识别并行线程已启动")
    def _ensure_detection_models(self):
        """延迟加载检测模型"""
        if not self._detection_loaded and self._user_use_detection:
            print("🎯 延迟加载YOLO检测模型...")
            try:
                from app.core.detection.yolo_detector import ObjectDetector
                self.detector = ObjectDetector()
                # ✅ 修复：同时设置 use_detection 标志
                self.use_detection = True
                self._detection_loaded = True
                print("✅ YOLO检测模型加载完成")
            except Exception as e:
                print(f"❌ 检测模型加载失败: {e}")
                self.use_detection = False
    def _ensure_tracking_models(self):
        """延迟加载跟踪模型 - 使用DeepSORT Realtime"""
        if not self._tracking_loaded and self._user_use_tracking:
            print("🔄 延迟加载DeepSORT Realtime跟踪模型...")
            try:
                from app.core.tracking.deep_sort_realtime_tracker import BasketballTracker
                self.tracker = BasketballTracker(device="mps")
                self.use_tracking = True
                self._tracking_loaded = True
                print("✅ DeepSORT Realtime跟踪模型加载完成")
            except Exception as e:
                print(f"❌ 跟踪模型加载失败: {e}")
                self.use_tracking = False
                self._tracking_loaded = False
                # 并行动作识别队列
                self.action_queue = queue.Queue()
                self.action_results = {}
                self.action_running = False
    def _action_worker(self):
        """独立线程：持续处理动作识别队列（使用并行动作识别器）"""
        # 延迟加载并行动作识别器
        if self.parallel_action_recognizer is None:
            try:
                from app.core.processors.parallel_action_processor import ParallelActionRecognizer, ActionBatch
                self.parallel_action_recognizer = ParallelActionRecognizer(
                    model_path='app/core/action_recognition/models/basketball_35/best_model.pth',
                    class_mapping_path='backend/data/basketball_index/classInd_2class.txt',
                    sequence_length=30,
                    frame_size=(64, 64),
                    device='mps'
                )
                self.parallel_action_recognizer._load_model()
                print("✅ 并行动作识别器加载成功")
            except Exception as e:
                print(f"❌ 并行动作识别器加载失败: {e}")
                self.action_running = False
                return

        while self.action_running:
            try:
                # 从队列获取帧批次（非阻塞）
                frames_batch = self.action_queue.get(timeout=0.1)
                frame_idx = frames_batch.get("frame_idx", 0)
                frames = frames_batch.get("frames", [])
                
                if frames and len(frames) >= 30:
                    # 创建批次并预测
                    from app.core.processors.parallel_action_processor import ActionBatch
                    batch = ActionBatch(
                        batch_id=frame_idx,
                        frames=frames[:30],
                        frame_indices=list(range(len(frames[:30]))),
                        timestamps=[i/30.0 for i in range(len(frames[:30]))],
                        video_task_id=0,
                        analysis_id=0
                    )
                    result = self.parallel_action_recognizer._predict_batch(batch)
                    self.action_results[frame_idx] = result
                    
                    # 添加到结果列表
                    self.action_recognition_results.append({
                        'timestamp': result.get('timestamp', ''),
                        'action': result.get('action', 'unknown'),
                        'confidence': result.get('confidence', 0.0),
                        'is_basketball_action': result.get('action_class', 0) == 1
                    })
                    print(f"✅ 动作识别结果添加: {result.get('action')} @ {result.get('timestamp')}")

            except queue.Empty:
                continue
            except Exception as e:
                print(f"⚠️ 动作识别线程错误: {e}")
                import traceback
                traceback.print_exc()
    def _recognize_action_batch(self, frames_batch: List[np.ndarray]) -> Dict:
        """批量动作识别（与检测跟踪并行）"""
        if not self.sports_commentator:
            return {"action": "unknown", "confidence": 0.0, "is_basketball_action": False}
        try:
            # 将帧列表转换为模型输入格式
            import torch
            import numpy as np
            # 调整尺寸并归一化
            processed_frames = []
            for frame in frames_batch:
                # 确保是最后16帧
                if len(processed_frames) >= 16:
                    break
                # 调整大小为64x64
                import cv2
                resized = cv2.resize(frame, (64, 64))
                # 归一化到[0,1]
                normalized = resized.astype(np.float32) / 255.0
                processed_frames.append(normalized)
            # 确保有16帧
            if len(processed_frames) < 16:
                # 重复最后一帧补齐
                last_frame = processed_frames[-1] if processed_frames else np.zeros((64, 64, 3), dtype=np.float32)
                while len(processed_frames) < 16:
                    processed_frames.append(last_frame)
            # 转换为tensor并调整维度
            sequence_array = np.array(processed_frames)  # [16, 64, 64, 3]
            sequence_tensor = torch.from_numpy(sequence_array).float()
            sequence_tensor = sequence_tensor.permute(0, 3, 1, 2)  # [16, 3, 64, 64]
            sequence_tensor = sequence_tensor.unsqueeze(0)  # [1, 16, 3, 64, 64]
            sequence_tensor = sequence_tensor.permute(0, 2, 1, 3, 4)  # [1, 3, 16, 64, 64]
            # 调用动作识别
            if hasattr(self.sports_commentator, 'recognize_action'):
                action_results = self.sports_commentator.recognize_action(sequence_tensor)
                if isinstance(action_results, list) and len(action_results) > 0:
                    top_result = action_results[0]
                    if len(top_result) >= 3:
                        action_id, action_name, confidence = top_result[:3]
                        is_basketball = self._is_basketball_action(action_id)
                        return {
                            "action": action_name,
                            "confidence": float(confidence),
                            "is_basketball_action": is_basketball,
                            "action_id": action_id
                        }
            return {"action": "unknown", "confidence": 0.0, "is_basketball_action": False}
        except Exception as e:
            print(f"⚠️ 批量动作识别错误: {e}")
            import traceback
            traceback.print_exc()
            return {"action": "error", "confidence": 0.0, "is_basketball_action": False}
    def stop_action_processor(self):
        """停止动作识别线程"""
        self.action_running = False
        if self.action_thread:
            self.action_thread.join(timeout=1.0)
        print("✅ 动作识别线程已停止")
    def _ensure_tracking_models(self):
        if not self._tracking_loaded and self._user_use_tracking:
            print("🔄 延迟加载ByteTrack跟踪模型...")
            try:
                from app.core.tracking.bytetrack_tracker import BasketballTracker
                self.tracker = BasketballTracker(device="mps")
                self.use_tracking = True
                self._tracking_loaded = True
                print("✅ ByteTrack跟踪模型加载完成")
            except Exception as e:
                print(f"❌ 跟踪模型加载失败: {e}")
                self.use_tracking = False
                self._tracking_loaded = False
                # 并行动作识别队列
                self.action_queue = queue.Queue()
                self.action_results = {}
                self.action_running = False
    def _ensure_ai_models(self):
        """延迟加载AI模型"""
        if not self._ai_loaded and (self.use_action_recognition or self.use_nlp_generation):
            print("🚀 首次调用，延迟加载AI模型...")
            self._load_ai_models()
            # 添加 action_recognizer 属性引用
            if self.sports_commentator:
                if hasattr(self.sports_commentator, 'action_recognizer'):
                    self.action_recognizer = self.sports_commentator.action_recognizer
                    print("✅ 动作识别器已挂载")
                else:
                    self.action_recognizer = self.sports_commentator
                    print("✅ 使用 sports_commentator 作为动作识别器")
            self._ai_loaded = True
            print("✅ 延迟加载完成")
    def _load_ai_models(self):
        """加载AI模型"""
        try:
            if self.use_action_recognition or self.use_nlp_generation:
                print("🚀 加载AI模型...")
                # 使用绝对路径
                current_dir = os.path.dirname(os.path.abspath(__file__))
                # 计算项目根目录
                project_root = os.path.abspath(os.path.join(current_dir, "../../../../"))
                print(f"🔍 项目根目录: {project_root}")
                # 体育解说器路径
                sports_commentator_path = os.path.join(
                    project_root,
                    "backend/app/core/integration/sports_commentator_final.py"
                )
                print(f"🔍 查找解说器: {sports_commentator_path}")
                print(f"🔍 文件是否存在: {os.path.exists(sports_commentator_path)}")
                if os.path.exists(sports_commentator_path):
                    # 添加路径到sys.path
                    sys.path.insert(0, os.path.dirname(sports_commentator_path))
                    # 动态导入
                    module_name = "sports_commentator_final"
                    if module_name in sys.modules:
                        del sys.modules[module_name]
                    spec = importlib.util.spec_from_file_location(
                        module_name,
                        sports_commentator_path
                    )
                    sports_module = importlib.util.module_from_spec(spec)
                    sys.modules[module_name] = sports_module
                    spec.loader.exec_module(sports_module)
                    from sports_commentator_final import SportsCommentatorFinal
                    # 初始化解说器
                    self.sports_commentator = SportsCommentatorFinal(project_root)
                    print("✅ AI模型加载成功")
                else:
                    print(f"⚠️  未找到sports_commentator_final.py")
                    self.use_action_recognition = False
                    self.use_nlp_generation = False
        except Exception as e:
            print(f"❌ AI模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            self.use_action_recognition = False
            self.use_nlp_generation = False
    def _extract_frames_for_sequence_analysis(
        self,
        video_path: str,
        interval: int = 30,
        max_frames: int = 100
    ) -> List[np.ndarray]:
        """提取帧用于序列分析"""
        frames = []
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"❌ 无法打开视频: {video_path}")
                return frames
            frame_count = 0
            processed_frames = 0
            while cap.isOpened() and processed_frames < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % interval == 0:
                    resized_frame = cv2.resize(frame, (64, 64))
                    frames.append(resized_frame)
                    processed_frames += 1
                frame_count += 1
            cap.release()
            print(f"  提取 {len(frames)} 个关键帧用于序列分析")
            # 将提取的帧放入动作识别队列
            if frames and len(frames) >= 30:
                self.action_queue.put({
                    "frame_idx": 0,
                    "frames": frames
                })
                print(f"📤 已将 {len(frames)} 帧放入动作识别队列")
        except Exception as e:
            print(f"❌ 关键帧提取失败: {e}")
        return frames
    def cleanup(self):
        """
        清理内存资源（全延迟加载版）
        """
        import gc
        import torch
        print("🧹 [Enhanced] 强制释放所有资源...")
        # 1. 删除解说器
        if hasattr(self, 'sports_commentator'):
            del self.sports_commentator
            self.sports_commentator = None
            self._ai_loaded = False
        # 2. 删除检测器
        if hasattr(self, 'detector'):
            del self.detector
            self.detector = None
            self._detection_loaded = False
        # 3. 删除跟踪器
        if hasattr(self, 'tracker'):
            del self.tracker
            self.tracker = None
            self._tracking_loaded = False
            # 并行动作识别队列
            self.action_queue = queue.Queue()
            self.action_results = {}
            self.action_running = False
        # 4. 删除缓存
        for attr in ['frame_buffer', 'frame_indices']:
            if hasattr(self, attr):
                delattr(self, attr)
        if self.parallel_action_recognizer:
            self.parallel_action_recognizer.cleanup()
            self.parallel_action_recognizer = None
            print("🧹 并行动作识别器已清理")
        # 6. 显存清理
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, 'mps') and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        # 7. 强制GC
        for _ in range(3):
            gc.collect()
        print("✅ [Enhanced] 内存释放完成")
    def process_video_with_ai(
        self,
        video_path: str,
        video_task_id: int,
        analysis_id: int,
        interval: int = 30,
        max_frames: int = 50,
        confidence_threshold: float = 0.5,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        处理视频并执行完整的AI分析流水线 - 并行动作识别版
        """
        print(f"🤖 sports_commentator存在: {self.sports_commentator is not None}", flush=True)        
        perf_start = time.time()
        perf_stats = {
            "detection_time": 0,
            "tracking_time": 0,
            "action_time": 0,
            "commentary_time": 0,
            "total_time": 0,
            "fps": 0
        }
        # ✅ 延迟加载AI模型
        self._ensure_detection_models()
        self._ensure_tracking_models()
        self._ensure_ai_models()
        print(f"🤖 开始AI视频分析流水线...")
        print(f"  视频: {os.path.basename(video_path)}")
        print(f"  任务ID: {video_task_id}")
        print(f"  分析ID: {analysis_id}")
        print(f"  GPU: MPS已启用")
        print(f"  检测批大小: {self.batch_size}")
        # 1. 调用父类的跟踪处理
        tracking_start = time.time()
        tracking_results = super().process_video_with_tracking(analysis_id=analysis_id, 
            video_path=video_path,
            task_id=video_task_id,
            interval=interval,
            max_frames=max_frames,
            confidence_threshold=confidence_threshold,
            output_dir=output_dir
        )
        perf_stats["tracking_time"] = time.time() - tracking_start
        # 添加：从tracking_results中提取跟踪对象数
        tracked_objects_count = 0
        if "tracking_results" in tracking_results:
            tracking_data = tracking_results["tracking_results"]
            if "tracked_objects" in tracking_data:
                tracked_objects_count = len(tracking_data["tracked_objects"])
        elif "tracked_objects" in tracking_results:
            tracked_objects_count = len(tracking_results["tracked_objects"])
        tracking_results["tracked_objects"] = tracked_objects_count
        # 如果没有AI模型，直接返回跟踪结果
        if not self.sports_commentator:
            print("⚠️  AI模型未加载，跳过动作识别和解说生成")
            tracking_results["ai_analysis"] = {
                "action_recognition": False,
                "commentary_generation": False,
                "message": "AI模型未加载"
            }
        # 2. 并行动作识别：启动独立线程
        perf_stats["total_time"] = time.time() - tracking_start
        perf_stats["fps"] = tracking_results.get("processed_frames", 0) / perf_stats["total_time"] if perf_stats["total_time"] > 0 else 0

        tracking_results["performance"] = perf_stats
        print("🚀 启动并行动作识别...")
        self.start_action_processor()
        # 3. 提取帧序列
        print("🖼️  提取关键帧进行动作识别...")
        frames = self._extract_frames_for_sequence_analysis(
            video_path=video_path,
            interval=interval,
            max_frames=max(self.sequence_length * 5, max_frames)
        )
        # 等待动作识别线程处理完成
        time.sleep(2.0)
        ai_results = {
            "action_recognition": self.action_recognition_results,
            "commentary": "",
        }
        print(f"🔍 action_recognition_results: {self.action_recognition_results}")
        print(f"🔍 action_recognition_results 长度: {len(self.action_recognition_results)}", flush=True)
        print(f"🔍 Basketball actions: {[r for r in self.action_recognition_results if r.get('action') == 'Basketball']}")
        print(f"🔍 检查条件: sports_commentator={self.sports_commentator is not None}, action_results长度={len(self.action_recognition_results)}", flush=True)

        
        final_results = {
            "basketball_actions_detected": len([r for r in self.action_recognition_results if r.get('action') == 'Basketball']),
            "parallel_processing": True,
            **tracking_results  # ✅ 合并tracking_results中的所有字段
        }

        # ✅ 返回结果
        # 确保返回的字典包含basketball_actions_detected
        # 生成解说文本
        commentary_text = ""
        condition = self.sports_commentator and self.action_recognition_results
        print(f"🔍 if条件结果: {condition}", flush=True)
        if condition:
            print(f"🎤 进入if块", flush=True) 
            print(f"🎤 开始生成解说，sports_commentator: {self.sports_commentator}", flush=True)
            print(f"🎤 action_recognition_results: {self.action_recognition_results}", flush=True)
            try:
                # 获取第一个动作（如果有）
                action_data = self.action_recognition_results[0] if self.action_recognition_results else {}
                action = action_data.get('action')
                confidence = action_data.get('confidence')
                
                print(f"🎤 调用参数: action={action}, confidence={confidence}", flush=True)
                
                commentary_result = self.sports_commentator.generate_commentary(
                    action=action,
                    confidence=confidence,
                    context=None
                )
                print(f"🎤 commentary_result: {commentary_result}", flush=True)
                commentary_text = commentary_result if isinstance(commentary_result, str) else str(commentary_result)
            except Exception as e:
                print(f"⚠️ T5解说生成失败: {e}", flush=True)
                print(f"⚠️ 错误类型: {type(e)}", flush=True)
                import traceback
                traceback.print_exc()
                print(f"⚠️ traceback 结束", flush=True)
                commentary_text = f"🏀 检测到 {len([a for a in self.action_recognition_results if a.get('action') == 'Basketball'])} 个篮球动作"
        else:
            print(f"⚠️ 无法生成解说: sports_commentator={self.sports_commentator is not None}, action_results={bool(self.action_recognition_results)}", flush=True)
            commentary_text = f"🏀 检测到 {len([a for a in self.action_recognition_results if a.get('action') == 'Basketball'])} 个篮球动作"

        result_dict = {
            **final_results,
            "action_recognition": self.action_recognition_results,
            "commentary": commentary_text,
        }
        print(f"📊 返回结果中的篮球动作数: {result_dict.get('basketball_actions_detected', 0)}")
        print(f"📝 最终解说文本: {commentary_text}", flush=True)
        
        # ✅ 保存分析结果到数据库
        self._save_analysis_results(
            analysis_id=analysis_id,
            results=result_dict,
            video_path=video_path
        )
        return result_dict
    
    def _save_analysis_results(self, analysis_id: int, results: Dict[str, Any], video_path: str):
        """保存分析结果到数据库 - 使用原始SQL"""
        try:
            import pymysql
            from datetime import datetime
            
            print(f"🔧 正在保存分析结果 ID: {analysis_id}")
            print(f"📝 连接数据库...")
            
            # 数据库连接
            conn = pymysql.connect(
                host='localhost',
                port=3306,
                user='sports_user',
                password='Sports_ai2025!',
                database='sports_ai',
                charset='utf8mb4'
            )
            print(f"✅ 数据库连接成功")
            
            # 准备 commentary 文本
            commentary_text = results.get('commentary', '')
            
            # 更新时间
            now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # 执行更新
            with conn.cursor() as cursor:
                sql = "UPDATE video_analysis SET commentary = %s, completed_at = %s WHERE id = %s"
                print(f"📝 执行SQL: {sql} 值: ({commentary_text}, {now}, {analysis_id})")
                cursor.execute(sql, (commentary_text, now, analysis_id))
                conn.commit()
                print(f"✅ 分析结果已保存，ID: {analysis_id}, 影响行数: {cursor.rowcount}")
                print(f"📝 解说文本: {commentary_text}")
            
            conn.close()
            
        except Exception as e:
            print(f"❌ 保存分析结果失败: {e}")
            import traceback
            traceback.print_exc()