"""
并行动作识别处理器
独立线程 + 队列，不阻塞检测跟踪流水线
"""

import threading
import queue
import torch
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ActionBatch:
    """动作识别批次数据"""
    batch_id: int
    frames: List[np.ndarray]  # 原始帧列表
    frame_indices: List[int]  # 对应的帧索引
    timestamps: List[float]   # 时间戳
    video_task_id: int
    analysis_id: int


class ParallelActionRecognizer:
    """
    并行动作识别器
    独立线程运行，从队列获取帧批次，异步执行推理
    """
    
    def __init__(
        self,
        model_path: str = "app/core/action_recognition/models/basketball_35/best_model.pth",
        class_mapping_path: str = "backend/data/basketball_index/classInd_2class.txt",
        sequence_length: int = 16,
        frame_size: tuple = (64, 64),
        device: str = "mps",
        max_queue_size: int = 10
    ):
        self.sequence_length = sequence_length
        self.frame_size = frame_size
        self.device = device if torch.cuda.is_available() or device == "mps" else "cpu"
        self.max_queue_size = max_queue_size
        self.batch_counter = 0
        
        # 队列和线程控制
        self.input_queue = queue.Queue(maxsize=max_queue_size)
        self.output_queue = queue.Queue()
        self.running = False
        self.thread = None
        
        # 延迟加载模型
        self.model = None
        self.model_path = model_path
        self.class_mapping_path = class_mapping_path
        self.class_names = ["Other", "Basketball"]
        self._load_model()
        
        logger.info(f"🎬 ParallelActionRecognizer 初始化完成，序列长度={sequence_length}")
    
    def _load_model(self):
        """延迟加载模型"""
        if self.model is not None:
            return
        
        try:
            from app.core.action_recognition.training.enhanced_model import EnhancedBasketballLSTM
            
            logger.info("🧠 加载 EnhancedBasketballLSTM 模型...")
            self.model = EnhancedBasketballLSTM(
                frame_size=self.frame_size,
                hidden_size=64,
                num_layers=1,
                num_classes=2,
                dropout=0.3,
                bidirectional=True,
                feature_size=256
            )
            
            # 加载权重
            checkpoint = torch.load(self.model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # 加载类别映射
            try:
                import os
                if os.path.exists(self.class_mapping_path):
                    with open(self.class_mapping_path, 'r') as f:
                        lines = f.readlines()
                        self.class_names = [line.strip().split()[1] for line in lines]
            except Exception as e:
                logger.warning(f"⚠️ 类别映射加载失败，使用默认: {e}")
            
            logger.info(f"✅ 模型加载成功，类别: {self.class_names}")
            
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            raise
    
    def start(self):
        """启动处理线程"""
        if self.running:
            logger.warning("⚠️ 已在运行中")
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._process_loop, daemon=True)
        self.thread.start()
        logger.info("✅ 并行动作识别线程已启动")
    
    def stop(self):
        """停止处理线程"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        logger.info("🛑 并行动作识别线程已停止")
    
    def add_batch(self, frames: List[np.ndarray], frame_indices: List[int], 
                  timestamps: List[float], video_task_id: int, analysis_id: int) -> int:
        """
        添加批次到处理队列（非阻塞）
        
        Returns:
            batch_id: 批次ID，用于后续获取结果
        """
        if not self.running:
            self.start()
        
        self.batch_counter += 1
        batch_id = self.batch_counter
        
        try:
            batch = ActionBatch(
                batch_id=batch_id,
                frames=frames,
                frame_indices=frame_indices,
                timestamps=timestamps,
                video_task_id=video_task_id,
                analysis_id=analysis_id
            )
            self.input_queue.put(batch, block=False)
            logger.debug(f"📦 批次 {batch_id} 已加入队列，帧数={len(frames)}")
            return batch_id
        except queue.Full:
            logger.warning(f"⚠️ 队列已满，批次 {batch_id} 被丢弃")
            return -1
    
    def _process_loop(self):
        """主处理循环（在独立线程中运行）"""
        self._load_model()
        
        while self.running:
            try:
                # 获取批次（阻塞1秒，用于检查running标志）
                batch = self.input_queue.get(timeout=1.0)
                
                # 执行推理
                result = self._predict_batch(batch)
                
                # 放入输出队列
                self.output_queue.put(result)
                
                logger.info(f"✨ 批次 {batch.batch_id} 推理完成，预测: {result['action']} ({result['confidence']:.1%})")
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"❌ 处理批次时出错: {e}")
    
    def _predict_batch(self, batch: ActionBatch) -> Dict[str, Any]:
        """
        对单个批次执行动作识别
        """
        try:
            print(f"🔍 处理批次 {batch.batch_id}, 帧数: {len(batch.frames)}")
            import time
            start_time = time.time()
            # 准备输入张量 [1, 3, seq_len, H, W]
            import cv2
            processed_frames = []
            for frame in batch.frames:
                # 调整大小
                resized = cv2.resize(frame, self.frame_size)
                # BGR -> RGB, HWC -> CHW
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                # 归一化
                tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
                processed_frames.append(tensor)
            
            # 堆叠序列
            sequence = torch.stack(processed_frames, dim=1)  # [3, seq_len, H, W]
            sequence = sequence.unsqueeze(0)  # [1, 3, seq_len, H, W]
            sequence = sequence.to(self.device)
            
            # 推理
            with torch.no_grad():
                logits = self.model(sequence)
                probs = torch.softmax(logits, dim=1)
                print(f"📊 原始logits: {logits.cpu().numpy()}")
                print(f"📈 概率分布: {probs.cpu().numpy()}")
                pred_class = torch.argmax(probs, dim=1).item()
                confidence = probs[0, pred_class].item()
            
            # 强制映射：类别1为Basketball
            action_name = "Basketball" if pred_class == 1 else "Other"
            
            if action_name == "Basketball" and confidence < 0.55:
                action_name = "Other"  # ✅ 低于阈值就判为Other
                confidence = 1 - confidence  # 用Other的概率
            
            return {
                "batch_id": batch.batch_id,
                "video_task_id": batch.video_task_id,
                "analysis_id": batch.analysis_id,
                "frame_indices": batch.frame_indices,
                "timestamps": batch.timestamps,
                "action": action_name,
                "action_class": pred_class,
                "confidence": confidence,
                "probabilities": probs.cpu().numpy()[0].tolist(),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"❌ 批次 {batch.batch_id} 推理失败: {e}")
            return {
                "batch_id": batch.batch_id,
                "video_task_id": batch.video_task_id,
                "analysis_id": batch.analysis_id,
                "frame_indices": batch.frame_indices,
                "action": "Error",
                "confidence": 0.0,
                "error": str(e)
            }
    
    def get_result(self, timeout: float = 0.1) -> Optional[Dict[str, Any]]:
        """
        非阻塞获取已完成的结果
        """
        try:
            print(f"🔍 处理批次 {batch.batch_id}, 帧数: {len(batch.frames)}")
            import time
            start_time = time.time()
            return self.output_queue.get(block=False)
        except queue.Empty:
            return None
    
    def get_all_results(self) -> List[Dict[str, Any]]:
        """获取所有当前可用的结果"""
        results = []
        while True:
            result = self.get_result()
            if result is None:
                break
            results.append(result)
        return results
    
    @property
    def is_ready(self) -> bool:
        """模型是否已加载"""
        return self.model is not None
    
    @property
    def queue_size(self) -> int:
        """当前队列大小"""
        return self.input_queue.qsize()
    
    def cleanup(self):
        """清理资源"""
        self.stop()
        self.model = None
        torch.mps.empty_cache() if hasattr(torch, 'mps') else None
        logger.info("🧹 并行动作识别器资源已释放")
