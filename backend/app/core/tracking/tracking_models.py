"""
跟踪数据模型定义
定义DeepSORT跟踪相关的数据结构
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import numpy as np


@dataclass
class TrackedObject:
    """单个跟踪对象的数据类"""
    track_id: int  # 跟踪ID
    object_class: str  # 对象类别（如：player, ball）
    class_id: int  # 类别ID
    confidence: float  # 置信度
    bbox: Tuple[float, float, float, float]  # [x_min, y_min, x_max, y_max] 归一化坐标
    center: Tuple[float, float]  # 中心点坐标 [x_center, y_center]
    velocity: Optional[Tuple[float, float]] = None  # 速度向量 [vx, vy]
    age: int = 1  # 跟踪年龄（存活帧数）
    is_player: bool = False
    is_ball: bool = False
    is_basket: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "track_id": self.track_id,
            "object_class": self.object_class,
            "class_id": self.class_id,
            "confidence": self.confidence,
            "x_min": self.bbox[0],
            "y_min": self.bbox[1],
            "x_max": self.bbox[2],
            "y_max": self.bbox[3],
            "center_x": self.center[0],
            "center_y": self.center[1],
            "velocity_x": self.velocity[0] if self.velocity else 0.0,
            "velocity_y": self.velocity[1] if self.velocity else 0.0,
            "age": self.age,
            "is_player": self.is_player,
            "is_ball": self.is_ball,
            "is_basket": self.is_basket
        }


@dataclass
class FrameTrackingResult:
    """单帧的跟踪结果"""
    frame_number: int  # 帧编号
    timestamp: float  # 时间戳（秒）
    tracked_objects: List[TrackedObject]  # 跟踪对象列表
    num_objects: int = 0  # 对象数量
    
    def __post_init__(self):
        """初始化后自动计算对象数量"""
        self.num_objects = len(self.tracked_objects)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "frame_number": self.frame_number,
            "timestamp": self.timestamp,
            "num_objects": self.num_objects,
            "tracked_objects": [obj.to_dict() for obj in self.tracked_objects]
        }


@dataclass  
class VideoTrackingResult:
    """整个视频的跟踪结果"""
    video_id: str  # 视频ID
    total_frames: int  # 总帧数
    frame_results: List[FrameTrackingResult]  # 所有帧的结果
    track_ids: List[int]  # 所有出现的跟踪ID
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "video_id": self.video_id,
            "total_frames": self.total_frames,
            "total_tracks": len(self.track_ids),
            "frame_results": [frame.to_dict() for frame in self.frame_results]
        }