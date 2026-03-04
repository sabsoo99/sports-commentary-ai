"""
视频处理相关的扩展模型

这个文件包含视频分析过程中需要的其他数据表：
1. VideoAnalysis - 视频分析结果
2. VideoFrame - 提取的帧信息
"""
"""
视频相关数据模型定义
定义视频处理、分析、检测、跟踪等所有数据表
"""

from datetime import datetime
from typing import Optional, List, Dict, Any

from sqlalchemy import (Column, Integer, String, Float, Boolean, Text, 
                       DateTime, ForeignKey, JSON, Index, LargeBinary)
from sqlalchemy.orm import relationship, Session
from . import Base  # 从当前包导入，确保使用相同的Base


class VideoAnalysis(Base):
    """
    视频分析结果表
    
    存储视频的详细分析结果，与VideoTask是一对一关系
    一个视频任务对应一个分析结果
    """
    __tablename__ = "video_analysis"
    
    # 主键
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    
    # 外键：关联到video_tasks表
    task_id = Column(Integer, ForeignKey("video_tasks.id", ondelete="CASCADE"), nullable=False, unique=True)
    
    # 基础分析结果
    total_frames_analyzed = Column(Integer, default=0)
    total_players_detected = Column(Integer, default=0)
    total_events_detected = Column(Integer, default=0)
    
    # 时间线分析
    game_start_time = Column(DateTime, nullable=True)
    game_end_time = Column(DateTime, nullable=True)
    quarters = Column(JSON, nullable=True)  # 存储各节比赛时间 [{"quarter": 1, "start": "...", "end": "..."}]
    
    # 队伍分析
    team_a_info = Column(JSON, nullable=True)  # {"name": "Team A", "color": "#FF0000", "players": [...]}
    team_b_info = Column(JSON, nullable=True)
    
    # 得分分析
    score_timeline = Column(JSON, nullable=True)  # 得分时间线
    final_score = Column(String(50), nullable=True)  # "98-95"
    
    # 关键事件
    highlights_summary = Column(JSON, nullable=True)  # 精彩瞬间汇总
    key_players = Column(JSON, nullable=True)  # 关键球员
    
    # 技术统计
    statistics = Column(JSON, nullable=True)  # 完整统计数据
    # AI解说
    commentary = Column(Text, nullable=True)  # 解说文本

    # 时间戳
    analyzed_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    analysis_duration = Column(Float, nullable=True)  # 分析耗时（秒）
    
    # 关系
    task = relationship("VideoTask", single_parent=True)
    frames = relationship("VideoFrame", back_populates="analysis", cascade="all, delete-orphan")
    
    def to_dict(self):
        """转换为字典格式"""
        return {
            "id": self.id,
            "task_id": self.task_id,
            "total_frames_analyzed": self.total_frames_analyzed,
            "total_players_detected": self.total_players_detected,
            "total_events_detected": self.total_events_detected,
            "final_score": self.final_score,
            "analysis_duration": self.analysis_duration,
            "analyzed_at": self.analyzed_at.isoformat() if self.analyzed_at else None
        }

    video_duration = Column(Float, nullable=True)  # 视频时长（秒）
    video_fps = Column(Float, nullable=True)       # 视频帧率
    resolution = Column(String(50), nullable=True) # 分辨率 "640x480"
    total_frames = Column(Integer, nullable=True)  # 总帧数
    frames_extracted = Column(Integer, default=0)  # 提取的关键帧数
    processing_time = Column(Float, nullable=True) # 处理时间（秒）
    analysis_status = Column(String(20), default="pending")  # 分析状态
    completed_at = Column(DateTime, nullable=True)  # 完成时间
    
    
class VideoFrame(Base):
    """
    视频帧信息表
    
    存储从视频中提取的关键帧信息
    与VideoAnalysis是多对一关系（一个分析包含多个帧）
    """
    __tablename__ = "video_frames"
    
    # 主键
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    
    # 外键：关联到video_analysis表
    analysis_id = Column(Integer, ForeignKey("video_analysis.id", ondelete="CASCADE"), nullable=False, index=True)
    
    # 帧基本信息
    frame_number = Column(Integer, nullable=False)  # 帧序号（从0开始）
    frame_index = Column(Integer)   
    timestamp = Column(Float, nullable=False)       # 时间戳（秒）
    task_id = Column(Integer, ForeignKey("video_tasks.id"), nullable=False)
    frame_path = Column(String(500), nullable=False)  # 帧图片保存路径
    
    # 帧特征
    is_keyframe = Column(Boolean, default=False, index=True)  # 是否关键帧
    frame_type = Column(String(50), default="normal")         # 帧类型: normal, highlight, event_start, etc.
    width = Column(Integer, nullable=True)           # 图像宽度
    height = Column(Integer, nullable=True)          # 图像高度
    has_detections = Column(Boolean, default=False)  # 是否包含检测结果
    # 检测结果（可以存储YOLO检测的原始结果）
    #detection_raw = Column(JSON, nullable=True)  # 原始检测结果
    #players_detected = Column(Integer, default=0)  # 检测到的球员数量
    #ball_detected = Column(Boolean, default=False)  # 是否检测到篮球
    
    # 帧质量指标
    #blur_score = Column(Float, nullable=True)      # 模糊度评分（越低越好）
    #brightness = Column(Float, nullable=True)       # 亮度
    #contrast = Column(Float, nullable=True)         # 对比度
    
    # 时间戳
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # 关系
    analysis = relationship("VideoAnalysis", back_populates="frames")
    
    # 🔥 新增：反向关系，让VideoFrame可以访问它的所有检测结果
    detections = relationship("DetectionResult", 
                            back_populates="frame", 
                            cascade="all, delete-orphan",
                            lazy="dynamic")  # 使用dynamic实现延迟加载
        # 🔥 新增：反向关系，让VideoFrame可以访问它的所有跟踪结果
    tracking_results = relationship("TrackingResult", 
                                   back_populates="frame", 
                                   cascade="all, delete-orphan",
                                   lazy="dynamic")  # 使用dynamic实现延迟加载
    # 复合索引：确保同一个分析中帧序号唯一
    __table_args__ = (Index('ix_analysis_frame', 'analysis_id', 'frame_number', unique=True),)
    
    # 复合索引：确保同一个分析中帧序号唯一
    __table_args__ = (Index('ix_analysis_frame', 'analysis_id', 'frame_number', unique=True),)
    
    def to_dict(self):
        """转换为字典格式"""
        return {
            "id": self.id,
            "analysis_id": self.analysis_id,
            "frame_number": self.frame_number,
            "timestamp": round(self.timestamp, 2),
            "frame_path": self.frame_path,
            "is_keyframe": self.is_keyframe,
            "frame_type": self.frame_type,
            "players_detected": self.players_detected,
            "ball_detected": self.ball_detected,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }
    
# ==================== 新增：DetectionResult模型 ====================

class DetectionResult(Base):
    """
    检测结果表
    
    存储每帧中每个检测到的对象详细信息
    与VideoFrame是多对一关系（一帧包含多个检测对象）
    """
    __tablename__ = "detection_results"
    
    # 主键
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    
    # 外键：关联到video_frames表
    frame_id = Column(Integer, ForeignKey("video_frames.id", ondelete="CASCADE"), nullable=False, index=True)
    
    # 对象类别信息
    object_class = Column(String(50), nullable=False, index=True)  # 类别名称，如'person', 'basketball'
    class_id = Column(Integer, nullable=False)                     # YOLOv8类别ID
    
    # 置信度
    confidence = Column(Float, nullable=False)                     # 检测置信度 0-1
    
    # 边界框坐标（归一化到0-1）
    x_min = Column(Float, nullable=False)  # 左上角X
    y_min = Column(Float, nullable=False)  # 左上角Y
    x_max = Column(Float, nullable=False)  # 右下角X
    y_max = Column(Float, nullable=False)  # 右下角Y
    
    # 边界框尺寸（归一化）
    bbox_width = Column(Float, nullable=False)   # 宽度
    bbox_height = Column(Float, nullable=False)  # 高度
    area = Column(Float, nullable=False)         # 面积（宽*高）
    
    # 对象类型标记（便于快速查询）
    is_player = Column(Boolean, default=False, index=True)   # 是否为球员
    is_ball = Column(Boolean, default=False, index=True)     # 是否为球
    is_basket = Column(Boolean, default=False, index=True)   # 是否为篮筐
    
    # 时间戳
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # 关系
    frame = relationship("VideoFrame", back_populates="detections")
    
    # 索引：支持按帧和类别查询
    __table_args__ = (
        Index('ix_frame_class', 'frame_id', 'object_class'),
        Index('ix_frame_confidence', 'frame_id', 'confidence'),
    )
    
    def to_dict(self):
        """转换为字典格式"""
        return {
            "id": self.id,
            "frame_id": self.frame_id,
            "object_class": self.object_class,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 4),
            "bbox": {
                "x_min": round(self.x_min, 4),
                "y_min": round(self.y_min, 4),
                "x_max": round(self.x_max, 4),
                "y_max": round(self.y_max, 4),
                "width": round(self.bbox_width, 4),
                "height": round(self.bbox_height, 4),
                "area": round(self.area, 4)
            },
            "is_player": self.is_player,
            "is_ball": self.is_ball,
            "is_basket": self.is_basket,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }
    
    @classmethod
    def from_yolo_detection(cls, frame_id, detection, image_width, image_height):
        """
        从YOLOv8检测结果创建DetectionResult对象
        
        Args:
            frame_id: 帧ID
            detection: YOLOv8检测结果（一个对象）
            image_width: 图像宽度
            image_height: 图像高度
        """
        # 提取边界框信息
        bbox = detection.boxes.xyxyn[0].cpu().numpy()  # 归一化坐标 [x1, y1, x2, y2]
        class_id = int(detection.boxes.cls[0].cpu().numpy())
        confidence = float(detection.boxes.conf[0].cpu().numpy())
        
        # 计算尺寸
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height
        
        # 确定对象类型
        object_class = detection.names[class_id]
        is_player = object_class == 'person'
        is_ball = object_class in ['sports ball', 'basketball', 'ball']
        is_basket = object_class in ['basket', 'hoop', 'backboard']
        
        return cls(
            frame_id=frame_id,
            object_class=object_class,
            class_id=class_id,
            confidence=confidence,
            x_min=float(bbox[0]),
            y_min=float(bbox[1]),
            x_max=float(bbox[2]),
            y_max=float(bbox[3]),
            bbox_width=float(width),
            bbox_height=float(height),
            area=float(area),
            is_player=is_player,
            is_ball=is_ball,
            is_basket=is_basket
        )


class TrackingResult(Base):
    """
    DeepSORT跟踪结果表
    
    存储每一帧的跟踪结果，与VideoFrame是多对一关系
    一个帧可以有多个跟踪对象
    """
    __tablename__ = "tracking_results"
    
    # 主键
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    
    # 外键：关联到video_frames表
    frame_id = Column(Integer, ForeignKey("video_frames.id", ondelete="CASCADE"), nullable=False, index=True)
    
    # 跟踪信息
    track_id = Column(Integer, nullable=False, index=True)  # 跟踪ID（在整个视频中唯一）
    track_age = Column(Integer, default=1, nullable=False)  # 跟踪年龄（存活帧数）
    
    # 对象信息（与DetectionResult保持一致）
    object_class = Column(String(50), nullable=False, index=True)  # 类别名称
    class_id = Column(Integer, nullable=False)                     # YOLOv8类别ID
    confidence = Column(Float, nullable=False)                     # 检测置信度 0-1
    
    # 位置信息（归一化到0-1）
    x_min = Column(Float, nullable=False)  # 左上角X
    y_min = Column(Float, nullable=False)  # 左上角Y
    x_max = Column(Float, nullable=False)  # 右下角X
    y_max = Column(Float, nullable=False)  # 右下角Y
    
    # 中心点坐标（新增，用于跟踪分析）
    center_x = Column(Float, nullable=False)  # 中心点X
    center_y = Column(Float, nullable=False)  # 中心点Y
    
    # 速度信息（可选的）
    velocity_x = Column(Float, default=0.0)  # X方向速度
    velocity_y = Column(Float, default=0.0)  # Y方向速度
    
    # 边界框尺寸（归一化）
    bbox_width = Column(Float, nullable=False)   # 宽度
    bbox_height = Column(Float, nullable=False)  # 高度
    area = Column(Float, nullable=False)         # 面积（宽*高）
    
    # 对象类型标记（便于快速查询）
    is_player = Column(Boolean, default=False, index=True)   # 是否为球员
    is_ball = Column(Boolean, default=False, index=True)     # 是否为球
    is_basket = Column(Boolean, default=False, index=True)   # 是否为篮筐
    
    # 跟踪状态
    is_active = Column(Boolean, default=True, nullable=False)  # 当前是否活跃跟踪
    first_seen_frame = Column(Integer, nullable=True)          # 首次出现帧号
    last_seen_frame = Column(Integer, nullable=True)           # 最后出现帧号
    
    # 时间戳
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    
    # 关系
    frame = relationship("VideoFrame", back_populates="tracking_results")
    
    # 索引：优化跟踪查询
    __table_args__ = (
        Index('ix_track_frame', 'track_id', 'frame_id'),  # 按跟踪ID和帧查询
        Index('ix_frame_class_track', 'frame_id', 'object_class', 'track_id'),  # 复合索引
        Index('ix_active_tracks', 'is_active', 'track_id'),  # 活跃跟踪查询
    )
    
    def to_dict(self):
        """转换为字典格式"""
        return {
            "id": self.id,
            "frame_id": self.frame_id,
            "track_id": self.track_id,
            "track_age": self.track_age,
            "object_class": self.object_class,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 4),
            "bbox": {
                "x_min": round(self.x_min, 4),
                "y_min": round(self.y_min, 4),
                "x_max": round(self.x_max, 4),
                "y_max": round(self.y_max, 4),
                "center_x": round(self.center_x, 4),
                "center_y": round(self.center_y, 4)
            },
            "velocity": {
                "x": round(self.velocity_x, 4),
                "y": round(self.velocity_y, 4)
            },
            "size": {
                "width": round(self.bbox_width, 4),
                "height": round(self.bbox_height, 4),
                "area": round(self.area, 4)
            },
            "is_player": self.is_player,
            "is_ball": self.is_ball,
            "is_basket": self.is_basket,
            "is_active": self.is_active,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }
    
    @classmethod
    def from_tracked_object(cls, frame_id, tracked_object, first_frame=None, last_frame=None):
        """
        从TrackedObject数据类创建TrackingResult对象
        
        Args:
            frame_id: 帧ID
            tracked_object: TrackedObject实例（来自tracking_models.py）
            first_frame: 首次出现帧号（可选）
            last_frame: 最后出现帧号（可选）
        """
        return cls(
            frame_id=frame_id,
            track_id=tracked_object.track_id,
            track_age=tracked_object.age,
            object_class=tracked_object.object_class,
            class_id=tracked_object.class_id,
            confidence=tracked_object.confidence,
            x_min=float(tracked_object.bbox[0]),
            y_min=float(tracked_object.bbox[1]),
            x_max=float(tracked_object.bbox[2]),
            y_max=float(tracked_object.bbox[3]),
            center_x=float(tracked_object.center[0]),
            center_y=float(tracked_object.center[1]),
            velocity_x=float(tracked_object.velocity[0]) if tracked_object.velocity else 0.0,
            velocity_y=float(tracked_object.velocity[1]) if tracked_object.velocity else 0.0,
            bbox_width=float(tracked_object.bbox[2] - tracked_object.bbox[0]),
            bbox_height=float(tracked_object.bbox[3] - tracked_object.bbox[1]),
            area=float((tracked_object.bbox[2] - tracked_object.bbox[0]) * 
                      (tracked_object.bbox[3] - tracked_object.bbox[1])),
            is_player=tracked_object.is_player,
            is_ball=tracked_object.is_ball,
            is_basket=tracked_object.is_basket,
            first_seen_frame=first_frame,
            last_seen_frame=last_frame
        )


class TrackSummary(Base):
    """
    轨迹汇总信息表
    
    存储每个跟踪ID在整个视频中的汇总信息
    与VideoTask是多对一关系
    """
    __tablename__ = "track_summary"
    
    # 主键
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # 外键：关联到video_tasks表
    video_task_id = Column(Integer, ForeignKey("video_tasks.id", ondelete="CASCADE"), nullable=False, index=True)
    
    # 跟踪信息
    track_id = Column(Integer, nullable=False, index=True)  # 跟踪ID
    object_class = Column(String(50), nullable=False)       # 类别名称
    class_id = Column(Integer, nullable=False)              # 类别ID
    
    # 统计信息
    total_frames = Column(Integer, default=0, nullable=False)  # 总共出现的帧数
    first_frame = Column(Integer, nullable=False)              # 首次出现帧号
    last_frame = Column(Integer, nullable=False)               # 最后出现帧号
    avg_confidence = Column(Float, nullable=True)              # 平均置信度
    avg_speed = Column(Float, nullable=True)                   # 平均速度
    avg_center_x = Column(Float, nullable=True)                # 平均中心X
    avg_center_y = Column(Float, nullable=True)                # 平均中心Y
    movement_range = Column(Float, nullable=True)              # 移动范围
    
    # 对象类型标记
    is_player = Column(Boolean, default=False)     # 是否为球员
    is_ball = Column(Boolean, default=False, index=True)  # 是否为球
    is_basket = Column(Boolean, default=False)     # 是否为篮筐
    
    # 时间戳
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    
    # 关系
#     video_task = relationship("VideoTask")
    
    # 唯一约束：一个视频任务中每个跟踪ID只能有一条汇总记录
    __table_args__ = (
        Index('ix_video_track', 'video_task_id', 'track_id', unique=True),
    )
    
    def to_dict(self):
        """转换为字典格式"""
        return {
            "id": self.id,
            "video_task_id": self.video_task_id,
            "track_id": self.track_id,
            "object_class": self.object_class,
            "class_id": self.class_id,
            "stats": {
                "total_frames": self.total_frames,
                "first_frame": self.first_frame,
                "last_frame": self.last_frame,
                "duration_frames": self.last_frame - self.first_frame + 1,
                "avg_confidence": round(self.avg_confidence, 4) if self.avg_confidence else None,
                "avg_speed": round(self.avg_speed, 4) if self.avg_speed else None,
                "avg_position": {
                    "x": round(self.avg_center_x, 4) if self.avg_center_x else None,
                    "y": round(self.avg_center_y, 4) if self.avg_center_y else None
                },
                "movement_range": round(self.movement_range, 4) if self.movement_range else None
            },
            "is_player": self.is_player,
            "is_ball": self.is_ball,
            "is_basket": self.is_basket,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }
    
    @classmethod
    def from_tracking_history(cls, video_task_id, track_id, tracking_history):
        """
        从跟踪历史记录创建TrackSummary对象
        
        Args:
            video_task_id: 视频任务ID
            track_id: 跟踪ID
            tracking_history: TrackingResult对象列表
        """
        if not tracking_history:
            return None
        
        # 基本统计
        total_frames = len(tracking_history)
        first_frame = min([tr.frame_id for tr in tracking_history])
        last_frame = max([tr.frame_id for tr in tracking_history])
        
        # 从第一个记录获取基本信息
        first_track = tracking_history[0]
        
        # 计算平均值
        avg_confidence = sum([tr.confidence for tr in tracking_history]) / total_frames
        
        # 计算平均位置
        if all(hasattr(tr, 'center_x') and hasattr(tr, 'center_y') for tr in tracking_history):
            avg_center_x = sum([tr.center_x for tr in tracking_history]) / total_frames
            avg_center_y = sum([tr.center_y for tr in tracking_history]) / total_frames
        else:
            avg_center_x = None
            avg_center_y = None
        
        # 计算移动范围（简化版：最大距离）
        movement_range = None
        if avg_center_x and avg_center_y and len(tracking_history) > 1:
            centers = [(tr.center_x, tr.center_y) for tr in tracking_history 
                      if hasattr(tr, 'center_x') and hasattr(tr, 'center_y')]
            if len(centers) > 1:
                import math
                distances = []
                for i in range(len(centers) - 1):
                    dx = centers[i+1][0] - centers[i][0]
                    dy = centers[i+1][1] - centers[i][1]
                    distances.append(math.sqrt(dx*dx + dy*dy))
                movement_range = sum(distances) / len(distances) if distances else 0.0
        
        return cls(
            video_task_id=video_task_id,
            track_id=track_id,
            object_class=first_track.object_class,
            class_id=first_track.class_id,
            total_frames=total_frames,
            first_frame=first_frame,
            last_frame=last_frame,
            avg_confidence=avg_confidence,
            avg_speed=None,  # 需要更复杂的计算
            avg_center_x=avg_center_x,
            avg_center_y=avg_center_y,
            movement_range=movement_range,
            is_player=first_track.is_player,
            is_ball=first_track.is_ball,
            is_basket=first_track.is_basket
        )
# 配置所有映射器（解决循环依赖问题）
