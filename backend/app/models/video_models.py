"""
视频处理相关的扩展模型

这个文件包含视频分析过程中需要的其他数据表：
1. VideoAnalysis - 视频分析结果
2. VideoFrame - 提取的帧信息
"""
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, Boolean, ForeignKey, JSON
from sqlalchemy import Index
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from datetime import datetime
from . import Base  # 从当前包导入Base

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
    
    # 时间戳
    analyzed_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    analysis_duration = Column(Float, nullable=True)  # 分析耗时（秒）
    
    # 关系
    task = relationship("VideoTask", back_populates="analysis", single_parent=True)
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
    timestamp = Column(Float, nullable=False)       # 时间戳（秒）
    frame_path = Column(String(500), nullable=False)  # 帧图片保存路径
    
    # 帧特征
    is_keyframe = Column(Boolean, default=False, index=True)  # 是否关键帧
    frame_type = Column(String(50), default="normal")         # 帧类型: normal, highlight, event_start, etc.
    
    # 检测结果（可以存储YOLO检测的原始结果）
    detection_raw = Column(JSON, nullable=True)  # 原始检测结果
    players_detected = Column(Integer, default=0)  # 检测到的球员数量
    ball_detected = Column(Boolean, default=False)  # 是否检测到篮球
    
    # 帧质量指标
    blur_score = Column(Float, nullable=True)      # 模糊度评分（越低越好）
    brightness = Column(Float, nullable=True)       # 亮度
    contrast = Column(Float, nullable=True)         # 对比度
    
    # 时间戳
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # 关系
    analysis = relationship("VideoAnalysis", back_populates="frames")
    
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