from sqlalchemy import Column, Integer, String, DateTime, Text, Float, JSON
from datetime import datetime
from sqlalchemy.orm import relationship
from . import Base  # ✅ 从当前包导入


class VideoTask(Base):
    """视频任务表"""
    __tablename__ = "video_tasks"
    
    # 主键和标识
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    task_id = Column(String(64), unique=True, nullable=False, index=True)
    
    # 文件信息
    filename = Column(String(255), nullable=False)
    file_size = Column(Integer)
    file_duration = Column(Float)
    file_resolution = Column(String(50))
    original_path = Column(String(500))
    processed_path = Column(String(500))
    
    # 任务状态
    status = Column(String(20), default="pending", nullable=False)
    progress = Column(Float, default=0.0)
    error_message = Column(Text)
    
    # 处理结果
    detection_results = Column(JSON)
    tracking_results = Column(JSON)
    action_results = Column(JSON)
    commentary_text = Column(Text)
    commentary_audio_path = Column(String(500))
    highlights = Column(JSON)
    
    # 统计信息
    total_players = Column(Integer)
    total_events = Column(Integer)
    total_frames = Column(Integer)
    processed_frames = Column(Integer)
    
    # 处理配置
    model_used = Column(String(100), default="yolov8n")
    processing_config = Column(JSON)
    
    # 时间戳
    analysis = relationship("VideoAnalysis", back_populates="task", uselist=False, cascade="all, delete-orphan")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    
    # 性能指标
    processing_time = Column(Float)
    fps = Column(Float)
    
        # 与VideoAnalysis的一对一关系
#     analysis = relationship("VideoAnalysis", back_populates="task", uselist=False, cascade="all, delete-orphan")
    # 🔥 新增：与TrackSummary的一对多关系
#     track_summaries = relationship("TrackSummary", back_populates="video_task",                                   cascade="all, delete-orphan",     lazy="dynamic")  # 一个视频任务可以有多个轨迹汇总
    # 方便直接访问frames（通过analysis）
    @property
    def frames(self):
        """通过analysis间接访问frames"""
        if self.analysis:
            return self.analysis.frames
        return []
    def to_dict(self):
        """转换为字典格式"""
        return {
            "task_id": self.task_id,
            "filename": self.filename,
            "status": self.status,
            "progress": round(self.progress, 2),
            "file_size": self.file_size,
            "file_duration": self.file_duration,
            "total_players": self.total_players,
            "total_events": self.total_events,
            "commentary_preview": self.commentary_text[:100] + "..." if self.commentary_text and len(self.commentary_text) > 100 else self.commentary_text,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "processing_time": self.processing_time,
            "error_message": self.error_message
        }
    