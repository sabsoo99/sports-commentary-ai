from sqlalchemy.ext.declarative import declarative_base

# 定义唯一的Base
Base = declarative_base()

# 导入所有模型
from .video_task import VideoTask
from .video_models import VideoAnalysis, VideoFrame

# 导出所有公共内容
__all__ = ["Base", "VideoTask", "VideoAnalysis", "VideoFrame"]