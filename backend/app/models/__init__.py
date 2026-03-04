from sqlalchemy.ext.declarative import declarative_base

# 定义唯一的Base
Base = declarative_base()

# 首先导入不依赖其他模型的基类
# 然后导入有依赖关系的类

# 1. 首先导入VideoAnalysis（它没有依赖VideoTask）
from .video_models import VideoAnalysis, VideoFrame

# 2. 然后导入VideoTask（它依赖VideoAnalysis）
from .video_task import VideoTask

# 导出所有公共内容
__all__ = ["Base", "VideoTask", "VideoAnalysis", "VideoFrame"]

# 确保SQLAlchemy知道所有类都已经定义
# 这有助于解决循环依赖问题
