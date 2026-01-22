# backend/app/config.py
from pydantic_settings import BaseSettings
from typing import Optional
import os
from pathlib import Path

class Settings(BaseSettings):
    # 数据库配置 - 刚设置的密码
    DATABASE_URL: str = "mysql+pymysql://sports_user:Sports_ai2025!@localhost/sports_ai?charset=utf8mb4"
    
    # 项目路径配置
    BASE_DIR: Path = Path(__file__).parent.parent.parent  # sports-commentary-ai/
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"  # 上传视频目录
    PROCESSED_DIR: Path = DATA_DIR / "processed"  # 处理结果目录
    
    # API配置
    API_V1_STR: str = "/api/v1"
    
    # 视频处理配置
    FRAME_EXTRACTION_RATE: int = 10  # 每10帧提取1帧
    DEFAULT_RESOLUTION: tuple = (640, 480)  # 默认分辨率
    
    # 确保目录存在
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 创建必要的目录
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# 创建全局配置实例
settings = Settings()