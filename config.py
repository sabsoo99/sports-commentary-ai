import os
from pathlib import Path
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 基础路径
BASE_DIR = Path(__file__).parent

# 数据库配置
DATABASE_URL = os.getenv("DATABASE_URL", "mysql+pymysql://root:password@localhost/sports_ai")

# 服务器配置
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))
DEBUG = os.getenv("DEBUG", "True").lower() == "true"

# 文件存储
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "data" / "uploads"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", BASE_DIR / "data" / "processed"))
MAX_UPLOAD_SIZE = int(os.getenv("MAX_UPLOAD_SIZE", 100_000_000))  # 100MB

# 模型配置
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")
DETECTION_CONFIDENCE = float(os.getenv("DETECTION_CONFIDENCE", 0.5))

# MPS配置（Apple Silicon）
USE_MPS = os.getenv("USE_MPS", "True").lower() == "true"

# 确保目录存在
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    print("✅ 配置文件加载成功")
    print(f"工作目录: {BASE_DIR}")
    print(f"上传目录: {UPLOAD_DIR}")
    print(f"MPS加速: {USE_MPS}")
