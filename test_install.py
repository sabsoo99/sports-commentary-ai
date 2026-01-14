import sys
print("=" * 50)
print("Python版本:", sys.version)

# 测试关键包
try:
    import torch
    print(f"✓ PyTorch版本: {torch.__version__}")
    print(f"  CUDA可用: {torch.cuda.is_available()}")
    if torch.backends.mps.is_available():  # MPS for Apple Silicon
        print(f"  MPS可用: {torch.backends.mps.is_available()}")
except ImportError as e:
    print(f"✗ PyTorch导入失败: {e}")

try:
    import fastapi
    print(f"✓ FastAPI版本: {fastapi.__version__}")
except ImportError as e:
    print(f"✗ FastAPI导入失败: {e}")

try:
    import ultralytics
    print("✓ YOLOv8安装成功")
except ImportError as e:
    print(f"✗ YOLOv8导入失败: {e}")

try:
    import cv2
    print(f"✓ OpenCV版本: {cv2.__version__}")
except ImportError as e:
    print(f"✗ OpenCV导入失败: {e}")

print("=" * 50)
