# 测试VSCode环境
def main():
    print("🎉 VSCode环境测试成功！")
    print(f"Python路径: {sys.executable}")
    
    # 测试关键库导入
    import torch
    print(f"PyTorch版本: {torch.__version__}")
    print(f"MPS可用: {torch.backends.mps.is_available()}")
    
    import fastapi
    print(f"FastAPI版本: {fastapi.__version__}")

if __name__ == "__main__":
    import sys
    main()
