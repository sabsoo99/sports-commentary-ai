FROM python:3.12-slim

WORKDIR /app

# 安装必要的编译工具
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    g++ \
    build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 复制文件
COPY backend/ /app/backend/
COPY requirements_final.txt /app/requirements.txt

# 安装 Python 依赖
RUN pip install --no-cache-dir -r /app/requirements.txt

# 创建必要的目录
RUN mkdir -p /app/backend/data/uploads
RUN mkdir -p /app/backend/app/core/models

WORKDIR /app/backend

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]