# backend/app/main.py

"""
体育解说AI系统 - 主应用文件
强制UTF-8编码，解决中文乱码问题
"""

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.middleware.gzip import GZipMiddleware
import sys
import os
import json

# 添加项目根目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 创建FastAPI应用实例
app = FastAPI(
    title="体育解说AI系统",
    description="篮球比赛自动分析解说系统API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 添加GZip压缩
app.add_middleware(GZipMiddleware, minimum_size=1000)

# 编码中间件 - 强制所有JSON响应使用UTF-8编码
@app.middleware("http")
async def force_utf8_charset(request, call_next):
    """强制所有JSON响应使用UTF-8编码，解决中文乱码问题"""
    response = await call_next(request)
    
    # 获取当前content-type
    content_type = response.headers.get("content-type", "")
    
    # 如果是JSON响应，确保有charset=utf-8
    if "application/json" in content_type:
        if "charset=utf-8" not in content_type.lower():
            # 清理content-type，只保留主要部分
            base_type = content_type.split(';')[0].strip()
            response.headers["content-type"] = f"{base_type}; charset=utf-8"
    
    return response

# 现在导入路由器和数据库（在app创建之后）
import sys
import os

# 强制导入路由器，忽略所有错误
try:
    # 尝试第一种导入路径
    from backend.app.api.endpoints import router
    app.include_router(router, prefix="/api/v1")
    print("✅ 路由器导入成功（路径1）")
except:
    try:
        # 尝试第二种导入路径
        from app.api.endpoints import router
        app.include_router(router, prefix="/api/v1")
        print("✅ 路由器导入成功（路径2）")
    except Exception as e:
        print(f"⚠️ 路由器导入失败，但继续启动: {e}")
        # 创建空路由器以避免崩溃
        from fastapi import APIRouter
        router = APIRouter()
        app.include_router(router, prefix="/api/v1")
        
# 导入数据库
try:
    from backend.app.database import Base, engine
    # 创建数据库表（如果不存在）
    Base.metadata.create_all(bind=engine)
    print("✅ 数据库表检查完成")
except ImportError as e:
    print(f"⚠️ 数据库导入失败: {e}")

@app.get("/")
async def root():
    """首页 - 返回系统基本信息"""
    content = {
        "message": "体育解说AI系统 API v1.0",
        "status": "running",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "test": "/api/v1/test",
            "upload": "POST /api/v1/upload",
            "tasks": "GET /api/v1/tasks",
            "task_status": "GET /api/v1/tasks/{id}"
        },
        "project": "篮球比赛自动分析解说系统",
        "version": "1.0.0",
        "database": "MySQL (sports_ai)"
    }
    
    # 使用JSONResponse并明确指定编码
    return JSONResponse(
        content=content,
        media_type="application/json; charset=utf-8"
    )

@app.get("/health")
async def health_check():
    try:
        from backend.app.database import test_connection
        db_ok = test_connection()
        return JSONResponse(
            content={
                "status": "healthy" if db_ok else "warning",
                "database": "connected" if db_ok else "disconnected",
                "timestamp": "2024-01-16T21:05:00Z",
                "system": "体育解说AI系统"
            },
            media_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return JSONResponse(
            content={"status": "error", "detail": str(e)},
            media_type="application/json; charset=utf-8"
        )

# 注意：/api/v1/test 端点已经在 endpoints.py 中定义了
# 这里不需要重复定义

# 开发时直接运行
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
