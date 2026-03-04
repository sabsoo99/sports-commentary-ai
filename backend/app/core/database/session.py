#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据库会话管理
FastAPI依赖注入的数据库会话
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from typing import Generator
import os

# 从环境变量获取数据库URL，或使用默认值
DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    "mysql+pymysql://sports_user:Sports_ai2025!@localhost/sports_ai?charset=utf8mb4"
)

# 创建数据库引擎
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,  # 连接前ping检查
    pool_recycle=3600,   # 1小时后回收连接
    echo=False           # 生产环境设为False
)

# 创建会话工厂
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db() -> Generator[Session, None, None]:
    """
    获取数据库会话的依赖函数
    使用方式：在FastAPI端点中作为依赖注入
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_db_session() -> Session:
    """
    直接获取数据库会话（非依赖注入方式）
    使用方式：在非FastAPI上下文中使用
    """
    return SessionLocal()

# 测试连接
def test_connection():
    """测试数据库连接"""
    try:
        db = SessionLocal()
        db.execute("SELECT 1")
        db.close()
        print("✅ 数据库连接成功")
        return True
    except Exception as e:
        print(f"❌ 数据库连接失败: {e}")
        return False

if __name__ == "__main__":
    # 直接运行时测试连接
    test_connection()
