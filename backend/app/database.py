# backend/app/database.py

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from backend.app.config import settings

# 创建数据库引擎
# 添加连接池和超时设置
engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,  # 连接前检查连接是否有效
    pool_recycle=3600,   # 每小时回收连接
    echo=False           # 设为True可查看SQL语句（调试用）
)

# 创建会话工厂
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# 创建Base类（用于定义模型）
Base = declarative_base()

# 依赖函数：获取数据库会话
def get_db():
    """
    获取数据库会话的依赖函数
    在FastAPI端点中使用：db: Session = Depends(get_db)
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()  # 确保会话被关闭


def test_connection():
    """测试数据库连接"""
    try:
        db = SessionLocal()
        # 使用text()包装SQL表达式（SQLAlchemy 2.0要求）
        from sqlalchemy import text
        result = db.execute(text("SELECT 1"))
        db.close()
        print("✅ 数据库连接测试成功！")
        return True
    except Exception as e:
        print(f"❌ 数据库连接测试失败: {e}")
        return False