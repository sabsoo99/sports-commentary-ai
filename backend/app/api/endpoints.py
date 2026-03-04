from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import List, Optional
import os
import uuid
import time
from datetime import datetime

# 导入数据库和模型
from backend.app.database import get_db
from backend.app.models.video_task import VideoTask
from backend.app.models.video_models import VideoAnalysis, VideoFrame
from backend.app.config import settings
import logging
import shutil
from pathlib import Path

# 创建路由器
router = APIRouter()
logger = logging.getLogger(__name__)

# 设置上传目录路径
# 从当前文件计算路径：backend/api/endpoints.py → ../../data/uploads
UPLOAD_DIR = Path(__file__).parent.parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)  # 确保目录存在

@router.post("/upload")

async def upload_video(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    上传篮球视频文件
    - 支持格式: mp4, avi, mov, mkv
    - 返回任务ID用于查询进度
    """
    from backend.app.core.processors.video_processor import VideoProcessor

    # 1. 检查文件类型
    allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {file_ext}。支持: {', '.join(allowed_extensions)}"
        )
    
    # 2. 生成唯一任务ID和文件名
    task_id = str(uuid.uuid4())
    safe_filename = f"{task_id}{file_ext}"  # 如: abc123-def456.mp4
    save_path = UPLOAD_DIR / safe_filename
    
    try:
        # 3. 保存文件到本地
        logger.info(f"开始保存文件: {file.filename}")
        with open(save_path, "wb") as buffer:
            # 分块读取和写入，避免内存问题
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"✅ 视频上传成功: {file.filename} -> {save_path}")
        
        # 4. 创建数据库记录
        db_task = None
        try:
            print(f"🔄 尝试创建数据库记录，文件路径: {save_path}")
            print(f"🔄 文件是否存在: {save_path.exists()}")
            file_size = save_path.stat().st_size if save_path.exists() else 0
            print(f"🔄 文件大小: {file_size}")
            
            db_task = VideoTask(
                task_id=task_id,  # 这是必填字段！
                filename=file.filename,
                file_size=file_size,
                original_path=str(save_path),  # 注意字段名是 original_path
                status="uploaded",  # 状态设为 uploaded
                created_at=datetime.now()
            )
            print(f"🔄 创建的VideoTask对象: {db_task}")
            
            db.add(db_task)
            db.commit()
            db.refresh(db_task)  # 获取数据库生成的ID
            logger.info(f"📝 数据库记录创建成功，ID: {db_task.id}")
            print(f"✅ 数据库记录创建成功，ID: {db_task.id}")
            print(f"✅ 数据库记录task_id: {db_task.task_id}")
        except Exception as db_error:
            logger.error(f"❌ 数据库记录创建失败: {db_error}")
            print(f"❌ 数据库记录创建失败，详细错误: {db_error}")
            # 即使数据库失败，文件已保存，继续执行
            db_task = None

        # 5. 返回成功响应
        # 如果有数据库记录，使用数据库整数ID；否则使用UUID
        real_task_id = db_task.id if db_task else task_id
        
        return JSONResponse(
            status_code=201,  # 201 Created
            content={
                "message": "视频上传成功",
                "task_id": str(db_task.id) if db_task else task_id,  # 整数ID转字符串
                "database_id": db_task.id if db_task else None,  # 添加数据库整数ID
                "filename": file.filename,
                "saved_as": safe_filename,
                "file_size": save_path.stat().st_size if save_path.exists() else 0,
                "status": db_task.status if db_task else "uploaded",
                "upload_time": "刚刚",
                "next_steps": {
                    "query_progress": f"GET /api/v1/tasks/{real_task_id}",
                    "check_all_tasks": "GET /api/v1/tasks",
                    "note": "系统将自动开始分析视频，请稍后查询进度"
                }
            }
        )
        
    except Exception as e:
        logger.error(f"❌ 上传失败: {e}")
        # 如果文件已经部分保存，删除它
        if save_path.exists():
            save_path.unlink()
        raise HTTPException(
            status_code=500,
            detail=f"文件保存失败: {str(e)}"
        )
    
@router.get("/tasks/{task_id}", response_class=JSONResponse)
async def get_task_status(
    task_id: str,
    db: Session = Depends(get_db)
):
    """
    获取任务状态
    从数据库查询真实的任务数据
    """
    try:
        # 将字符串task_id转换为整数（因为数据库ID是整数）
        task_id_int = int(task_id)
        
        # 查询数据库
        task = db.query(VideoTask).filter(VideoTask.id == task_id_int).first()
        
        if not task:
            raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
        
        # 构建响应
        response = {
            "task_id": str(task.id),
            "status": task.status,
            "progress": task.progress,
            "filename": task.filename,  # ✅ 正确字段名
            "created_at": task.created_at.isoformat() if task.created_at else None,
            "updated_at": task.updated_at.isoformat() if task.updated_at else None,
            "error_message": task.error_message,
            "file_size": task.file_size,  # 不是 file_size_mb
            "file_duration": task.file_duration,
            "file_resolution": task.file_resolution,
            "original_path": task.original_path
        }
        
        # 如果有分析结果，也包含进来
        if task.analysis:
            response["analysis"] = {
                "id": task.analysis.id,
                "frame_count": task.analysis.frames_extracted,
                "processing_time": task.analysis.processing_time,
                "video_duration": task.analysis.video_duration,
                "total_frames": task.analysis.total_frames,
                "analysis_status": task.analysis.analysis_status,
                "commentary": task.analysis.commentary,  # 🆕 新增commentary字段
                "analyzed_at": task.analysis.analyzed_at.isoformat() if task.analysis.analyzed_at else None
            }
        
        return JSONResponse(
            content=response,
            media_type="application/json; charset=utf-8"
        )
        
    except ValueError:
        raise HTTPException(status_code=400, detail="任务ID必须是数字")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")
    
@router.get("/tasks", response_class=JSONResponse)
async def get_all_tasks(
    skip: int = Query(0, ge=0, description="跳过的记录数"),
    limit: int = Query(100, ge=1, le=1000, description="返回的记录数"),
    db: Session = Depends(get_db)
):
    """
    获取所有任务列表
    支持分页查询
    """
    try:
        # 查询数据库（按创建时间倒序排列）
        tasks = db.query(VideoTask)\
                 .order_by(VideoTask.created_at.desc())\
                 .offset(skip)\
                 .limit(limit)\
                 .all()
        
        # 获取总数
        total = db.query(VideoTask).count()
        
        # 构建响应
        task_list = []
        for task in tasks:
            task_list.append({
                "id": str(task.id),
                "task_id": str(task.id),  # 保持兼容性
                "status": task.status,
                "filename": task.filename,  
                "created_at": task.created_at.isoformat() if task.created_at else None,
                "progress": task.progress,
                "file_size": task.file_size, 
                "file_duration": task.file_duration 
            })
        
        return JSONResponse(
    content={
        "tasks": task_list,
        "pagination": {
            "total": total,
            "skip": skip,
            "limit": limit,
            "has_more": total > (skip + limit)
        }
    },
    media_type="application/json; charset=utf-8"
)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")
    

@router.post("/tasks/{task_id}/analyze")
async def analyze_video(
    task_id: int,
    background_tasks: BackgroundTasks,
    
    db: Session = Depends(get_db)
):
    """
    触发视频分析任务
    - 接收任务ID
    - 异步启动视频处理
    - 立即返回，处理在后台进行
    """
    try:
        print(f"🎬 收到视频分析请求，任务ID: {task_id}")
        
        # 1. 验证任务是否存在
        task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
        
        if not task:
            raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
        
        # 2. 检查任务状态
        if task.status == "processing":
            return JSONResponse(
                status_code=200,
                content={
                    "message": "任务已在处理中",
                    "task_id": task_id,
                    "status": task.status,
                    "progress": task.progress
                }
            )
        
        if task.status == "completed":
            return JSONResponse(
                status_code=200,
                content={
                    "message": "任务已完成",
                    "task_id": task_id,
                    "status": task.status,
                    "progress": task.progress
                }
            )
        
        # 3. 更新任务状态为"processing"
        task.status = "processing"
        task.started_at = datetime.now()
        task.progress = 10.0  # 开始处理
        db.commit()
        
        # 4. 添加到后台任务队列
        background_tasks.add_task(
            process_video_background,
            task_id=task_id,
            video_path=task.original_path,  # 从数据库获取视频路径
            db=db
        )
        
        print(f"✅ 分析任务已加入后台队列，任务ID: {task_id}")
        
        # 5. 立即返回响应
        return JSONResponse(
            status_code=202,  # 202 Accepted
            content={
                "message": "视频分析已开始",
                "task_id": task_id,
                "status": "processing",
                "progress": 10.0,
                "note": "处理将在后台进行，请稍后查询进度"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ 分析请求失败: {e}")
        raise HTTPException(status_code=500, detail=f"分析请求失败: {str(e)}")

# 后台处理函数

@router.post("/tasks/{task_id}/analyze-ai")
async def analyze_video_with_ai(
    task_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    触发完整的AI视频分析任务
    - 使用EnhancedVideoProcessor进行完整的AI分析
    - 包括：YOLOv8检测 + DeepSORT跟踪 + 动作识别 + T5解说生成
    - 返回AI分析结果
    """
    try:
        print(f"🤖 收到AI视频分析请求，任务ID: {task_id}")
        
        # 1. 验证任务是否存在
        task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
        
        if not task:
            raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
        
        # 2. 检查任务状态
        if task.status == "processing" or task.status == "ai_processing":
            return JSONResponse(
                status_code=200,
                content={
                    "message": "任务已在处理中",
                    "task_id": task_id,
                    "status": task.status,
                    "progress": task.progress
                }
            )
        
        if task.status == "completed":
            return JSONResponse(
                status_code=200,
                content={
                    "message": "任务已完成",
                    "task_id": task_id,
                    "status": task.status,
                    "progress": task.progress
                }
            )
        
        # 3. 更新任务状态为"ai_processing"
        task.status = "ai_processing"
        task.started_at = datetime.now()
        task.progress = 10.0  # 开始处理
        db.commit()
        
        # 4. 添加到后台任务队列（使用AI处理版本）
        background_tasks.add_task(
            process_video_with_ai_background,
            task_id=task_id,
            video_path=task.original_path,  # 从数据库获取视频路径
            db=db
        )
        
        print(f"✅ AI分析任务已加入后台队列，任务ID: {task_id}")
        
        # 5. 立即返回响应
        return JSONResponse(
            status_code=202,  # 202 Accepted
            content={
                "message": "AI视频分析已开始",
                "task_id": task_id,
                "status": "ai_processing",
                "progress": 10.0,
                "note": "AI处理将在后台进行，包括动作识别和解说生成，请稍后查询进度",
                "ai_features": [
                    "YOLOv8目标检测",
                    "DeepSORT目标跟踪",
                    "EnhancedBasketballLSTM动作识别",
                    "T5-small解说生成"
                ]
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ AI分析请求失败: {e}")
        raise HTTPException(status_code=500, detail=f"AI分析请求失败: {str(e)}")

async def process_video_background(
    task_id: int,
    video_path: str,
    db: Session
):
    """
    后台处理视频的完整流程
    1. 加载视频信息
    2. 提取关键帧
    3. 保存处理结果到数据库
    4. 更新任务状态
    """
    try:
        print(f"🎬 开始处理任务 {task_id}, 视频路径: {video_path}")
        
        # 步骤1：更新任务状态为 "processing"
        task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
        if not task:
            print(f"❌ 任务 {task_id} 不存在")
            return
        
        task.status = "processing"
        task.updated_at = datetime.now()
        db.commit()
        print(f"✅ 任务状态更新为: processing")
        
        # 步骤2：初始化VideoProcessor并处理视频
        print(f"🔧 初始化VideoProcessor...")
        processor = VideoProcessor()
        
        # 2.1 获取视频基本信息
        print(f"📊 获取视频信息...")
        video_info = processor.get_video_info(video_path)
        print(f"   时长: {video_info['duration_seconds']:.2f}秒")
        print(f"   帧率: {video_info['fps']:.2f} FPS")
        print(f"   分辨率: {video_info['width']}x{video_info['height']}")
        print(f"   总帧数: {video_info['total_frames']}")
        
        # 2.2 提取关键帧（每隔1秒提取一帧）
        print(f"🖼️  提取关键帧...")
        frames = processor.extract_frames(
            video_path=video_path,  # ✅ 传递video_path
            interval=30,  # 每隔30帧提取一帧（约等于1秒，如果fps=30）
            max_frames=100  # 最多提取100帧
)
        print(f"   成功提取 {len(frames)} 个关键帧")
        
# 步骤3：创建VideoAnalysis记录
        print(f"💾 创建分析记录...")
        analysis = VideoAnalysis(
            task_id=task_id,
            video_duration=video_info['duration_seconds'],
            video_fps=video_info['fps'],
            resolution=f"{video_info['width']}x{video_info['height']}",
            total_frames=video_info['total_frames'],
            frames_extracted=len(frames),
            processing_time=0,  # 先设为0，处理完成再更新
            analysis_status="processing",  # ✅ 注意：字段名是analysis_status，不是status
    
    # 同时设置现有字段的默认值
            total_frames_analyzed=0,
            total_players_detected=0,
            total_events_detected=0,
            analyzed_at=datetime.now()  # 这个字段是必填的
)
        db.add(analysis)
        db.flush()  # 获取analysis的ID
        print(f"   分析记录ID: {analysis.id}")
        
        # 步骤4：保存关键帧到数据库和文件系统
        print(f"💿 保存关键帧数据...")
        frame_records = []

        for idx, frame_info in enumerate(frames): 
            frame_path = frame_info['filepath']  
            frame_filename = os.path.basename(frame_path)
    
    # 创建数据库记录
            frame_record = VideoFrame(
            analysis_id=analysis.id,
            frame_index=frame_info['frame_index'],
            timestamp=frame_info['timestamp'],
            frame_path=frame_path,
            frame_filename=frame_filename,
            is_keyframe=True,
            detection_data={},
            tracking_data={},
            action_data={}
        )
        frame_records.append(frame_record)
    
        print(f"   保存帧 {idx}: {frame_filename}")
        
        db.bulk_save_objects(frame_records)
        
        # 步骤5：计算处理时间并更新状态
        end_time = time.time()
        processing_time = end_time - task.start_time.timestamp()
        
        # 更新VideoAnalysis
        analysis.processing_time = processing_time
        analysis.analysis_status = "completed"
        analysis.completed_at = datetime.now()
        
        # 更新VideoTask
        task.status = "completed"
        task.processing_time = processing_time
        task.updated_at = datetime.now()
        task.completed_at = datetime.now()
        
        # 提交所有更改
        db.commit()
        
        print(f"🎉 任务 {task_id} 处理完成！")
        print(f"⏱️  总处理时间: {processing_time:.2f}秒")
        print(f"📁 保存了 {len(frames)} 个关键帧")
        
    except Exception as e:
        print(f"❌ 处理任务 {task_id} 时出错: {str(e)}")
        
        # 更新任务状态为 "failed"
        task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
        if task:
            task.status = "failed"
            task.error_message = str(e)
            task.updated_at = datetime.now()
            db.commit()
            print(f"⚠️  任务状态更新为: failed")

@router.get("/test")
async def test_endpoint():
    """
    测试端点 - 确认API工作正常
    """
    return JSONResponse(
        content={
            "message": "🎉 API端点工作正常！",
            "status": "success",
            "timestamp": "刚刚",
            "upload_directory": str(UPLOAD_DIR),
            "directory_exists": UPLOAD_DIR.exists(),
            "available_endpoints": [
                "POST   /api/v1/upload      - 上传篮球视频",
                "GET    /api/v1/tasks/{id}  - 查询任务状态",
                "GET    /api/v1/tasks       - 所有任务列表",
                "GET    /api/v1/test        - 测试端点（当前）"
            ],
            "next_steps": [
                "1. 使用 /upload 上传视频",
                "2. 使用返回的task_id查询进度",
                "3. 连接数据库后会有真实数据"
            ]
        },
        media_type="application/json; charset=utf-8"
    )

async def process_video_with_ai_background(
    task_id: int,
    video_path: str,
    db: Session
):
    """
    后台处理视频的完整AI分析流程（增强版）
    1. 加载视频信息
    2. YOLOv8目标检测
    3. DeepSORT目标跟踪
    4. EnhancedBasketballLSTM动作识别
    5. T5解说生成
    6. 保存所有结果到数据库
    """
    try:
        print(f"🎬 开始AI处理任务 {task_id}, 视频路径: {video_path}")
        
        # 步骤1：更新任务状态为 "ai_processing"
        task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
        if not task:
            print(f"❌ 任务 {task_id} 不存在")
            return
        
        task.status = "ai_processing"
        task.updated_at = datetime.now()
        db.commit()
        print(f"✅ 任务状态更新为: ai_processing")
        
        # 步骤2：初始化EnhancedVideoProcessor
        print(f"🔧 初始化EnhancedVideoProcessor...")
        try:
            from ..core.processors.enhanced_video_processor import EnhancedVideoProcessor
            
            processor = EnhancedVideoProcessor(
                use_detection=True,
                use_tracking=True,
                use_action_recognition=True,
                use_nlp_generation=True,
                sequence_length=8
            )
            print(f"✅ EnhancedVideoProcessor初始化成功")
        except Exception as e:
            print(f"❌ EnhancedVideoProcessor初始化失败: {e}")
            # 回退到普通VideoProcessor
            from backend.app.core.processors.video_processor import VideoProcessor
            processor = VideoProcessor(use_detection=True, use_tracking=True)
            print(f"⚠️  回退到普通VideoProcessor")
        
        # 步骤3：执行完整的AI分析流水线
        print(f"🤖 开始AI视频分析流水线...")
        start_time = time.time()
        
        try:
            # 使用process_video_with_ai方法
            if hasattr(processor, 'process_video_with_ai'):
                print(f"🚀 调用process_video_with_ai...")
                # 获取或创建 video_analysis 记录
                from backend.app.models.video_models import VideoAnalysis
                # 使用已有的 get_db 依赖
                db_gen = get_db()
                db = next(db_gen)
                try:
                    # 先检查是否已存在
                    existing_analysis = db.query(VideoAnalysis).filter(VideoAnalysis.task_id == task_id).first()
                    
                    if existing_analysis:
                        # 使用已有的
                        analysis_id = existing_analysis.id
                        logger.info(f"✅ 使用已存在的VideoAnalysis记录，ID: {analysis_id}")
                    else:
                        # 创建新记录
                        new_analysis = VideoAnalysis(task_id=task_id)
                        db.add(new_analysis)
                        db.commit()
                        db.refresh(new_analysis)
                        analysis_id = new_analysis.id
                        logger.info(f"✅ 创建VideoAnalysis记录，ID: {analysis_id}")
                finally:
                    db.close()

                # 使用增强版处理器（带 analysis_id）
                analysis_results = processor.process_video_with_ai(
                    video_path=video_path,
                    video_task_id=task_id,
                    analysis_id=analysis_id,  # 必须传入！
                    interval=30,
                    max_frames=100,
                    confidence_threshold=0.5,
                    output_dir=None
                )
            else:
                # 回退到普通处理
                print(f"⚠️  EnhancedVideoProcessor没有process_video_with_ai方法，使用普通处理")
                analysis_results = processor.process_video_with_tracking(
                    video_path=video_path,
                    video_task_id=task_id,
                    interval=30,
                    max_frames=100,
                    confidence_threshold=0.5
                )
                # 添加空的AI分析结果
                analysis_results["ai_analysis"] = {
                    "action_recognition": [],
                    "commentary": "EnhancedVideoProcessor不可用，仅进行基础分析",
                    "basketball_actions_detected": 0
                }
            
            processing_time = time.time() - start_time
            print(f"✅ AI分析完成，耗时: {processing_time:.2f}秒")
            
        except Exception as e:
            print(f"❌ AI分析失败: {e}")
            import traceback
            traceback.print_exc()
            # 创建错误结果
            analysis_results = {
                "video_task_id": task_id,
                "video_path": video_path,
                "error": str(e),
                "ai_analysis": {
                    "error": str(e),
                    "commentary": f"AI分析失败: {str(e)}"
                }
            }
            processing_time = time.time() - start_time
        
        # 步骤4：获取视频基本信息（用于数据库记录）
        video_info = {}
        try:
            video_info = processor.get_video_info(video_path)
            print(f"📊 视频信息: {video_info.get('duration_seconds', 0):.2f}秒, {video_info.get('fps', 0):.2f} FPS")
        except Exception as e:
            print(f"⚠️  获取视频信息失败: {e}")
            video_info = {
                "duration_seconds": 0,
                "fps": 0,
                "width": 0,
                "height": 0,
                "total_frames": 0
            }
        
        # 步骤5：创建或更新VideoAnalysis记录
        print(f"💾 保存分析结果到数据库...")
        
            # 保存分析结果到数据库
        # 保存分析结果到数据库
        try:
            # 获取或创建analysis记录
            existing_analysis = db.query(VideoAnalysis).filter(VideoAnalysis.task_id == task_id).first()
            if not existing_analysis:
                existing_analysis = VideoAnalysis(task_id=task_id)
                db.add(existing_analysis)
                db.commit()
                db.refresh(existing_analysis)
            
            # 更新分析结果
            analysis = existing_analysis
            analysis.total_frames_analyzed = analysis_results.get('total_frames_analyzed', 0)
            analysis.total_players_detected = analysis_results.get('total_players_detected', 0)
            analysis.total_events_detected = analysis_results.get('total_events_detected', 0)
            
            # 获取解说文本
            commentary = analysis_results.get('commentary', '')
            basketball_actions = analysis_results.get('basketball_actions_detected', 0)
            
            # 如果commentary为空但有篮球动作，生成解说文本
            if not commentary and basketball_actions > 0:
                analysis.commentary = f"🏀 检测到 {basketball_actions} 个篮球动作"
            else:
                analysis.commentary = commentary
            
            analysis.video_duration = video_info.get('duration_seconds', 0)
            analysis.video_fps = video_info.get('fps', 0)
            analysis.resolution = f"{video_info.get('width', 0)}x{video_info.get('height', 0)}"
            analysis.total_frames = video_info.get('total_frames', 0)
            analysis.frames_extracted = analysis_results.get('processed_frames', 0)
            analysis.processing_time = processing_time
            analysis.analysis_status = "completed"
            
            db.commit()
            print(f"✅ 分析结果已保存，ID: {analysis.id}")
            # 更新分析结果字段
            analysis.total_frames_analyzed = analysis_results.get('processed_frames', 0)
            analysis.total_players_detected = analysis_results.get('tracked_objects', 0)
            analysis.total_events_detected = analysis_results.get('ai_analysis', {}).get('basketball_actions_detected', 0)
            analysis.processing_time = processing_time
            
            # 保存AI分析结果
            ai_analysis = analysis_results.get('ai_analysis', {})
            if ai_analysis:
                # 保存动作识别结果
                action_recognition = ai_analysis.get('action_recognition', [])
                if action_recognition:
                    analysis.action_recognition_data = {
                        "actions": action_recognition,
                        "total_actions": len(action_recognition),
                        "basketball_actions": ai_analysis.get('basketball_actions_detected', 0)
                    }
                
                # 保存解说文本
                commentary = ai_analysis.get('commentary', '')
                if commentary:
                    task.commentary = commentary
                    print(f"📝 保存解说文本: {commentary[:100]}...")
            
            analysis.completed_at = datetime.now()
            analysis.analysis_status = "completed"
            
            # 提交到数据库
            db.commit()
            print(f"✅ 分析记录保存成功")
            
        except Exception as e:
            print(f"❌ 数据库保存失败: {e}")
            import traceback
            traceback.print_exc()
            # 尝试回滚
            try:
                db.rollback()
            except:
                pass
        
        # 步骤6：更新VideoTask状态
        try:
            task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
            if task:
                task.status = "completed"
                task.processing_time = processing_time
                task.updated_at = datetime.now()
                task.completed_at = datetime.now()
                
                # 保存AI分析摘要
                ai_summary = {
                    "has_ai_analysis": "ai_analysis" in analysis_results,
                    "basketball_actions": analysis_results.get('ai_analysis', {}).get('basketball_actions_detected', 0),
                    "has_commentary": bool(analysis_results.get('ai_analysis', {}).get('commentary', ''))
                }
                task.ai_analysis_summary = ai_summary
                
                db.commit()
                print(f"✅ 任务状态更新为: completed")
                print(f"🎉 AI分析任务 {task_id} 完成!")
                print(f"⏱️  总处理时间: {processing_time:.2f}秒")
                #print(f"🏀 篮球动作检测: {ai_summary['basketball_actions']}")
                if ai_summary['has_commentary']:
                    commentary_preview = analysis_results.get('ai_analysis', {}).get('commentary', '')[:50]
                    print(f"📝 解说预览: {commentary_preview}...")
        except Exception as e:
            print(f"⚠️  任务状态更新失败: {e}")
        
    except Exception as e:
        print(f"❌ AI处理任务 {task_id} 整体失败: {e}")
        import traceback
        traceback.print_exc()
        
        # 更新任务状态为 "failed"
        try:
            task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
            if task:
                task.status = "failed"
                task.error_message = str(e)
                task.updated_at = datetime.now()
                db.commit()
                print(f"⚠️  任务状态更新为: failed")
        except:
            pass
