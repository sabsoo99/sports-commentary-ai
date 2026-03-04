# backend/app/core/detection/storage_service.py

import logging
from typing import List, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from ...models.video_models import DetectionResult
try:
    # 尝试相对导入
    from ..database.session import get_db
except ImportError:
    # 如果失败，使用绝对导入
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from backend.app.core.database.session import get_db
logger = logging.getLogger(__name__)

class DetectionStorageService:
    """检测结果存储服务"""
    
    def __init__(self, db: Session = None):
        """
        初始化存储服务
        
        参数:
            db: 数据库会话，如果为None则自动获取
        """
        self.db = db
    
    def _get_db_session(self):
        """获取数据库会话"""
        if self.db is None:
            # 创建一个新的会话
            db_gen = get_db()
            return next(db_gen)
        return self.db
    
    def _close_session(self, session, created: bool):
        """关闭数据库会话（如果是创建的）"""
        if created and session is not self.db:
            session.close()
    
    def save_single_detection(self, detection_data: Dict[str, Any]) -> DetectionResult:
        """
        保存单个检测结果到数据库
        
        参数:
            detection_data: 检测数据字典
            
        返回:
            DetectionResult对象
        """
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            # 创建检测结果对象
            detection = DetectionResult(**detection_data)
            
            # 添加到会话
            session.add(detection)
            session.commit()
            session.refresh(detection)
            
            logger.info(f"✅ 成功保存检测结果 ID: {detection.id}, 类别: {detection.object_class}")
            
            return detection
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"❌ 保存检测结果失败: {str(e)}")
            raise
            
        finally:
            self._close_session(session, created)
    
    def save_batch_detections(self, detections_data: List[Dict[str, Any]]) -> List[DetectionResult]:
        """
        批量保存检测结果（优化性能）
        
        参数:
            detections_data: 检测数据字典列表
            
        返回:
            DetectionResult对象列表
        """
        if not detections_data:
            logger.info("⚠️ 没有检测结果需要保存")
            return []
        
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            # 批量创建检测结果对象
            detections = []
            for data in detections_data:
                detection = DetectionResult(**data)
                detections.append(detection)
            
            # 批量添加到会话
            session.add_all(detections)
            session.commit()
            
            # 刷新获取ID
            for detection in detections:
                session.refresh(detection)
            
            logger.info(f"✅ 成功批量保存 {len(detections)} 个检测结果")
            
            return detections
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"❌ 批量保存检测结果失败: {str(e)}")
            raise
            
        finally:
            self._close_session(session, created)
    
    def save_detections_for_frame(
        self, 
        frame_id: int, 
        detections_data: List[Dict[str, Any]]
    ) -> List[DetectionResult]:
        """
        为特定帧保存检测结果（带帧ID验证）
        
        参数:
            frame_id: 视频帧ID
            detections_data: 检测数据字典列表
            
        返回:
            DetectionResult对象列表
        """
        # 确保每个检测结果都有正确的frame_id
        for detection_data in detections_data:
            detection_data['frame_id'] = frame_id
        
        return self.save_batch_detections(detections_data)
    
    def get_detections_by_frame(self, frame_id: int) -> List[DetectionResult]:
        """
        获取特定帧的所有检测结果
        
        参数:
            frame_id: 视频帧ID
            
        返回:
            检测结果列表
        """
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            detections = session.query(DetectionResult)\
                .filter(DetectionResult.frame_id == frame_id)\
                .order_by(DetectionResult.confidence.desc())\
                .all()
            
            logger.info(f"📊 查询到帧 {frame_id} 的 {len(detections)} 个检测结果")
            
            return detections
            
        except SQLAlchemyError as e:
            logger.error(f"❌ 查询检测结果失败: {str(e)}")
            raise
            
        finally:
            self._close_session(session, created)
    
    def count_detections_by_video_task(self, task_id: int) -> Dict[str, int]:
        """
        统计视频任务的所有检测结果
        
        参数:
            task_id: 视频任务ID
            
        返回:
            统计信息字典
        """
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            # 需要联表查询
            from ...models.video_models import VideoFrame
            
            # 统计总检测数
            total_count = session.query(DetectionResult)\
                .join(VideoFrame, DetectionResult.frame_id == VideoFrame.id)\
                .filter(VideoFrame.task_id == task_id)\
                .count()
            
            # 统计不同类别的检测数
            player_count = session.query(DetectionResult)\
                .join(VideoFrame, DetectionResult.frame_id == VideoFrame.id)\
                .filter(VideoFrame.task_id == task_id)\
                .filter(DetectionResult.is_player == True)\
                .count()
            
            ball_count = session.query(DetectionResult)\
                .join(VideoFrame, DetectionResult.frame_id == VideoFrame.id)\
                .filter(VideoFrame.task_id == task_id)\
                .filter(DetectionResult.is_ball == True)\
                .count()
            
            stats = {
                'total_detections': total_count,
                'player_detections': player_count,
                'ball_detections': ball_count,
                'other_detections': total_count - player_count - ball_count
            }
            
            logger.info(f"📊 视频任务 {task_id} 检测统计: {stats}")
            
            return stats
            
        except SQLAlchemyError as e:
            logger.error(f"❌ 统计检测结果失败: {str(e)}")
            raise
            
        finally:
            self._close_session(session, created)