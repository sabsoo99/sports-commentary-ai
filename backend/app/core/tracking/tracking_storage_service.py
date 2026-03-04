"""
跟踪结果存储服务
将DeepSORT跟踪结果保存到数据库
"""

import logging
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import func

# 导入模型
from ...models.video_models import TrackingResult, TrackSummary, VideoFrame
from ...models.video_task import VideoTask

# 导入数据类
from .tracking_models import TrackedObject, FrameTrackingResult, VideoTrackingResult

# 数据库会话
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


class TrackingStorageService:
    """跟踪结果存储服务"""
    
    def __init__(self, db: Session = None):
        """
        初始化跟踪存储服务
        
        参数:
            db: 数据库会话，如果为None则自动获取
        """
        self.db = db
        self.class_names = {
            0: "person",      # 球员
            32: "ball",       # 篮球
        }
        if db is not None:
            self.engine = db.get_bind()
        else:
            from sqlalchemy import create_engine
            from ...core.config import settings
            self.engine = create_engine(settings.DATABASE_URL)
    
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
    
    def save_frame_tracking_result(self, 
                                  frame_id: int,
                                  frame_result) -> bool:
        """
        保存单帧跟踪结果 - 适配DeepSORT Realtime
        """
        try:
            if not frame_result or not frame_result.tracked_objects:
                return True
            
            # 获取类名映射
            class_names = getattr(self, 'class_names', {
                0: "person",
                32: "ball"
            })
            
            # 批量插入跟踪结果
            tracking_records = []
            for obj in frame_result.tracked_objects:
                # 获取class_id
                class_id = 0
                if hasattr(obj, 'class_id'):
                    class_id = obj.class_id
                elif isinstance(obj, dict):
                    class_id = obj.get('class_id', 0)
                
                # 获取object_class
                object_class = 'unknown'
                if hasattr(obj, 'object_class'):
                    object_class = obj.object_class
                elif isinstance(obj, dict):
                    object_class = obj.get('object_class', 'unknown')
                else:
                    object_class = class_names.get(class_id, 'unknown')
                
                # 获取bbox
                bbox = [0, 0, 0, 0]
                if hasattr(obj, 'bbox'):
                    bbox = obj.bbox
                elif isinstance(obj, dict):
                    bbox = obj.get('bbox', [0, 0, 0, 0])
                
                # 获取track_id
                track_id = 0
                if hasattr(obj, 'track_id'):
                    track_id = obj.track_id
                elif isinstance(obj, dict):
                    track_id = obj.get('track_id', 0)
                
                # 获取confidence
                confidence = 0.5
                if hasattr(obj, 'confidence'):
                    confidence = obj.confidence
                elif isinstance(obj, dict):
                    confidence = obj.get('confidence', 0.5)
                
                record = {
                    "frame_id": frame_id,
                    "track_id": track_id,
                    "bbox_x1": float(bbox[0]),
                    "bbox_y1": float(bbox[1]),
                    "bbox_x2": float(bbox[2]),
                    "bbox_y2": float(bbox[3]),
                    "class_name": object_class,
                    "class_id": class_id,
                    "confidence": float(confidence),
                    "velocity_x": 0.0,
                    "velocity_y": 0.0
                }
                tracking_records.append(record)
            
            # ✅ 修复：使用 _get_db_session 而不是 self.engine
            session = self._get_db_session()
            created = session is not self.db
            
            try:
                # 尝试导入MySQL的insert（支持ON DUPLICATE KEY UPDATE）
                from sqlalchemy.dialects.mysql import insert
            except ImportError:
                # 如果不是MySQL，使用普通insert
                from sqlalchemy.sql import insert
            
            from app.models.video_models import TrackingResult
            
            stmt = insert(TrackingResult).values(tracking_records)
            
            # 只有MySQL支持ON DUPLICATE KEY UPDATE
            if hasattr(self, 'engine') and 'mysql' in str(self.engine.url).lower():
                stmt = stmt.on_duplicate_key_update(
                    bbox_x1=stmt.values.bbox_x1,
                    bbox_y1=stmt.values.bbox_y1,
                    bbox_x2=stmt.values.bbox_x2,
                    bbox_y2=stmt.values.bbox_y2,
                    confidence=stmt.values.confidence
                )
            
            session.execute(stmt)
            session.commit()
            return True
            
        except Exception as e:
            session.rollback()
            logger.error(f"保存帧跟踪结果失败: {e}")
            return False
        finally:
            self._close_session(session, created)
    
    def save_video_tracking_result(self, 
                                  video_task_id: int, 
                                  video_result: VideoTrackingResult) -> Dict[str, Any]:
        """
        保存整个视频的跟踪结果
        
        参数:
            video_task_id: 视频任务ID
            video_result: 视频跟踪结果对象
            
        返回:
            包含统计信息的字典
        """
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            stats = {
                "total_frames": 0,
                "total_tracking_results": 0,
                "track_ids": [],
                "tracks_summary": {}
            }
            
            # 获取视频任务的所有帧
            video_task = session.query(VideoTask).filter(VideoTask.id == video_task_id).first()
            if not video_task or not video_task.analysis:
                raise ValueError(f"视频任务 {video_task_id} 或分析结果不存在")
            
            analysis_id = video_task.analysis.id
            
            # 获取帧映射（帧号 -> 帧ID）
            frames = session.query(VideoFrame).filter(VideoFrame.task_id == video_task_id).all()
            frame_map = {frame.frame_number: frame.id for frame in frames}
            
            # 保存每一帧的跟踪结果
            for frame_result in video_result.frame_results:
                frame_number = frame_result.frame_number
                

                
                if frame_number not in frame_map:
                    logger.warning(f"⚠️  帧 {frame_number} 在数据库中不存在，创建新记录")
                    
                    # 获取analysis_id
                    from app.models.video_models import VideoAnalysis
                    analysis = session.query(VideoAnalysis).filter(VideoAnalysis.task_id == video_task_id).first()
                    analysis_id = analysis.id if analysis else None
                    
                    # 创建新的VideoFrame记录
                    new_frame = VideoFrame(
                        task_id=video_task_id,
                        analysis_id=analysis_id,  # ✅ 添加analysis_id
                        frame_number=frame_number,
                        frame_index=frame_number,
                        timestamp=frame_number / 30.0,
                        frame_path=f"frame_{frame_number:06d}.jpg",
                        is_keyframe=False,
                        frame_type="normal",
                        width=None,
                        height=None,
                        has_detections=False
                    )
                    session.add(new_frame)
                    session.commit()
                    session.refresh(new_frame)
                    
                    frame_id = new_frame.id
                    frame_map[frame_number] = frame_id
                    logger.info(f"    创建帧记录: {frame_number} -> ID {frame_id}")
                
                stats["total_frames"] += 1
                #stats["total_tracking_results"] += len(saved_results)
            
            # 收集所有跟踪ID
            stats["track_ids"] = video_result.track_ids
            
            # 为每个轨迹创建汇总信息
            for track_id in video_result.track_ids:
                track_summary = self._create_track_summary(video_task_id, track_id, session)
                if track_summary:
                    stats["tracks_summary"][track_id] = track_summary.to_dict()
            
            logger.info(f"✅ 成功保存视频任务 {video_task_id} 的跟踪结果: "
                       f"{stats['total_frames']} 帧, {stats['total_tracking_results']} 个跟踪结果, "
                       f"{len(stats['track_ids'])} 个轨迹")
            
            return stats
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"❌ 保存视频跟踪结果失败 (任务ID: {video_task_id}): {str(e)}")
            raise
            
        finally:
            self._close_session(session, created)
    
    def _create_track_summary(self, 
                             video_task_id: int, 
                             track_id: int, 
                             session: Session) -> Optional[TrackSummary]:
        """
        创建轨迹汇总信息
        
        参数:
            video_task_id: 视频任务ID
            track_id: 跟踪ID
            session: 数据库会话
            
        返回:
            TrackSummary对象或None
        """
        try:
            # 查询该轨迹的所有跟踪结果
            track_results = session.query(TrackingResult).filter(
                TrackingResult.track_id == track_id
            ).all()
            
            if not track_results:
                return None
            
            # 找到这些结果对应的视频任务ID
            # 需要通过frame → analysis → video_task的关联
            first_result = track_results[0]
            frame = session.query(VideoFrame).filter(VideoFrame.id == first_result.frame_id).first()
            
            if not frame:
                return None
            
            # 创建轨迹汇总
            track_summary = TrackSummary.from_tracking_history(
                video_task_id=video_task_id,
                track_id=track_id,
                tracking_history=track_results
            )
            
            # 保存到数据库
            session.add(track_summary)
            session.commit()
            session.refresh(track_summary)
            
            logger.info(f"✅ 创建轨迹汇总: 跟踪ID {track_id}, 共 {len(track_results)} 帧")
            
            return track_summary
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"❌ 创建轨迹汇总失败 (跟踪ID: {track_id}): {str(e)}")
            return None
    
    def get_track_history(self, 
                         video_task_id: int, 
                         track_id: int) -> List[Dict[str, Any]]:
        """
        获取指定轨迹的历史记录
        
        参数:
            video_task_id: 视频任务ID
            track_id: 跟踪ID
            
        返回:
            轨迹历史记录列表
        """
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            # 查询轨迹的所有结果，按帧号排序
            track_results = session.query(TrackingResult).join(VideoFrame).join(
                VideoTask, VideoTask.analysis_id == VideoFrame.analysis_id
            ).filter(
                VideoTask.id == video_task_id,
                TrackingResult.track_id == track_id
            ).order_by(VideoFrame.frame_number).all()
            
            history = []
            for result in track_results:
                history.append(result.to_dict())
            
            logger.info(f"📊 获取轨迹 {track_id} 历史: {len(history)} 条记录")
            
            return history
            
        except SQLAlchemyError as e:
            logger.error(f"❌ 获取轨迹历史失败 (任务ID: {video_task_id}, 跟踪ID: {track_id}): {str(e)}")
            return []
            
        finally:
            self._close_session(session, created)
    
    def get_frame_tracking_results(self, frame_id: int) -> List[Dict[str, Any]]:
        """
        获取指定帧的所有跟踪结果
        
        参数:
            frame_id: 帧ID
            
        返回:
            帧跟踪结果列表
        """
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            track_results = session.query(TrackingResult).filter(
                TrackingResult.frame_id == frame_id
            ).all()
            
            results = []
            for result in track_results:
                results.append(result.to_dict())
            
            logger.info(f"📊 获取帧 {frame_id} 跟踪结果: {len(results)} 个对象")
            
            return results
            
        except SQLAlchemyError as e:
            logger.error(f"❌ 获取帧跟踪结果失败 (帧ID: {frame_id}): {str(e)}")
            return []
            
        finally:
            self._close_session(session, created)
    
    def get_video_tracking_statistics(self, video_task_id: int) -> Dict[str, Any]:
        """
        获取视频跟踪统计信息
        
        参数:
            video_task_id: 视频任务ID
            
        返回:
            跟踪统计信息字典
        """
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            # 获取轨迹汇总
            track_summaries = session.query(TrackSummary).filter(
                TrackSummary.video_task_id == video_task_id
            ).all()
            
            # 统计信息
            stats = {
                "video_task_id": video_task_id,
                "total_tracks": len(track_summaries),
                "player_tracks": 0,
                "ball_tracks": 0,
                "basket_tracks": 0,
                "tracks_by_class": {},
                "longest_track": None,
                "most_confident_track": None,
                "track_summaries": []
            }
            
            max_duration = 0
            max_confidence = 0.0
            
            for summary in track_summaries:
                # 分类统计
                if summary.is_player:
                    stats["player_tracks"] += 1
                if summary.is_ball:
                    stats["ball_tracks"] += 1
                if summary.is_basket:
                    stats["basket_tracks"] += 1
                
                # 按类别统计
                class_name = summary.object_class
                stats["tracks_by_class"][class_name] = stats["tracks_by_class"].get(class_name, 0) + 1
                
                # 寻找最长轨迹
                track_duration = summary.last_frame - summary.first_frame + 1
                if track_duration > max_duration:
                    max_duration = track_duration
                    stats["longest_track"] = {
                        "track_id": summary.track_id,
                        "duration_frames": track_duration,
                        "object_class": summary.object_class
                    }
                
                # 寻找最可信轨迹
                if summary.avg_confidence and summary.avg_confidence > max_confidence:
                    max_confidence = summary.avg_confidence
                    stats["most_confident_track"] = {
                        "track_id": summary.track_id,
                        "avg_confidence": summary.avg_confidence,
                        "object_class": summary.object_class
                    }
                
                # 添加到摘要列表
                stats["track_summaries"].append(summary.to_dict())
            
            logger.info(f"📊 视频 {video_task_id} 跟踪统计: {stats['total_tracks']} 个轨迹")
            
            return stats
            
        except SQLAlchemyError as e:
            logger.error(f"❌ 获取跟踪统计失败 (任务ID: {video_task_id}): {str(e)}")
            return {"error": str(e), "video_task_id": video_task_id}
            
        finally:
            self._close_session(session, created)
    
    def clear_tracking_results(self, video_task_id: int) -> bool:
        """
        清除指定视频任务的所有跟踪结果
        
        参数:
            video_task_id: 视频任务ID
            
        返回:
            是否成功
        """
        session = self._get_db_session()
        created = session is not self.db
        
        try:
            # 获取视频任务
            video_task = session.query(VideoTask).filter(VideoTask.id == video_task_id).first()
            if not video_task or not video_task.analysis:
                logger.warning(f"⚠️  视频任务 {video_task_id} 不存在，无需清除")
                return False
            
            analysis_id = video_task.analysis.id
            
            # 获取所有帧ID
            frame_ids = session.query(VideoFrame.id).filter(
                VideoFrame.analysis_id == analysis_id
            ).all()
            frame_ids = [fid[0] for fid in frame_ids]
            
            if not frame_ids:
                logger.info(f"📝 视频任务 {video_task_id} 没有帧数据，无需清除跟踪结果")
                return True
            
            # 删除跟踪结果
            tracking_deleted = session.query(TrackingResult).filter(
                TrackingResult.frame_id.in_(frame_ids)
            ).delete(synchronize_session=False)
            
            # 删除轨迹汇总
            summary_deleted = session.query(TrackSummary).filter(
                TrackSummary.video_task_id == video_task_id
            ).delete(synchronize_session=False)
            
            session.commit()
            
            logger.info(f"🧹 清除视频任务 {video_task_id} 跟踪结果: "
                       f"{tracking_deleted} 个跟踪结果, {summary_deleted} 个轨迹汇总")
            
            return True
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"❌ 清除跟踪结果失败 (任务ID: {video_task_id}): {str(e)}")
            return False
            
        finally:
            self._close_session(session, created)


# 工具函数
def create_tracking_storage_service(db_session=None) -> TrackingStorageService:
    """
    创建跟踪存储服务实例
    
    参数:
        db_session: 数据库会话（可选）
        
    返回:
        TrackingStorageService实例
    """
    return TrackingStorageService(db=db_session)


# 测试代码
if __name__ == "__main__":
    """简单测试跟踪存储服务"""
    print("🧪 测试TrackingStorageService...")
    
    # 创建服务实例
    service = TrackingStorageService()
    
    print("✅ TrackingStorageService创建成功")
    print("📋 可用方法:")
    print("  - save_frame_tracking_result()")
    print("  - save_video_tracking_result()")
    print("  - get_track_history()")
    print("  - get_frame_tracking_results()")
    print("  - get_video_tracking_statistics()")
    print("  - clear_tracking_results()")
    
    print("\n🔧 服务测试完成！")