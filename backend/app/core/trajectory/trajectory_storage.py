"""
轨迹数据存储模块
将轨迹分析结果保存到数据库
"""

import logging
from typing import List, Dict, Optional
from datetime import datetime
import json
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from backend.app.models.video_models import (
    VideoTask, 
    VideoAnalysis, 
    TrackingResult,
    TrackSummary
)

try:
    from backend.app.core.trajectory.trajectory_models import (
        TrajectoryAnalysis,
        PlayerTrajectory,
        TrajectoryPoint
    )
except ImportError:
    from .trajectory_models import (
        TrajectoryAnalysis,
        PlayerTrajectory,
        TrajectoryPoint
    )

logger = logging.getLogger(__name__)


class TrajectoryStorageService:
    """轨迹存储服务"""
    
    def __init__(self, db_session: Session):
        """
        初始化存储服务
        
        Args:
            db_session: 数据库会话
        """
        self.db = db_session
    
    def save_trajectory_analysis(
        self,
        task_id: int,
        analysis: TrajectoryAnalysis,
        player_trajectories: List[PlayerTrajectory]
    ) -> int:
        """
        保存轨迹分析结果到数据库
        
        Args:
            task_id: 视频任务ID
            analysis: 轨迹分析结果
            player_trajectories: 球员轨迹列表
            
        Returns:
            保存的记录ID
        """
        try:
            logger.info(f"开始保存轨迹分析结果到数据库，任务ID: {task_id}")
            
            # 获取视频任务
            video_task = self.db.query(VideoTask).filter(
                VideoTask.id == task_id
            ).first()
            
            if not video_task:
                logger.error(f"未找到视频任务 ID: {task_id}")
                return -1
            
            # 获取或创建视频分析记录
            video_analysis = video_task.analysis
            if not video_analysis:
                video_analysis = VideoAnalysis(video_task_id=task_id)
                self.db.add(video_analysis)
                self.db.flush()  # 获取ID
            
            # 将轨迹分析结果转换为JSON
            analysis_data = self._convert_analysis_to_dict(analysis)
            
            # 更新视频分析记录
            video_analysis.trajectory_analysis = json.dumps(analysis_data)
            video_analysis.trajectory_summary = self._generate_summary_text(analysis)
            video_analysis.analysis_completed = True
            video_analysis.completed_at = datetime.now()
            
            # 保存球员轨迹数据
            self._save_player_trajectories(task_id, player_trajectories)
            
            # 更新轨迹统计信息
            self._update_track_summary(task_id, analysis)
            
            # 提交事务
            self.db.commit()
            
            logger.info(f"轨迹分析结果保存成功，任务ID: {task_id}")
            return video_analysis.id
            
        except SQLAlchemyError as e:
            logger.error(f"保存轨迹分析结果到数据库失败: {e}")
            self.db.rollback()
            return -1
        except Exception as e:
            logger.error(f"保存轨迹分析结果时发生未知错误: {e}")
            self.db.rollback()
            return -1
    
    def load_trajectory_analysis(self, task_id: int) -> Optional[TrajectoryAnalysis]:
        """
        从数据库加载轨迹分析结果
        
        Args:
            task_id: 视频任务ID
            
        Returns:
            轨迹分析结果对象，如果不存在则返回None
        """
        try:
            logger.info(f"从数据库加载轨迹分析结果，任务ID: {task_id}")
            
            # 获取视频分析记录
            video_analysis = self.db.query(VideoAnalysis).join(VideoTask).filter(
                VideoTask.id == task_id
            ).first()
            
            if not video_analysis or not video_analysis.trajectory_analysis:
                logger.warning(f"未找到轨迹分析数据，任务ID: {task_id}")
                return None
            
            # 解析JSON数据
            analysis_data = json.loads(video_analysis.trajectory_analysis)
            
            # 转换为TrajectoryAnalysis对象
            analysis = self._convert_dict_to_analysis(analysis_data)
            
            logger.info(f"轨迹分析结果加载成功，任务ID: {task_id}")
            return analysis
            
        except json.JSONDecodeError as e:
            logger.error(f"解析轨迹分析JSON数据失败: {e}")
            return None
        except Exception as e:
            logger.error(f"加载轨迹分析结果时发生未知错误: {e}")
            return None
    
    def load_player_trajectories(self, task_id: int) -> List[PlayerTrajectory]:
        """
        从数据库加载球员轨迹数据
        
        Args:
            task_id: 视频任务ID
            
        Returns:
            球员轨迹列表
        """
        try:
            logger.info(f"从数据库加载球员轨迹数据，任务ID: {task_id}")
            
            # 从tracking_results表加载轨迹数据
            tracking_results = self.db.query(TrackingResult).join(
                VideoTask, VideoTask.id == TrackingResult.video_task_id
            ).filter(
                VideoTask.id == task_id
            ).order_by(
                TrackingResult.frame_number,
                TrackingResult.track_id
            ).all()
            
            if not tracking_results:
                logger.warning(f"未找到跟踪结果数据，任务ID: {task_id}")
                return []
            
            # 按球员ID分组轨迹点
            player_trajectories_dict = {}
            
            for result in tracking_results:
                player_id = result.track_id
                
                if player_id not in player_trajectories_dict:
                    player_trajectories_dict[player_id] = PlayerTrajectory(
                        player_id=player_id,
                        team=self._infer_team_from_label(result.class_label),
                        jersey_number=self._extract_jersey_number(result.class_label)
                    )
                
                # 创建轨迹点
                point = TrajectoryPoint(
                    frame_id=result.frame_number,
                    player_id=player_id,
                    x=result.center_x,  # 假设已经是归一化坐标
                    y=result.center_y,
                    confidence=result.confidence,
                    timestamp=result.frame_number / 30.0  # 假设30fps
                )
                
                player_trajectories_dict[player_id].add_point(point)
            
            # 转换为列表
            player_trajectories = list(player_trajectories_dict.values())
            
            logger.info(f"加载了 {len(player_trajectories)} 个球员的轨迹数据")
            return player_trajectories
            
        except Exception as e:
            logger.error(f"加载球员轨迹数据失败: {e}")
            return []
    
    def get_analysis_summary(self, task_id: int) -> Dict:
        """
        获取轨迹分析摘要信息
        
        Args:
            task_id: 视频任务ID
            
        Returns:
            分析摘要字典
        """
        try:
            # 获取视频分析记录
            video_analysis = self.db.query(VideoAnalysis).join(VideoTask).filter(
                VideoTask.id == task_id
            ).first()
            
            if not video_analysis:
                return {"error": "未找到分析记录"}
            
            summary = {
                "task_id": task_id,
                "analysis_completed": video_analysis.analysis_completed,
                "completed_at": video_analysis.completed_at.isoformat() if video_analysis.completed_at else None,
                "has_trajectory_analysis": bool(video_analysis.trajectory_analysis),
                "trajectory_summary": video_analysis.trajectory_summary,
            }
            
            # 如果有轨迹分析数据，添加统计信息
            if video_analysis.trajectory_analysis:
                try:
                    analysis_data = json.loads(video_analysis.trajectory_analysis)
                    summary.update({
                        "player_count": len(analysis_data.get("avg_speeds", {})),
                        "max_speed": max(analysis_data.get("max_speeds", {}).values()) if analysis_data.get("max_speeds") else 0,
                        "total_distance": sum(analysis_data.get("total_distances", {}).values()) if analysis_data.get("total_distances") else 0,
                    })
                except:
                    pass
            
            return summary
            
        except Exception as e:
            logger.error(f"获取分析摘要失败: {e}")
            return {"error": str(e)}
    
    def _convert_analysis_to_dict(self, analysis: TrajectoryAnalysis) -> Dict:
        """将轨迹分析对象转换为字典"""
        # 注意：numpy数组需要转换为Python列表
        analysis_dict = {
            "avg_speeds": analysis.avg_speeds,
            "max_speeds": analysis.max_speeds,
            "total_distances": analysis.total_distances,
            "effective_distances": analysis.effective_distances,
            "movement_directions": analysis.movement_directions,
            "direction_changes": analysis.direction_changes,
            "zone_occupancy": analysis.zone_occupancy,
            "hot_zones": analysis.hot_zones,
            "player_distances": {
                f"{p1}_{p2}": distances 
                for (p1, p2), distances in analysis.player_distances.items()
            },
            "closest_opponents": analysis.closest_opponents,
            "created_at": analysis.created_at.isoformat() if analysis.created_at else None
        }
        
        return analysis_dict
    
    def _convert_dict_to_analysis(self, analysis_dict: Dict) -> TrajectoryAnalysis:
        """将字典转换为轨迹分析对象"""
        # 转换player_distances键
        player_distances = {}
        for key, distances in analysis_dict.get("player_distances", {}).items():
            p1, p2 = map(int, key.split("_"))
            player_distances[(p1, p2)] = distances
        
        # 创建分析对象
        analysis = TrajectoryAnalysis(
            avg_speeds=analysis_dict.get("avg_speeds", {}),
            max_speeds=analysis_dict.get("max_speeds", {}),
            total_distances=analysis_dict.get("total_distances", {}),
            effective_distances=analysis_dict.get("effective_distances", {}),
            movement_directions=analysis_dict.get("movement_directions", {}),
            direction_changes=analysis_dict.get("direction_changes", {}),
            zone_occupancy=analysis_dict.get("zone_occupancy", {}),
            hot_zones=analysis_dict.get("hot_zones", {}),
            player_distances=player_distances,
            closest_opponents=analysis_dict.get("closest_opponents", {}),
            created_at=datetime.fromisoformat(analysis_dict["created_at"]) if analysis_dict.get("created_at") else None
        )
        
        return analysis
    
    def _generate_summary_text(self, analysis: TrajectoryAnalysis) -> str:
        """生成轨迹分析摘要文本"""
        if not analysis.avg_speeds:
            return "无轨迹分析数据"
        
        player_count = len(analysis.avg_speeds)
        avg_speed_values = list(analysis.avg_speeds.values())
        total_distance_values = list(analysis.total_distances.values())
        
        summary_lines = [
            f"轨迹分析摘要（{player_count}名球员）",
            f"平均速度范围: {min(avg_speed_values):.1f} - {max(avg_speed_values):.1f} m/s",
            f"总移动距离: {sum(total_distance_values):.1f} m",
            f"最高速度: {max(analysis.max_speeds.values()):.1f} m/s",
            f"主要移动方向: {', '.join(set(analysis.movement_directions.values()))}",
        ]
        
        return "\n".join(summary_lines)
    
    def _save_player_trajectories(
        self, 
        task_id: int, 
        player_trajectories: List[PlayerTrajectory]
    ):
        """保存球员轨迹数据到数据库（扩展tracking_results表）"""
        # 这里我们假设tracking_results表已经包含了轨迹数据
        # 实际实现中可能需要创建专门的轨迹点表
        logger.info(f"保存 {len(player_trajectories)} 个球员的轨迹数据")
        
        # 在实际项目中，这里可以创建专门的轨迹点表
        # 当前实现中，轨迹点已经存在于tracking_results表中
        
        # 记录轨迹统计信息
        for trajectory in player_trajectories:
            logger.debug(f"球员 {trajectory.player_id}: {len(trajectory.trajectory_points)} 个轨迹点")
    
    def _update_track_summary(self, task_id: int, analysis: TrajectoryAnalysis):
        """更新轨迹统计信息"""
        try:
            # 获取轨迹摘要记录
            track_summary = self.db.query(TrackSummary).filter(
                TrackSummary.video_task_id == task_id
            ).first()
            
            if track_summary:
                # 更新现有记录
                track_summary.avg_speed = sum(analysis.avg_speeds.values()) / len(analysis.avg_speeds) if analysis.avg_speeds else 0
                track_summary.max_speed = max(analysis.max_speeds.values()) if analysis.max_speeds else 0
                track_summary.total_distance = sum(analysis.total_distances.values()) if analysis.total_distances else 0
                track_summary.updated_at = datetime.now()
            else:
                # 创建新记录
                track_summary = TrackSummary(
                    video_task_id=task_id,
                    avg_speed=sum(analysis.avg_speeds.values()) / len(analysis.avg_speeds) if analysis.avg_speeds else 0,
                    max_speed=max(analysis.max_speeds.values()) if analysis.max_speeds else 0,
                    total_distance=sum(analysis.total_distances.values()) if analysis.total_distances else 0,
                    player_count=len(analysis.avg_speeds),
                    created_at=datetime.now(),
                    updated_at=datetime.now()
                )
                self.db.add(track_summary)
            
            self.db.flush()
            
        except Exception as e:
            logger.error(f"更新轨迹统计信息失败: {e}")
            # 不抛出异常，避免影响主流程
    
    def _infer_team_from_label(self, class_label: str) -> Optional[str]:
        """从类别标签推断球队"""
        if not class_label:
            return None
        
        # 简单逻辑：根据标签包含的文本判断
        label_lower = class_label.lower()
        
        if any(team_word in label_lower for team_word in ['home', '主场', '红']):
            return 'home'
        elif any(team_word in label_lower for team_word in ['away', '客场', '白', '蓝']):
            return 'away'
        
        return None
    
    def _extract_jersey_number(self, class_label: str) -> Optional[int]:
        """从类别标签提取球衣号码"""
        if not class_label:
            return None
        
        import re
        
        # 查找数字
        numbers = re.findall(r'\d+', class_label)
        if numbers:
            try:
                return int(numbers[0])
            except:
                return None
        
        return None