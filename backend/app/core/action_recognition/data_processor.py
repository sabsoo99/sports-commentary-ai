import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Generator
from dataclasses import dataclass
from datetime import datetime
import logging

from .action_models import FrameData, ActionSequence, LabeledActionSequence, BasketballAction

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BasketballDataProcessor:
    """篮球数据处理和序列生成器"""
    
    def __init__(self, sequence_length: int = 32, stride: int = 8):
        """
        初始化数据处理器
        
        Args:
            sequence_length: 序列长度（帧数）
            stride: 滑动窗口步长（帧数）
        """
        self.sequence_length = sequence_length
        self.stride = stride
        
        # 默认球场尺寸（用于归一化）
        self.court_width = 28.0  # 米
        self.court_length = 15.0  # 米
    
    def create_frame_data_from_tracking(
        self, 
        frame_id: int,
        timestamp: float,
        player_data: List[Dict[str, Any]],
        ball_data: Dict[str, Any],
        game_clock: Optional[float] = None,
        shot_clock: Optional[float] = None
    ) -> FrameData:
        """
        从跟踪数据创建FrameData对象
        
        Args:
            frame_id: 帧ID
            timestamp: 时间戳（秒）
            player_data: 球员数据列表，每个元素包含：
                - 'id': 球员跟踪ID
                - 'position': (x, y) 位置
                - 'velocity': (vx, vy) 速度（可选）
                - 'orientation': 方向（可选）
                - 'status': 状态字符串（可选）
            ball_data: 篮球数据，包含：
                - 'position': (x, y) 位置
                - 'velocity': (vx, vy) 速度（可选）
                - 'height': 高度（可选）
            game_clock: 比赛时钟（秒）
            shot_clock: 进攻时钟（秒）
            
        Returns:
            FrameData对象
        """
        # 提取球员数据
        player_positions = []
        player_velocities = []
        player_orientations = []
        player_ids = []
        player_status = []
        
        for player in player_data:
            # 位置
            if 'position' in player and player['position'] is not None:
                player_positions.append(player['position'])
                player_ids.append(player.get('id', len(player_ids)))
            else:
                continue
            
            # 速度
            if 'velocity' in player and player['velocity'] is not None:
                player_velocities.append(player['velocity'])
            else:
                player_velocities.append((0.0, 0.0))
            
            # 方向
            if 'orientation' in player and player['orientation'] is not None:
                player_orientations.append(player['orientation'])
            else:
                # 从速度计算方向
                if len(player_velocities[-1]) > 0 and np.linalg.norm(player_velocities[-1]) > 0.1:
                    vx, vy = player_velocities[-1]
                    orientation = np.arctan2(vy, vx)
                    player_orientations.append(orientation)
                else:
                    player_orientations.append(0.0)
            
            # 状态
            if 'status' in player and player['status'] is not None:
                player_status.append(player['status'])
            else:
                player_status.append('unknown')
        
        # 篮球数据
        ball_position = ball_data.get('position', (0.0, 0.0))
        ball_velocity = ball_data.get('velocity', (0.0, 0.0))
        ball_height = ball_data.get('height', 0.0)
        
        # 归一化坐标（如果需要）
        normalized_player_positions = self._normalize_positions(player_positions)
        normalized_ball_position = self._normalize_position(ball_position)
        
        return FrameData(
            frame_id=frame_id,
            timestamp=timestamp,
            player_positions=normalized_player_positions,
            player_velocities=player_velocities,
            player_orientations=player_orientations,
            player_ids=player_ids,
            ball_position=normalized_ball_position,
            ball_velocity=ball_velocity,
            ball_height=ball_height,
            game_clock=game_clock,
            shot_clock=shot_clock,
            player_status=player_status
        )
    
    def _normalize_positions(self, positions: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """归一化位置坐标到[0, 1]范围"""
        if not positions:
            return []
        
        positions_array = np.array(positions)
        
        # 简单归一化：除以球场尺寸
        normalized = positions_array / np.array([self.court_width, self.court_length])
        
        # 限制在[0, 1]范围内
        normalized = np.clip(normalized, 0.0, 1.0)
        
        return [tuple(pos) for pos in normalized]
    
    def _normalize_position(self, position: Tuple[float, float]) -> Tuple[float, float]:
        """归一化单个位置"""
        if not position:
            return (0.0, 0.0)
        
        normalized = (
            position[0] / self.court_width,
            position[1] / self.court_length
        )
        
        return (
            max(0.0, min(1.0, normalized[0])),
            max(0.0, min(1.0, normalized[1]))
        )
    
    def create_sequences_from_frames(
        self, 
        frames: List[FrameData],
        video_id: Optional[str] = None,
        focus_player_id: Optional[int] = None
    ) -> List[ActionSequence]:
        """
        从帧列表创建滑动窗口序列
        
        Args:
            frames: FrameData列表
            video_id: 视频ID
            focus_player_id: 焦点球员ID（如果只关心特定球员）
            
        Returns:
            动作序列列表
        """
        if len(frames) < self.sequence_length:
            logger.warning(f"帧数({len(frames)})少于序列长度({self.sequence_length})")
            return []
        
        sequences = []
        sequence_count = 0
        
        # 使用滑动窗口生成序列
        for start_idx in range(0, len(frames) - self.sequence_length + 1, self.stride):
            end_idx = start_idx + self.sequence_length
            
            # 提取帧子序列
            frame_subset = frames[start_idx:end_idx]
            
            # 检查数据质量（排除太多缺失帧的序列）
            if self._check_sequence_quality(frame_subset, focus_player_id):
                sequence = ActionSequence(
                    sequence_id=f"{video_id or 'seq'}_{sequence_count:04d}",
                    frames=frame_subset,
                    sequence_length=self.sequence_length,
                    video_id=video_id,
                    start_frame=frame_subset[0].frame_id,
                    end_frame=frame_subset[-1].frame_id,
                    player_focus=focus_player_id
                )
                sequences.append(sequence)
                sequence_count += 1
        
        logger.info(f"从{len(frames)}帧生成了{len(sequences)}个序列")
        return sequences
    
    def _check_sequence_quality(self, frames: List[FrameData], focus_player_id: Optional[int] = None) -> bool:
        """检查序列质量"""
        if len(frames) != self.sequence_length:
            return False
        
        # 检查焦点球员是否在大多数帧中出现（如果指定了焦点球员）
        if focus_player_id is not None:
            frames_with_player = sum(
                1 for frame in frames 
                if focus_player_id in frame.player_ids
            )
            
            # 要求焦点球员在至少70%的帧中出现
            if frames_with_player < 0.7 * self.sequence_length:
                return False
        
        # 检查篮球数据
        frames_with_ball = sum(
            1 for frame in frames 
            if frame.ball_position and frame.ball_position != (0.0, 0.0)
        )
        
        # 要求篮球在至少50%的帧中被检测到
        if frames_with_ball < 0.5 * self.sequence_length:
            return False
        
        # 检查球员数量（至少要有一些球员）
        avg_players = np.mean([len(frame.player_positions) for frame in frames])
        if avg_players < 2:  # 至少2个球员
            return False
        
        return True
    
    def create_labeled_sequences(
        self,
        frames: List[FrameData],
        annotations: List[Dict[str, Any]],
        video_id: Optional[str] = None
    ) -> List[LabeledActionSequence]:
        """
        从标注数据创建带标签的序列（用于训练）
        
        Args:
            frames: 帧数据列表
            annotations: 标注列表，每个标注包含：
                - 'action': 动作类型（BasketballAction或字符串）
                - 'start_frame': 开始帧
                - 'end_frame': 结束帧
                - 'player_id': 执行球员ID
                - 'confidence': 标注置信度（可选）
            video_id: 视频ID
            
        Returns:
            带标签的动作序列列表
        """
        labeled_sequences = []
        
        # 按动作标注切分帧
        for ann in annotations:
            action_type = ann['action']
            if isinstance(action_type, str):
                try:
                    action_type = BasketballAction(action_type)
                except ValueError:
                    logger.warning(f"未知动作类型: {action_type}")
                    continue
            
            start_frame = ann['start_frame']
            end_frame = ann['end_frame']
            player_id = ann.get('player_id')
            confidence = ann.get('confidence', 1.0)
            
            # 提取该动作对应的帧
            action_frames = [
                frame for frame in frames
                if start_frame <= frame.frame_id <= end_frame
            ]
            
            if len(action_frames) == 0:
                continue
            
            # 如果动作长度超过序列长度，进行切分
            if len(action_frames) > self.sequence_length:
                # 从中间取一个序列
                start_idx = len(action_frames) // 2 - self.sequence_length // 2
                start_idx = max(0, start_idx)
                end_idx = start_idx + self.sequence_length
                
                if end_idx > len(action_frames):
                    end_idx = len(action_frames)
                    start_idx = end_idx - self.sequence_length
                
                action_frames = action_frames[start_idx:end_idx]
            
            # 如果动作长度不足，可以填充或跳过
            if len(action_frames) < self.sequence_length:
                # 这里简单跳过，实际可以填充
                continue
            
            # 创建带标签的序列
            sequence = LabeledActionSequence(
                sequence_id=f"{video_id}_{action_type.value}_{player_id}_{start_frame}",
                frames=action_frames,
                sequence_length=len(action_frames),
                video_id=video_id,
                start_frame=action_frames[0].frame_id,
                end_frame=action_frames[-1].frame_id,
                player_focus=player_id,
                action_label=action_type,
                confidence=confidence,
                action_start_frame=start_frame,
                action_end_frame=end_frame,
                primary_player=player_id
            )
            
            labeled_sequences.append(sequence)
        
        logger.info(f"从{len(annotations)}个标注生成了{len(labeled_sequences)}个带标签序列")
        return labeled_sequences
    
    def load_frames_from_database(
        self,
        video_task_id: int,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        db_session = None
    ) -> List[FrameData]:
        """
        从数据库加载帧数据
        
        Args:
            video_task_id: 视频任务ID
            start_frame: 起始帧（可选）
            end_frame: 结束帧（可选）
            db_session: 数据库会话（可选）
            
        Returns:
            FrameData列表
        """
        # 这里需要导入数据库模型
        # 为了模块解耦，我们使用延迟导入
        try:
            from app.models.video_models import VideoFrame, TrackingResult
            from app.database import SessionLocal
            
            # 如果未提供session，创建新的
            if db_session is None:
                db_session = SessionLocal()
                close_session = True
            else:
                close_session = False
            
            try:
                # 查询视频帧
                query = db_session.query(VideoFrame).filter(
                    VideoFrame.video_task_id == video_task_id
                )
                
                if start_frame is not None:
                    query = query.filter(VideoFrame.frame_number >= start_frame)
                if end_frame is not None:
                    query = query.filter(VideoFrame.frame_number <= end_frame)
                
                video_frames = query.order_by(VideoFrame.frame_number).all()
                
                frames = []
                for vf in video_frames:
                    # 查询该帧的跟踪结果
                    tracking_results = db_session.query(TrackingResult).filter(
                        TrackingResult.frame_id == vf.id
                    ).all()
                    
                    # 提取球员数据
                    player_data = []
                    for tr in tracking_results:
                        # 假设对象0是篮球，其他是球员
                        if tr.object_class == 0:  # 篮球
                            ball_data = {
                                'position': (tr.position_x, tr.position_y),
                                'velocity': (tr.velocity_x, tr.velocity_y) if tr.velocity_x else (0.0, 0.0),
                                'height': getattr(tr, 'object_height', 0.0)
                            }
                        else:  # 球员
                            player_data.append({
                                'id': tr.track_id,
                                'position': (tr.position_x, tr.position_y),
                                'velocity': (tr.velocity_x, tr.velocity_y) if tr.velocity_x else (0.0, 0.0),
                                'orientation': tr.direction if hasattr(tr, 'direction') else 0.0,
                                'status': 'unknown'  # 可以从其他字段推导
                            })
                    
                    # 创建FrameData
                    frame_data = self.create_frame_data_from_tracking(
                        frame_id=vf.frame_number,
                        timestamp=vf.timestamp,
                        player_data=player_data,
                        ball_data=ball_data if 'ball_data' in locals() else {'position': (0.0, 0.0)},
                        game_clock=None,  # 可以从其他字段获取
                        shot_clock=None
                    )
                    
                    frames.append(frame_data)
                
                return frames
                
            finally:
                if close_session and db_session:
                    db_session.close()
                    
        except ImportError as e:
            logger.error(f"无法导入数据库模块: {e}")
            logger.info("返回空列表，请确保数据库模型可用")
            return []
        except Exception as e:
            logger.error(f"从数据库加载数据时出错: {e}")
            return []
    
    def save_sequences_to_file(
        self,
        sequences: List[ActionSequence],
        file_path: str,
        format: str = 'numpy'
    ) -> bool:
        """
        将序列保存到文件
        
        Args:
            sequences: 动作序列列表
            file_path: 文件路径
            format: 保存格式 ('numpy', 'pickle', 'json')
            
        Returns:
            是否保存成功
        """
        try:
            if format == 'numpy':
                # 提取所有序列的特征并保存为numpy数组
                import numpy as np
                from .feature_extractor import BasketballFeatureExtractor
                
                extractor = BasketballFeatureExtractor()
                all_features = []
                
                for seq in sequences:
                    features = extractor.extract_sequence_features(seq)
                    all_features.append(features)
                
                # 保存为.npz文件
                np.savez_compressed(
                    file_path,
                    sequences=np.array(all_features, dtype=object),
                    sequence_ids=[seq.sequence_id for seq in sequences],
                    video_ids=[seq.video_id for seq in sequences]
                )
                
            elif format == 'pickle':
                import pickle
                with open(file_path, 'wb') as f:
                    pickle.dump(sequences, f)
            
            elif format == 'json':
                import json
                # 需要将对象转换为可序列化的字典
                sequences_dict = []
                for seq in sequences:
                    seq_dict = {
                        'sequence_id': seq.sequence_id,
                        'video_id': seq.video_id,
                        'start_frame': seq.start_frame,
                        'end_frame': seq.end_frame,
                        'player_focus': seq.player_focus,
                        'sequence_length': seq.sequence_length,
                        # 注意：frames数据较大，可能需要特殊处理
                    }
                    sequences_dict.append(seq_dict)
                
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(sequences_dict, f, ensure_ascii=False, indent=2)
            
            logger.info(f"成功保存{len(sequences)}个序列到{file_path}")
            return True
            
        except Exception as e:
            logger.error(f"保存序列到文件时出错: {e}")
            return False