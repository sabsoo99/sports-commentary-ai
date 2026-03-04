import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from .action_models import FrameData, ActionSequence


class BasketballFeatureExtractor:
    """篮球动作特征提取器"""
    
    def __init__(self, court_width: float = 28.0, court_length: float = 15.0):
        """
        初始化特征提取器
        
        Args:
            court_width: 球场宽度（米）
            court_length: 球场长度（米）
        """
        self.court_width = court_width
        self.court_length = court_length
        
        # 特征名称（用于调试和解释）
        self.feature_names = []
        
    def extract_frame_features(self, frame: FrameData) -> Dict[str, float]:
        """
        提取单帧特征
        
        Args:
            frame: 单帧数据
            
        Returns:
            特征字典
        """
        features = {}
        
        # 1. 球员基础特征
        player_features = self._extract_player_features(frame)
        features.update(player_features)
        
        # 2. 篮球特征
        ball_features = self._extract_ball_features(frame)
        features.update(ball_features)
        
        # 3. 交互特征
        interaction_features = self._extract_interaction_features(frame)
        features.update(interaction_features)
        
        # 4. 比赛状态特征
        game_features = self._extract_game_features(frame)
        features.update(game_features)
        
        return features
    
    def _extract_player_features(self, frame: FrameData) -> Dict[str, float]:
        """提取球员相关特征"""
        features = {}
        
        if not frame.player_positions:
            return features
            
        # 球员数量
        features['num_players'] = len(frame.player_positions)
        
        # 球员位置统计（归一化到球场坐标）
        positions = np.array(frame.player_positions)
        
        # 球员分布特征
        if len(positions) > 0:
            # 球员位置的中心点
            center_x = np.mean(positions[:, 0])
            center_y = np.mean(positions[:, 1])
            features['player_center_x'] = center_x
            features['player_center_y'] = center_y
            
            # 球员分布范围
            features['player_spread_x'] = np.std(positions[:, 0]) if len(positions) > 1 else 0.0
            features['player_spread_y'] = np.std(positions[:, 1]) if len(positions) > 1 else 0.0
        
        # 球员速度统计
        if frame.player_velocities:
            velocities = np.array(frame.player_velocities)
            speed = np.linalg.norm(velocities, axis=1)
            
            features['avg_player_speed'] = np.mean(speed) if len(speed) > 0 else 0.0
            features['max_player_speed'] = np.max(speed) if len(speed) > 0 else 0.0
            features['min_player_speed'] = np.min(speed) if len(speed) > 0 else 0.0
        
        return features
    
    def _extract_ball_features(self, frame: FrameData) -> Dict[str, float]:
        """提取篮球相关特征"""
        features = {}
        
        # 篮球位置（归一化）
        features['ball_x'] = frame.ball_position[0] if frame.ball_position else 0.0
        features['ball_y'] = frame.ball_position[1] if frame.ball_position else 0.0
        
        # 篮球速度
        if frame.ball_velocity:
            ball_speed = np.linalg.norm(frame.ball_velocity)
            features['ball_speed'] = ball_speed
            features['ball_vx'] = frame.ball_velocity[0]
            features['ball_vy'] = frame.ball_velocity[1]
        
        # 篮球高度（如果可用）
        if hasattr(frame, 'ball_height') and frame.ball_height:
            features['ball_height'] = frame.ball_height
        
        return features
    
    def _extract_interaction_features(self, frame: FrameData) -> Dict[str, float]:
        """提取球员与篮球的交互特征"""
        features = {}
        
        if not frame.player_positions or not frame.ball_position:
            return features
        
        ball_pos = np.array(frame.ball_position)
        player_positions = np.array(frame.player_positions)
        
        # 1. 最近球员到篮球的距离
        if len(player_positions) > 0:
            distances = np.linalg.norm(player_positions - ball_pos, axis=1)
            features['min_ball_distance'] = np.min(distances) if len(distances) > 0 else 100.0
            features['avg_ball_distance'] = np.mean(distances) if len(distances) > 0 else 100.0
            
            # 最近球员的ID
            if frame.player_ids and len(distances) > 0:
                closest_idx = np.argmin(distances)
                features['closest_player_id'] = float(frame.player_ids[closest_idx])
                features['closest_player_distance'] = distances[closest_idx]
        
        # 2. 球员间距离特征
        if len(player_positions) > 1:
            # 计算所有球员对之间的距离
            player_distances = []
            for i in range(len(player_positions)):
                for j in range(i + 1, len(player_positions)):
                    dist = np.linalg.norm(player_positions[i] - player_positions[j])
                    player_distances.append(dist)
            
            if player_distances:
                features['min_player_distance'] = np.min(player_distances)
                features['avg_player_distance'] = np.mean(player_distances)
                features['max_player_distance'] = np.max(player_distances)
        
        # 3. 篮球到篮筐的距离（假设篮筐在(14, 0)和(14, 15) - 半场）
        basket_positions = [(14.0, 0.0), (14.0, 15.0)]  # 两个篮筐位置
        basket_distances = [np.linalg.norm(ball_pos - np.array(basket)) for basket in basket_positions]
        features['ball_to_basket1'] = basket_distances[0]
        features['ball_to_basket2'] = basket_distances[1]
        features['ball_to_nearest_basket'] = min(basket_distances)
        
        return features
    
    def _extract_game_features(self, frame: FrameData) -> Dict[str, float]:
        """提取比赛状态特征"""
        features = {}
        
        # 比赛时钟
        if frame.game_clock is not None:
            features['game_clock'] = frame.game_clock
        
        # 进攻时钟
        if frame.shot_clock is not None:
            features['shot_clock'] = frame.shot_clock
        
        # 球员状态统计
        if hasattr(frame, 'player_status') and frame.player_status:
            status_counts = {}
            for status in frame.player_status:
                status_counts[status] = status_counts.get(status, 0) + 1
            
            # 将状态转换为特征
            for status, count in status_counts.items():
                features[f'status_{status}_count'] = float(count)
        
        return features
    
    def extract_sequence_features(self, sequence: ActionSequence) -> np.ndarray:
        """
        提取序列特征（用于动作识别模型输入）
        
        Args:
            sequence: 动作序列
            
        Returns:
            特征矩阵 [sequence_length, num_features]
        """
        frame_features = []
        
        for frame in sequence.frames:
            features = self.extract_frame_features(frame)
            
            # 转换为有序列表（确保每次顺序一致）
            feature_list = []
            
            # 定义特征顺序（需要根据实际特征调整）
            base_feature_names = [
                'num_players', 'player_center_x', 'player_center_y',
                'player_spread_x', 'player_spread_y', 'avg_player_speed',
                'max_player_speed', 'ball_x', 'ball_y', 'ball_speed',
                'min_ball_distance', 'avg_ball_distance', 'min_player_distance',
                'avg_player_distance', 'ball_to_nearest_basket'
            ]
            
            for name in base_feature_names:
                feature_list.append(features.get(name, 0.0))
            
            frame_features.append(feature_list)
        
        return np.array(frame_features)
    
class BasketballActionFeatureExtractor(BasketballFeatureExtractor):
    """篮球动作专用的特征提取器（添加动作相关特征）"""
    
    def __init__(self, court_width: float = 28.0, court_length: float = 15.0):
        super().__init__(court_width, court_length)
        
        # 添加动作特定的特征名称
        self.action_feature_names = [
            'shooting_likelihood',
            'passing_likelihood', 
            'dribbling_likelihood',
            'is_near_basket',
            'ball_height_velocity',
            'player_jump_detected'
        ]
        self.feature_names.extend(self.action_feature_names)
    
    def extract_action_features(self, frame: FrameData) -> Dict[str, float]:
        """
        提取动作特定的高级特征
        
        Args:
            frame: 单帧数据
            
        Returns:
            动作特征字典
        """
        features = {}
        
        # 基础特征
        base_features = super().extract_frame_features(frame)
        features.update(base_features)
        
        # 1. 投篮可能性特征
        features['shooting_likelihood'] = self._calculate_shooting_likelihood(frame)
        
        # 2. 传球可能性特征
        features['passing_likelihood'] = self._calculate_passing_likelihood(frame)
        
        # 3. 运球可能性特征
        features['dribbling_likelihood'] = self._calculate_dribbling_likelihood(frame)
        
        # 4. 是否在篮筐附近
        features['is_near_basket'] = self._check_near_basket(frame)
        
        # 5. 篮球高度变化（如果可用）
        if hasattr(frame, 'ball_height'):
            features['ball_height'] = frame.ball_height
        
        return features
    
    def _calculate_shooting_likelihood(self, frame: FrameData) -> float:
        """计算投篮可能性"""
        if not frame.ball_position:
            return 0.0
        
        likelihood = 0.0
        
        # 特征1：篮球在篮筐附近
        ball_pos = np.array(frame.ball_position)
        basket_pos = np.array([14.0, 7.5])  # 半场中心篮筐
        distance_to_basket = np.linalg.norm(ball_pos - basket_pos)
        
        if distance_to_basket < 3.0:  # 3米内
            likelihood += 0.3
        elif distance_to_basket < 6.0:  # 6米内
            likelihood += 0.2
        
        # 特征2：篮球有向上的速度（如果是投篮）
        if frame.ball_velocity:
            ball_vy = frame.ball_velocity[1]
            if ball_vy > 2.0:  # 向上速度较大
                likelihood += 0.3
        
        # 特征3：有球员在跳跃
        if hasattr(frame, 'player_status') and frame.player_status:
            jumping_players = sum(1 for status in frame.player_status if status == 'jumping')
            if jumping_players > 0:
                likelihood += 0.2
        
        return min(likelihood, 1.0)  # 限制在0-1之间
    
    def _calculate_passing_likelihood(self, frame: FrameData) -> float:
        """计算传球可能性"""
        likelihood = 0.0
        
        # 特征1：篮球快速移动
        if frame.ball_velocity:
            ball_speed = np.linalg.norm(frame.ball_velocity)
            if ball_speed > 5.0:  # 篮球快速移动
                likelihood += 0.4
        
        # 特征2：两名球员距离较近且有篮球经过
        if len(frame.player_positions) >= 2 and frame.player_velocities:
            # 检查球员间的相对运动
            pass
        
        # 特征3：篮球高度适中（不是运球高度，也不是投篮高度）
        if hasattr(frame, 'ball_height') and frame.ball_height:
            if 1.5 < frame.ball_height < 2.5:  # 传球典型高度
                likelihood += 0.3
        
        return min(likelihood, 1.0)
    
    def _calculate_dribbling_likelihood(self, frame: FrameData) -> float:
        """计算运球可能性"""
        likelihood = 0.0
        
        # 特征1：篮球高度较低且上下运动
        if hasattr(frame, 'ball_height') and frame.ball_height:
            if frame.ball_height < 1.2:  # 运球高度
                likelihood += 0.4
        
        # 特征2：篮球与最近球员距离很近
        if 'min_ball_distance' in frame.__dict__ or hasattr(frame, 'min_ball_distance'):
            min_dist = frame.min_ball_distance if hasattr(frame, 'min_ball_distance') else 1.0
            if min_dist < 0.5:  # 篮球非常接近球员
                likelihood += 0.3
        
        # 特征3：球员在移动但速度不快
        if frame.player_velocities:
            speeds = [np.linalg.norm(v) for v in frame.player_velocities]
            avg_speed = np.mean(speeds) if speeds else 0.0
            if 1.0 < avg_speed < 3.0:  # 运球典型速度
                likelihood += 0.3
        
        return min(likelihood, 1.0)
    
    def _check_near_basket(self, frame: FrameData) -> float:
        """检查是否在篮筐附近（用于篮板、上篮等动作）"""
        if not frame.ball_position:
            return 0.0
        
        ball_pos = np.array(frame.ball_position)
        basket_positions = [(14.0, 0.0), (14.0, 15.0)]
        
        for basket in basket_positions:
            distance = np.linalg.norm(ball_pos - np.array(basket))
            if distance < 2.0:  # 2米内
                return 1.0
            elif distance < 4.0:  # 4米内
                return 0.5
        
        return 0.0