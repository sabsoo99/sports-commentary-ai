"""
轨迹分析器
分析球员轨迹数据，计算速度、方向、热点区域等
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import logging

try:
    from backend.app.core.trajectory.trajectory_models import (
        TrajectoryPoint, 
        PlayerTrajectory, 
        TrajectoryAnalysis,
        CourtZones
    )
except ImportError:
    # 如果绝对导入失败，使用相对导入（在作为模块运行时）
    from .trajectory_models import (
        TrajectoryPoint, 
        PlayerTrajectory, 
        TrajectoryAnalysis,
        CourtZones
    )

logger = logging.getLogger(__name__)


class TrajectoryAnalyzer:
    """轨迹分析器类"""
    
    def __init__(self, court_length: float = 28.0, court_width: float = 15.0):
        """
        初始化轨迹分析器
        
        Args:
            court_length: 篮球场长度（米）
            court_width: 篮球场宽度（米）
        """
        self.court_length = court_length
        self.court_width = court_width
        self.fps = 30.0  # 默认帧率，可从视频信息获取
        
    def analyze_player_trajectories(
        self, 
        player_trajectories: List[PlayerTrajectory]
    ) -> TrajectoryAnalysis:
        """
        分析多个球员的轨迹数据
        
        Args:
            player_trajectories: 球员轨迹列表
            
        Returns:
            TrajectoryAnalysis: 轨迹分析结果
        """
        logger.info(f"开始分析 {len(player_trajectories)} 个球员的轨迹")
        
        # 初始化结果字典
        avg_speeds = {}
        max_speeds = {}
        total_distances = {}
        effective_distances = {}
        movement_directions = {}
        direction_changes = {}
        zone_occupancy = {}
        hot_zones = {}
        player_distances = {}
        closest_opponents = {}
        
        # 分析每个球员
        for player_traj in player_trajectories:
            player_id = player_traj.player_id
            logger.debug(f"分析球员 {player_id} 的轨迹")
            
            # 计算速度
            speeds = self._calculate_speeds(player_traj)
            avg_speeds[player_id] = np.mean(speeds) if len(speeds) > 0 else 0.0
            max_speeds[player_id] = np.max(speeds) if len(speeds) > 0 else 0.0
            
            # 计算移动距离
            distances = self._calculate_distances(player_traj)
            total_distances[player_id] = np.sum(distances)
            
            # 计算有效移动距离（去除微小抖动）
            effective_distances[player_id] = self._calculate_effective_distance(distances)
            
            # 分析移动方向
            movement_directions[player_id] = self._analyze_movement_direction(player_traj)
            direction_changes[player_id] = self._count_direction_changes(player_traj)
            
            # 分析区域占用
            zone_occupancy[player_id] = self._analyze_zone_occupancy(player_traj)
            
            # 识别热点区域
            hot_zones[player_id] = self._identify_hot_zones(player_traj)
        
        # 分析球员间交互（需要至少2个球员）
        if len(player_trajectories) >= 2:
            player_distances, closest_opponents = self._analyze_player_interactions(player_trajectories)
        
        # 创建分析结果
        analysis = TrajectoryAnalysis(
            avg_speeds=avg_speeds,
            max_speeds=max_speeds,
            total_distances=total_distances,
            effective_distances=effective_distances,
            movement_directions=movement_directions,
            direction_changes=direction_changes,
            zone_occupancy=zone_occupancy,
            hot_zones=hot_zones,
            player_distances=player_distances,
            closest_opponents=closest_opponents
        )
        
        logger.info("轨迹分析完成")
        return analysis
    
    def _calculate_speeds(self, trajectory: PlayerTrajectory) -> List[float]:
        """计算球员速度序列"""
        speeds = []
        points = trajectory.trajectory_points
        
        if len(points) < 2:
            return speeds
        
        # 按时间排序
        sorted_points = sorted(points, key=lambda p: p.timestamp)
        
        for i in range(1, len(sorted_points)):
            p1 = sorted_points[i-1]
            p2 = sorted_points[i]
            
            # 计算时间差
            dt = p2.timestamp - p1.timestamp
            if dt <= 0:
                continue
            
            # 计算距离（归一化坐标转为实际距离）
            dx = (p2.x - p1.x) * self.court_length
            dy = (p2.y - p1.y) * self.court_width
            distance = np.sqrt(dx**2 + dy**2)
            
            # 计算速度（米/秒）
            speed = distance / dt
            speeds.append(speed)
        
        return speeds
    
    def _calculate_distances(self, trajectory: PlayerTrajectory) -> List[float]:
        """计算相邻帧间的移动距离"""
        distances = []
        points = trajectory.trajectory_points
        
        if len(points) < 2:
            return distances
        
        sorted_points = sorted(points, key=lambda p: p.timestamp)
        
        for i in range(1, len(sorted_points)):
            p1 = sorted_points[i-1]
            p2 = sorted_points[i]
            
            dx = (p2.x - p1.x) * self.court_length
            dy = (p2.y - p1.y) * self.court_width
            distance = np.sqrt(dx**2 + dy**2)
            distances.append(distance)
        
        return distances
    
    def _calculate_effective_distance(self, distances: List[float], threshold: float = 0.1) -> float:
        """
        计算有效移动距离，过滤掉微小抖动
        
        Args:
            distances: 距离序列
            threshold: 距离阈值（米），小于此值的移动视为抖动
            
        Returns:
            有效移动距离
        """
        effective_dist = sum([d for d in distances if d >= threshold])
        return effective_dist
    
    def _analyze_movement_direction(self, trajectory: PlayerTrajectory) -> str:
        """分析主要移动方向"""
        points = trajectory.trajectory_points
        
        if len(points) < 2:
            return "stationary"
        
        # 获取起始点和结束点
        start_point = min(points, key=lambda p: p.timestamp)
        end_point = max(points, key=lambda p: p.timestamp)
        
        # 计算总体移动方向
        dx = end_point.x - start_point.x
        dy = end_point.y - start_point.y
        
        # 判断方向
        if abs(dx) < 0.01 and abs(dy) < 0.01:
            return "stationary"
        elif abs(dx) > abs(dy):
            if dx > 0:
                return "right"  # 向右（进攻方向）
            else:
                return "left"   # 向左（防守方向）
        else:
            if dy > 0:
                return "down"   # 向下
            else:
                return "up"     # 向上
    
    def _count_direction_changes(self, trajectory: PlayerTrajectory) -> int:
        """计算方向变化次数"""
        points = trajectory.trajectory_points
        
        if len(points) < 3:
            return 0
        
        sorted_points = sorted(points, key=lambda p: p.timestamp)
        direction_changes = 0
        prev_dx, prev_dy = 0, 0
        
        for i in range(1, len(sorted_points)):
            p1 = sorted_points[i-1]
            p2 = sorted_points[i]
            
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            
            # 判断方向是否变化
            if i > 1:
                # 检查方向是否反转
                if prev_dx * dx < 0 or prev_dy * dy < 0:
                    direction_changes += 1
            
            prev_dx, prev_dy = dx, dy
        
        return direction_changes
    
    def _analyze_zone_occupancy(self, trajectory: PlayerTrajectory) -> Dict[str, float]:
        """分析球员在不同区域的停留时间"""
        zone_times = {zone: 0.0 for zone in CourtZones.ZONES.keys()}
        zone_times['other'] = 0.0
        
        points = trajectory.trajectory_points
        if len(points) < 2:
            return zone_times
        
        sorted_points = sorted(points, key=lambda p: p.timestamp)
        
        for i in range(len(sorted_points) - 1):
            p1 = sorted_points[i]
            p2 = sorted_points[i+1]
            
            # 计算时间差
            dt = p2.timestamp - p1.timestamp
            
            # 确定位置所在的区域（取两点中点）
            avg_x = (p1.x + p2.x) / 2
            avg_y = (p1.y + p2.y) / 2
            zone = CourtZones.get_zone_for_position(avg_x, avg_y)
            
            # 累加时间
            zone_times[zone] += dt
        
        return zone_times
    
    def _identify_hot_zones(self, trajectory: PlayerTrajectory, 
                           grid_size: int = 10, 
                           threshold: float = 0.7) -> List[Tuple[float, float]]:
        """识别热点区域（球员停留时间长的区域）"""
        points = trajectory.trajectory_points
        if len(points) == 0:
            return []
        
        # 创建网格统计
        grid = np.zeros((grid_size, grid_size))
        
        for point in points:
            # 将归一化坐标映射到网格
            grid_x = int(point.x * grid_size)
            grid_y = int(point.y * grid_size)
            
            # 确保在网格范围内
            grid_x = max(0, min(grid_x, grid_size-1))
            grid_y = max(0, min(grid_y, grid_size-1))
            
            grid[grid_y, grid_x] += 1
        
        # 归一化
        if grid.max() > 0:
            grid = grid / grid.max()
        
        # 找出热点区域（超过阈值的网格）
        hot_spots = []
        for y in range(grid_size):
            for x in range(grid_size):
                if grid[y, x] >= threshold:
                    # 将网格坐标转回归一化坐标
                    center_x = (x + 0.5) / grid_size
                    center_y = (y + 0.5) / grid_size
                    hot_spots.append((center_x, center_y))
        
        return hot_spots
    
    def _analyze_player_interactions(
        self, 
        player_trajectories: List[PlayerTrajectory]
    ) -> Tuple[Dict[Tuple[int, int], List[float]], Dict[int, List[Tuple[int, float]]]]:
        """分析球员间交互（距离、防守紧密度等）"""
        player_distances = {}
        closest_opponents = {}
        
        # 为每个球员初始化最近对手列表
        for player in player_trajectories:
            closest_opponents[player.player_id] = []
        
        # 两两分析球员
        for i in range(len(player_trajectories)):
            for j in range(i + 1, len(player_trajectories)):
                player1 = player_trajectories[i]
                player2 = player_trajectories[j]
                
                # 计算两个球员的轨迹点距离序列
                distances = self._calculate_pairwise_distances(player1, player2)
                
                # 存储距离序列
                pair_key = (player1.player_id, player2.player_id)
                player_distances[pair_key] = distances
                
                # 计算最小距离
                if distances:
                    min_distance = min(distances)
                    
                    # 更新player1的最近对手
                    closest_opponents[player1.player_id].append((player2.player_id, min_distance))
                    # 更新player2的最近对手
                    closest_opponents[player2.player_id].append((player1.player_id, min_distance))
        
        # 为每个球员排序最近对手（按距离升序）
        for player_id in closest_opponents:
            closest_opponents[player_id].sort(key=lambda x: x[1])
        
        return player_distances, closest_opponents
    
    def _calculate_pairwise_distances(
        self, 
        player1: PlayerTrajectory, 
        player2: PlayerTrajectory
    ) -> List[float]:
        """计算两个球员间的距离序列"""
        distances = []
        
        # 创建时间对齐的轨迹点字典
        points1 = {p.timestamp: p for p in player1.trajectory_points}
        points2 = {p.timestamp: p for p in player2.trajectory_points}
        
        # 找出共同的时间点
        common_times = set(points1.keys()) & set(points2.keys())
        
        for timestamp in sorted(common_times):
            p1 = points1[timestamp]
            p2 = points2[timestamp]
            
            # 计算距离（实际距离，米）
            dx = (p1.x - p2.x) * self.court_length
            dy = (p1.y - p2.y) * self.court_width
            distance = np.sqrt(dx**2 + dy**2)
            distances.append(distance)
        
        return distances