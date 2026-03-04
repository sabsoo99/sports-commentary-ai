"""
轨迹分析数据模型
定义轨迹分析相关的数据结构和数据库模型
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import numpy as np
from datetime import datetime


@dataclass
class TrajectoryPoint:
    """单个轨迹点数据"""
    frame_id: int
    player_id: int
    x: float  # 归一化x坐标 (0-1)
    y: float  # 归一化y坐标 (0-1)
    confidence: float  # 置信度
    timestamp: float  # 时间戳（秒）


@dataclass
class PlayerTrajectory:
    """单个球员的完整轨迹"""
    player_id: int
    team: Optional[str] = None  # 'home' 或 'away'
    jersey_number: Optional[int] = None
    trajectory_points: List[TrajectoryPoint] = None
    
    def __post_init__(self):
        if self.trajectory_points is None:
            self.trajectory_points = []
    
    def add_point(self, point: TrajectoryPoint):
        """添加轨迹点"""
        self.trajectory_points.append(point)
    
    def get_positions(self) -> np.ndarray:
        """获取所有位置点的numpy数组 (n_points, 2)"""
        points = np.array([[p.x, p.y] for p in self.trajectory_points])
        return points


@dataclass
class TrajectoryAnalysis:
    """轨迹分析结果"""
    # 速度分析
    avg_speeds: Dict[int, float]  # 球员ID -> 平均速度
    max_speeds: Dict[int, float]  # 球员ID -> 最大速度
    
    # 移动距离
    total_distances: Dict[int, float]  # 球员ID -> 总移动距离
    effective_distances: Dict[int, float]  # 球员ID -> 有效移动距离
    
    # 方向分析
    movement_directions: Dict[int, str]  # 球员ID -> 主要移动方向
    direction_changes: Dict[int, int]  # 球员ID -> 方向变化次数
    
    # 区域分析
    zone_occupancy: Dict[int, Dict[str, float]]  # 球员ID -> 区域 -> 停留时间
    hot_zones: Dict[int, List[Tuple[float, float]]]  # 球员ID -> 热点坐标列表
    
    # 交互分析
    player_distances: Dict[Tuple[int, int], List[float]]  # (球员A, 球员B) -> 距离序列
    closest_opponents: Dict[int, List[Tuple[int, float]]]  # 球员ID -> [(对手ID, 最小距离)]
    
    # 时间戳
    created_at: datetime = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()


@dataclass
class CourtZones:
    """篮球场区域定义"""
    # 标准篮球场尺寸 (28m x 15m)
    COURT_LENGTH = 28.0
    COURT_WIDTH = 15.0
    
    # 区域定义：进攻半场、防守半场、三分线内、油漆区等
    ZONES = {
        'backcourt_defense': (0, 0.5, 0, 1.0),  # 后场防守区
        'backcourt_offense': (0.5, 1.0, 0, 1.0),  # 后场进攻区
        'paint': (0.35, 0.65, 0.4, 0.6),  # 油漆区
        'three_point_area': (0.25, 0.75, 0.2, 0.8),  # 三分区域
        'corner_left': (0.7, 0.85, 0, 0.2),  # 左底角
        'corner_right': (0.7, 0.85, 0.8, 1.0),  # 右底角
        'top_key': (0.45, 0.55, 0.4, 0.6),  # 顶部关键区
    }
    
    @classmethod
    def get_zone_for_position(cls, x: float, y: float) -> str:
        """根据位置返回所在区域"""
        for zone_name, (x1, x2, y1, y2) in cls.ZONES.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return zone_name
        return 'other'