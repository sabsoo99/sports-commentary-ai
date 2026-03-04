"""
轨迹可视化器
绘制球员轨迹、热力图、速度矢量等可视化效果
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
from matplotlib import cm
from dataclasses import dataclass
import logging

try:
    from backend.app.core.trajectory.trajectory_models import PlayerTrajectory, TrajectoryAnalysis
except ImportError:
    # 如果绝对导入失败，使用相对导入
    from ..trajectory_models import PlayerTrajectory, TrajectoryAnalysis
logger = logging.getLogger(__name__)


@dataclass
class VisualizationConfig:
    """可视化配置"""
    # 颜色配置
    player_colors = {
        0: (255, 0, 0),      # 红色 - 球员1
        1: (0, 255, 0),      # 绿色 - 球员2  
        2: (0, 0, 255),      # 蓝色 - 球员3
        3: (255, 255, 0),    # 青色 - 球员4
        4: (255, 0, 255),    # 品红 - 球员5
        5: (0, 255, 255),    # 黄色 - 球员6
        6: (128, 0, 0),      # 栗色 - 球员7
        7: (0, 128, 0),      # 深绿 - 球员8
        8: (0, 0, 128),      # 海军蓝 - 球员9
        9: (128, 128, 0),    # 橄榄绿 - 球员10
    }
    
    # 轨迹线配置
    trajectory_line_thickness = 2
    trajectory_line_alpha = 0.6
    max_trajectory_points = 50  # 最多显示最近50个轨迹点
    
    # 热力图配置
    heatmap_blur_radius = 15
    heatmap_alpha = 0.5
    heatmap_colormap = 'hot'
    
    # 速度矢量配置
    velocity_arrow_scale = 2.0
    velocity_arrow_thickness = 2
    
    # 篮球场配置
    court_line_color = (200, 200, 200)
    court_line_thickness = 1
    zone_alpha = 0.2


class TrajectoryVisualizer:
    """轨迹可视化器类"""
    
    def __init__(self, config: VisualizationConfig = None):
        """
        初始化可视化器
        
        Args:
            config: 可视化配置
        """
        self.config = config if config else VisualizationConfig()
        self.court_overlay = None
    
    def draw_trajectories_on_frame(
        self,
        frame: np.ndarray,
        player_trajectories: List[PlayerTrajectory],
        current_frame_id: int,
        frame_shape: Tuple[int, int] = (1280, 720)
    ) -> np.ndarray:
        """
        在视频帧上绘制球员轨迹
        
        Args:
            frame: 原始视频帧 (BGR格式)
            player_trajectories: 球员轨迹列表
            current_frame_id: 当前帧ID
            frame_shape: 帧尺寸 (宽度, 高度)
            
        Returns:
            绘制了轨迹的帧
        """
        if frame is None:
            logger.error("输入帧为空")
            return None
        
        # 创建副本以免修改原始帧
        result_frame = frame.copy()
        frame_width, frame_height = frame_shape
        
        for player_traj in player_trajectories:
            if not player_traj.trajectory_points:
                continue
            
            # 获取球员颜色
            player_color = self.config.player_colors.get(
                player_traj.player_id % len(self.config.player_colors),
                (255, 255, 255)  # 默认白色
            )
            
            # 获取最近的历史轨迹点
            recent_points = self._get_recent_trajectory_points(
                player_traj, current_frame_id, self.config.max_trajectory_points
            )
            
            if len(recent_points) < 2:
                continue
            
            # 绘制轨迹线
            for i in range(1, len(recent_points)):
                p1 = recent_points[i-1]
                p2 = recent_points[i]
                
                # 将归一化坐标转换为像素坐标
                x1 = int(p1.x * frame_width)
                y1 = int(p1.y * frame_height)
                x2 = int(p2.x * frame_width)
                y2 = int(p2.y * frame_height)
                
                # 绘制线段
                cv2.line(
                    result_frame,
                    (x1, y1), (x2, y2),
                    player_color,
                    self.config.trajectory_line_thickness,
                    cv2.LINE_AA
                )
            
            # 绘制当前点
            last_point = recent_points[-1]
            last_x = int(last_point.x * frame_width)
            last_y = int(last_point.y * frame_height)
            
            # 绘制球员当前位置（圆形）
            cv2.circle(
                result_frame,
                (last_x, last_y),
                radius=8,
                color=player_color,
                thickness=-1,  # 填充
                lineType=cv2.LINE_AA
            )
            
            # 绘制球员ID
            cv2.putText(
                result_frame,
                f"P{player_traj.player_id}",
                (last_x + 10, last_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                player_color,
                1,
                cv2.LINE_AA
            )
        
        return result_frame
    
    def draw_heatmap_on_frame(
        self,
        frame: np.ndarray,
        player_trajectories: List[PlayerTrajectory],
        frame_shape: Tuple[int, int] = (1280, 720)
    ) -> np.ndarray:
        """
        在视频帧上绘制热力图
        
        Args:
            frame: 原始视频帧
            player_trajectories: 球员轨迹列表
            frame_shape: 帧尺寸
            
        Returns:
            绘制了热力图的帧
        """
        if frame is None:
            logger.error("输入帧为空")
            return None
        
        frame_width, frame_height = frame_shape
        
        # 创建热力图蒙版
        heatmap = np.zeros((frame_height, frame_width), dtype=np.float32)
        
        for player_traj in player_trajectories:
            if not player_traj.trajectory_points:
                continue
            
            for point in player_traj.trajectory_points:
                # 将归一化坐标转换为像素坐标
                x = int(point.x * frame_width)
                y = int(point.y * frame_height)
                
                # 确保在图像范围内
                if 0 <= x < frame_width and 0 <= y < frame_height:
                    # 在热力图上添加高斯权重
                    cv2.circle(
                        heatmap,
                        (x, y),
                        radius=20,
                        color=point.confidence,  # 使用置信度作为权重
                        thickness=-1,
                        lineType=cv2.LINE_AA
                    )
        
        # 如果热力图全为零，返回原始帧
        if heatmap.max() <= 0:
            return frame.copy()
        
        # 归一化热力图
        heatmap = heatmap / heatmap.max()
        
        # 应用高斯模糊
        heatmap = cv2.GaussianBlur(
            heatmap,
            (self.config.heatmap_blur_radius, self.config.heatmap_blur_radius),
            0
        )
        
        # 将热力图转换为彩色
        heatmap_color = self._apply_colormap(heatmap, self.config.heatmap_colormap)
        
        # 将热力图与原始帧混合
        result_frame = cv2.addWeighted(
            frame, 1.0,
            heatmap_color, self.config.heatmap_alpha,
            0
        )
        
        return result_frame
    
    def draw_velocity_vectors(
        self,
        frame: np.ndarray,
        player_trajectories: List[PlayerTrajectory],
        current_frame_id: int,
        frame_shape: Tuple[int, int] = (1280, 720)
    ) -> np.ndarray:
        """
        在视频帧上绘制速度矢量
        
        Args:
            frame: 原始视频帧
            player_trajectories: 球员轨迹列表
            current_frame_id: 当前帧ID
            frame_shape: 帧尺寸
            
        Returns:
            绘制了速度矢量的帧
        """
        if frame is None:
            logger.error("输入帧为空")
            return None
        
        result_frame = frame.copy()
        frame_width, frame_height = frame_shape
        
        for player_traj in player_trajectories:
            if len(player_traj.trajectory_points) < 2:
                continue
            
            # 获取最近的轨迹点
            recent_points = self._get_recent_trajectory_points(player_traj, current_frame_id, 2)
            if len(recent_points) < 2:
                continue
            
            p1, p2 = recent_points[-2], recent_points[-1]
            
            # 计算速度向量
            start_x = int(p1.x * frame_width)
            start_y = int(p1.y * frame_height)
            end_x = int(p2.x * frame_width)
            end_y = int(p2.y * frame_height)
            
            # 计算速度大小
            dx = end_x - start_x
            dy = end_y - start_y
            speed = np.sqrt(dx**2 + dy**2)
            
            # 如果速度太小，不绘制
            if speed < 2:
                continue
            
            # 获取球员颜色
            player_color = self.config.player_colors.get(
                player_traj.player_id % len(self.config.player_colors),
                (255, 255, 255)
            )
            
            # 绘制速度箭头
            cv2.arrowedLine(
                result_frame,
                (start_x, start_y),
                (end_x, end_y),
                player_color,
                self.config.velocity_arrow_thickness,
                tipLength=0.3
            )
            
            # 在箭头旁显示速度值
            speed_text = f"{speed:.1f}px"
            cv2.putText(
                result_frame,
                speed_text,
                (end_x + 5, end_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                player_color,
                1,
                cv2.LINE_AA
            )
        
        return result_frame
    
    def draw_court_overlay(
        self,
        frame: np.ndarray,
        frame_shape: Tuple[int, int] = (1280, 720)
    ) -> np.ndarray:
        """
        绘制篮球场覆盖层
        
        Args:
            frame: 原始视频帧
            frame_shape: 帧尺寸
            
        Returns:
            绘制了篮球场的帧
        """
        if frame is None:
            logger.error("输入帧为空")
            return None
        
        result_frame = frame.copy()
        frame_width, frame_height = frame_shape
        
        # 绘制半场线
        mid_x = frame_width // 2
        cv2.line(
            result_frame,
            (mid_x, 0), (mid_x, frame_height),
            self.config.court_line_color,
            self.config.court_line_thickness,
            cv2.LINE_AA
        )
        
        # 绘制三分线（简化版 - 半圆）
        three_point_radius = int(frame_height * 0.3)
        three_point_center = (frame_width // 2, frame_height // 2)
        
        cv2.ellipse(
            result_frame,
            three_point_center,
            (three_point_radius, three_point_radius),
            0, 0, 360,
            self.config.court_line_color,
            self.config.court_line_thickness,
            cv2.LINE_AA
        )
        
        # 绘制油漆区（矩形）
        paint_width = int(frame_width * 0.2)
        paint_height = int(frame_height * 0.4)
        paint_x1 = (frame_width - paint_width) // 2
        paint_y1 = (frame_height - paint_height) // 2
        paint_x2 = paint_x1 + paint_width
        paint_y2 = paint_y1 + paint_height
        
        cv2.rectangle(
            result_frame,
            (paint_x1, paint_y1), (paint_x2, paint_y2),
            self.config.court_line_color,
            self.config.court_line_thickness,
            cv2.LINE_AA
        )
        
        # 绘制篮筐位置
        hoop_radius = 5
        hoop_left = (int(frame_width * 0.25), frame_height // 2)
        hoop_right = (int(frame_width * 0.75), frame_height // 2)
        
        cv2.circle(result_frame, hoop_left, hoop_radius, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(result_frame, hoop_right, hoop_radius, (0, 255, 0), -1, cv2.LINE_AA)
        
        return result_frame
    
    def create_analysis_summary_image(
        self,
        analysis: TrajectoryAnalysis,
        frame_shape: Tuple[int, int] = (800, 600)
    ) -> np.ndarray:
        """
        创建轨迹分析摘要图像
        
        Args:
            analysis: 轨迹分析结果
            frame_shape: 图像尺寸
            
        Returns:
            分析摘要图像 (BGR格式)
        """
        # 创建空白图像
        width, height = frame_shape
        image = np.ones((height, width, 3), dtype=np.uint8) * 240  # 浅灰色背景
        
        # 绘制标题
        cv2.putText(
            image,
            "轨迹分析摘要",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )
        
        y_offset = 100
        line_height = 30
        
        # 绘制每个球员的分析结果
        for player_id, avg_speed in analysis.avg_speeds.items():
            max_speed = analysis.max_speeds.get(player_id, 0)
            total_distance = analysis.total_distances.get(player_id, 0)
            direction = analysis.movement_directions.get(player_id, "未知")
            
            # 获取球员颜色
            player_color = self.config.player_colors.get(
                player_id % len(self.config.player_colors),
                (0, 0, 0)
            )
            
            # 绘制球员信息
            info_text = (
                f"球员 {player_id}: "
                f"均速={avg_speed:.1f}m/s, "
                f"最高速={max_speed:.1f}m/s, "
                f"移动={total_distance:.1f}m, "
                f"方向={direction}"
            )
            
            cv2.putText(
                image,
                info_text,
                (50, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                player_color,
                1,
                cv2.LINE_AA
            )
            
            y_offset += line_height
        
        return image
    
    def _get_recent_trajectory_points(
        self,
        trajectory: PlayerTrajectory,
        current_frame_id: int,
        max_points: int
    ) -> List:
        """获取最近的轨迹点"""
        if not trajectory.trajectory_points:
            return []
        
        # 过滤出当前帧及之前的点
        recent_points = [
            p for p in trajectory.trajectory_points 
            if hasattr(p, 'frame_id') and p.frame_id <= current_frame_id
        ]
        
        # 如果没有frame_id属性，使用所有点
        if not recent_points:
            recent_points = trajectory.trajectory_points
        
        # 按时间戳排序并取最近的点
        recent_points.sort(key=lambda p: p.timestamp)
        return recent_points[-max_points:]
    
    def _apply_colormap(self, heatmap: np.ndarray, colormap_name: str) -> np.ndarray:
        """应用颜色映射到热力图"""
        # 获取matplotlib颜色映射
        cmap = cm.get_cmap(colormap_name)
        
        # 应用颜色映射
        heatmap_color = cmap(heatmap)
        
        # 转换为BGR格式并缩放到0-255
        heatmap_color = (heatmap_color[:, :, :3] * 255).astype(np.uint8)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_RGB2BGR)
        
        return heatmap_color
    
    def save_visualization(
        self,
        frame: np.ndarray,
        output_path: str
    ):
        """保存可视化结果到文件"""
        if frame is None:
            logger.error("无法保存空帧")
            return
        
        try:
            cv2.imwrite(output_path, frame)
            logger.info(f"可视化结果已保存到: {output_path}")
        except Exception as e:
            logger.error(f"保存可视化结果失败: {e}")