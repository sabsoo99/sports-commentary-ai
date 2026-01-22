#!/usr/bin/env python3
"""
创建虚拟篮球测试视频
用于开发和测试视频处理器
"""
import cv2
import numpy as np
import os
from pathlib import Path

def draw_basketball_court(frame):
    """在帧上绘制简单的篮球场"""
    height, width = frame.shape[:2]
    
    # 场地颜色（木质地板）
    court_color = (200, 150, 100)  # BGR: 浅棕色
    frame[:] = court_color
    
    # 场地边界线（白色）
    boundary_margin = 20
    cv2.rectangle(frame, 
                  (boundary_margin, boundary_margin), 
                  (width - boundary_margin, height - boundary_margin), 
                  (255, 255, 255), 2)
    
    # 中线
    cv2.line(frame, 
             (width // 2, boundary_margin), 
             (width // 2, height - boundary_margin), 
             (255, 255, 255), 2)
    
    # 三分线（半圆）
    center_x = width // 2
    center_y = height // 2
    radius = min(width, height) // 4
    cv2.circle(frame, (center_x, center_y), radius, (255, 255, 255), 2)
    
    # 篮筐位置
    hoop_radius = 10
    left_hoop = (width // 4, height // 2)
    right_hoop = (3 * width // 4, height // 2)
    
    # 画篮筐（橙色）
    cv2.circle(frame, left_hoop, hoop_radius, (0, 165, 255), -1)  # 左篮筐
    cv2.circle(frame, right_hoop, hoop_radius, (0, 165, 255), -1)  # 右篮筐
    
    return left_hoop, right_hoop

def create_basketball_video(output_path="test_basketball.mp4"):
    """
    创建虚拟篮球视频
    包含一个移动的篮球和一些简单动作
    """
    # 视频参数
    width, height = 640, 480
    fps = 30
    duration = 8  # 8秒视频
    total_frames = fps * duration
    
    # 确保输出目录存在
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"🎬 开始创建测试视频...")
    print(f"   - 输出路径: {output_path}")
    print(f"   - 分辨率: {width}x{height}")
    print(f"   - 帧率: {fps} FPS")
    print(f"   - 时长: {duration}秒 ({total_frames}帧)")
    
    # 篮球参数
    ball_radius = 15
    ball_color = (255, 0, 0)  # 红色篮球（BGR格式）
    
    # 初始化篮球位置（从左侧开始）
    ball_x = ball_radius + 50
    ball_y = height // 2
    
    # 篮球运动轨迹参数
    trajectory = []
    frame_count = 0
    
    for frame_idx in range(total_frames):
        # 创建新帧
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 绘制篮球场
        left_hoop, right_hoop = draw_basketball_court(frame)
        
        # 篮球运动轨迹（模拟运球到投篮）
        time = frame_idx / fps
        
        if time < 3:  # 前3秒：运球移动
            ball_x = 100 + int(200 * time)  # 向右移动
            ball_y = height // 2 + int(50 * np.sin(time * 5))  # 上下跳动
            
        elif time < 5:  # 3-5秒：准备投篮
            # 篮球移动到投篮位置
            target_x = width // 4 + 50
            target_y = height // 2 - 50
            
            progress = (time - 3) / 2
            ball_x = 300 + int((target_x - 300) * progress)
            ball_y = height // 2 + int((target_y - height // 2) * progress)
            
        else:  # 5-8秒：投篮动作
            # 抛物线轨迹投篮
            shot_time = time - 5
            if shot_time < 2:
                # 抛物线方程
                t = shot_time / 2
                start_x = width // 4 + 50
                end_x = 3 * width // 4
                
                ball_x = int(start_x + (end_x - start_x) * t)
                ball_y = int((height // 2 - 50) - 100 * (4 * t * (1 - t)))
        
        # 限制篮球在边界内
        ball_x = max(ball_radius, min(width - ball_radius, ball_x))
        ball_y = max(ball_radius, min(height - ball_radius, ball_y))
        
        # 绘制篮球（带阴影效果）
        # 阴影
        cv2.circle(frame, (ball_x + 3, ball_y + 3), ball_radius, (50, 50, 50), -1)
        # 篮球主体
        cv2.circle(frame, (ball_x, ball_y), ball_radius, ball_color, -1)
        # 篮球线条
        cv2.circle(frame, (ball_x, ball_y), ball_radius, (0, 0, 0), 2)
        cv2.line(frame, 
                (ball_x - ball_radius//2, ball_y), 
                (ball_x + ball_radius//2, ball_y), 
                (0, 0, 0), 1)
        cv2.line(frame, 
                (ball_x, ball_y - ball_radius//2), 
                (ball_x, ball_y + ball_radius//2), 
                (0, 0, 0), 1)
        
        # 轨迹点（用于可视化）
        trajectory.append((ball_x, ball_y))
        if len(trajectory) > 20:  # 只保留最近20个点
            trajectory.pop(0)
        
        # 绘制轨迹
        for i in range(1, len(trajectory)):
            alpha = i / len(trajectory)
            color = (0, int(255 * alpha), 0)  # 绿色渐变
            cv2.line(frame, trajectory[i-1], trajectory[i], color, 2)
        
        # 添加帧编号和时间戳
        cv2.putText(frame, f"Frame: {frame_idx:04d}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Time: {time:.2f}s", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 添加动作标签
        if time < 3:
            action = "Dribbling"
        elif time < 5:
            action = "Preparing to shoot"
        else:
            action = "Shooting!"
        
        cv2.putText(frame, f"Action: {action}", (width - 250, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # 写入帧
        out.write(frame)
        
        # 显示进度
        frame_count += 1
        if frame_count % 30 == 0:  # 每秒钟显示一次
            progress = (frame_count / total_frames) * 100
            print(f"   - 进度: {progress:.1f}% ({frame_count}/{total_frames}帧)")
    
    # 释放视频写入器
    out.release()
    
    print(f"✅ 测试视频创建完成: {output_path}")
    print(f"📁 文件大小: {os.path.getsize(output_path) / 1024:.1f} KB")
    
    return output_path

def main():
    """主函数"""
    print("=" * 50)
    print("🏀 虚拟篮球测试视频生成器")
    print("=" * 50)
    
    # 设置输出路径
    project_root = Path(__file__).parent
    output_path = project_root / "data" / "videos" / "test_basketball.mp4"
    
    # 创建视频
    video_path = create_basketball_video(str(output_path))
    
    print("\n🎉 视频生成完成！")
    print(f"\n📋 接下来要做的事情:")
    print(f"1. 在终端运行: python3 test_video.py")
    print(f"2. 检查视频是否被正确加载")
    print(f"3. 继续完善VideoProcessor类")
    
    # 预览第一帧
    try:
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        if ret:
            # 显示预览
            cv2.imshow("第一帧预览 (按任意键关闭)", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        cap.release()
    except:
        print("⚠️  无法显示预览，但视频文件已创建")

if __name__ == "__main__":
    main()