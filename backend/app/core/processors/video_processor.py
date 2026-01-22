"""
视频处理器 - 负责视频文件的读取、帧提取和基础处理
"""

import cv2
import os
from pathlib import Path
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoProcessor:
    """视频处理核心类"""
    
    def __init__(self):
        """初始化视频处理器"""
        logger.info("视频处理器初始化完成")
    
    def get_video_info(self, video_path: str) -> Dict:
        """
        获取视频的基本信息
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            包含视频信息的字典
            
        Raises:
            FileNotFoundError: 如果视频文件不存在
            ValueError: 如果无法读取视频
        """
        # 检查文件是否存在
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        # 使用OpenCV打开视频
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        try:
            # 获取视频属性
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # 计算时长（秒）
            duration = total_frames / fps if fps > 0 else 0
            
            # 获取文件大小
            file_size = os.path.getsize(video_path)
            
            info = {
                "file_path": video_path,
                "file_size_mb": round(file_size / (1024 * 1024), 2),
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "total_frames": total_frames,
                "duration_seconds": round(duration, 2),
                "duration_formatted": f"{int(duration // 60)}分{int(duration % 60)}秒",
                "resolution": f"{width}x{height}",
                "codec": "待检测"
            }
            
            logger.info(f"视频信息获取成功: {os.path.basename(video_path)}")
            logger.info(f"  分辨率: {info['resolution']}, 时长: {info['duration_formatted']}")
            logger.info(f"  帧率: {info['fps']} fps, 总帧数: {info['total_frames']}")
            
            return info
            
        except Exception as e:
            logger.error(f"获取视频信息时出错: {e}")
            raise
        finally:
            # 释放视频捕获对象
            cap.release()
    
    def load_video(self, video_path: str) -> cv2.VideoCapture:
        """
        加载视频文件并返回VideoCapture对象
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            OpenCV VideoCapture对象
            
        Raises:
            FileNotFoundError: 如果视频文件不存在
            ValueError: 如果无法打开视频
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        logger.info(f"视频加载成功: {os.path.basename(video_path)}")
        return cap
    def extract_frames(
        self, 
        video_path: str, 
        output_dir: str = None,
        interval: int = 30,
        max_frames: int = 100
    ) -> List[Dict[str, any]]:
        """
        从视频中提取关键帧
        
        Args:
            video_path: 视频文件路径
            output_dir: 输出目录（如果为None，则自动创建）
            interval: 帧间隔（每多少帧提取一帧）
            max_frames: 最大提取帧数
            
        Returns:
            包含帧信息的字典列表
            
        Raises:
            FileNotFoundError: 如果视频文件不存在
            ValueError: 如果无法处理视频
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        # 设置输出目录
        if output_dir is None:
            video_name = Path(video_path).stem
            output_dir = os.path.join("data", "processed", f"frames_{video_name}")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"开始提取帧: {os.path.basename(video_path)}")
        logger.info(f"  输出目录: {output_dir}")
        logger.info(f"  帧间隔: {interval}, 最大帧数: {max_frames}")
        
        cap = None
        try:
            # 加载视频
            cap = self.load_video(video_path)
            
            # 获取视频信息
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                raise ValueError("视频没有帧数据")
            
            logger.info(f"  视频总帧数: {total_frames}, 帧率: {fps:.2f}")
            
            extracted_frames = []
            frame_count = 0
            saved_count = 0
            
            for frame_idx in range(0, total_frames, interval):
                if saved_count >= max_frames:
                    logger.info(f"  已达到最大帧数限制: {max_frames}")
                    break
                
                # 设置到指定帧
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                
                # 读取帧
                ret, frame = cap.read()
                if not ret:
                    logger.warning(f"  无法读取帧 {frame_idx}")
                    continue
                
                # 调整帧大小（优化处理速度）
                height, width = frame.shape[:2]
                if width > 1280:  # 如果宽度超过1280，等比例缩小
                    scale = 1280 / width
                    new_width = 1280
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                # 生成文件名
                timestamp = frame_idx / fps if fps > 0 else 0
                filename = f"frame_{frame_idx:06d}_{timestamp:.2f}s.jpg"
                filepath = os.path.join(output_dir, filename)
                
                # 保存帧
                save_success = cv2.imwrite(filepath, frame)
                
                if save_success:
                    frame_info = {
                        "frame_index": frame_idx,
                        "timestamp": round(timestamp, 2),
                        "filepath": filepath,
                        "filename": filename,
                        "width": frame.shape[1],
                        "height": frame.shape[0],
                        "channels": frame.shape[2] if len(frame.shape) > 2 else 1
                    }
                    extracted_frames.append(frame_info)
                    saved_count += 1
                    
                    # 每10帧显示一次进度
                    if saved_count % 10 == 0:
                        progress = (frame_idx / total_frames) * 100
                        logger.info(f"  进度: {progress:.1f}%, 已保存: {saved_count}帧")
                
                frame_count += 1
            
            logger.info(f"✅ 帧提取完成: 共提取 {saved_count} 帧")
            logger.info(f"  保存到: {output_dir}")
            
            return extracted_frames
            
        except Exception as e:
            logger.error(f"❌ 提取帧失败: {e}")
            raise
        finally:
            if cap is not None:
                cap.release()
    
    def save_frame(self, frame: np.ndarray, output_path: str) -> bool:
        """
        保存帧为图片
        
        Args:
            frame: 图像帧（numpy数组）
            output_path: 输出文件路径
            
        Returns:
            保存是否成功
        """
        try:
            # 确保输出目录存在
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            # 保存图像
            success = cv2.imwrite(output_path, frame)
            
            if success:
                logger.info(f"✅ 帧保存成功: {output_path}")
            else:
                logger.error(f"❌ 帧保存失败: {output_path}")
            
            return success
            
        except Exception as e:
            logger.error(f"❌ 保存帧时出错: {e}")
            return False


def test_basic_functionality():
    """测试基本功能"""
    print("✅ 视频处理器模块导入成功！")
    processor = VideoProcessor()
    print("✅ VideoProcessor类实例化成功！")
    
    # 测试OpenCV
    print("🧪 测试OpenCV功能...")
    try:
        # 创建一个简单的测试图像
        test_image = cv2.imread("non_existent.jpg")  # 应该返回None
        print("✅ OpenCV导入正常")
        
        # 检查OpenCV版本
        print(f"📦 OpenCV版本: {cv2.__version__}")
        
    except Exception as e:
        print(f"❌ OpenCV测试失败: {e}")
    
    return processor


if __name__ == "__main__":
    # 当直接运行这个文件时进行测试
    processor = test_basic_functionality()
    print("\n🎉 视频处理器基础测试完成！")
    print("下一步：找一个测试视频放到 data/test_videos/ 目录")
