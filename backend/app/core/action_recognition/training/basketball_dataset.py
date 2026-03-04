import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Tuple, Optional
import random

class BasketballDataset(Dataset):
    """BasketballDataset数据集加载器"""
    
    def __init__(self, 
                 root_dir: str,
                 classes_file: str,
                 clip_length: int = 16,
                 frame_size: Tuple[int, int] = (224, 224),
                 transform=None,
                 is_training: bool = True):
        """
        初始化UCF101数据集
        
        Args:
            root_dir: UCF101数据根目录
            annotation_file: 标注文件路径 (trainlist.txt/vallist.txt)
            classes_file: 类别文件路径 (classInd.txt)
            clip_length: 每个clip的视频帧数
            frame_size: 帧尺寸 (height, width)
            transform: 数据增强变换
            is_training: 是否为训练模式
        """
        self.root_dir = Path(root_dir)
        self.clip_length = clip_length
        self.frame_size = frame_size
        self.transform = transform
        self.is_training = is_training
        
        # 加载类别映射
        self.class_to_idx = {}
        self.idx_to_class = {}
        with open(classes_file, 'r') as f:
            for line in f:
                idx, class_name = line.strip().split()
                idx = int(idx)
                self.class_to_idx[class_name] = idx
                self.idx_to_class[idx] = class_name
        
        # 加载视频文件列表 - 篮球35片段专用
        self.video_files = []
        self.labels = []
        
        # 确定是训练集还是验证集
        split_dir = "train" if is_training else "val"
        data_path = self.root_dir / split_dir
        
        # 篮球动作类别 - 假设所有片段都是"Basketball"类别
        basketball_class = "Basketball"
        basketball_idx = self.class_to_idx.get(basketball_class, 1)  # 默认为1
        
        # 扫描所有mp4文件
        for video_file in data_path.glob("*.mp4"):
            self.video_files.append(str(video_file))
            self.labels.append(basketball_idx)  # 所有都是篮球类别
        
        print(f"📊 Basketball35数据集加载完成:")
        print(f"  数据集: {split_dir}")
        print(f"  视频数量: {len(self.video_files)}")
        print(f"  类别: {basketball_class} (idx={basketball_idx})")
        print(f"  Clip长度: {clip_length}帧")
        print(f"  帧尺寸: {frame_size}")
        
        # 篮球类别统计
        basketball_classes = ['Basketball', 'BasketballDunk']
        basketball_count = sum(1 for label in self.labels 
                              if self.idx_to_class[label] in basketball_classes)
        print(f"🏀 篮球相关视频: {basketball_count}个")
    
    def __len__(self) -> int:
        return len(self.video_files)
    
    def _load_video_frames(self, video_path: str) -> Optional[np.ndarray]:
        """加载视频并提取帧"""
        try:
            cap = cv2.VideoCapture(video_path)
            frames = []
            
            # 获取视频总帧数
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames < self.clip_length:
                print(f"⚠️  视频帧数不足: {video_path} ({total_frames}帧)")
                cap.release()
                return None
            
            # 随机选择起始帧（训练时）或从中间开始（测试时）
            if self.is_training:
                start_frame = random.randint(0, max(0, total_frames - self.clip_length))
            else:
                start_frame = max(0, (total_frames - self.clip_length) // 2)
            
            # 设置起始帧
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            # 读取指定数量的帧
            for _ in range(self.clip_length):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 转换颜色空间 BGR -> RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 调整尺寸
                frame_resized = cv2.resize(frame_rgb, (self.frame_size[1], self.frame_size[0]))
                
                # 归一化到 [0, 1]
                frame_normalized = frame_resized.astype(np.float32) / 255.0
                
                frames.append(frame_normalized)
            
            cap.release()
            
            if len(frames) < self.clip_length:
                print(f"⚠️  实际读取帧数不足: {video_path} ({len(frames)}/{self.clip_length}帧)")
                return None
            
            # 转换为 numpy array: [T, H, W, C]
            frames_array = np.stack(frames, axis=0)
            
            # 转换维度: [T, H, W, C] -> [C, T, H, W]
            frames_array = np.transpose(frames_array, (3, 0, 1, 2))
            
            return frames_array
            
        except Exception as e:
            print(f"❌ 加载视频失败: {video_path}, 错误: {e}")
            return None
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """获取一个样本"""
        video_path = self.video_files[idx]
        label = self.labels[idx]
        
        # 加载视频帧
        frames = self._load_video_frames(video_path)
        
        if frames is None:
            # 如果加载失败，返回一个随机的有效样本
            return self.__getitem__(random.randint(0, len(self) - 1))
        
        # 转换为torch tensor
        frames_tensor = torch.from_numpy(frames).float()
        
        # 应用数据增强
        if self.transform:
            frames_tensor = self.transform(frames_tensor)
        
        return frames_tensor, label
    
    def get_class_name(self, class_idx: int) -> str:
        """获取类别名称"""
        return self.idx_to_class.get(class_idx, f"未知类别_{class_idx}")


def test_basketball_loader():
    """测试UCF101数据加载器"""
    print("🧪 测试UCF101数据加载器...")
    
    # 项目根目录
    project_root = Path("/Users/sabrinasoo/sports-commentary-ai")
    
    # 数据路径
    data_root = project_root / "backend" / "data" / "basketball_finetune"
    classes_file = project_root / "backend" / "data" / "basketball_index" / "classInd_full.txt"

    
    # 创建训练集
    train_dataset = BasketballDataset(
        root_dir=str(data_root),
        classes_file=str(classes_file),
        clip_length=16,
        frame_size=(224, 224),
        is_training=True
    )
    
    # 测试加载一个样本
    if len(train_dataset) > 0:
        print(f"\n🎬 测试加载第一个样本...")
        frames, label = train_dataset[0]
        
        print(f"  视频路径: {train_dataset.video_files[0]}")
        print(f"  标签: {label} ({train_dataset.get_class_name(label)})")
        print(f"  帧数据shape: {frames.shape}")  # 应该是 [C, T, H, W]
        print(f"  帧数据范围: [{frames.min():.3f}, {frames.max():.3f}]")
        
        # 统计篮球样本
        basketball_count = 0
        basketball_samples = []
        for i in range(min(100, len(train_dataset))):
            if train_dataset.get_class_name(train_dataset.labels[i]) in ['Basketball', 'BasketballDunk']:
                basketball_count += 1
                basketball_samples.append(i)
        
        print(f"\n🏀 前100个样本中的篮球视频: {basketball_count}个")
        if basketball_samples:
            print(f"  篮球样本索引: {basketball_samples[:5]}{'...' if len(basketball_samples) > 5 else ''}")
    
    return train_dataset


if __name__ == "__main__":
    test_basketball_loader()
