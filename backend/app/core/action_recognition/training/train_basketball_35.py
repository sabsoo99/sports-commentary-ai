#!/usr/bin/env python3
"""
UCF101动作识别训练脚本（CPU优化版）
使用EnhancedBasketballLSTM模型
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import argparse
import time
from tqdm import tqdm

# 添加父目录到路径
sys.path.append(str(Path(__file__).parent.parent))

# 导入模型和数据集
try:
    from enhanced_model import EnhancedBasketballLSTM
    print("✅ 成功导入EnhancedBasketballLSTM")
except ImportError:
    print("❌ 无法导入EnhancedBasketballLSTM")
    sys.exit(1)
# 篮球35片段数据集配置
DATA_DIR = "data/basketball_finetune/"
CLASS_INDEX_FILE = "data/basketball_index/classInd_full.txt"
from training.basketball_dataset import BasketballDataset

class CPUUCF101Trainer:
    """CPU优化的UCF101训练器"""
    
    def __init__(self, config_path):
        # 加载配置
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # 设置设备（强制使用CPU）
        self.device = torch.device("cpu")
        print(f"🎯 使用设备: {self.device}")
        
        # 创建保存目录
        self.save_dir = Path(self.config['training']['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 日志文件
        self.log_file = self.save_dir / "training_log.txt"
        
        # 初始化数据集和数据加载器
        self._init_datasets()
        
        # 初始化模型
        self._init_model()
        
        # 初始化优化器
        self._init_optimizer()
        
        # 初始化损失函数
        self._init_criterion()
        
        # 训练状态
        self.current_epoch = 0
        self.best_val_accuracy = 0.0
        self.log_entries = []
    
    def _init_datasets(self):
        """初始化数据集（CPU优化版）"""
        print("📊 初始化UCF101数据集（CPU优化）...")
        
        dataset_config = self.config['dataset']
        
        # 减小尺寸和长度以节省CPU内存
        clip_length = dataset_config.get('cpu_clip_length', 8)
        frame_size = tuple(dataset_config.get('cpu_frame_size', [64, 64]))
        
        # 训练集
        self.train_dataset = BasketballDataset(
            root_dir=dataset_config['root_dir'],
            classes_file=dataset_config['classes_file'],
            clip_length=clip_length,
            frame_size=frame_size,
            is_training=True
        )
        
        # 验证集
        self.val_dataset = BasketballDataset(
            root_dir=dataset_config['root_dir'],
            classes_file=dataset_config['classes_file'],
            clip_length=clip_length,
            frame_size=frame_size,
            is_training=False
        )
        
        # 测试集
        self.test_dataset = BasketballDataset(
            root_dir=dataset_config['root_dir'],
            classes_file=dataset_config['classes_file'],
            clip_length=clip_length,
            frame_size=frame_size,
            is_training=False
        )
        
        print(f"  训练集: {len(self.train_dataset)} 个样本")
        print(f"  验证集: {len(self.val_dataset)} 个样本")
        print(f"  测试集: {len(self.test_dataset)} 个样本")
        print(f"  Clip长度: {clip_length}帧")
        print(f"  帧尺寸: {frame_size}")
        
        # 数据加载器（使用更小的batch size和更少的工作线程）
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['training'].get('cpu_batch_size', 4),
            shuffle=True,
            num_workers=0,  # CPU上使用0避免多进程问题
            pin_memory=False
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config['training'].get('cpu_batch_size', 4),
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.config['training'].get('cpu_batch_size', 4),
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
    
    def _init_model(self):
        """初始化模型"""
        print("🧠 初始化EnhancedBasketballLSTM模型...")
        
        model_config = self.config['model']
        dataset_config = self.config['dataset']
        
        self.model = EnhancedBasketballLSTM(
            frame_size=tuple(dataset_config.get('cpu_frame_size', [64, 64])),
            hidden_size=model_config['hidden_size'],
            num_layers=model_config['num_layers'],
            num_classes=dataset_config['num_classes'],
            dropout=model_config['dropout'],
            bidirectional=model_config.get('bidirectional', True),
            feature_size=model_config.get('feature_size', 512)
        )
        
        self.model = self.model.to(self.device)
        
        # 打印模型信息
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  总参数量: {total_params:,}")
        print(f"  可训练参数量: {trainable_params:,}")
    
    def _init_optimizer(self):
        """初始化优化器"""
        training_config = self.config['training']
        
        # 使用Adam优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=training_config['learning_rate'],
            weight_decay=training_config['weight_decay']
        )
        
        # 简单的学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True
        )
    
    def _init_criterion(self):
        """初始化损失函数"""
        # 如果启用篮球重点训练，使用加权交叉熵
        if self.config['basketball_focus']['enable_focus_training']:
            # 创建类别权重
            num_classes = self.config['dataset']['num_classes']
            class_weights = torch.ones(num_classes)
            
            # 增加篮球类别的权重
            basketball_indices = self.config['basketball_focus']['basketball_class_indices']
            basketball_weight = self.config['basketball_focus']['basketball_weight']
            
            for idx in basketball_indices:
                if idx < num_classes:
                    class_weights[idx] = basketball_weight
            
            class_weights = class_weights.to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
            print(f"🏀 使用加权损失函数，篮球类别权重: {basketball_weight}")
        else:
            self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
        
        for batch_idx, (inputs, targets) in enumerate(progress_bar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # 前向传播
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # 每100个batch更新一次进度条
            if batch_idx % 100 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                accuracy = 100. * correct / total
                progress_bar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{accuracy:.2f}%'
                })
        
        avg_loss = total_loss / len(self.train_loader)
        train_accuracy = 100. * correct / total
        
        return avg_loss, train_accuracy
    
    def validate(self, loader, mode='val'):
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        avg_loss = total_loss / len(loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def log_progress(self, epoch, train_loss, train_acc, val_loss, val_acc):
        """记录训练进度"""
        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': self.optimizer.param_groups[0]['lr'],
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.log_entries.append(log_entry)
        
        # 保存到文件
        with open(self.log_file, 'w') as f:
            for entry in self.log_entries:
                f.write(f"Epoch {entry['epoch']} | "
                       f"Train: loss={entry['train_loss']:.4f}, acc={entry['train_acc']:.2f}% | "
                       f"Val: loss={entry['val_loss']:.4f}, acc={entry['val_acc']:.2f}% | "
                       f"LR: {entry['lr']:.6f} | "
                       f"Time: {entry['timestamp']}\n")
        
        # 打印
        print(f"📈 Epoch {epoch+1} 总结:")
        print(f"   训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%")
        print(f"   验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%")
        print(f"   学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 50)
    
    def train(self, num_epochs=None):
        """主训练循环"""
        if num_epochs is None:
            num_epochs = self.config['training']['num_epochs']
        
        print(f"🚀 开始UCF101训练（CPU版，{num_epochs}个epoch）...")
        print("=" * 60)
        
        for epoch in range(self.current_epoch, num_epochs):
            start_time = time.time()
            
            # 训练一个epoch
            train_loss, train_acc = self.train_epoch(epoch)
            
            # 验证
            val_loss, val_acc = self.validate(self.val_loader, 'val')
            
            # 更新学习率
            self.scheduler.step(val_acc)
            
            # 记录进度
            epoch_time = time.time() - start_time
            self.log_progress(epoch, train_loss, train_acc, val_loss, val_acc)
            print(f"   时间: {epoch_time:.2f}秒")
            
            # 保存最佳模型
            if val_acc > self.best_val_accuracy:
                self.best_val_accuracy = val_acc
                self.save_checkpoint(epoch, is_best=True)
                print(f"💾 保存最佳模型，准确率: {val_acc:.2f}%")
            
            # 定期保存
            if (epoch + 1) % self.config['training']['save_frequency'] == 0:
                self.save_checkpoint(epoch, is_best=False)
                print(f"💾 保存检查点 epoch {epoch+1}")
        
        # 训练完成，测试最终模型
        print("\n🎯 训练完成！开始测试...")
        self.test()
    
    def test(self):
        """测试模型"""
        print("🧪 在测试集上评估模型...")
        
        # 加载最佳模型
        best_model_path = self.save_dir / "best_model.pth"
        if best_model_path.exists():
            checkpoint = torch.load(best_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"📥 加载最佳模型 (epoch {checkpoint['epoch']})")
        
        test_loss, test_acc = self.validate(self.test_loader, 'test')
        
        print("\n🎉 最终测试结果:")
        print(f"   测试损失: {test_loss:.4f}")
        print(f"   测试准确率: {test_acc:.2f}%")
        print(f"   最佳验证准确率: {self.best_val_accuracy:.2f}%")
        
        # 保存测试结果
        result_file = self.save_dir / "test_results.txt"
        with open(result_file, 'w') as f:
            f.write(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"测试损失: {test_loss:.4f}\n")
            f.write(f"测试准确率: {test_acc:.2f}%\n")
            f.write(f"最佳验证准确率: {self.best_val_accuracy:.2f}%\n")
        
        print(f"📄 测试结果已保存到: {result_file}")
    
    def save_checkpoint(self, epoch, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_accuracy': self.best_val_accuracy,
            'config': self.config,
            'log_entries': self.log_entries
        }
        
        if is_best:
            torch.save(checkpoint, self.save_dir / "best_model.pth")
        else:
            torch.save(checkpoint, self.save_dir / f"checkpoint_epoch_{epoch+1}.pth")
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_accuracy = checkpoint['best_val_accuracy']
        self.log_entries = checkpoint.get('log_entries', [])
        
        print(f"📥 加载检查点 epoch {self.current_epoch}")
        print(f"   最佳验证准确率: {self.best_val_accuracy:.2f}%")

def main():
    parser = argparse.ArgumentParser(description='UCF101动作识别训练（CPU版）')
    parser.add_argument('--config', type=str, default='config_basketball_35.yaml',
                       help='配置文件路径')
    parser.add_argument('--epochs', type=int, default=None,
                       help='训练epoch数（覆盖配置文件）')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    
    args = parser.parse_args()
    
    # 创建训练器
    trainer = CPUUCF101Trainer(args.config)
    
    # 如果指定了检查点，恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # 开始训练
    trainer.train(args.epochs)

if __name__ == "__main__":
    main()
