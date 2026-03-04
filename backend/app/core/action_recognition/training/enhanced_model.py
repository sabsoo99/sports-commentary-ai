"""
增强版篮球动作识别模型
添加CNN特征提取层
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedBasketballLSTM(nn.Module):
    """带有CNN特征提取的篮球动作识别模型"""
    
    def __init__(
        self,
        frame_size: tuple = (64, 64),     # 输入帧尺寸 (H, W)
        hidden_size: int = 256,          # LSTM隐藏层维度
        num_layers: int = 2,             # LSTM层数
        num_classes: int = 2,          # 动作类别数
        dropout: float = 0.3,           # Dropout率
        bidirectional: bool = True,      # 是否使用双向LSTM
        feature_size: int = 512          # 提取的特征维度
    ):
        super().__init__()
        
        self.frame_size = frame_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        self.feature_size = feature_size
        
        # CNN特征提取器
        self.cnn_feature_extractor = nn.Sequential(
            # 输入: [batch, 3, H, W]
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # H/2, W/2
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # H/4, W/4
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # H/8, W/8
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # 输出: [batch, 256, 1, 1]
        )
        
        # 计算CNN输出特征维度
        # 经过3次maxpool: 64 -> 32 -> 16 -> 8 (对于64x64输入)
        # 最后adaptive pool到1x1，通道数为256
        cnn_output_features = 256
        
        # 全连接层将CNN特征映射到指定维度
        self.feature_projection = nn.Linear(cnn_output_features, feature_size)
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=feature_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # 分类器
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        # 初始化权重
        self._init_weights()
        
        print(f"🎯 创建EnhancedBasketballLSTM:")
        print(f"  输入帧尺寸: {frame_size}")
        print(f"  CNN输出特征: {cnn_output_features}")
        print(f"  投影特征维度: {feature_size}")
        print(f"  LSTM隐藏层: {hidden_size}")
        print(f"  LSTM层数: {num_layers}")
        print(f"  输出类别: {num_classes}")
        print(f"  双向LSTM: {bidirectional}")
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def extract_features(self, x):
        """
        提取视频帧特征
        
        Args:
            x: 输入张量 [batch_size, channels, seq_len, height, width]
        
        Returns:
            features: 特征张量 [batch_size, seq_len, feature_size]
        """
        batch_size, channels, seq_len, height, width = x.shape
        
        # 重塑为 [batch_size * seq_len, channels, height, width]
        # 需要: [batch, channels, seq_len, H, W] -> [batch, seq_len, channels, H, W] -> [batch*seq_len, channels, H, W]
        x_reshaped = x.permute(0, 2, 1, 3, 4).contiguous()
        x_reshaped = x_reshaped.view(-1, channels, height, width)
        
        # CNN特征提取
        cnn_features = self.cnn_feature_extractor(x_reshaped)  # [batch*seq_len, 256, 1, 1]
        cnn_features = cnn_features.view(-1, 256)  # [batch*seq_len, 256]
        
        # 特征投影
        projected_features = self.feature_projection(cnn_features)  # [batch*seq_len, feature_size]
        
        # 重塑回 [batch_size, seq_len, feature_size]
        features = projected_features.view(batch_size, seq_len, -1)
        
        return features
        
        return features
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入视频张量 [batch_size, channels, seq_len, height, width]
        
        Returns:
            output: 分类输出 [batch_size, num_classes]
        """
        # 1. 提取特征
        features = self.extract_features(x)  # [batch_size, seq_len, feature_size]
        
        # 2. LSTM处理时序特征
        lstm_out, _ = self.lstm(features)  # [batch_size, seq_len, lstm_output_size]
        
        # 3. 取最后一个时间步
        last_output = lstm_out[:, -1, :]  # [batch_size, lstm_output_size]
        
        # 4. 分类
        output = self.classifier(last_output)  # [batch_size, num_classes]
        
        return output
    
    def predict(self, x):
        """预测（推理模式）"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=-1)
            predicted_class = torch.argmax(probabilities, dim=-1)
            return predicted_class, probabilities
