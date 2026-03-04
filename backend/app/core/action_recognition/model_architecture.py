import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Any
import numpy as np


class BasketballLSTM(nn.Module):
    """基于LSTM的篮球动作识别模型"""
    
    def __init__(
        self,
        input_size: int = 64,           # 输入特征维度
        hidden_size: int = 128,         # LSTM隐藏层维度
        num_layers: int = 2,            # LSTM层数
        num_classes: int = 10,          # 动作类别数
        dropout: float = 0.3,          # Dropout率
        bidirectional: bool = True      # 是否使用双向LSTM
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        
        # 注意力机制（可选）
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * (2 if bidirectional else 1), hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # 分类器
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
        
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, sequence_length, input_size]
            
        Returns:
            logits: 分类logits [batch_size, num_classes]
            attention_weights: 注意力权重 [batch_size, sequence_length]（可选）
        """
        batch_size, seq_len, _ = x.shape
        
        # LSTM处理
        lstm_out, (hidden, cell) = self.lstm(x)  # lstm_out: [batch_size, seq_len, hidden_size*2]
        
        # 注意力机制
        attention_scores = self.attention(lstm_out)  # [batch_size, seq_len, 1]
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # 加权求和
        context_vector = torch.sum(lstm_out * attention_weights, dim=1)  # [batch_size, hidden_size*2]
        
        # 分类
        logits = self.classifier(context_vector)  # [batch_size, num_classes]
        
        return logits, attention_weights.squeeze(-1)
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        预测（包含softmax）
        
        Args:
            x: 输入张量
            
        Returns:
            probabilities: 类别概率 [batch_size, num_classes]
            predicted_class: 预测类别 [batch_size]
        """
        logits, attention_weights = self.forward(x)
        probabilities = F.softmax(logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1)
        
        return probabilities, predicted_class
    
class Basketball3DCNN(nn.Module):
    """基于3D CNN的篮球动作识别模型"""
    
    def __init__(
        self,
        input_channels: int = 64,       # 输入通道数（特征维度）
        num_classes: int = 10,          # 动作类别数
        dropout: float = 0.3           # Dropout率
    ):
        super().__init__()
        
        # 3D卷积层（处理时空特征）
        self.conv1 = nn.Sequential(
            nn.Conv3d(
                in_channels=input_channels,
                out_channels=64,
                kernel_size=(3, 3, 3),  # (time, height, width)
                padding=(1, 1, 1)
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv3d(
                in_channels=64,
                out_channels=128,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1)
            ),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv3d(
                in_channels=128,
                out_channels=256,
                kernel_size=(3, 3, 3),
                padding=(1, 1, 1)
            ),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, channels, depth, height, width]
               通常是 [batch_size, 特征维度, 序列长度, 1, 1] 对于特征向量
            
        Returns:
            logits: 分类logits [batch_size, num_classes]
        """
        # 调整输入形状以适应3D卷积
        if x.dim() == 3:  # [batch_size, seq_len, features]
            x = x.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)  # [batch_size, features, seq_len, 1, 1]
        
        # 3D卷积处理
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        # 全局池化
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)  # 展平
        
        # 分类
        logits = self.classifier(x)
        
        return logits


class HybridActionModel(nn.Module):
    """混合模型：CNN提取空间特征 + LSTM处理时序"""
    
    def __init__(
        self,
        cnn_input_channels: int = 16,
        cnn_output_features: int = 64,
        lstm_hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 10,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # CNN部分：提取每帧的空间特征
        self.cnn = nn.Sequential(
            nn.Conv2d(cnn_input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            
            nn.Flatten()
        )
        
        # 计算CNN输出维度
        self.cnn_output_features = cnn_output_features
        
        # LSTM部分：处理时序特征
        self.lstm = nn.LSTM(
            input_size=cnn_output_features,
            hidden_size=lstm_hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )
        
        # 分类器
        lstm_output_size = lstm_hidden_size * 2  # 双向
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, lstm_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_size // 2, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, seq_len, channels, height, width]
               或 [batch_size, seq_len, spatial_features]
        """
        batch_size, seq_len = x.shape[0], x.shape[1]
        
        # 如果是特征向量，直接使用
        if x.dim() == 3:
            spatial_features = x
        else:
            # 提取每帧的空间特征
            spatial_features = []
            for t in range(seq_len):
                frame = x[:, t, :, :, :]  # [batch_size, channels, height, width]
                features = self.cnn(frame)  # [batch_size, cnn_output_features]
                spatial_features.append(features)
            
            spatial_features = torch.stack(spatial_features, dim=1)  # [batch_size, seq_len, features]
        
        # LSTM处理时序
        lstm_out, _ = self.lstm(spatial_features)  # [batch_size, seq_len, hidden_size*2]
        
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size*2]
        
        # 分类
        logits = self.classifier(last_output)
        
        return logits
    
class ModelFactory:
    """模型工厂，用于创建不同类型的动作识别模型"""
    
    @staticmethod
    def create_model(
        model_type: str = "lstm",
        input_size: int = 64,
        num_classes: int = 10,
        **kwargs
    ) -> nn.Module:
        """
        创建动作识别模型
        
        Args:
            model_type: 模型类型 ('lstm', '3dcnn', 'hybrid', 'transformer')
            input_size: 输入特征维度
            num_classes: 动作类别数
            **kwargs: 模型特定参数
            
        Returns:
            创建好的模型
        """
        model_type = model_type.lower()
        
        if model_type == "lstm":
            return BasketballLSTM(
                input_size=input_size,
                hidden_size=kwargs.get('hidden_size', 128),
                num_layers=kwargs.get('num_layers', 2),
                num_classes=num_classes,
                dropout=kwargs.get('dropout', 0.3),
                bidirectional=kwargs.get('bidirectional', True)
            )
        
        elif model_type == "3dcnn":
            return Basketball3DCNN(
                input_channels=input_size,
                num_classes=num_classes,
                dropout=kwargs.get('dropout', 0.3)
            )
        
        elif model_type == "hybrid":
            return HybridActionModel(
                cnn_input_channels=kwargs.get('cnn_input_channels', 16),
                cnn_output_features=kwargs.get('cnn_output_features', 64),
                lstm_hidden_size=kwargs.get('lstm_hidden_size', 128),
                num_layers=kwargs.get('num_layers', 2),
                num_classes=num_classes,
                dropout=kwargs.get('dropout', 0.3)
            )
        
        elif model_type == "transformer":
            # 简化版Transformer（如果需要可以完整实现）
            return TransformerActionModel(
                input_size=input_size,
                num_classes=num_classes,
                **kwargs
            )
        
        else:
            raise ValueError(f"未知的模型类型: {model_type}。可选: 'lstm', '3dcnn', 'hybrid', 'transformer'")
    
    @staticmethod
    def get_model_info(model: nn.Module) -> Dict[str, Any]:
        """获取模型信息"""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            "model_name": model.__class__.__name__,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "parameter_size_mb": total_params * 4 / (1024 ** 2),  # 假设float32
            "layers": str(model).count("\n") + 1
        }


class TransformerActionModel(nn.Module):
    """基于Transformer的动作识别模型（简化版）"""
    
    def __init__(
        self,
        input_size: int = 64,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        num_classes: int = 10,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # 输入投影
        self.input_proj = nn.Linear(input_size, d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, input_size]
        
        # 投影到d_model维度
        x = self.input_proj(x)  # [batch_size, seq_len, d_model]
        
        # 添加位置编码
        x = self.pos_encoder(x)
        
        # Transformer编码
        x = self.transformer_encoder(x)  # [batch_size, seq_len, d_model]
        
        # 取[CLS]标记（这里用第一个时间步）
        cls_output = x[:, 0, :]  # [batch_size, d_model]
        
        # 分类
        logits = self.classifier(cls_output)  # [batch_size, num_classes]
        
        return logits


class PositionalEncoding(nn.Module):
    """Transformer位置编码（简化版）"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# 模型工具函数
def count_parameters(model: nn.Module) -> int:
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """计算可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model: nn.Module, path: str, metadata: Dict[str, Any] = None):
    """保存模型和元数据"""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'model_type': model.__class__.__name__,
            'input_size': getattr(model, 'input_size', None),
            'num_classes': getattr(model, 'num_classes', None),
        },
        'metadata': metadata or {}
    }
    torch.save(checkpoint, path)
    print(f"模型已保存到: {path}")


def load_model(path: str, model_type: str = None, **kwargs) -> nn.Module:
    """加载模型"""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    
    # 从checkpoint获取配置
    config = checkpoint.get('model_config', {})
    
    # 如果指定了model_type，使用它，否则从checkpoint获取
    if model_type is None:
        model_type = config.get('model_type', 'lstm')
    
    # 创建模型
    model = ModelFactory.create_model(
        model_type=model_type,
        input_size=config.get('input_size', kwargs.get('input_size', 64)),
        num_classes=config.get('num_classes', kwargs.get('num_classes', 10)),
        **kwargs
    )
    
    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"模型已从 {path} 加载")
    print(f"模型类型: {model_type}, 参数: {count_parameters(model):,}")
    
    return model