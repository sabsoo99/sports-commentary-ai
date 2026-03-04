# backend/app/models/detection_schemas.py

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class DetectionBase(BaseModel):
    """检测结果的基础模型"""
    frame_id: int = Field(..., description="关联的视频帧ID")
    object_class: str = Field(..., max_length=50, description="检测到的对象类别")
    class_id: int = Field(..., description="YOLOv8类别ID")
    confidence: float = Field(..., ge=0.0, le=1.0, description="检测置信度")
    x_min: float = Field(..., ge=0.0, le=1.0, description="边界框左上角X坐标（归一化）")
    y_min: float = Field(..., ge=0.0, le=1.0, description="边界框左上角Y坐标（归一化）")
    x_max: float = Field(..., ge=0.0, le=1.0, description="边界框右下角X坐标（归一化）")
    y_max: float = Field(..., ge=0.0, le=1.0, description="边界框右下角Y坐标（归一化）")
    bbox_width: float = Field(..., description="边界框宽度")
    bbox_height: float = Field(..., description="边界框高度")
    area: float = Field(..., description="边界框面积")
    is_player: bool = Field(default=False, description="是否是球员")
    is_ball: bool = Field(default=False, description="是否是篮球")
    is_basket: bool = Field(default=False, description="是否是篮筐")

class DetectionCreate(DetectionBase):
    """用于创建检测结果的模型"""
    pass

class DetectionResponse(DetectionBase):
    """API返回的检测结果模型"""
    id: int
    created_at: datetime
    
    class Config:
        from_attributes = True

class BatchDetectionCreate(BaseModel):
    """批量检测结果创建模型"""
    detections: List[DetectionCreate] = Field(..., description="批量检测结果列表")
    frame_id: int = Field(..., description="关联的视频帧ID")

# 篮球相关的类别映射
BASKETBALL_CLASSES = {
    'person': {'is_player': True, 'is_ball': False, 'is_basket': False},
    'sports ball': {'is_player': False, 'is_ball': True, 'is_basket': False},
    # 注意：YOLOv8可能需要特定类别名，我们可以根据实际情况调整
}