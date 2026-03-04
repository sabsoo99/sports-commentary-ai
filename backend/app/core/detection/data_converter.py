#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8检测结果数据转换器（修复版）
"""

import numpy as np
from typing import List, Dict, Any

class DetectionDataConverter:
    """将YOLOv8检测结果转换为数据库格式的转换器"""
    
    # 篮球相关类别映射
    BASKETBALL_CLASS_MAPPING = {
        0: {'name': 'person', 'is_player': True, 'is_ball': False, 'is_basket': False},
        32: {'name': 'sports ball', 'is_player': False, 'is_ball': True, 'is_basket': False},
    }
    
    @staticmethod
    def normalize_bbox(bbox: np.ndarray, frame_width: int, frame_height: int) -> Dict[str, float]:
        """边界框坐标归一化"""
        x_min, y_min, x_max, y_max = bbox
        
        x_min_norm = x_min / frame_width
        y_min_norm = y_min / frame_height
        x_max_norm = x_max / frame_width
        y_max_norm = y_max / frame_height
        
        bbox_width = x_max_norm - x_min_norm
        bbox_height = y_max_norm - y_min_norm
        area = bbox_width * bbox_height
        
        return {
            'x_min': float(x_min_norm),
            'y_min': float(y_min_norm),
            'x_max': float(x_max_norm),
            'y_max': float(y_max_norm),
            'bbox_width': float(bbox_width),
            'bbox_height': float(bbox_height),
            'area': float(area)
        }
    
    @staticmethod
    def get_class_info(class_id: int) -> Dict[str, Any]:
        """获取类别信息"""
        if class_id in DetectionDataConverter.BASKETBALL_CLASS_MAPPING:
            return DetectionDataConverter.BASKETBALL_CLASS_MAPPING[class_id]
        else:
            return {
                'name': f'class_{class_id}',
                'is_player': False,
                'is_ball': False,
                'is_basket': False
            }
    
    def convert_yolo_to_db_format(
        self, 
        yolo_results: Any,
        frame_id: int,
        frame_width: int,
        frame_height: int
    ) -> List[Dict[str, Any]]:
        """将YOLOv8检测结果转换为数据库格式"""
        db_detections = []
        
        # 处理空输入
        if yolo_results is None:
            return db_detections
        
        if isinstance(yolo_results, list) and len(yolo_results) == 0:
            return db_detections
        
        # 获取第一个结果
        result = yolo_results[0] if isinstance(yolo_results, list) else yolo_results
        
        if result.boxes is None:
            return db_detections
        
        boxes = result.boxes
        
        for i in range(len(boxes)):
            # 获取边界框坐标（处理tensor和numpy）
            bbox_tensor = boxes.xyxy[i]
            if hasattr(bbox_tensor, 'cpu'):
                bbox = bbox_tensor.cpu().numpy()  # PyTorch tensor
            else:
                bbox = bbox_tensor  # numpy数组
            
            # 获取类别ID
            class_id_tensor = boxes.cls[i]
            if hasattr(class_id_tensor, 'item'):
                class_id = int(class_id_tensor.item())
            else:
                class_id = int(class_id_tensor)
            
            # 获取置信度
            confidence_tensor = boxes.conf[i]
            if hasattr(confidence_tensor, 'item'):
                confidence = float(confidence_tensor.item())
            else:
                confidence = float(confidence_tensor)
            
            # 获取类别信息
            class_info = self.get_class_info(class_id)
            
            # 归一化边界框坐标
            normalized_bbox = self.normalize_bbox(bbox, frame_width, frame_height)
            
            # 构建数据库记录
            detection_record = {
                'frame_id': frame_id,
                'object_class': class_info['name'],
                'class_id': class_id,
                'confidence': confidence,
                'x_min': normalized_bbox['x_min'],
                'y_min': normalized_bbox['y_min'],
                'x_max': normalized_bbox['x_max'],
                'y_max': normalized_bbox['y_max'],
                'bbox_width': normalized_bbox['bbox_width'],
                'bbox_height': normalized_bbox['bbox_height'],
                'area': normalized_bbox['area'],
                'is_player': class_info['is_player'],
                'is_ball': class_info['is_ball'],
                'is_basket': class_info['is_basket']
            }
            
            db_detections.append(detection_record)
        
        return db_detections
