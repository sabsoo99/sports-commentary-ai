#!/usr/bin/env python3
"""
最终版体育解说AI集成处理器
包含UCF101完整类别映射和篮球动作筛选
"""
import torch
import os
import sys
import importlib.util
from transformers import T5ForConditionalGeneration, T5Tokenizer
from typing import Tuple, Dict, List, Optional

class SportsCommentatorFinal:
    """最终版体育解说AI集成处理器"""
    
    def __init__(self, project_root: str = None):
        if project_root is None:
            self.project_root = "/Users/sabrinasoo/sports-commentary-ai"
        else:
            self.project_root = project_root
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"📱 使用设备: {self.device}")
        
        # 使用训练时的实际参数
        self.model_params = {
            "frame_size": (64, 64),
            "hidden_size": 64,
            "num_layers": 1,
            "num_classes": 101,
            "dropout": 0.3,
            "bidirectional": True,
            "feature_size": 256
        }
        
        # 加载UCF101类别映射
        self.class_mapping = self._load_class_mapping()
        print(f"📋 加载 {len(self.class_mapping)} 个动作类别")
        
        # 篮球相关动作（UCF101中的篮球类别）
        self.basketball_classes = {7: "Basketball", 8: "BasketballDunk"}
        
        # 初始化模型
        self.action_model = None
        self.t5_model = None
        self.t5_tokenizer = None
        
        self._load_models()
    
    def _load_class_mapping(self) -> Dict[int, str]:
        """加载UCF101类别映射文件"""
        mapping_path = os.path.join(self.project_root, "data/ucf101_index/classInd.txt")
        class_mapping = {}
        
        try:
            with open(mapping_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 2:
                            class_id = int(parts[0])
                            class_name = ' '.join(parts[1:])
                            class_mapping[class_id] = class_name
            print(f"   ✅ 加载类别映射: {len(class_mapping)} 个类别")
        except Exception as e:
            print(f"   ⚠️  无法加载类别映射: {e}")
            # 使用默认映射
            class_mapping = {i: f"Class_{i}" for i in range(101)}
        
        return class_mapping
    
    def _load_action_model(self):
        """加载动作识别模型"""
        print("🧠 加载动作识别模型...")
        
        # 动态导入enhanced_model
        spec = importlib.util.spec_from_file_location(
            "enhanced_model",
            os.path.join(self.project_root, "backend/app/core/action_recognition/training/enhanced_model.py")
        )
        enhanced_module = importlib.util.module_from_spec(spec)
        sys.modules["enhanced_model"] = enhanced_module
        spec.loader.exec_module(enhanced_module)
        
        from enhanced_model import EnhancedBasketballLSTM
        
        # 使用训练参数初始化
        self.action_model = EnhancedBasketballLSTM(
            frame_size=self.model_params["frame_size"],
            hidden_size=self.model_params["hidden_size"],
            num_layers=self.model_params["num_layers"],
            num_classes=self.model_params["num_classes"],
            dropout=self.model_params["dropout"],
            bidirectional=self.model_params["bidirectional"],
            feature_size=self.model_params["feature_size"]
        )
        
        # 加载权重
        model_path = os.path.join(
            self.project_root, 
            "backend/app/core/action_recognition/models/ucf101_cpu/best_model.pth"
        )
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            self.action_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"   ✅ 加载权重，准确率: {checkpoint.get('best_val_accuracy', '未知')}%")
        else:
            print(f"   ⚠️  权重文件不存在")
        
        self.action_model.to(self.device)
        self.action_model.eval()
    
    def _load_t5_model(self):
        """加载T5解说生成模型"""
        print("📝 加载T5解说模型...")
        
        t5_model_path = os.path.join(
            self.project_root,
            "backend/app/core/nlp/models/t5_basketball_finetuned_v2"
        )
        
        if os.path.exists(t5_model_path):
            self.t5_tokenizer = T5Tokenizer.from_pretrained(t5_model_path)
            self.t5_model = T5ForConditionalGeneration.from_pretrained(t5_model_path)
            self.t5_model.to(self.device)
            self.t5_model.eval()
            print(f"   ✅ 加载微调T5模型")
        else:
            print(f"   ⚠️  使用原始T5-small")
            self.t5_tokenizer = T5Tokenizer.from_pretrained("t5-small")
            self.t5_model = T5ForConditionalGeneration.from_pretrained("t5-small")
            self.t5_model.to(self.device)
            self.t5_model.eval()
    
    def _load_models(self):
        """加载所有模型"""
        self._load_action_model()
        self._load_t5_model()
        print("🎉 所有模型加载完成！")
    
    def recognize_action(self, video_tensor: torch.Tensor, top_k: int = 3) -> List[Tuple[int, str, float]]:
        """
        识别动作，返回top-k结果
        
        Returns:
            List of (action_id, action_name, confidence)
        """
        if self.action_model is None:
            raise ValueError("动作识别模型未加载")
        
        with torch.no_grad():
            video_tensor = video_tensor.to(self.device)
            outputs = self.action_model(video_tensor)
            
            # 获取top-k预测结果
            probabilities = torch.softmax(outputs, dim=1)[0]
            top_probs, top_indices = torch.topk(probabilities, top_k)
            
            results = []
            for idx, prob in zip(top_indices, top_probs):
                action_id = idx.item()
                action_name = self.class_mapping.get(action_id, f"Unknown_{action_id}")
                confidence = prob.item() * 100  # 转为百分比
                
                # 检查是否为篮球动作
                is_basketball = action_id in self.basketball_classes
                if is_basketball:
                    action_name = f"🏀 {action_name}"
                
                results.append((action_id, action_name, confidence))
            
            return results
    
    def generate_commentary(self, action_description: str) -> str:
        """生成篮球解说"""
        if self.t5_model is None or self.t5_tokenizer is None:
            raise ValueError("T5模型未加载")
        
        input_text = f"generate basketball commentary: {action_description}"
        
        inputs = self.t5_tokenizer(
            input_text,
            max_length=128,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.t5_model.generate(
                **inputs,
                max_length=64,
                temperature=0.7,
                num_beams=3,
                do_sample=True,  # 修复警告
                early_stopping=True
            )
        
        commentary = self.t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return commentary
    
    def process_video(self, video_tensor: torch.Tensor) -> dict:
        """
        完整处理流程，显示top-3预测结果
        """
        print("🔄 开始处理视频...")
        
        # 1. 动作识别（top-3）
        top_actions = self.recognize_action(video_tensor, top_k=3)
        
        print("   🏀 Top-3 动作预测:")
        for i, (action_id, action_name, confidence) in enumerate(top_actions):
            is_basketball = action_id in self.basketball_classes
            marker = "✅" if is_basketball else "  "
            print(f"      {marker} {i+1}. {action_name} ({confidence:.1f}%)")
        
        # 使用置信度最高的结果
        best_action_id, best_action_name, best_confidence = top_actions[0]
        
        # 2. 生成解说（如果是篮球动作）
        if best_action_id in self.basketball_classes:
            commentary = self.generate_commentary(best_action_name.replace("🏀 ", ""))
            print(f"   📝 篮球解说: {commentary}")
        else:
            commentary = f"检测到非篮球动作: {best_action_name}"
            print(f"   ⚠️  {commentary}")
        
        return {
            "top_actions": top_actions,
            "best_action": {
                "id": best_action_id,
                "name": best_action_name,
                "confidence": best_confidence
            },
            "commentary": commentary,
            "is_basketball": best_action_id in self.basketball_classes,
            "success": True
        }

def main():
    """测试主函数"""
    print("🏀 最终版体育解说AI集成处理器测试")
    print("=" * 60)
    
    # 初始化处理器
    commentator = SportsCommentatorFinal()
    
    # 模拟视频输入
    print("\n🎬 模拟视频输入...")
    dummy_video = torch.randn(1, 3, 8, 64, 64)
    print(f"   视频形状: {dummy_video.shape}")
    
    # 完整处理流程
    result = commentator.process_video(dummy_video)
    
    print("\n📊 最终结果:")
    print(f"   最佳动作: {result['best_action']['name']}")
    print(f"   置信度: {result['best_action']['confidence']:.1f}%")
    print(f"   是否为篮球动作: {'✅ 是' if result['is_basketball'] else '❌ 否'}")
    print(f"   解说: {result['commentary']}")
    
    print("\n🎉 最终集成测试完成！")

if __name__ == "__main__":
    main()
