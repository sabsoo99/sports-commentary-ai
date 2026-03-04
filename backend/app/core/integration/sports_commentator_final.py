#!/usr/bin/env python3
"""
最终版体育解说AI集成处理器
包含UCF101完整类别映射和篮球动作筛选
"""
import numpy as np  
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
            "num_classes": 2,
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
        
        # ✅ 添加：暴露 action_recognizer 属性（兼容旧代码）
        self.action_recognizer = self.action_model
        
        # ✅ 添加：兼容 tokenizer 属性名
        self.tokenizer = self.t5_tokenizer
    
    def _load_class_mapping(self) -> Dict[int, str]:
        """加载UCF101类别映射文件"""
        mapping_path = os.path.join(self.project_root, "backend/data/basketball_index/classInd_2class.txt")
        print(f"📂 尝试加载类别映射文件: {mapping_path}")
        print(f"📂 文件是否存在: {os.path.exists(mapping_path)}")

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
            "backend/app/core/action_recognition/models/basketball_35/best_model.pth"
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
    
    def recognize_action(self, video_sequence, top_k=3):
        """识别视频序列中的动作"""
        try:
            # 确保模型在评估模式
            self.action_recognizer.eval()
            
            # 如果输入是numpy数组，转换为tensor
            if isinstance(video_sequence, np.ndarray):
                video_sequence = torch.from_numpy(video_sequence).float()
            
            # 确保维度正确
            if video_sequence.dim() == 4:
                # 如果是 [C, T, H, W]，添加batch维度
                video_sequence = video_sequence.unsqueeze(0)
            
            # 移动到设备
            video_sequence = video_sequence.to(self.device)
            
            with torch.no_grad():
                # 前向传播
                outputs = self.action_recognizer(video_sequence)
                
                # 获取概率
                probabilities = torch.softmax(outputs, dim=1)[0]
                
                # ✅ 修复：确保top_k不超过类别数
                num_classes = probabilities.size(0)
                k = min(top_k, num_classes)
                
                # 获取top-k预测
                top_probs, top_indices = torch.topk(probabilities, k)
                
                # 转换为numpy
                top_probs = top_probs.cpu().numpy()
                top_indices = top_indices.cpu().numpy()
                
                # 构建结果
                results = []
                for i in range(k):
                    action_id = int(top_indices[i])
                    action_name = self.class_mapping.get(action_id, f"动作{action_id}")
                    confidence = float(top_probs[i])
                    results.append((action_id, action_name, confidence))
                
                return results
                
        except Exception as e:
            print(f"❌ 动作识别失败: {e}")
            import traceback
            traceback.print_exc()
            return [(0, "unknown", 0.0)]
    
    def generate_commentary(self, action=None, confidence=None, context=None):
        """生成篮球解说 - 临时使用高质量模板"""
        try:
            # 直接使用模板（跳过T5，因为还没微调好）
            return self._get_template_commentary(action, confidence, context)
        except Exception as e:
            print(f"❌ 解说生成失败: {e}")
            return "精彩的篮球进攻！"

    def _get_template_commentary(self, action=None, confidence=None, context=None):
        """使用增强模板生成高质量篮球解说"""
        if isinstance(context, dict):
            action_type = context.get('action', '篮球动作')
            player = context.get('player', '球员')
            team = context.get('team', '球队')
            number = context.get('number', '')
            score = context.get('score', '0-0')
            quarter = context.get('quarter', '')
            
            # 球员名处理
            player_display = f"{player}" if player != '球员' else f"#{number}" if number else "球员"
            
            # 根据不同动作类型返回不同模板
            templates = {
                "进球": [
                    f"{player_display} 跳投命中！为{team}拿下两分！",
                    f"漂亮的进球！{player_display} 手感火热！",
                    f"{team}的{player_display} 轻松上篮得分！"
                ],
                "三分": [
                    f"{player_display} 三分命中！百步穿杨！",
                    f"三分球！{player_display} 远投得手！",
                    f"{team}的{player_display} 在外线开炮，球进！"
                ],
                "扣篮": [
                    f"暴力扣篮！{player_display} 势大力沉！",
                    f"{player_display} 起飞！精彩的灌篮表演！",
                    f"双手暴扣！{player_display} 点燃全场！"
                ],
                "抢断": [
                    f"{player_display} 眼疾手快！完成抢断！",
                    f"漂亮的抢断！{player_display} 破坏对方进攻！",
                    f"{team}的防守悍将{player_display} 抢断成功！"
                ],
                "盖帽": [
                    f"大帽！{player_display} 的钉板火锅！",
                    f"排球大帽！{player_display} 拒绝对手！",
                    f"精彩的封盖！{player_display} 守护篮筐！"
                ],
                "犯规": [
                    f"裁判哨响，{player_display} 犯规",
                    f"{team}队{player_display} 防守犯规",
                    f"犯规！{player_display} 需要控制一下"
                ],
                "助攻": [
                    f"{player_display} 送出精彩助攻！",
                    f"漂亮的传球！{player_display} 视野开阔！"
                ],
                "篮板": [
                    f"{player_display} 抢下篮板球！",
                    f"关键的篮板！{player_display} 拼抢积极！"
                ]
            }
            
            # 随机选择一个模板（让解说不单调）
            import random
            action_templates = templates.get(action_type, [f"精彩的{action_type}！"])
            commentary = random.choice(action_templates)
            
            # 添加比分和节数信息
            if score and score != '0-0':
                commentary += f" 目前比分 {score}"
            if quarter:
                commentary += f"，{quarter}"
            
            return commentary
        else:
            # 简单情况
            simple_templates = [
                "精彩的篮球进攻！",
                "漂亮的配合！",
                "好球！",
                "防守反击！"
            ]
            import random
            return random.choice(simple_templates)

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
