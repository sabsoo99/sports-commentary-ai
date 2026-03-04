"""
T5解说生成器模型
用于体育解说生成的T5-small微调模型
"""

import torch
import torch.nn as nn
from transformers import T5Tokenizer, T5ForConditionalGeneration
from pathlib import Path
import os
import yaml
from typing import Optional, Dict, Any, List


class T5CommentaryGenerator:
    """T5解说生成器"""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        初始化T5解说生成器
        
        Args:
            model_path: 模型路径（如果是None，使用默认路径）
            config_path: 配置文件路径
            device: 设备（cuda/cpu）
        """
        # 设置设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"📱 T5使用设备: {self.device}")
        
        # 确定模型路径
        if model_path is None:
            # 默认路径
            base_dir = Path(__file__).parent
            self.model_path = base_dir / "t5_basketball_finetuned_v2"
        else:
            self.model_path = Path(model_path)
        
        # 加载配置
        self.config = self._load_config(config_path)
        
        # 加载模型和分词器
        self._load_model()
        
    def _load_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        """加载配置文件"""
        default_config = {
            "model_name": "t5-small",
            "max_input_length": 128,
            "max_output_length": 64,
            "num_beams": 4,
            "temperature": 1.0,
            "repetition_penalty": 1.2,
            "length_penalty": 1.0,
            "early_stopping": True,
            "no_repeat_ngram_size": 3,
            "num_return_sequences": 1
        }
        
        if config_path is None:
            config_path = Path(__file__).parent / "t5_config.yaml"
        
        config_file = Path(config_path)
        if config_file.exists():
            try:
                with open(config_file, 'r') as f:
                    loaded_config = yaml.safe_load(f)
                default_config.update(loaded_config)
                print(f"✅ 加载配置文件: {config_file}")
            except Exception as e:
                print(f"⚠️ 加载配置文件失败: {e}，使用默认配置")
        else:
            print(f"📝 使用默认配置")
        
        return default_config
    
    def _load_model(self):
        """加载T5模型和分词器"""
        try:
            # 检查是否存在微调模型
            if self.model_path.exists():
                print(f"📂 加载微调T5模型: {self.model_path}")
                self.tokenizer = T5Tokenizer.from_pretrained(str(self.model_path))
                self.model = T5ForConditionalGeneration.from_pretrained(
                    str(self.model_path),
                    torch_dtype=torch.float32
                )
            else:
                # 加载预训练模型
                model_name = self.config.get("model_name", "t5-small")
                print(f"📂 加载预训练T5模型: {model_name}")
                self.tokenizer = T5Tokenizer.from_pretrained(model_name)
                self.model = T5ForConditionalGeneration.from_pretrained(model_name)
            
            # 移动到设备
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"✅ T5模型加载成功")
            print(f"  模型类型: {type(self.model).__name__}")
            print(f"  词表大小: {len(self.tokenizer)}")
            
        except Exception as e:
            print(f"❌ T5模型加载失败: {e}")
            raise
    
    def generate(
        self,
        prompt: str,
        max_length: Optional[int] = None,
        num_beams: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> str:
        """
        生成解说文本
        
        Args:
            prompt: 输入提示
            max_length: 最大生成长度
            num_beams: beam search数量
            temperature: 温度参数
            **kwargs: 其他生成参数
            
        Returns:
            生成的解说文本
        """
        # 使用配置或传入的参数
        max_length = max_length or self.config.get("max_output_length", 64)
        num_beams = num_beams or self.config.get("num_beams", 4)
        temperature = temperature or self.config.get("temperature", 1.0)
        
        # 编码输入
        inputs = self.tokenizer(
            prompt,
            max_length=self.config.get("max_input_length", 128),
            truncation=True,
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                temperature=temperature,
                repetition_penalty=self.config.get("repetition_penalty", 1.2),
                length_penalty=self.config.get("length_penalty", 1.0),
                early_stopping=self.config.get("early_stopping", True),
                no_repeat_ngram_size=self.config.get("no_repeat_ngram_size", 3),
                num_return_sequences=self.config.get("num_return_sequences", 1),
                **kwargs
            )
        
        # 解码输出
        generated_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        return generated_text
    
    def generate_batch(
        self,
        prompts: List[str],
        max_length: Optional[int] = None,
        **kwargs
    ) -> List[str]:
        """
        批量生成解说文本
        
        Args:
            prompts: 输入提示列表
            max_length: 最大生成长度
            **kwargs: 其他生成参数
            
        Returns:
            生成的解说文本列表
        """
        max_length = max_length or self.config.get("max_output_length", 64)
        
        # 编码输入
        inputs = self.tokenizer(
            prompts,
            max_length=self.config.get("max_input_length", 128),
            truncation=True,
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=self.config.get("num_beams", 4),
                temperature=self.config.get("temperature", 1.0),
                repetition_penalty=self.config.get("repetition_penalty", 1.2),
                length_penalty=self.config.get("length_penalty", 1.0),
                early_stopping=self.config.get("early_stopping", True),
                no_repeat_ngram_size=self.config.get("no_repeat_ngram_size", 3),
                num_return_sequences=1,
                **kwargs
            )
        
        # 解码输出
        generated_texts = []
        for output in outputs:
            text = self.tokenizer.decode(
                output,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            generated_texts.append(text)
        
        return generated_texts
    
    def save_model(self, save_path: str):
        """保存模型和分词器"""
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存模型和分词器
        self.model.save_pretrained(str(save_dir))
        self.tokenizer.save_pretrained(str(save_dir))
        
        # 保存配置
        config_path = save_dir / "t5_config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f)
        
        print(f"✅ 模型已保存到: {save_dir}")