#!/usr/bin/env python3
"""
T5模型微调脚本 - 篮球解说专用
"""

import os
import sys
import torch
import yaml
from pathlib import Path
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
import pandas as pd
import argparse

# 添加父目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from app.core.nlp.models.t5_model import T5CommentaryGenerator

def load_basketball_commentary_data(data_path: str):
    """
    加载篮球解说训练数据
    
    Args:
        data_path: 数据文件路径（csv或json）
    
    Returns:
        格式化的数据集
    """
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    elif data_path.endswith('.json'):
        df = pd.read_json(data_path)
    else:
        raise ValueError(f"不支持的文件格式: {data_path}")
    
    # 确保必要的列存在
    required_cols = ['prompt', 'commentary']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"数据文件缺少必要的列: {col}")
    
    # 格式化数据
    dataset = Dataset.from_pandas(df[['prompt', 'commentary']])
    
    print(f"📊 加载篮球解说数据:")
    print(f"  样本数量: {len(dataset)}")
    print(f"  示例prompt: {dataset[0]['prompt'][:100]}...")
    
    return dataset


def preprocess_function(examples, tokenizer, max_input_length=128, max_output_length=64):
    """预处理函数"""
    inputs = [f"basketball commentary: {p}" for p in examples['prompt']]
    targets = examples['commentary']
    
    model_inputs = tokenizer(
        inputs,
        max_length=max_input_length,
        truncation=True,
        padding=False
    )
    
    # 准备标签
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=max_output_length,
            truncation=True,
            padding=False
        )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def main():
    parser = argparse.ArgumentParser(description="T5模型微调")
    parser.add_argument('--data_path', type=str, required=True, help='训练数据路径')
    parser.add_argument('--config', type=str, default='app/core/nlp/models/t5_config.yaml', help='配置文件路径')
    parser.add_argument('--output_dir', type=str, default='app/core/nlp/models/t5_basketball_finetuned_v2', help='输出目录')
    parser.add_argument('--num_epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-5, help='学习率')
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 覆盖配置
    config['num_epochs'] = args.num_epochs
    config['batch_size'] = args.batch_size
    config['learning_rate'] = args.learning_rate
    
    print("🚀 开始T5模型微调...")
    print(f"  数据路径: {args.data_path}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  训练轮数: {args.num_epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  学习率: {args.learning_rate}")
    
    # 加载数据
    dataset = load_basketball_commentary_data(args.data_path)
    
    # 分割数据集
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split_dataset['train']
    eval_dataset = split_dataset['test']
    
    print(f"  训练集大小: {len(train_dataset)}")
    print(f"  验证集大小: {len(eval_dataset)}")
    
    # 加载模型和分词器
    model_name = config.get('model_name', 't5-small')
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    # 预处理数据集
    max_input_length = config.get('max_input_length', 128)
    max_output_length = config.get('max_output_length', 64)
    
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer, max_input_length, max_output_length),
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    eval_dataset = eval_dataset.map(
        lambda x: preprocess_function(x, tokenizer, max_input_length, max_output_length),
        batched=True,
        remove_columns=eval_dataset.column_names
    )
    
    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_steps=config.get('warmup_steps', 500),
        weight_decay=config.get('weight_decay', 0.01),
        logging_dir='./logs',
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=3,
        remove_unused_columns=False,
        report_to="none"
    )
    
    # 训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer
    )
    
    # 开始训练
    trainer.train()
    
    # 保存模型
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    
    # 保存配置
    with open(output_path / 't5_config.yaml', 'w') as f:
        yaml.dump(config, f)
    
    print(f"\n🎉 微调完成！模型已保存到: {output_path}")
    
    # 测试生成
    test_prompts = [
        "LeBron James drives to the basket",
        "Stephen Curry shoots a three-pointer",
        "Giannis Antetokounmpo blocks the shot"
    ]
    
    print("\n🧪 测试生成:")
    generator = T5CommentaryGenerator(model_path=str(output_path))
    
    for prompt in test_prompts:
        commentary = generator.generate(prompt)
        print(f"  Prompt: {prompt}")
        print(f"  Commentary: {commentary}\n")


if __name__ == "__main__":
    main()

