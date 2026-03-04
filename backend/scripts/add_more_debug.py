#!/usr/bin/env python3
"""
添加更多调试信息到 parallel_action_processor.py
"""

import os

file_path = 'app/core/processors/parallel_action_processor.py'
backup_path = file_path + '.day29_debug'

print(f"🔧 添加调试信息: {file_path}")

# 创建备份
os.system(f"cp {file_path} {backup_path}")
print(f"✅ 备份创建: {backup_path}")

# 读取文件
with open(file_path, 'r') as f:
    lines = f.readlines()

# 在 _predict_batch 方法中添加调试输出
new_lines = []
in_predict_batch = False
for line in lines:
    if 'def _predict_batch' in line:
        in_predict_batch = True
        new_lines.append(line)
    elif in_predict_batch and 'try:' in line:
        new_lines.append(line)
        # 添加调试输出
        new_lines.append('            print(f"🔍 处理批次 {batch.batch_id}, 帧数: {len(batch.frames)}")\n')
        new_lines.append('            import time\n')
        new_lines.append('            start_time = time.time()\n')
    elif in_predict_batch and 'result = {' in line:
        new_lines.append('            elapsed = time.time() - start_time\n')
        new_lines.append('            print(f"✨ 批次 {batch.batch_id} 推理完成，耗时: {elapsed:.2f}s, 预测: {action_name} ({confidence:.1%})")\n')
        new_lines.append(line)
    elif in_predict_batch and 'return result' in line:
        new_lines.append(line)
        in_predict_batch = False
    else:
        new_lines.append(line)

# 写入文件
with open(file_path, 'w') as f:
    f.writelines(new_lines)

print("✅ 已添加调试信息")
print("✅ 修复完成！请重启后端服务")
