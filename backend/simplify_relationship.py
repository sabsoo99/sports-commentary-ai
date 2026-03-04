with open('app/models/video_task.py', 'r') as f:
    lines = f.readlines()

# 找到relationship行（第57行）
for i, line in enumerate(lines):
    if 'analysis = relationship' in line:
        # 简化为更基本的定义
        lines[i] = '    analysis = relationship("VideoAnalysis", uselist=False, cascade="all, delete-orphan")\n'
        break

with open('app/models/video_task.py', 'w') as f:
    f.writelines(lines)

print("✅ relationship简化完成")
