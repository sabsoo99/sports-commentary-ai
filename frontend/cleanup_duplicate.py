with open('lib/screens/home_screen.dart', 'r') as f:
    content = f.read()

# 移除重复的progress声明和setState调用
lines = content.split('\n')
output = []
i = 0
while i < len(lines):
    # 检查是否有重复的progress声明
    if "final progress = result['progress']" in lines[i] and i+1 < len(lines) and "final progress = result['progress']" in lines[i+1]:
        # 跳过第一个重复的
        i += 1
        continue
    # 检查是否有重复的setState调用
    if "setState(() {" in lines[i] and i+2 < len(lines) and "setState(() {" in lines[i+2]:
        # 跳过第一个setState块
        # 找到第一个setState块的结束
        j = i
        while j < len(lines) and "});" not in lines[j]:
            j += 1
        i = j + 1
        continue
    
    output.append(lines[i])
    i += 1

with open('lib/screens/home_screen.dart', 'w') as f:
    f.write('\n'.join(output))

print("✅ 重复代码清理完成！")
