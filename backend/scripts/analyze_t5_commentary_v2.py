#!/usr/bin/env python3
"""
T5解说生成分析工具 - 查看当前解说质量 (参数修复版)
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.core.integration.sports_commentator_final import SportsCommentatorFinal
import json

def test_commentary_scenarios():
    """测试不同场景的解说生成"""
    
    print("🎯 加载T5解说模型...")
    commentator = SportsCommentatorFinal()
    
    # 测试场景1: 进球
    print("\n🏀 场景1: 进球")
    context = {
        "action": "进球",
        "player": "詹姆斯",
        "team": "湖人",
        "number": 23,
        "score": "45-42",
        "quarter": "第3节"
    }
    commentary = commentator.generate_commentary(context=context)
    print(f"  解说: {commentary}")
    
    # 测试场景2: 抢断
    print("\n🔒 场景2: 抢断")
    context = {
        "action": "抢断",
        "player": "库里",
        "team": "勇士",
        "number": 30,
        "score": "32-35",
        "quarter": "第2节"
    }
    commentary = commentator.generate_commentary(context=context)
    print(f"  解说: {commentary}")
    
    # 测试场景3: 三分
    print("\n🎯 场景3: 三分")
    context = {
        "action": "三分",
        "player": "杜兰特",
        "team": "篮网",
        "number": 7,
        "score": "78-75",
        "quarter": "第4节"
    }
    commentary = commentator.generate_commentary(context=context)
    print(f"  解说: {commentary}")
    
    # 测试场景4: 扣篮
    print("\n💪 场景4: 扣篮")
    context = {
        "action": "扣篮",
        "player": "字母哥",
        "team": "雄鹿",
        "number": 34,
        "score": "65-63",
        "quarter": "第3节"
    }
    commentary = commentator.generate_commentary(context=context)
    print(f"  解说: {commentary}")
    
    # 测试场景5: 盖帽
    print("\n🛡️ 场景5: 盖帽")
    context = {
        "action": "盖帽",
        "player": "巴特勒",
        "team": "热火",
        "number": 22,
        "score": "55-58",
        "quarter": "第4节"
    }
    commentary = commentator.generate_commentary(context=context)
    print(f"  解说: {commentary}")
    
    # 测试场景6: 无球员信息
    print("\n📢 场景6: 犯规")
    context = {
        "action": "犯规",
        "score": "88-85",
        "quarter": "第4节"
    }
    commentary = commentator.generate_commentary(context=context)
    print(f"  解说: {commentary}")

if __name__ == "__main__":
    test_commentary_scenarios()
