#!/usr/bin/env python3
"""
T5解说生成分析工具 - 查看当前解说质量 (修复版)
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
    commentary = commentator.generate_commentary(
        action_type="进球",
        player_info={"team": "湖人", "player_number": 23, "player_name": "詹姆斯"},
        context={"score": "45-42", "quarter": "第3节"}
    )
    print(f"  解说: {commentary}")
    
    # 测试场景2: 抢断
    print("\n🔒 场景2: 抢断")
    commentary = commentator.generate_commentary(
        action_type="抢断",
        player_info={"team": "勇士", "player_number": 30, "player_name": "库里"},
        context={"score": "32-35", "quarter": "第2节"}
    )
    print(f"  解说: {commentary}")
    
    # 测试场景3: 三分
    print("\n🎯 场景3: 三分")
    commentary = commentator.generate_commentary(
        action_type="三分",
        player_info={"team": "篮网", "player_number": 7, "player_name": "杜兰特"},
        context={"score": "78-75", "quarter": "第4节"}
    )
    print(f"  解说: {commentary}")
    
    # 测试场景4: 扣篮
    print("\n💪 场景4: 扣篮")
    commentary = commentator.generate_commentary(
        action_type="扣篮",
        player_info={"team": "雄鹿", "player_number": 34, "player_name": "字母哥"},
        context={"score": "65-63", "quarter": "第3节"}
    )
    print(f"  解说: {commentary}")
    
    # 测试场景5: 防守
    print("\n🛡️ 场景5: 防守")
    commentary = commentator.generate_commentary(
        action_type="盖帽",
        player_info={"team": "热火", "player_number": 22, "player_name": "巴特勒"},
        context={"score": "55-58", "quarter": "第4节"}
    )
    print(f"  解说: {commentary}")
    
    # 测试场景6: 无球员信息
    print("\n📢 场景6: 无球员信息")
    commentary = commentator.generate_commentary(
        action_type="犯规",
        player_info={},
        context={"score": "88-85", "quarter": "第4节"}
    )
    print(f"  解说: {commentary}")

if __name__ == "__main__":
    test_commentary_scenarios()
