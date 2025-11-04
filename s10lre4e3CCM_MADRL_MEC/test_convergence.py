#!/usr/bin/env python3
"""收敛性测试脚本"""

import numpy as np
import matplotlib.pyplot as plt
from CCM_MADRL import CCM_MADDPG
from mec_env import MecEnv

def test_convergence():
    """测试收敛性优化效果"""
    # 创建环境
    env = MecEnv(n_agents=10, env_seed=42)  # 减少智能体数量
    eval_env = MecEnv(n_agents=10, env_seed=42)
    
    # 创建智能体
    agent = CCM_MADDPG(
        InfdexofResult="convergence_test",
        env=env,
        env_eval=eval_env,
        n_agents=10,
        n_edges=3,
        n_services=3,
        state_dim=env.state_size,
        action_dim=env.action_size,
        action_lower_bound=env.action_lower_bound,
        action_higher_bound=env.action_higher_bound,
        episodes_before_train=50,
        epsilon_decay=1000
    )
    
    # 简单训练循环
    rewards = []
    for episode in range(200):
        state = env.reset_mec()
        episode_reward = 0
        
        for step in range(5):  # 简化步数
            placement_action, offload_action = agent.choose_action(state, False)
            next_state, reward, done, _, _ = env.step_mec(offload_action)
            episode_reward += np.mean(reward)
            
            if episode >= 50:
                agent.append_sample(state, placement_action, offload_action, reward, next_state, done)
                agent.train()
            
            state = next_state
            if done:
                break
        
        rewards.append(episode_reward)
        
        if episode % 50 == 0:
            print(f"Episode {episode}: 平均奖励 = {np.mean(rewards[-10:]):.3f}")
    
    # 绘制结果
    plt.figure(figsize=(10, 6))
    plt.plot(rewards)
    plt.title('收敛性测试结果')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.grid(True)
    plt.savefig('./Figures/convergence_test.png')
    plt.show()
    
    return rewards

if __name__ == "__main__":
    import os
    os.makedirs('./Figures', exist_ok=True)
    rewards = test_convergence()
    print(f"测试完成，最终平均奖励: {np.mean(rewards[-20:]):.3f}") 