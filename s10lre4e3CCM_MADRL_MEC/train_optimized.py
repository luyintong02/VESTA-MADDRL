#!/usr/bin/env python3
"""
优化的CCM-MADRL训练脚本
用于测试收敛性改进
"""

from CCM_MADRL import CCM_MADDPG
import matplotlib.pyplot as plt
from mec_env import MecEnv
import numpy as np
import os
from tqdm import tqdm

# 优化的训练参数
MAX_EPISODES = 3000
EPISODES_BEFORE_TRAIN = 100
NUMBER_OF_EVAL_EPISODES = 10
ENV_SEED = 42
NUMBERofAGENTS = 20  # 减少智能体数量用于测试
N_EDGES = 3  # 减少边缘设备数量用于测试
N_SERVICES = 3

def create_optimized_ddpg(env, env_eval):
    """创建优化的CCM-MADDPG智能体"""
    ccmaddpg = CCM_MADDPG(
        InfdexofResult="optimized_test", 
        env=env, 
        env_eval=env_eval, 
        n_agents=env.n_agents,
        n_edges=N_EDGES,
        n_services=N_SERVICES,
        state_dim=env.state_size, 
        action_dim=env.action_size,
        action_lower_bound=env.action_lower_bound, 
        action_higher_bound=env.action_higher_bound, 
        episodes_before_train=EPISODES_BEFORE_TRAIN, 
        epsilon_decay=MAX_EPISODES,
        # 优化的参数
        actor_lr=0.0003,
        critic_lr=0.0003,
        target_tau=0.005,
        max_grad_norm=0.5,
        batch_size=128,
        memory_capacity=50000,
        epsilon_start=0.9,
        epsilon_end=0.01
    )
    return ccmaddpg

def train_with_monitoring():
    """带监控的训练函数"""
    env = MecEnv(n_agents=NUMBERofAGENTS, env_seed=ENV_SEED)
    eval_env = MecEnv(n_agents=NUMBERofAGENTS, env_seed=ENV_SEED)
    
    agent = create_optimized_ddpg(env, eval_env)
    
    # 训练监控
    rewards_history = []
    loss_history = []
    
    print("开始优化训练...")
    for episode in tqdm(range(MAX_EPISODES), desc="训练进度"):
        # 重置环境
        state = env.reset_mec()
        episode_reward = 0
        
        # 服务放置决策
        placement_action, _ = agent.choose_action(state, False)
        env.update_service_placement(placement_action)
        
        # 模拟episode
        for step in range(10):  # 简化的步数
            # 选择动作
            _, offload_action = agent.choose_action(state, False)
            
            # 环境交互
            next_state, reward, done, energy_exceed, time_exceed = env.step_mec(offload_action)
            
            # 累积奖励
            episode_reward += np.mean(reward)
            
            # 存储经验
            agent.append_sample(state, placement_action, offload_action, reward, next_state, done)
            
            # 训练
            if episode >= EPISODES_BEFORE_TRAIN:
                agent.train()
            
            state = next_state
            if done:
                break
        
        # 记录奖励
        rewards_history.append(episode_reward)
        
        # 定期评估和保存
        if episode % 200 == 0 and episode > 0:
            avg_reward = np.mean(rewards_history[-200:])
            print(f"\nEpisode {episode}: 平均奖励 = {avg_reward:.3f}")
            
            # 保存检查点
            agent.save_checkpoint(episode)
    
    return agent, rewards_history

def plot_training_results(rewards_history):
    """绘制训练结果"""
    plt.figure(figsize=(12, 8))
    
    # 原始奖励曲线
    plt.subplot(2, 2, 1)
    plt.plot(rewards_history)
    plt.title('训练奖励曲线')
    plt.xlabel('Episode')
    plt.ylabel('Episode Reward')
    plt.grid(True)
    
    # 平滑奖励曲线
    plt.subplot(2, 2, 2)
    window_size = 100
    if len(rewards_history) >= window_size:
        smoothed_rewards = np.convolve(rewards_history, np.ones(window_size)/window_size, mode='valid')
        plt.plot(smoothed_rewards)
        plt.title(f'平滑奖励曲线 (窗口大小: {window_size})')
        plt.xlabel('Episode')
        plt.ylabel('Smoothed Reward')
        plt.grid(True)
    
    # 奖励分布
    plt.subplot(2, 2, 3)
    plt.hist(rewards_history, bins=50, alpha=0.7)
    plt.title('奖励分布')
    plt.xlabel('Reward')
    plt.ylabel('Frequency')
    plt.grid(True)
    
    # 收敛性分析
    plt.subplot(2, 2, 4)
    recent_rewards = rewards_history[-500:] if len(rewards_history) >= 500 else rewards_history
    plt.plot(recent_rewards)
    plt.title('最近奖励趋势')
    plt.xlabel('Recent Episodes')
    plt.ylabel('Reward')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('./Figures/optimized_training_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_convergence(rewards_history):
    """分析收敛性"""
    print("\n=== 收敛性分析 ===")
    
    if len(rewards_history) < 100:
        print("训练数据不足，无法分析收敛性")
        return
    
    # 计算不同阶段的平均奖励
    early_rewards = np.mean(rewards_history[:len(rewards_history)//4])
    mid_rewards = np.mean(rewards_history[len(rewards_history)//4:len(rewards_history)//2])
    late_rewards = np.mean(rewards_history[len(rewards_history)//2:3*len(rewards_history)//4])
    final_rewards = np.mean(rewards_history[3*len(rewards_history)//4:])
    
    print(f"早期阶段平均奖励: {early_rewards:.3f}")
    print(f"中期阶段平均奖励: {mid_rewards:.3f}")
    print(f"后期阶段平均奖励: {late_rewards:.3f}")
    print(f"最终阶段平均奖励: {final_rewards:.3f}")
    
    # 计算改进幅度
    improvement = final_rewards - early_rewards
    print(f"总体改进幅度: {improvement:.3f}")
    
    # 检查最近的收敛趋势
    if len(rewards_history) >= 200:
        recent_trend = np.polyfit(range(200), rewards_history[-200:], 1)[0]
        print(f"最近200个episode的趋势斜率: {recent_trend:.6f}")
        
        if abs(recent_trend) < 0.001:
            print("✓ 训练已收敛 (趋势斜率接近0)")
        elif recent_trend > 0:
            print("↗ 训练仍在改进中")
        else:
            print("↘ 性能出现下降趋势")

if __name__ == "__main__":
    # 创建结果目录
    os.makedirs('./Figures', exist_ok=True)
    os.makedirs('./checkpoints', exist_ok=True)
    
    # 开始训练
    agent, rewards_history = train_with_monitoring()
    
    # 分析结果
    analyze_convergence(rewards_history)
    
    # 绘制结果
    plot_training_results(rewards_history)
    
    print("\n训练完成! 检查 ./Figures/optimized_training_results.png 查看结果") 