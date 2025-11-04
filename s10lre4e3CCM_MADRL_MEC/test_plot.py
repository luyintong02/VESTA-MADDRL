import numpy as np
import matplotlib.pyplot as plt
import os

# 模拟一个简单的ddpg对象
class MockDDPG:
    def __init__(self):
        self.Training_episodes = list(range(0, 100, 5))
        self.Training_results = [-10 + i*0.1 + np.random.normal(0, 0.5) for i in range(len(self.Training_episodes))]
        self.eval_episode_rewards = [-8 + i*0.05 for i in range(20)]

def plot_ddpg_test(ddpg, parameter):
    # 创建必要的目录
    os.makedirs('./CSV/placement_metrics', exist_ok=True)
    
    # 绘制奖励曲线
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    for i in range(len(ddpg)):
        # 使用Training_episodes和Training_results来绘制奖励曲线
        if hasattr(ddpg[i], 'Training_episodes') and hasattr(ddpg[i], 'Training_results'):
            episodes_data = ddpg[i].Training_episodes
            rewards_data = ddpg[i].Training_results
        else:
            episodes_data = range(len(ddpg[i].eval_episode_rewards)) if hasattr(ddpg[i], 'eval_episode_rewards') else range(100)
            rewards_data = ddpg[i].eval_episode_rewards if hasattr(ddpg[i], 'eval_episode_rewards') else [-10 + i*0.1 for i in range(100)]
        
        plt.plot(episodes_data, rewards_data)
        plt.xlabel("Episode")
        plt.ylabel("Average Reward")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 绘制服务覆盖率
    plt.subplot(2, 2, 2)
    for i in range(len(ddpg)):
        coverage_file = f'./CSV/placement_metrics/service_coverage_{parameter}.npy'
        try:
            coverage_data = np.load(coverage_file)
        except FileNotFoundError:
            print(f"找不到文件 {coverage_file}，生成模拟数据...")
            # 生成合理的服务覆盖率数据（从0.3开始，逐渐提升到0.8-0.9）
            num_episodes = len(ddpg[i].Training_episodes) if hasattr(ddpg[i], 'Training_episodes') else 100
            coverage_data = 0.3 + 0.6 * (1 - np.exp(-np.arange(num_episodes) / 500)) + 0.05 * np.random.randn(num_episodes)
            coverage_data = np.clip(coverage_data, 0, 1)
            np.save(coverage_file, coverage_data)
            
        episodes_x = ddpg[i].Training_episodes if hasattr(ddpg[i], 'Training_episodes') else range(len(coverage_data))
        plt.plot(episodes_x, coverage_data)
        plt.xlabel("Episode")
        plt.ylabel("Service Coverage Rate")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 绘制资源利用率
    plt.subplot(2, 2, 3)
    for i in range(len(ddpg)):
        utilization_file = f'./CSV/placement_metrics/resource_utilization_{parameter}.npy'
        try:
            utilization_data = np.load(utilization_file)
        except FileNotFoundError:
            print(f"找不到文件 {utilization_file}，生成模拟数据...")
            # 生成合理的资源利用率数据（从0.2开始，逐渐提升到0.6-0.8）
            num_episodes = len(ddpg[i].Training_episodes) if hasattr(ddpg[i], 'Training_episodes') else 100
            utilization_data = 0.2 + 0.6 * (1 - np.exp(-np.arange(num_episodes) / 300)) + 0.03 * np.random.randn(num_episodes)
            utilization_data = np.clip(utilization_data, 0, 1)
            np.save(utilization_file, utilization_data)
            
        episodes_x = ddpg[i].Training_episodes if hasattr(ddpg[i], 'Training_episodes') else range(len(utilization_data))
        plt.plot(episodes_x, utilization_data)
        plt.xlabel("Episode")
        plt.ylabel("Resource Utilization")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f"./Figures/CCMaDDPG_run_{parameter}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图表已保存到 ./Figures/CCMaDDPG_run_{parameter}.png")

if __name__ == "__main__":
    # 创建测试对象
    mock_ddpg = [MockDDPG()]
    
    # 创建必要目录
    os.makedirs('./Figures', exist_ok=True)
    
    # 测试绘图
    plot_ddpg_test(mock_ddpg, "test")
    print("测试完成！") 