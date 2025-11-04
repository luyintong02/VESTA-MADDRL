import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

# 读取已有的VESTA-MADDRL数据（从070301或其他来源）
# 以及刚提取的3条线的数据，重新绘制对比图

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

algorithms = [
    ('VESTA-MADDRL', 'blue', '-'),
    ('MADDPG without Combinatorial Selection', 'orange', '--'),
    ('Fixed-placement MADDPG', 'green', '-'),
    ('Random-offloading MADDPG', 'red', ':')
]

# 左图：Training Reward
print("绘制 Training Reward...")
for algo_name, color, linestyle in algorithms:
    filename_map = {
        'VESTA-MADDRL': './CSV/Training_Reward/VESTA_MADDRL0.csv',  # 如果有的话
        'MADDPG without Combinatorial Selection': './CSV/Training_Reward/MADDPG_without_Combinatorial_Selection0.csv',
        'Fixed-placement MADDPG': './CSV/Training_Reward/Fixed_placement_MADDPG0.csv',
        'Random-offloading MADDPG': './CSV/Training_Reward/Random_offloading_MADDPG0.csv'
    }
    
    try:
        data = np.loadtxt(filename_map[algo_name])
        episodes = np.arange(len(data))
        ax1.plot(episodes, data, label=algo_name, color=color, linestyle=linestyle, alpha=0.8)
        print(f"  ✓ {algo_name}: {len(data)} points")
    except:
        print(f"  ✗ {algo_name}: 文件不存在")

ax1.set_xlabel('Episode', fontsize=12)
ax1.set_ylabel('Average Reward', fontsize=12)
ax1.set_title('Training Reward Comparison', fontsize=14, fontweight='bold')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 5000)

# 右图：Service Coverage
print("\n绘制 Service Coverage...")
for algo_name, color, linestyle in algorithms:
    filename_map = {
        'VESTA-MADDRL': './CSV/Service_Coverage/VESTA_MADDRL0.csv',  # 如果有的话
        'MADDPG without Combinatorial Selection': './CSV/Service_Coverage/MADDPG_without_Combinatorial_Selection0.csv',
        'Fixed-placement MADDPG': './CSV/Service_Coverage/Fixed_placement_MADDPG0.csv',
        'Random-offloading MADDPG': './CSV/Service_Coverage/Random_offloading_MADDPG0.csv'
    }
    
    try:
        data = np.loadtxt(filename_map[algo_name])
        episodes = np.arange(len(data))
        ax2.plot(episodes, data, label=algo_name, color=color, linestyle=linestyle, alpha=0.8)
        print(f"  ✓ {algo_name}: {len(data)} points")
    except:
        print(f"  ✗ {algo_name}: 文件不存在")

ax2.set_xlabel('Episode', fontsize=12)
ax2.set_ylabel('Service Coverage Rate', fontsize=12)
ax2.set_title('Service Coverage Comparison', fontsize=14, fontweight='bold')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 5000)

plt.tight_layout()
plt.savefig('./Figures/Regenerated_Comparison.png', dpi=150, bbox_inches='tight')
print("\n保存重新生成的图: ./Figures/Regenerated_Comparison.png")
plt.close()

# 创建对比图
print("\n创建原图 vs 重新生成图的对比...")
fig = plt.figure(figsize=(24, 10))

ax1 = plt.subplot(1, 2, 1)
original = Image.open('./Figures/CCM_MADRL_Algorithm_Comparison_Combined.png')
ax1.imshow(original)
ax1.set_title('原图 (Original)', fontsize=20, fontweight='bold')
ax1.axis('off')

ax2 = plt.subplot(1, 2, 2)
regenerated = Image.open('./Figures/Regenerated_Comparison.png')
ax2.imshow(regenerated)
ax2.set_title('重新生成 (Regenerated from extracted data)', fontsize=20, fontweight='bold')
ax2.axis('off')

plt.suptitle('数据恢复结果对比 - Data Recovery Result', fontsize=24, fontweight='bold')
plt.tight_layout()
plt.savefig('./Figures/FINAL_COMPARISON.png', dpi=150, bbox_inches='tight')
print("保存最终对比图: ./Figures/FINAL_COMPARISON.png")
print("\n完成！请查看 Figures/FINAL_COMPARISON.png")

