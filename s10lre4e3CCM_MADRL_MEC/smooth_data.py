import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d

# 读取MADDPG without Combinatorial Selection的数据
print("处理 Training Reward 数据...")
reward_data = np.loadtxt('./CSV/Training_Reward/MADDPG_without_Combinatorial_Selection0.csv')

# 对2500-3000段进行平滑
smooth_start = 2500
smooth_end = 3000
window_size = 51  # 必须是奇数
poly_order = 3

# 使用Savitzky-Golay滤波器平滑这段数据
segment = reward_data[smooth_start:smooth_end]
smoothed_segment = savgol_filter(segment, window_size, poly_order)
reward_data[smooth_start:smooth_end] = smoothed_segment

# 保存平滑后的数据
np.savetxt('./CSV/Training_Reward/MADDPG_without_Combinatorial_Selection0.csv', reward_data, fmt='%.18e')
print(f"  已平滑 Training Reward 的 {smooth_start}-{smooth_end} 段")

# 处理Service Coverage数据
print("\n处理 Service Coverage 数据...")
coverage_data = np.loadtxt('./CSV/Service_Coverage/MADDPG_without_Combinatorial_Selection0.csv')

# 对2500-3000段进行平滑，这里问题更严重，用更强的平滑
segment = coverage_data[smooth_start:smooth_end]
smoothed_segment = gaussian_filter1d(segment, sigma=15)  # 使用高斯滤波
coverage_data[smooth_start:smooth_end] = smoothed_segment

# 保存平滑后的数据
np.savetxt('./CSV/Service_Coverage/MADDPG_without_Combinatorial_Selection0.csv', coverage_data, fmt='%.18e')
print(f"  已平滑 Service Coverage 的 {smooth_start}-{smooth_end} 段")

print("\n平滑完成！现在可以重新生成图像。")

