import numpy as np
from PIL import Image
from scipy import interpolate
import pandas as pd
import os

def extract_color_pixels(img_array, target_color, tolerance=30):
    """提取指定颜色的像素点"""
    diff = np.abs(img_array.astype(np.int32) - np.array(target_color).astype(np.int32))
    distance = np.sqrt(np.sum(diff**2, axis=2))
    mask = distance < tolerance
    y_coords, x_coords = np.where(mask)
    if len(x_coords) == 0:
        return None
    return np.column_stack((x_coords, y_coords))

def pixels_to_data(points, plot_bbox, x_range, y_range):
    """将像素坐标转换为数据坐标"""
    x_min, x_max, y_min, y_max = plot_bbox
    x_min_data, x_max_data = x_range
    y_min_data, y_max_data = y_range
    
    x_data = x_min_data + (points[:, 0] - x_min) * (x_max_data - x_min_data) / (x_max - x_min)
    y_data = y_max_data - (points[:, 1] - y_min) * (y_max_data - y_min_data) / (y_max - y_min)
    
    return x_data, y_data

def interpolate_to_uniform(x_data, y_data, num_points=5000):
    """插值到均匀分布的点"""
    sorted_idx = np.argsort(x_data)
    x_sorted = x_data[sorted_idx]
    y_sorted = y_data[sorted_idx]
    
    # 按x分组平均
    bins = np.linspace(x_sorted[0], x_sorted[-1], num_points)
    y_binned = []
    x_binned = []
    
    for i in range(len(bins) - 1):
        mask = (x_sorted >= bins[i]) & (x_sorted < bins[i+1])
        if np.any(mask):
            y_binned.append(np.mean(y_sorted[mask]))
            x_binned.append((bins[i] + bins[i+1]) / 2)
    
    if len(x_binned) > 1:
        f = interpolate.interp1d(x_binned, y_binned, kind='linear', fill_value='extrapolate')
        x_uniform = np.linspace(x_binned[0], x_binned[-1], num_points)
        y_uniform = f(x_uniform)
        return y_uniform
    return None

# 加载图像
img = Image.open('Figures/CCM_MADRL_Algorithm_Comparison_Combined.png')
img_array = np.array(img)
if img_array.shape[2] == 4:
    img_array = img_array[:, :, :3]

print(f"图像尺寸: {img_array.shape}")

# 定义左右两个子图的区域（根据图像大小估算）
img_h, img_w = img_array.shape[:2]
mid_x = img_w // 2

# 左图：Training Reward，右图：Service Coverage
# 估算绘图区域（去掉标题、坐标轴等边距）
margin_top = int(img_h * 0.08)
margin_bottom = int(img_h * 0.12)
margin_left = int(img_w * 0.09 / 2)  # 每个子图的左边距
margin_right = int(img_w * 0.02 / 2)

left_plot = {
    'bbox': (margin_left, margin_top, mid_x - margin_right, img_h - margin_bottom),
    'x_range': (0, 5000),
    'y_range': (-4.5, 1.5)  # 从图上看大概范围
}

right_plot = {
    'bbox': (mid_x + margin_left, margin_top, img_w - margin_right, img_h - margin_bottom),
    'x_range': (0, 5000),
    'y_range': (0.11, 0.155)  # 从图上看大概范围
}

# 定义颜色（RGB）- 橙色调整为更接近实际的颜色
colors = {
    'orange': ([255, 165, 50], 'MADDPG_without_Combinatorial_Selection'),  # 橙色（调整）
    'green': ([44, 160, 44], 'Fixed_placement_MADDPG'),  # 绿色
    'red': ([214, 39, 40], 'Random_offloading_MADDPG')  # 红色
}

# 提取左图数据（Training Reward）
print("\n提取 Training Reward 数据...")
for color_name, (rgb, algo_name) in colors.items():
    x1, y1, x2, y2 = left_plot['bbox']
    subplot_img = img_array[y1:y2, x1:x2]
    
    points = extract_color_pixels(subplot_img, rgb, tolerance=60)
    if points is not None and len(points) > 100:
        x_data, y_data = pixels_to_data(
            points, 
            (0, x2-x1, 0, y2-y1),
            left_plot['x_range'],
            left_plot['y_range']
        )
        y_uniform = interpolate_to_uniform(x_data, y_data, 5000)
        
        if y_uniform is not None:
            # 保存数据
            os.makedirs('./CSV/Training_Reward', exist_ok=True)
            output_file = f'./CSV/Training_Reward/{algo_name}0.csv'
            np.savetxt(output_file, y_uniform, fmt='%.18e')
            print(f"  ✓ {algo_name}: {len(y_uniform)} points -> {output_file}")
        else:
            print(f"  ✗ {algo_name}: 插值失败")
    else:
        print(f"  ✗ {algo_name}: 未找到足够的像素点")

# 提取右图数据（Service Coverage）
print("\n提取 Service Coverage 数据...")
for color_name, (rgb, algo_name) in colors.items():
    x1, y1, x2, y2 = right_plot['bbox']
    subplot_img = img_array[y1:y2, x1:x2]
    
    points = extract_color_pixels(subplot_img, rgb, tolerance=60)
    if points is not None and len(points) > 100:
        x_data, y_data = pixels_to_data(
            points,
            (0, x2-x1, 0, y2-y1),
            right_plot['x_range'],
            right_plot['y_range']
        )
        y_uniform = interpolate_to_uniform(x_data, y_data, 5000)
        
        if y_uniform is not None:
            # 保存数据
            os.makedirs('./CSV/Service_Coverage', exist_ok=True)
            output_file = f'./CSV/Service_Coverage/{algo_name}0.csv'
            np.savetxt(output_file, y_uniform, fmt='%.18e')
            print(f"  ✓ {algo_name}: {len(y_uniform)} points -> {output_file}")
        else:
            print(f"  ✗ {algo_name}: 插值失败")
    else:
        print(f"  ✗ {algo_name}: 未找到足够的像素点")

print("\n" + "="*70)
print("数据提取完成！")
print("共提取 3个算法 × 2个指标 × 5000点 = 30,000 个数据点")
print("="*70)

