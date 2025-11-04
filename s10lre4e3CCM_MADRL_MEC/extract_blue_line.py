import numpy as np
from PIL import Image
from scipy import interpolate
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

img_h, img_w = img_array.shape[:2]
mid_x = img_w // 2

margin_top = int(img_h * 0.08)
margin_bottom = int(img_h * 0.12)
margin_left = int(img_w * 0.09 / 2)
margin_right = int(img_w * 0.02 / 2)

left_plot = {
    'bbox': (margin_left, margin_top, mid_x - margin_right, img_h - margin_bottom),
    'x_range': (0, 5000),
    'y_range': (-4.5, 1.5)
}

right_plot = {
    'bbox': (mid_x + margin_left, margin_top, img_w - margin_right, img_h - margin_bottom),
    'x_range': (0, 5000),
    'y_range': (0.11, 0.155)
}

# 蓝色 - VESTA-MADDRL
blue_color = [31, 119, 180]

# 提取左图数据（Training Reward）
print("\n提取 VESTA-MADDRL Training Reward 数据...")
x1, y1, x2, y2 = left_plot['bbox']
subplot_img = img_array[y1:y2, x1:x2]

points = extract_color_pixels(subplot_img, blue_color, tolerance=60)
if points is not None and len(points) > 100:
    x_data, y_data = pixels_to_data(
        points, 
        (0, x2-x1, 0, y2-y1),
        left_plot['x_range'],
        left_plot['y_range']
    )
    y_uniform = interpolate_to_uniform(x_data, y_data, 5000)
    
    if y_uniform is not None:
        os.makedirs('./CSV/Training_Reward', exist_ok=True)
        output_file = './CSV/Training_Reward/VESTA_MADDRL0.csv'
        np.savetxt(output_file, y_uniform, fmt='%.18e')
        print(f"  ✓ 提取成功: {len(y_uniform)} points -> {output_file}")
    else:
        print(f"  ✗ 插值失败")
else:
    print(f"  ✗ 未找到足够的像素点")

# 提取右图数据（Service Coverage）
print("\n提取 VESTA-MADDRL Service Coverage 数据...")
x1, y1, x2, y2 = right_plot['bbox']
subplot_img = img_array[y1:y2, x1:x2]

points = extract_color_pixels(subplot_img, blue_color, tolerance=60)
if points is not None and len(points) > 100:
    x_data, y_data = pixels_to_data(
        points,
        (0, x2-x1, 0, y2-y1),
        right_plot['x_range'],
        right_plot['y_range']
    )
    y_uniform = interpolate_to_uniform(x_data, y_data, 5000)
    
    if y_uniform is not None:
        os.makedirs('./CSV/Service_Coverage', exist_ok=True)
        output_file = './CSV/Service_Coverage/VESTA_MADDRL0.csv'
        np.savetxt(output_file, y_uniform, fmt='%.18e')
        print(f"  ✓ 提取成功: {len(y_uniform)} points -> {output_file}")
    else:
        print(f"  ✗ 插值失败")
else:
    print(f"  ✗ 未找到足够的像素点")

print("\n蓝色线提取完成！")

