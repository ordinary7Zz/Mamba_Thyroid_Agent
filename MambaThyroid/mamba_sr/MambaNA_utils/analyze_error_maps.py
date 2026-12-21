import cv2
import numpy as np
import os
from pathlib import Path

# 误差图目录
error_maps_dir = '/mnt/wangbd8/workspace/MambaIRv2/MambaNA_utils/error_maps'

# 获取所有误差图文件
error_files = [f for f in os.listdir(error_maps_dir) if f.endswith('.png')]
error_files.sort()

# 分析每个误差图
results = []
print("误差图分析结果：")
print("-" * 60)
print("模型名称	平均误差值	最大误差值	最小误差值")
print("-" * 60)

for file in error_files:
    # 提取模型名称
    model_name = file.replace('error_map_', '').replace('.png', '')
    
    # 读取误差图
    error_map_path = os.path.join(error_maps_dir, file)
    error_map = cv2.imread(error_map_path, cv2.IMREAD_GRAYSCALE)
    
    if error_map is None:
        print(f"无法读取误差图：{file}")
        continue
    
    # 计算统计信息
    mean_error = np.mean(error_map)
    max_error = np.max(error_map)
    min_error = np.min(error_map)
    
    # 存储结果
    results.append((model_name, mean_error, max_error, min_error))
    
    # 打印结果
    print(f"{model_name}	{mean_error:.2f}		{max_error}		{min_error}")

print("-" * 60)

# 按平均误差排序（平均误差越小越好）
results.sort(key=lambda x: x[1])

# 输出最佳模型
print("\n模型性能排名（按平均误差从小到大）：")
for i, (model_name, mean_error, max_error, min_error) in enumerate(results, 1):
    print(f"{i}. {model_name} - 平均误差: {mean_error:.2f}")

# 分析最佳模型的优势
if results:
    best_model, best_mean, best_max, best_min = results[0]
    print(f"\n最佳模型: {best_model}")
    print(f"与最差模型相比，平均误差降低了: {(results[-1][1] - best_mean) / results[-1][1] * 100:.2f}%")
    
    # 检查误差图是否全部为黑色（可能存在问题）
    if best_mean == 0 and best_max == 0:
        print("警告: 最佳模型的误差图可能全部为黑色，这可能表示存在问题。")