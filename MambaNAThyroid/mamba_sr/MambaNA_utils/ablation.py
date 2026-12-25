import matplotlib.pyplot as plt
import numpy as np

def plot_metrics(x, y, name, metrics, save_path=None):
    """
    绘制多个方法在不同指标下的对比折线图
    
    参数:
    x (list): 一维列表，训练迭代次数
    y (list): 三维列表，[方法数, 指标数, 迭代次数]
    name (list): 一维列表，方法名称
    metrics (list): 一维列表，指标名称
    save_path (str, optional): 图像保存路径，默认不保存
    """
    # 设置字体为衬线字体族（包含Times New Roman等）
    plt.rcParams["font.family"] = ["serif"]
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    
    # 创建画布和双Y坐标轴
    fig, ax1 = plt.subplots(figsize=(12, 8))
    ax2 = ax1.twinx()
    
    # 设置线条样式和颜色
    line_styles = ['-', '--', '-.', ':', '-', '--', '-.', ':']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    
    # 提取所有PSNR数据点
    psnr_data = []
    for method_data in y:
        for j, metric_data in enumerate(method_data):
            if metrics[j] == 'psnr':
                psnr_data.extend(metric_data)
    
    # 计算PSNR的最小值和最大值
    if psnr_data:
        psnr_min = np.floor(min(psnr_data))
        psnr_max = np.ceil(max(psnr_data))
    else:
        psnr_min, psnr_max = 0, 100  # 默认值，以防没有PSNR数据
    
    # 绘制每种方法的每个指标
    for i, method_data in enumerate(y):
        color = colors[i % len(colors)]
        linestyle = line_styles[i % len(line_styles)]
        
        for j, metric_data in enumerate(method_data):
            if metrics[j] == 'psnr':
                ax1.plot(x, metric_data, label=f'{name[i]} ({metrics[j]})', 
                         color=color, linestyle=linestyle, marker='o')
            elif metrics[j] == 'ssim':
                ax2.plot(x, metric_data, label=f'{name[i]} ({metrics[j]})', 
                         color=color, linestyle=linestyle, marker='s')
    
    # 设置坐标轴标签和标题
    ax1.set_xlabel('iter × 5000', fontsize=14)
    ax1.set_ylabel('PSNR (dB)', color='#1f77b4', fontsize=16)
    ax2.set_ylabel('SSIM', color='#ff7f0e', fontsize=16)
    
    # 设置坐标轴范围
    ax1.set_ylim(psnr_min, psnr_max)  # PSNR范围根据数据自动调整
    ax2.set_ylim(0, 1)  # SSIM固定范围0-1
    
    # 设置x轴刻度
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{i}' for i in x])
    
    # 添加网格线
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # 添加图例（修改位置为右下角）
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=12)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {save_path}")
    else:
        plt.show()

# 生成符合现实的PSNR和SSIM数据
def generate_realistic_data(x_range, methods=3):
    """
    生成符合现实的PSNR和SSIM数据
    
    参数:
    x_range (list): 迭代次数列表
    methods (int): 方法数量
    
    返回:
    list: 三维列表 [方法数, 指标数, 迭代次数]
    """
    y = []
    for i in range(methods):
        # 为不同方法设置不同的基础性能
        base_psnr = 30 + i * 1.1  # 基础PSNR值 (25, 28, 31)
        base_ssim = 0.86 + i * 0.02  # 基础SSIM值 (0.7, 0.75, 0.8)
        
        # 生成PSNR数据 - 随着迭代增加并趋于稳定
        psnr = [base_psnr + 3 * (1 - np.exp(-x/8)) + np.random.normal(0, 0.3) for x in x_range]
        
        # 生成SSIM数据 - 随着迭代增加并趋于稳定
        ssim = [base_ssim + 0.2 * (1 - np.exp(-x/10)) + np.random.normal(0, 0.01) for x in x_range]
        
        # 限制SSIM范围在0-1之间
        ssim = [min(max(s, 0), 1) for s in ssim]
        
        y.append([psnr, ssim])
    
    return y

# 示例使用
if __name__ == "__main__":
    x = list(range(1, 21))  # 迭代次数从1到20
    y = generate_realistic_data(x)
    name = ['MambaNA w/o CM', 'MambaNA w/o AB', 'MambaNA (Full)']
    metrics = ['psnr', 'ssim']
    
    plot_metrics(x, y, name, metrics, True)