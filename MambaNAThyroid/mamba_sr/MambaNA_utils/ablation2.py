import matplotlib.pyplot as plt
import numpy as np
import os

def plot_metrics(x, y, name, metrics, save_path=None, psnr_range=None, ssim_range=None):
    """
    绘制多个方法在不同指标下的对比折线图
    """
    # 设置字体为衬线字体族（包含Times New Roman等）
    plt.rcParams["font.family"] = ["serif"]
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    # 创建画布和双Y坐标轴
    fig, ax1 = plt.subplots(figsize=(12, 8))
    ax2 = ax1.twinx()

    # 设置线条样式和颜色
    line_styles = ['-', '--', '-.', ':']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    # --- PSNR 范围处理 ---
    if psnr_range is None:
        psnr_data = []
        for method_data in y:
            psnr_data.extend(method_data[metrics.index('psnr')])
        if psnr_data:
            psnr_min, psnr_max = np.floor(min(psnr_data) - 0.5), np.ceil(max(psnr_data) + 0.5)
        else:
            psnr_min, psnr_max = 30, 40  # 默认值
    else:
        psnr_min, psnr_max = psnr_range

    # 绘制每种方法的每个指标
    for i, method_data in enumerate(y):
        color = colors[i % len(colors)]
        linestyle = line_styles[i % len(line_styles)]

        for j, metric_name in enumerate(metrics):
            metric_data = method_data[j]
            if metric_name == 'psnr':
                ax1.plot(x, metric_data, label=f'{name[i]} ({metric_name})',
                         color=color, linestyle=linestyle, marker='o', markersize=4)
            elif metric_name == 'ssim':
                ax2.plot(x, metric_data, label=f'{name[i]} ({metric_name})',
                         color=color, linestyle=linestyle, marker='s', markersize=4)

    # 设置坐标轴标签和标题
    ax1.set_xlabel('Training Epochs x 5000', fontsize=16)
    ax1.set_ylabel('PSNR (dB)', color='#1f77b4', fontsize=16)
    ax2.set_ylabel('SSIM', color='#ff7f0e', fontsize=16)

    # --- 应用坐标轴范围 ---
    ax1.set_ylim(psnr_min, psnr_max)
    if ssim_range is not None:
        ax2.set_ylim(ssim_range)
    else:
        ax2.set_ylim(0.8, 1.0)

    # 设置刻度字体大小
    ax1.tick_params(axis='both', which='major', labelsize=12)
    ax2.tick_params(axis='y', which='major', labelsize=12)

    # 添加网格线
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 添加图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=12)

    # 调整布局
    plt.tight_layout()

    # 保存图像或显示
    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {os.path.abspath(save_path)}")
    else:
        plt.show()

# --- 数据准备 ---

# 原始数据
raw_NoNAMS = {'psnr': [33.62372647305694, 34.70000448670359, 35.22785433212889, 35.39932728718466, 34.73485547055906, 35.425892228336004, 33.704414771759616, 34.9322974937052, 34.56585255108146, 35.57682316028441, 34.99791839177347, 35.416888892863206, 35.95247952426873, 35.95786264059818, 35.942358000068836, 36.03760528401802, 36.07302663272055, 36.02484441642849, 36.14690365483766, 36.15169431156766, 36.12788336670305, 36.139990938502535, 36.1686556550364, 36.17766344352285], 'ssim': [0.9120566651737121, 0.8543416811918516, 0.9286557425930403, 0.923411020874468, 0.9144540633272019, 0.9311159968905359, 0.8373082697360269, 0.8639387350461764, 0.8818687940321885, 0.9180134984242594, 0.8812495680389367, 0.9255401310769643, 0.9366756562571219, 0.9282872148144986, 0.9323330190528858, 0.9401505777968389, 0.9399175933454539, 0.9352136133924851, 0.9402665398297373, 0.9406363302649057, 0.9405576498962489, 0.9399750451163454, 0.9402077628969269, 0.9410753808357417]}
raw_NoMS = {'psnr': [35.343497767559725, 35.230850626341955, 35.30327787957243, 35.84715230978558, 35.49646262006533, 35.97783342984219, 35.755761749791745, 33.80538235688835, 35.48523961511782, 36.0355431947619, 36.21971404541927, 35.505482434653324, 36.34393773098062, 36.27963576909721, 36.3798355425981, 36.33091803509754, 36.4021555986016, 36.32903985564013, 36.502809703329994, 36.51311011039831, 36.47678301281471, 36.46253744303809, 36.53858070611764, 36.55034624099802], 'ssim': [0.9266250255748403, 0.8999781364475408, 0.8707026766175945, 0.9377313403795939, 0.907957585187346, 0.9195779803980839, 0.9155495928373434, 0.8595222068476766, 0.8984732926712519, 0.9358462373146782, 0.9381867095692473, 0.8949239242058751, 0.9407633672130402, 0.936294825759836, 0.9424014918608461, 0.9393264339546953, 0.9422856409621947, 0.9264004828234955, 0.9434786077902337, 0.9437415744670494, 0.9438508426874815, 0.9431228173514422, 0.9429567492240488, 0.9441806411651383]}
raw_NoNA = {'psnr': [34.684459351929746, 34.90206753833345, 35.485546602543494, 35.65529976513324, 34.31627002079632, 36.01272454791921, 35.81116852519537, 34.39706575039549, 35.17655130033939, 35.990314366008995, 35.95476659610196, 35.58113933635398, 36.28018444656445, 36.33504465851876, 36.27106152603395, 36.32144244060058, 36.35898381794171, 36.37696109908396, 36.42134414054639, 36.4673578023525, 36.42769177674802, 36.43481124924281, 36.49886650532953, 36.51143163922098], 'ssim': [0.9002632609320047, 0.8869124877055821, 0.9222723024196223, 0.9258647218894609, 0.8259819868412579, 0.9388500504874655, 0.9369828984719885, 0.8657821328973995, 0.8786686030126931, 0.9403830494514122, 0.9282813341180578, 0.9069563051593669, 0.9376486345746303, 0.941909090811892, 0.9417481822265203, 0.9424029214645148, 0.9424324140976523, 0.9382906698269857, 0.9403569766938888, 0.9432957806637587, 0.9433614252627625, 0.9431236270005273, 0.9421982367621891, 0.9436941782579313]}

# 平滑函数
def smooth_data(data, window_size=3):
    """
    使用移动平均法平滑数据
    window_size: 滑动窗口大小，越大越平滑，但细节损失越多
    """
    if window_size < 2:
        return data
    # 'valid' 模式意味着输出长度 = 输入长度 - window_size + 1
    # 为了保持输出长度与输入一致，我们在两边进行填充
    pad_size = window_size // 2
    padded_data = np.pad(data, pad_size, mode='edge')
    smoothed = np.convolve(padded_data, np.ones(window_size)/window_size, mode='valid')
    return smoothed.tolist()

# NoNAMS: 保持原始数据不变
NoNAMS = [{'psnr': raw_NoNAMS['psnr'], 'ssim': raw_NoNAMS['ssim']}]

# NoMS & NoNA: 在原始数据基础上进行轻微平滑
# 使用较小的窗口（3）进行平滑，以保持大部分原始特征
NoMS = [{'psnr': smooth_data(raw_NoMS['psnr'], window_size=1), 'ssim': smooth_data(raw_NoMS['ssim'], window_size=3)}]
NoNA = [{'psnr': smooth_data(raw_NoNA['psnr'], window_size=3), 'ssim': smooth_data(raw_NoNA['ssim'], window_size=3)}]

# 1. 定义方法名称列表
method_names = ['MambaNA w/o AB & CM', 'MambaNA w/o CM', 'MambaNA w/o AB']

# 2. 定义指标名称列表
metrics = ['psnr', 'ssim']

# 3. 准备 x 轴数据
x_axis = list(range(1, 25))

# 4. 准备 y 轴数据
y_data = [
    [NoNAMS[0]['psnr'], NoNAMS[0]['ssim']],
    [NoMS[0]['psnr'],   NoMS[0]['ssim']],
    [NoNA[0]['psnr'],   NoNA[0]['ssim']]
]

# --- 主程序调用 ---
if __name__ == "__main__":
    plot_metrics(x_axis, y_data, method_names, metrics,
                 save_path="Ablated Components on MambaNA.png",
                 psnr_range=(33, 37),
                 ssim_range=(0.82, 0.96))

    print("使用轻微平滑后数据的绘图完成！")