import numpy as np
from PIL import Image
import os
import logging
from datetime import datetime
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def setup_logger(name, log_file):
    """
    创建并返回一个独立的 logger 实例。

    参数:
    name (str): logger 名称
    log_file (str): 日志文件路径
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # 避免重复添加 handler
    if not logger.handlers:
        fh = logging.FileHandler(log_file)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger

def bicubic_psnrssim(lr_path, hr_path):
    # 加载图像（不转换颜色模式，后续自动判断）
    lr_img = Image.open(lr_path)
    hr_img = Image.open(hr_path)

    # 检查是否是灰度图像
    is_gray = lr_img.mode == 'L' and hr_img.mode == 'L'

    # 转换为灰度或RGB一致格式
    if is_gray:
        lr_img = lr_img.convert('L')
        hr_img = hr_img.convert('L')
    else:
        lr_img = lr_img.convert('RGB')
        hr_img = hr_img.convert('RGB')

    # 转换为 NumPy 数组
    sr_np = np.array(lr_img.resize((hr_img.width, hr_img.height), Image.BICUBIC))
    hr_np = np.array(hr_img)

    # PSNR 和 SSIM 计算
    if is_gray:
        psnr_up_hr = psnr(hr_np, sr_np)
        ssim_up_hr = ssim(hr_np, sr_np, channel_axis=None)
    else:
        psnr_up_hr = psnr(hr_np, sr_np)
        ssim_up_hr = ssim(hr_np, sr_np, channel_axis=-1)

    return sr_np, psnr_up_hr, ssim_up_hr

if __name__ == '__main__':
    # 设置源目录和目标目录
    lr_dir = r'/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/IXI_4SR_png_interval_10_8/IXI_LR'
    sr_dir = r'./Bicubic_Res'
    gt_dir = r'/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/IXI_4SR_png_interval_10_8/IXI_HR'
    if not os.path.exists(sr_dir):
        os.makedirs(sr_dir)

    scales = ['2','4']
    paths_2 = ['PD','T1','T2']
    paths_3 = ['test', 'train']

    log_path = os.path.join(sr_dir, f"BICUBIC_IXI_SR_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = setup_logger(f'BICUBIC_IXI_SR', log_path)

    for _, scale in enumerate(scales):
        for _, j in enumerate(paths_2):
            for _, k in enumerate(paths_3):
                lr_directory = os.path.join(lr_dir, f'bicubic_{scale}x', j, k)
                sr_directory = os.path.join(sr_dir, f'{scale}x', j, k)
                gt_directory = os.path.join(gt_dir, j, k)
                if not os.path.exists(sr_directory):
                    os.makedirs(sr_directory)
                png_files = [f for f in os.listdir(lr_directory) if f.lower().endswith('.png')]

                sum_pnsr, sum_ssim = 0, 0
                for _, png_file in enumerate(png_files):
                    lr_path = os.path.join(lr_directory, png_file)
                    parts = png_file.split('.')[0].split('_')
                    gt_name = f'HR_{parts[1]}_{parts[4]}_{parts[5]}.png'
                    gt_path = os.path.join(gt_directory, gt_name)
                    sr_np, psnr_val, ssim_val = bicubic_psnrssim(lr_path=lr_path, hr_path=gt_path)
                    sum_pnsr = sum_pnsr + psnr_val
                    sum_ssim = sum_ssim + ssim_val

                    # === 保存 SR 图像 ===
                    # 将值缩放到 0-255 并转换为 uint8
                    sr_image_norm = sr_np  # 图像为常数时不做归一化

                    sr_image_uint8 = sr_np.astype(np.uint8)
                    # 转为 PIL Image 并保存为 PNG
                    sr_pil = Image.fromarray(sr_image_uint8)

                    save_path = os.path.join(sr_directory, gt_name)
                    sr_pil.save(save_path)
                logger.info(f"Avg PSNR & SSIM {sr_directory}:")
                logger.info(f"    PSNR: {sum_pnsr / len(png_files):.2f} dB, SSIM: {sum_ssim / len(png_files):.4f}")
