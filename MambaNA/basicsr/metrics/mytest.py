import numpy as np
from PIL import Image
from basicsr.metrics import calculate_IXI_psnr, calculate_IXI_ssim

def load_image(path):
    """读取 int16 图像为 numpy 数组"""
    return np.array(Image.open(path))

def main(img_path1, img_path2, crop_border=0, input_order='HWC', test_y_channel=False):
    """
    主程序：加载图像并计算 PSNR 和 SSIM。

    Args:
        img_path1 (str): Ground-truth 图像路径。
        img_path2 (str): 重建图像路径。
        crop_border (int): 可选裁剪边缘像素数。
        input_order (str): 图像通道顺序，'HWC' 或 'CHW'。
        test_y_channel (bool): 是否测试 Y 通道。
    """
    img1 = load_image(img_path1)
    img2 = load_image(img_path2)

    psnr = calculate_IXI_psnr(img1, img2, crop_border=crop_border,
                               input_order=input_order, test_y_channel=test_y_channel)
    ssim = calculate_IXI_ssim(img1, img2, crop_border=crop_border,
                               input_order=input_order, test_y_channel=test_y_channel)

    print(f"PSNR: {psnr:.4f} dB")
    print(f"SSIM: {ssim:.4f}")

if __name__ == '__main__':
    # 替换为你本地的图像路径
    img_path1 = 'D:/workspace/MyJupyter/data/myIXIpng/HR_T1_0_0.png'
    img_path2 = 'D:/workspace/MyJupyter/data/myIXIpng/SR_T1_0_0.png'

    # 调用主程序
    main(img_path1, img_path2, crop_border=2, input_order='HWC', test_y_channel=False)
