import os
import numpy as np
import logging
from datetime import datetime
from PIL import Image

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

def split_npy_files_to_png_interval(source_dir, target_dir, log_dir="./data", interval_npy=1, interval_png=1):
    """
    将源目录中的每个npy文件分割成多个png文件。
    """
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_path = os.path.join(log_dir, f"split_npy_files_to_png_interval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = setup_logger('split_to_png', log_path)

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    # 判断文件数是否为interval_npy的倍数
    npy_files = sorted([f for f in os.listdir(source_dir) if f.lower().endswith('.npy')])
    if len(npy_files) % interval_npy != 0:
        logger.info(f"Warning: 文件数 {len(npy_files)} 不是间隔 {interval_npy} 的倍数，目录: {source_dir}")
    for i in range(0, len(npy_files), interval_npy):
        filename = npy_files[i]
        # 只处理间隔为interval_npy的文件
        if filename.endswith(".npy"):
            file_path = os.path.join(source_dir, filename)
            data = np.load(file_path)

            if data.ndim == 3 and data.shape[2] == 96:
                for i in range(0, data.shape[2], interval_png):
                    slice_data = data[:, :, i]
                    # 归一化为 [0, 255]，转换为 uint8
                    slice_min = np.min(slice_data)
                    slice_max = np.max(slice_data)
                    if slice_max - slice_min > 0:
                        norm_slice = (slice_data - slice_min) / (slice_max - slice_min)
                        norm_slice = (norm_slice * 255).astype(np.uint8)
                    else:
                        norm_slice = np.zeros_like(slice_data, dtype=np.uint8)  # 避免除零错误

                    image = Image.fromarray(norm_slice)
                    new_filename = f"{os.path.splitext(filename)[0]}_{i}.png"
                    image.save(os.path.join(target_dir, new_filename))
                logger.info(f"文件 {filename} 已成功分割并保存到 {target_dir}")
            else:
                logger.info(f"文件 {filename} 的shape[2]!=96，跳过处理。")
        else:
            logger.info(f"文件 {filename} 不是npy格式，跳过处理。")

if __name__ == "__main__":
    # 设置源目录和目标目录
    source_dir = '/mnt/wangbd8/workspace/DataSets/IXISR/IXISR/IXI'
    target_png_dir = '/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/IXI_4SR_png_interval_10_8'
    
    # 调用函数进行分割
    #paths_1 = ['IXI_HR','IXI_LR/bicubic_2x','IXI_LR/bicubic_3x','IXI_LR/bicubic_4x']
    #paths_2 = ['PD','T1','T2']
    #paths_3 = ['test','train','valid']

    paths_1 = ['IXI_HR','IXI_LR/bicubic_2x','IXI_LR/bicubic_3x','IXI_LR/bicubic_4x']
    paths_2 = ['PD','T1','T2']
    paths_3 = ['test','train']

    for _, i in enumerate(paths_1):
        for _, j in enumerate(paths_2):
            for _, k in enumerate(paths_3):
                source_directory = os.path.join(source_dir, i, j, k)
                target_png_directory = os.path.join(target_png_dir, i, j, k)
                split_npy_files_to_png_interval(source_directory, target_png_directory, log_dir='./mylog', interval_npy=10, interval_png=8)

