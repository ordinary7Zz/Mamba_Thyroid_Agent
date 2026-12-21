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

def split_npy_files_to_png(source_dir, target_dir, log_dir="./data"):
    """
    将源目录中的每个npy文件分割成多个png文件。
    """
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_path = os.path.join(log_dir, f"split_npy_files_to_png_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = setup_logger('split_to_png', log_path)

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    for filename in os.listdir(source_dir):
        if filename.endswith(".npy"):
            file_path = os.path.join(source_dir, filename)
            data = np.load(file_path)

            if data.shape[2] == 96:
                for i in range(data.shape[2]):
                    slice_data = data[:, :, i]
                    if slice_data.dtype == np.int16 and np.min(slice_data) == 0:
                        image = Image.fromarray(slice_data.astype(np.uint16))
                        new_filename = f"{os.path.splitext(filename)[0]}_{i}.png"
                        image.save(os.path.join(target_dir, new_filename))
                logger.info(f"文件 {filename} 已成功分割并保存到 {target_dir}")
            else:
                logger.info(f"文件 {filename} 的shape[2]!=96，跳过处理。")
        else:
            logger.info(f"文件 {filename} 不是npy格式，跳过处理。")

def compare_npy_png_files(source_dir, target_dir, log_dir="./data"):
    """
    比较两个目录下每一对同名文件的数据是否完全一致。
    """
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_path = os.path.join(log_dir, f"compare_npy_png_files_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = setup_logger('compare_npy_png', log_path)

    files_npy = [f for f in os.listdir(source_dir) if f.endswith('.npy')]
    files_png = [f.replace('.npy', '.png') for f in files_npy]

    if set(files_png) != set(os.listdir(target_dir)):
        logger.info(f"目录{source_dir}中的文件名与目录{target_dir}中的文件名不完全对应")
        return

    for filename in files_npy:
        npy_file_path = os.path.join(source_dir, filename)
        png_file_path = os.path.join(target_dir, filename.replace('.npy', '.png'))

        npy_data = np.load(npy_file_path)
        png_data = np.array(Image.open(png_file_path))

        if npy_data.shape != png_data.shape:
            logger.info(f"文件 {npy_file_path} 和 {png_file_path} 的形状不相同，跳过处理。")
            continue

        if not np.array_equal(npy_data, png_data):
            logger.info(f"文件 {npy_file_path} 和 {png_file_path} 数据不一致。")

def split_npy_files(source_dir, target_dir, log_dir="./data"):
    """
    将源目录中的每个npy文件分割成多个npy文件。
    """
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_path = os.path.join(log_dir, f"split_npy_files_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = setup_logger('split_to_npy', log_path)

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    for filename in os.listdir(source_dir):
        if filename.endswith(".npy"):
            file_path = os.path.join(source_dir, filename)
            data = np.load(file_path)

            if data.shape[2] == 96:
                for i in range(data.shape[2]):
                    slice_data = data[:, :, i]
                    new_filename = f"{os.path.splitext(filename)[0]}_{i}.npy"
                    np.save(os.path.join(target_dir, new_filename), slice_data)
                logger.info(f"文件 {filename} 已成功分割并保存到 {target_dir}")
            else:
                logger.info(f"文件 {filename} 的shape[2]!=96，跳过处理。")
        else:
            logger.info(f"文件 {filename} 不是npy格式，跳过处理。")

if __name__ == "__main__":
    # 设置源目录和目标目录
    source_dir = '/mnt/wangbd8/workspace/DataSets/IXISR/IXISR/IXI'
    target_png_dir = '/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/IXI_for_SR_png'
    target_npy_dir = '/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/IXI_for_SR_npy'
    
    # 调用函数进行分割
    paths_1 = ['IXI_HR','IXI_LR/bicubic_2x','IXI_LR/bicubic_3x','IXI_LR/bicubic_4x']
    paths_2 = ['PD','T1','T2']
    paths_3 = ['test','train','valid']

    for _, i in enumerate(paths_1):
        for _, j in enumerate(paths_2):
            for _, k in enumerate(paths_3):
                source_directory = os.path.join(source_dir, i, j, k)
                target_npy_directory = os.path.join(target_npy_dir, i, j, k)
                target_png_directory = os.path.join(target_png_dir, i, j, k)
                split_npy_files(source_directory, target_npy_directory, log_dir='./mylog')
                #split_npy_files_to_png(source_directory, target_png_directory, log_dir='./mylog')

    
    # 比较npy和png文件
    for _, i in enumerate(paths_1):
        for _, j in enumerate(paths_2):
            for _, k in enumerate(paths_3):
                source_directory = os.path.join(source_dir, i, j, k)
                target_npy_directory = os.path.join(target_npy_dir, i, j, k)
                target_png_directory = os.path.join(target_png_dir, i, j, k)
                compare_npy_png_files(target_npy_directory, target_png_directory, log_dir='./mylog')
