import os
import shutil

def copy_png_files_with_interval(src_dir, dst_dir, interval):
    """
    从src_dir复制png文件到dst_dir，按interval间隔复制，保持目录结构。

    Args:
        src_dir (str): 源目录A路径
        dst_dir (str): 目标目录B路径
        interval (int): 复制间隔，比如interval=2表示每隔2个文件复制一个
    """
    src_dir = os.path.abspath(src_dir)
    dst_dir = os.path.abspath(dst_dir)

    def is_leaf_dir_with_png_files(dir_path):
        # 判断该目录是否只包含png文件（无子目录）
        items = os.listdir(dir_path)
        if not items:
            return False
        # 目录中无子目录，且所有文件均为png
        for item in items:
            full_path = os.path.join(dir_path, item)
            if os.path.isdir(full_path):
                return False
            if not item.lower().endswith('.png'):
                return False
        return True

    def recursive_copy(current_src, current_dst):
        # 如果当前目录是叶子目录且只包含png文件
        if is_leaf_dir_with_png_files(current_src):
            os.makedirs(current_dst, exist_ok=True)
            png_files = sorted([f for f in os.listdir(current_src) if f.lower().endswith('.png')])
            # 判断文件数是否为interval的倍数
            if len(png_files) % interval != 0:
                print(f"Warning: 文件数 {len(png_files)} 不是间隔 {interval} 的倍数，目录: {current_src}")
            # 按间隔复制文件
            for i in range(0, len(png_files), interval):
                src_file = os.path.join(current_src, png_files[i])
                dst_file = os.path.join(current_dst, png_files[i])
                shutil.copy2(src_file, dst_file)
        else:
            # 当前目录不是叶子目录，递归处理子目录
            os.makedirs(current_dst, exist_ok=True)
            for item in os.listdir(current_src):
                src_subdir = os.path.join(current_src, item)
                dst_subdir = os.path.join(current_dst, item)
                if os.path.isdir(src_subdir):
                    recursive_copy(src_subdir, dst_subdir)

    recursive_copy(src_dir, dst_dir)

if __name__ == '__main__':
    source_directory = '/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/IXI_for_SR_png'
    target_directory = '/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/IXI_for_SR_png_interval8'
    interval = 8
    copy_png_files_with_interval(source_directory, target_directory, interval)