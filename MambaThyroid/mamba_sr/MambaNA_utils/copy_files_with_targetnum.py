import os
import shutil
from typing import List, Dict

def copy_files_by_target_num(source_dir: str, target_dir: str, target_num: int) -> Dict[str, List[str]]:
    """
    从源目录按间隔复制文件到目标目录，每个子目录都复制target_num个文件
    
    参数:
        source_dir: 源目录路径
        target_dir: 目标目录路径
        target_num: 每个子目录需要复制的文件数量
    
    返回:
        字典，键为子目录路径，值为该子目录下成功复制的文件列表
    """
    # 确保目标目录存在
    os.makedirs(target_dir, exist_ok=True)
    
    # 扫描所有文件并构建目录结构
    file_dict = {}  # 键: 相对路径, 值: 该目录下的文件列表
    
    for root, _, files in os.walk(source_dir):
        relative_path = os.path.relpath(root, source_dir)
        if relative_path == '.':
            relative_path = ''  # 根目录
            
        # 只处理包含文件的目录
        if files:
            file_dict[relative_path] = sorted(files)
    
    # 在每个子目录中按间隔复制target_num个文件
    copied_files = {}
    
    for rel_path, files in file_dict.items():
        sub_dir_total = len(files)
        
        # 创建对应的目标子目录
        sub_target_dir = os.path.join(target_dir, rel_path)
        os.makedirs(sub_target_dir, exist_ok=True)
        
        # 计算间隔并选择文件
        if target_num >= sub_dir_total:
            # 如果目标数量大于等于该目录文件数，复制所有文件
            interval = 1
            selected_indices = list(range(sub_dir_total))
        else:
            # 计算适当的间隔，确保选中target_num个文件
            interval = max(1, (sub_dir_total - 1) // (target_num - 1))
            selected_indices = list(range(0, sub_dir_total, interval))
            
            # 如果计算出的文件数量超过target_num，进行调整
            if len(selected_indices) > target_num:
                # 均匀选择target_num个文件
                step = (sub_dir_total - 1) / (target_num - 1)
                selected_indices = [int(round(i * step)) for i in range(target_num)]
            # 如果不足，尝试从末尾减少间隔
            elif len(selected_indices) < target_num:
                # 从后往前补全到target_num个
                additional = target_num - len(selected_indices)
                if additional > 0 and sub_dir_total > len(selected_indices):
                    # 从最后一个索引开始往前补
                    last_idx = selected_indices[-1] if selected_indices else 0
                    additional_indices = list(range(last_idx + 1, min(last_idx + 1 + additional, sub_dir_total)))
                    selected_indices.extend(additional_indices)
                    # 如果还不够，从前往后补
                    if len(selected_indices) < target_num:
                        needed = target_num - len(selected_indices)
                        selected_indices = list(range(needed)) + selected_indices[-target_num + needed:]
        
        # 复制文件
        sub_copied = []
        for idx in selected_indices[:target_num]:  # 确保不超过target_num个
            source_file = files[idx]
            source_path = os.path.join(source_dir, rel_path, source_file)
            target_path = os.path.join(sub_target_dir, source_file)
            
            try:
                shutil.copy2(source_path, target_path)
                sub_copied.append(source_file)
            except Exception as e:
                print(f"Error copying {source_path}: {e}")
        
        if sub_copied:
            copied_files[rel_path] = sub_copied
    
    return copied_files

def main(source_directory, target_directory, target_count):
    copied = copy_files_by_target_num(source_directory, target_directory, target_count)
    total_copied = sum(len(files) for files in copied.values())
    
    print(f"成功从 {len(copied)} 个子目录复制了 {total_copied} 个文件到 {target_directory}")
    for rel_path, files in copied.items():
        print(f"  子目录 '{rel_path}': 复制了 {len(files)} 个文件")


# 示例用法
if __name__ == "__main__":
    source_directory = r"/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/Brain_Tumor_MRI_Dataset_for_SR/Training"
    target_directory = r"/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/BTMRI_4SR_3000_100/Training"
    target_count = 3000
    main(source_directory, target_directory, target_count)

    source_directory = r"/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/Brain_Tumor_MRI_Dataset_for_SR/Testing"
    target_directory = r"/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/BTMRI_4SR_3000_100/Testing"
    target_count = 100
    main(source_directory, target_directory, target_count)

