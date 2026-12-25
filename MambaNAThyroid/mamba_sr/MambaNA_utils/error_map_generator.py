import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def generate_error_maps(gt_path, sr_path_list, save_dir):
    """
    为每个SR图像生成独立的误差图并保存（修复图像形状错误）
    
    参数:
    - gt_path: GT图像路径
    - sr_path_list: SR图像路径列表，每个元素为{"方法名": "路径"}格式的字典
    - save_dir: 误差图保存目录
    
    返回:
    - error_maps: 包含所有误差图的字典，键为方法名，值为误差图像数组
    """
    # 读取GT图像（保持原始格式）
    gt_img = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
    if gt_img is None:
        raise FileNotFoundError(f"无法读取GT图像: {gt_path}")
    
    n_methods = len(sr_path_list)
    if n_methods == 0:
        raise ValueError("SR路径列表不能为空")
    
    error_maps = {}
    Path(save_dir).mkdir(parents=True, exist_ok=True)  # 创建保存目录
    
    # 检测GT图像格式
    is_gray = gt_img.ndim == 2
    is_bgr = gt_img.ndim == 3 and gt_img.shape[2] == 3  # OpenCV读取为BGR
    
    print(f"GT图像格式检测: {'灰度' if is_gray else '彩色'}")
    if is_bgr:
        print("GT图像通道顺序: BGR")
    
    # 处理每个SR方法
    for method_dict in sr_path_list:
        method_name = list(method_dict.keys())[0]
        sr_path = method_dict[method_name]
        
        # 读取SR图像（保持原始格式）
        sr_img = cv2.imread(str(sr_path), cv2.IMREAD_UNCHANGED)
        if sr_img is None:
            raise FileNotFoundError(f"无法读取{method_name}的SR图像: {sr_path}")
        
        # 检测SR图像格式
        sr_is_gray = sr_img.ndim == 2
        sr_is_bgr = sr_img.ndim == 3 and sr_img.shape[2] == 3
        
        if sr_is_bgr:
            print(f"{method_name}图像通道顺序: BGR")
        elif sr_is_gray:
            print(f"{method_name}图像通道: 灰度")
        
        # 检查图像尺寸一致性
        if gt_img.shape[:2] != sr_img.shape[:2]:
            raise ValueError(f"GT与{method_name}图像尺寸不一致！GT尺寸: {gt_img.shape}, SR尺寸: {sr_img.shape}")
        
        # 分别对GT和SR进行灰度转换（根据各自的格式）
        # GT图像转换为灰度
        if is_bgr:
            gt_gray = cv2.cvtColor(gt_img, cv2.COLOR_BGR2GRAY)
        else:
            gt_gray = gt_img
        
        # SR图像转换为灰度
        if sr_is_bgr:
            sr_gray = cv2.cvtColor(sr_img, cv2.COLOR_BGR2GRAY)
        else:
            sr_gray = sr_img
        
        # 计算误差图（每个像素的均方误差，不全局平均）
        error = (gt_gray.astype(np.float32) - sr_gray.astype(np.float32)) ** 2
        max_error = np.max(error) if np.max(error) != 0 else 1  # 避免除以0
        error_normalized = (error / max_error * 255).astype(np.uint8)
        error_maps[method_name] = error_normalized
        
        # 保存误差图（灰度映射）
        save_path = Path(save_dir) / f"error_map_{method_name}.png"
        plt.figure(figsize=(gt_gray.shape[1]/100, gt_gray.shape[0]/100))
        plt.imshow(error_normalized, cmap='jet')
        plt.axis('off')  # 移除坐标轴
        plt.tight_layout(pad=0)  # 移除子图周围空白
        plt.subplots_adjust(left=0, right=1, bottom=0, top=1)  # 紧贴图像边缘
        
        # 保存时去除边框
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        print(f"{method_name}误差图生成完成，尺寸: {error_normalized.shape}")
    
    return error_maps

# 使用示例
if __name__ == "__main__":
    try:
        # 替换为实际路径
        gt_path = "/mnt/wangbd8/workspace/DataSets/Medical_Image_SR/BTMRI_4_infer/HR/Te-gl_0013.jpg"
        
        sr_path_list = [
            {"bicubic": "/mnt/wangbd8/workspace/MambaIRv2/MambaNA_utils/Bicubic_Infer_BTMRI/2x/Te-gl_0013.jpg"},
            {"EDSR+MHCA": "/mnt/wangbd8/workspace/SuperResolution/MHCA-main/edsr/MHCA_Infer_BTMRI/2x/Te-gl_0013.jpg"},
            {"SwinIR": "/mnt/wangbd8/workspace/MambaIRv2/experiments/test_SwinIR_BTMRI_x2/result_Te-gl_0013x2.jpg"},    
            {"MambaIR": "/mnt/wangbd8/workspace/MambaIRv2/experiments/test_MambaIR_BTMRI_x2/result_Te-gl_0013x2.jpg"}, 
            {"MambaIRv2": "/mnt/wangbd8/workspace/MambaIRv2/experiments/test_MambaIRv2_BTMRI_x2/result_Te-gl_0013x2.jpg"},
            {"MambaNA": "/mnt/wangbd8/workspace/MambaIRv2/experiments/test_MambaNA_BTMRI_x2/result_Te-gl_0013x2.jpg"}
        ]
        
        save_dir = "./error_maps"  # 保存目录
        
        # 生成并保存误差图
        error_maps = generate_error_maps(
            gt_path=gt_path,
            sr_path_list=sr_path_list,
            save_dir=save_dir
        )
        
        for method_name in error_maps:
            print(f"{method_name}的误差图已保存至: {save_dir}/error_map_{method_name}.png")
            
    except FileNotFoundError as fe:
        print(f"文件错误: {fe}")
    except ValueError as ve:
        print(f"参数错误: {ve}")
    except Exception as e:
        print(f"发生错误: {e}")