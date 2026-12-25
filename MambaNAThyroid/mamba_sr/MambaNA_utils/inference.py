import os
import sys
import argparse
import yaml
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入basicsr模块
try:
    from basicsr.utils.options import parse_options
    from basicsr.utils import img_util, scandir
    from basicsr.models import build_model
    from basicsr.data.data_util import paths_from_folder
    logger.info('Successfully imported basicsr modules')
except ImportError as e:
    logger.error(f'Error importing basicsr modules: {e}')
    raise


def load_image(image_path):
    """加载图像并转换为tensor"""
    try:
        img = Image.open(image_path).convert('RGB')
        transform = transforms.ToTensor()
        img_tensor = transform(img).unsqueeze(0)
        logger.info(f'Loaded image: {image_path}, shape: {img.size}')
        return img_tensor
    except Exception as e:
        logger.error(f'Error loading image {image_path}: {e}')
        raise


def save_image(tensor, save_path):
    """保存tensor为图像"""
    try:
        tensor = tensor.squeeze(0).clamp(0, 1)
        img_np = tensor.cpu().numpy().transpose(1, 2, 0)
        img = Image.fromarray((img_np * 255).astype(np.uint8))
        img.save(save_path)
        logger.info(f'Successfully saved image to {save_path}')
    except Exception as e:
        logger.error(f'Error saving image to {save_path}: {e}')
        raise


def pad_test(img_lq, window_size=16):
    """对输入图像进行填充，以适应窗口大小"""
    _, _, h, w = img_lq.size()
    mod_pad_h = (window_size - h % window_size) % window_size
    mod_pad_w = (window_size - w % window_size) % window_size
    img_lq = F.pad(img_lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
    logger.debug(f'Padded image from ({h}, {w}) to ({h+mod_pad_h}, {w+mod_pad_w})')
    return img_lq, h, w


def inference_single_image(model, img_lq_path, save_dir, scale=2, window_size=16):
    """对单张图像进行推断"""
    try:
        # 加载低质量图像
        img_lq = load_image(img_lq_path)
        
        # 检查CUDA是否可用
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        img_lq = img_lq.to(device)
        model = model.to(device)
        logger.info(f'Using device: {device}')
        
        # 获取图像尺寸
        _, _, h, w = img_lq.size()
        
        # 运行推断 - 针对不同模型使用不同的处理方式
        model.eval()
        with torch.no_grad():
            # 检测模型类型，为SwinIR等特殊模型提供适当的参数
            if hasattr(model, '__class__') and 'SwinIR' in model.__class__.__name__:
                # 对于SwinIR模型，传递图像尺寸信息
                try:
                    output = model(img_lq, img_size=(h, w))
                except TypeError:
                    # 如果模型不接受img_size参数，则使用标准调用
                    output = model(img_lq)
            else:
                # 标准模型调用
                output = model(img_lq)
        
        # 裁剪回原始大小
        output = output[:, :, :h*scale, :w*scale]
        
        # 保存结果
        filename = os.path.basename(img_lq_path)
        save_path = os.path.join(save_dir, f'result_{filename}')
        save_image(output, save_path)
        
        return save_path
    except Exception as e:
        logger.error(f'Error processing image {img_lq_path}: {e}')
        import traceback
        logger.error(f'Traceback: {traceback.format_exc()}')
        raise


def paths_from_folder(dataroot):
    """从文件夹获取图像路径列表"""
    if not os.path.isdir(dataroot):
        logger.error(f'Directory not found: {dataroot}')
        raise FileNotFoundError(f'Directory not found: {dataroot}')
    
    # 支持的图像格式
    img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    img_paths = []
    
    for file in os.listdir(dataroot):
        if any(file.lower().endswith(ext) for ext in img_extensions):
            img_paths.append(os.path.join(dataroot, file))
    
    img_paths.sort()
    logger.info(f'Found {len(img_paths)} images in {dataroot}')
    return img_paths


def main():
    try:
        # 解析命令行参数
        parser = argparse.ArgumentParser(description='MambaNA Inference')
        parser.add_argument('-opt', type=str, required=True, help='Path to the configuration file')
        parser.add_argument('--lq_dir', type=str, default=None, help='Directory containing low-quality images')
        parser.add_argument('--output_dir', type=str, default=None, help='Directory to save output images')
        parser.add_argument('--window_size', type=int, default=16, help='Window size for padding')
        args = parser.parse_args()
        
        # 检查配置文件是否存在
        if not os.path.isfile(args.opt):
            logger.error(f'Configuration file not found: {args.opt}')
            raise FileNotFoundError(f'Configuration file not found: {args.opt}')
        
        # 解析配置文件
        opt, _ = parse_options(args.opt, is_train=False)
        logger.info(f'Loaded configuration from {args.opt}')
        
        # 更新配置
        if args.lq_dir is not None:
            if 'datasets' not in opt:
                opt['datasets'] = {}
            if 'test_1' not in opt['datasets']:
                opt['datasets']['test_1'] = {}
            opt['datasets']['test_1']['dataroot_lq'] = args.lq_dir
            logger.info(f'Updated low-quality image directory to: {args.lq_dir}')
        
        # 设置输出目录
        if args.output_dir is not None:
            output_dir = args.output_dir
        else:
            # 安全地获取输出目录，考虑多种可能的配置路径
            save_img_config = None
            # 尝试多种可能的配置路径
            for config_path in [
                ('val', 'save_img'),
                ('test', 'save_img'),
                ('datasets', 'test_1', 'save_img')
            ]:
                current = opt
                try:
                    for key in config_path:
                        current = current[key]
                    save_img_config = current
                    break
                except (KeyError, TypeError):
                    continue
            
            # 如果没有找到有效的配置，使用默认值
            if save_img_config is None:
                save_img_config = './results'
            
            # 确保输出目录是字符串类型
            output_dir = './results' if isinstance(save_img_config, bool) else save_img_config
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f'Output directory set to: {output_dir}')
        
        # 构建模型
        logger.info('Creating model...')
        model = build_model(opt)
        logger.info('Model created successfully')
        
        # 获取低质量图像路径
        try:
            lq_dir = opt['datasets']['test_1']['dataroot_lq']
        except KeyError:
            logger.error('Missing dataroot_lq in configuration')
            # 尝试其他可能的配置路径
            try:
                if 'dataroot_lq' in opt:
                    lq_dir = opt['dataroot_lq']
                elif 'datasets' in opt and 'test' in opt['datasets'] and 'dataroot_lq' in opt['datasets']['test']:
                    lq_dir = opt['datasets']['test']['dataroot_lq']
                else:
                    raise ValueError('Missing dataroot_lq in configuration')
            except Exception:
                raise ValueError('Missing dataroot_lq in configuration')
        
        img_paths = paths_from_folder(lq_dir)
        
        if not img_paths:
            logger.warning(f'No images found in {lq_dir}')
            return
        
        # 对每张图像进行推断
        scale = opt.get('scale', 2)
        window_size = args.window_size
        logger.info(f'Starting inference with scale factor {scale} and window size {window_size}...')
        
        for i, img_path in enumerate(img_paths, 1):
            logger.info(f'Processing image {i}/{len(img_paths)}: {img_path}')
            try:
                inference_single_image(model.net_g, img_path, output_dir, scale, window_size)
            except Exception as e:
                logger.error(f'Skipping image {img_path} due to error: {e}')
                continue
        
        logger.info(f'All images processed. Results saved to: {output_dir}')
        
    except Exception as e:
        logger.error(f'Error in main process: {e}')
        raise


if __name__ == '__main__':
    """使用示例：
    cd /mnt/wangbd8/workspace/MambaIRv2
    python MambaNA_utils/inference.py -opt options/mytest/MambaNA/test_MambaNA_BTMRI_x2.yml
    
    自定义参数示例：
    cd /mnt/wangbd8/workspace/MambaIRv2
    python MambaNA_utils/inference.py -opt options/mytest/MambaNA/test_MambaNA_BTMRI_x2.yml \
                       --lq_dir /path/to/low_quality/images \
                       --output_dir /path/to/save/results \
                       --window_size 16
    """
    main()