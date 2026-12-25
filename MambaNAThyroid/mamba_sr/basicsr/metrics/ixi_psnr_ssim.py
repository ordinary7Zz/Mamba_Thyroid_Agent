import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from basicsr.utils.registry import METRIC_REGISTRY

def reorder_image(img, input_order='HWC'):
    """确保多通道图像为HWC格式，单通道图像不变"""
    if img.ndim == 3 and input_order == 'CHW':
        img = np.transpose(img, (1, 2, 0))
    return img

def to_y_channel(img):
    """转为Y通道，假设输入是uint16或int16范围的图像，使用ITU-R BT.601转换公式"""
    img = img.astype(np.float64)
    if img.ndim == 3 and img.shape[2] == 3:
        y = 16.0 + (65.738 * img[..., 0] + 129.057 * img[..., 1] + 25.064 * img[..., 2]) / 256.0
        return y
    else:
        return img

@METRIC_REGISTRY.register()
def calculate_IXI_psnr(img, img2, crop_border=0, input_order='HWC', test_y_channel=False, **kwargs):
    assert img.shape == img2.shape, f'Image shapes are different: {img.shape}, {img2.shape}'

    if img.ndim == 3:
        img = reorder_image(img, input_order)
        img2 = reorder_image(img2, input_order)

    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)

    if crop_border > 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img = to_y_channel(img)
        img2 = to_y_channel(img2)

    data_min = min(img.min(), img2.min())
    data_max = max(img.max(), img2.max())
    data_range = data_max - data_min
    if data_range == 0:
        data_range = 1

    return peak_signal_noise_ratio(img, img2, data_range=data_range)


@METRIC_REGISTRY.register()
def calculate_IXI_ssim(img, img2, crop_border=0, input_order='HWC', test_y_channel=False, **kwargs):
    assert img.shape == img2.shape, f'Image shapes are different: {img.shape}, {img2.shape}'

    if img.ndim == 3:
        img = reorder_image(img, input_order)
        img2 = reorder_image(img2, input_order)

    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)

    if crop_border > 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img = to_y_channel(img)
        img2 = to_y_channel(img2)

    data_min = min(img.min(), img2.min())
    data_max = max(img.max(), img2.max())
    data_range = data_max - data_min
    if data_range == 0:
        data_range = 1

    if img.ndim == 2:
        return structural_similarity(img, img2, data_range=data_range)
    elif img.ndim == 3:
        return structural_similarity(img, img2, channel_axis=-1, data_range=data_range)
    else:
        raise ValueError('Unsupported image dimension for SSIM.')
