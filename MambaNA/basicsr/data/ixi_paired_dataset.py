import os
from os import path as osp
from torch.utils import data as data
from torchvision.transforms.functional import normalize

from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor
from basicsr.utils.matlab_functions import rgb2ycbcr
from basicsr.utils.registry import DATASET_REGISTRY
from basicsr.utils import scandir
import numpy as np


def paired_paths_from_ixi_folder(lq_folder, gt_folder, modality='PD', scale='2X'):
    if isinstance(gt_folder, (list, tuple)):
        gt_folder = gt_folder[0]
    if isinstance(lq_folder, (list, tuple)):
        lq_folder = lq_folder[0]

    paths = []
    hr_filenames = sorted(list(scandir(gt_folder, full_path=False, suffix='.png')))
    for hr_name in hr_filenames:
        if not hr_name.startswith(f'HR_{modality}_'):
            continue
        index = hr_name.replace(f'HR_{modality}_', '').replace('.png', '')
        lr_name = f'LR_{modality}_B_{scale}_{index}.png'

        gt_path = osp.join(gt_folder, hr_name)
        lq_path = osp.join(lq_folder, lr_name)

        if osp.exists(lq_path):
            paths.append({'gt_path': gt_path, 'lq_path': lq_path})
        else:
            print(f'[Warning] No LR match for HR: {hr_name} → {lr_name}')

    print(f'[Info] Loaded {len(paths)} image pairs for IXI [{modality}, {scale}]')
    return paths


@DATASET_REGISTRY.register()
class IXIPairedDataset(data.Dataset):
    def __init__(self, opt):
        super(IXIPairedDataset, self).__init__()
        self.opt = opt
        self.io_backend_opt = opt['io_backend']
        self.mean = opt.get('mean', None)
        self.std = opt.get('std', None)
        self.task = opt.get('task', None)
        self.noise = opt.get('noise', 0)
        self.filename_tmpl = opt.get('filename_tmpl', '{}')
        self.phase = opt.get('phase', 'train')

        self.gt_folder = opt['dataroot_gt']
        self.lq_folder = opt['dataroot_lq']
        self.ixi_modality = opt.get('ixi_modality', 'PD')
        self.ixi_scale = opt.get('ixi_scale', '2X')

        self.file_client = None
        self.paths = paired_paths_from_ixi_folder(self.lq_folder, self.gt_folder, self.ixi_modality, self.ixi_scale)

    def __getitem__(self, index):
        if self.file_client is None:
            io_opt = self.io_backend_opt.copy()
            backend_type = io_opt.pop('type')
            self.file_client = FileClient(backend_type, **io_opt)

        scale = int(self.opt['scale']) if isinstance(self.opt['scale'], str) else self.opt['scale']
        gt_path = self.paths[index]['gt_path']
        lq_path = self.paths[index]['lq_path']

        img_bytes = self.file_client.get(gt_path, 'gt')
        img_gt = imfrombytes(img_bytes, float32=True)
        img_bytes = self.file_client.get(lq_path, 'lq')
        img_lq = imfrombytes(img_bytes, float32=True)

        if self.phase == 'train':
            gt_size = self.opt['gt_size']
            img_gt, img_lq = paired_random_crop(img_gt, img_lq, gt_size, scale, gt_path)
            img_gt, img_lq = augment([img_gt, img_lq], self.opt['use_hflip'], self.opt['use_rot'])

        if self.opt.get('color', None) == 'y':
            img_gt = rgb2ycbcr(img_gt, y_only=True)[..., None]
            img_lq = rgb2ycbcr(img_lq, y_only=True)[..., None]

        if self.phase != 'train':
            img_gt = img_gt[0:img_lq.shape[0] * scale, 0:img_lq.shape[1] * scale, :]

        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)

        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        return {'lq': img_lq, 'gt': img_gt, 'lq_path': lq_path, 'gt_path': gt_path}

    def __len__(self):
        return len(self.paths)
