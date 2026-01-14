import os
import torch
import numpy as np
import tqdm

from utils.graphics_utils import getWorld2View2, getProjectionMatrix, c2w_to_world_view

import math, random
from typing import List, Tuple, Optional
from torch.utils.data import Dataset, Sampler, DataLoader
import torch.nn as nn
from utils.graphics_utils import BasicPointCloud, focal2fov
from utils.general_utils import PILtoTorch
# from tqdm import tqdm
from PIL import Image
from typing import NamedTuple
import json


class CameraInfo(NamedTuple):
    uid: int
    image: np.array
    image_path: str
    image_name: str
    image_width: int
    image_height: int
    time: float
    mask: np.array
    # When eval, [R, T, FovY, FovX] are all real value. When not eval, they are all None.
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array


class Camera(nn.Module):
    def __init__(self, camera_dict: dict,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device="cuda",
                 gt_alpha_mask=False
                 ):
        super(Camera, self).__init__()

        self.uid = camera_dict['uid']
        # self.colmap_id = colmap_id
        # self.camera_id = camera_id
        self.R = camera_dict['R']
        self.T = camera_dict['T']
        if self.T.shape != (3,):
            self.T = self.T.reshape(3, )
        self.FovX = camera_dict['FovX']
        self.FovY = camera_dict['FovY']
        self.image_name = camera_dict['image_name']
        self.time = camera_dict['time']
        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")
        self.image = camera_dict['image'].clamp(0.0, 1.0)[:3, :, :]

        self.image_width = self.image.shape[2]
        self.image_height = self.image.shape[1]
        self.image_path = camera_dict['image_path']
        self.depth = camera_dict['depth'] if 'depth' in camera_dict else None
        self.valid_mask = camera_dict['mask'].bool()
        if gt_alpha_mask is True:
            self.image *= self.valid_mask
            # .to(self.data_device)
        else:
            self.image *= torch.ones((1, self.image_height, self.image_width))
            #   , device=self.data_device)

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        pose_mode = 'W2C'  # 'C2W'  #
        if pose_mode == 'W2C':
            world_view_transform = torch.tensor(getWorld2View2(self.R, self.T, trans, scale),
                                                dtype=torch.float32).transpose(0, 1)
            cam_center = world_view_transform.inverse()[3, :3]  # tensor([-0.6757,  2.4133,  0.8535])
        else:
            T_wc, C_w = c2w_to_world_view(self.R, self.T)  # R,T 是 C2W
            world_view_transform = torch.tensor(T_wc, dtype=torch.float32)
            cam_center = torch.tensor(C_w, dtype=torch.float32)

        self.world_view_transform = world_view_transform
        self.camera_center = cam_center
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, FovX=self.FovX,
                                                     FovY=self.FovY).transpose(0, 1)
        # .cuda()
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)

    def to_device(self):
        # 1) 先让 nn.Module 自己搬（buffers/params）
        device = self.data_device
        super().to(device)

        # 2) 把那些没 register_buffer 的 tensor 也手动搬
        for k, v in list(self.__dict__.items()):
            if torch.is_tensor(v):
                self.__dict__[k] = v.to(device, non_blocking=True)

        return self


class CameraDataset(Dataset):
    def __init__(self, dataset_name='zju-mocap', views=None, resolution=(518, 518), max_samples=1000,
                 max_frame_num=20):
        if 'zju' not in dataset_name:
            raise RuntimeError("Unknown scene type")
        self.dataroot = '/mnt/d/Datasets/ZJU-MoCap/CoreView_313'
        camera_id_pool = os.listdir(self.dataroot)
        camera_id_pool = [int(x.split(' ')[1][1:-1]) for x in camera_id_pool if x.startswith('Camera')]
        self.camera_id_pool = sorted(camera_id_pool)
        self.camera_nums = len(self.camera_id_pool)
        if views is None:
            self.views = self.camera_id_pool
        else:
            self.views = list(views)
        self.resolution = resolution
        self.max_samples = max_samples
        self.max_frame_num = max_frame_num

        self.samples_by_view = self.read_ZJU_MoCap_Multi(self.views, resolution, max_samples)
        self.num_frames = min(len(v) for v in self.samples_by_view.values())

    def read_ZJU_MoCap_Multi(self, views, resolution=(518, 518), max_samples=None):

        print(f'Reading mono video from {self.dataroot}')
        print(f'Reading multi-view video from {self.dataroot}')

        annots = json.load(open(os.path.join(self.dataroot, 'annots.json'), 'r'))
        cam_date = '20190823'
        cams_K = annots['cams'][cam_date]['K']
        cams_R = annots['cams'][cam_date]['R']
        cams_T = annots['cams'][cam_date]['T']
        H_tgt, W_tgt = resolution
        samples_by_view = {}
        for view in views:
            img_root = os.path.join(self.dataroot, f'Camera ({view})')
            images_dir = os.listdir(img_root)
            images_dir.sort(key=lambda x: int(x.split('_')[4]))  # frame id

            # 取该 view 的标定（靠 camera_id_pool 找索引）
            cur_view_idx = self.camera_id_pool.index(view)
            K = np.asarray(cams_K[cur_view_idx])
            R = np.asarray(cams_R[cur_view_idx])
            T = np.asarray(cams_T[cur_view_idx])

            # 计算缩放后 fov
            first_img_path = os.path.join(img_root, images_dir[0])
            with Image.open(first_img_path) as img:
                W_orig, H_orig = img.size  # PIL: W,H

            sx, sy = W_tgt / float(W_orig), H_tgt / float(H_orig)
            K_rescaled = K.copy()
            K_rescaled[0, 0] *= sx
            K_rescaled[1, 1] *= sy
            K_rescaled[0, 2] *= sx
            K_rescaled[1, 2] *= sy
            fx_res, fy_res = K_rescaled[0, 0], K_rescaled[1, 1]
            FovX = focal2fov(fx_res, W_tgt)
            FovY = focal2fov(fy_res, H_tgt)

            cam_infos = []
            for idx, image_name in tqdm.tqdm(enumerate(images_dir), desc=f"View {view}"):
                if max_samples is not None and idx == max_samples or idx == self.max_frame_num - 1:
                    break

                img_path = os.path.join(img_root, image_name)
                image = Image.open(img_path)
                image = PILtoTorch(image, resolution=resolution)

                mask_path = os.path.join(self.dataroot, 'mask_cihp', f'Camera ({view})',
                                         image_name.replace('jpg', 'png'))
                if os.path.exists(mask_path):
                    mask = Image.open(mask_path).convert('L')
                    mask = PILtoTorch(mask, resolution)
                    mask = (mask > 0).float()
                else:
                    mask = None

                cam_info = {
                    'uid': idx,  # 这里是 time index
                    'camera_id': view,  # 新增：视角 id
                    'image': image,
                    'image_path': img_path,
                    'image_name': image_name,
                    'image_width': W_tgt,
                    'image_height': H_tgt,
                    'R': R,
                    'T': T,
                    'FovX': FovX,
                    'FovY': FovY,
                    'time': float(idx / max(1, len(images_dir))),  # 归一化时间
                    'mask': mask
                }
                cam_infos.append(cam_info)

            samples_by_view[view] = cam_infos

        return samples_by_view

    def __len__(self):
        # 返回“时间长度”（对齐后）
        return self.num_frames

    def get_frame(self, t, view):
        """显式获取某一帧某一视角"""
        return self.samples_by_view[view][t]


#
#     img_root = os.path.join(self.dataroot, f'Camera ({view})')
#     images_dir = os.listdir(img_root)
#     images_dir.sort(key=lambda x: int(x.split('_')[4]))  # frame id
#
#     annots = json.load(open(os.path.join(self.dataroot, 'annots.json'), 'r'))
#
#     cur_view_idx = self.camera_id_pool.index(view)
#     K = np.asarray(annots['cams']['20190823']['K'][cur_view_idx])
#     R = np.asarray(annots['cams']['20190823']['R'][cur_view_idx])
#     T = np.asarray(annots['cams']['20190823']['T'][cur_view_idx])
#
#     fitst_img_path = os.path.join(img_root, images_dir[0])
#     with Image.open(fitst_img_path) as img:
#         W_orig, H_orig = img.size  # PIL: W,H
#     H_tgt, W_tgt = resolution
#     sx, sy = W_tgt / float(W_orig), H_tgt / float(H_orig)
#     K_rescaled = K.copy()
#     K_rescaled[0, 0] *= sx  # fx
#     K_rescaled[1, 1] *= sy  # fy
#     K_rescaled[0, 2] *= sx  # cx
#     K_rescaled[1, 2] *= sy  # cy
#     fx_res, fy_res = K_rescaled[0, 0], K_rescaled[1, 1]
#     FovX = focal2fov(fx_res, W_tgt)
#     FovY = focal2fov(fy_res, H_tgt)
#
#     cam_infos = []
#     for idx, image_name in tqdm.tqdm(enumerate(images_dir)):
#         if max_samples is not None and idx == max_samples:
#             print(f'Max samples {max_samples} reached')
#             break
#         img_path = os.path.join(img_root, image_name)
#         image = Image.open(img_path)
#         image = PILtoTorch(image, resolution=resolution)
#         mask_path = os.path.join(self.dataroot, 'mask_cihp', f'Camera ({view})', image_name.replace('jpg', 'png'))
#         if os.path.exists(mask_path):
#             mask = Image.open(mask_path).convert('L')
#             mask = PILtoTorch(mask, resolution)
#             mask = (mask > 0).float()
#         else:
#             mask = None
#         cam_info = {'uid': idx, 'image': image, 'image_path': img_path, 'image_name': image_name,
#                     'image_width': W_tgt, 'image_height': H_tgt,
#                     'R': R, 'T': T, 'FovX': FovX, 'FovY': FovY,
#                     'time': float(idx / len(images_dir)), 'mask': mask}
#         cam_infos.append(cam_info)
#     return cam_infos
#
#
# def __len__(self):
#     return len(self.samples)
#
# # def __getitem__(self, idx):
# #     # Fetch the CameraInfo object for the given index
# #     cam_info = self.samples[idx]
# #     return Camera(cam_info)


def make_window_keys(num_frames: int, K: int, stride: int):
    keys = []
    t = 0
    while t + K <= num_frames:
        keys.append(t)  # 每个 key 是一个窗口的起点
        t += stride
    return keys


# class WindowedCameraDataset(Dataset):
#     """把单帧 CameraDataset 封装成窗口样本：每个样本是 K 连续帧"""
#
#     def __init__(self, base_ds: CameraDataset, K: int = 4, stride: int = None, sort_by_time: bool = True):
#         self.base = base_ds
#         self.K = K
#         self.stride = stride if stride is not None else K  # 无重叠：默认为 K；想要重叠就设 K//2 等
#         self.keys = make_window_keys(len(self.base.samples), K=self.K, stride=self.stride)
#
#     def __len__(self):
#         return len(self.keys)
#
#     def __getitem__(self, idx):
#         start = self.keys[idx]
#         # 连续 K 帧（升序）
#         items = [Camera(self.base.samples[i]) for i in range(start, start + self.K)]
#         return items
class WindowedCameraDataset(Dataset):
    """
    每个样本：多视角输入
      return: dict[camera_id] -> List[Camera] (长度 K)
    """

    def __init__(self, base_ds: CameraDataset, K: int = 4, stride: int = None,
                 views=None,  # 可只取部分视角
                 num_views_per_sample=None,  # 可每次随机抽 N 个视角
                 random_views=False):
        self.base = base_ds
        self.K = K
        self.stride = stride if stride is not None else K

        self.views = list(views) if views is not None else list(self.base.views)
        self.num_views_per_sample = num_views_per_sample
        self.random_views = random_views

        # 用对齐后的时间长度来做窗口
        self.keys = make_window_keys(self.base.num_frames, K=self.K, stride=self.stride)

    def __len__(self):
        return len(self.keys)

    def _pick_views(self):
        if self.num_views_per_sample is None or self.num_views_per_sample >= len(self.views):
            return self.views
        if not self.random_views:
            # 固定取前 N 个（确定性）
            return self.views[:self.num_views_per_sample]
        # 随机取 N 个（训练时常用）
        return list(np.random.choice(self.views, size=self.num_views_per_sample, replace=False))

    def __getitem__(self, idx):
        start = self.keys[idx]
        view_ids = self._pick_views()

        out = {}
        for v in view_ids:
            # 连续 K 帧
            cams = [Camera(self.base.samples_by_view[v][t]) for t in range(start, start + self.K)]
            out[v] = cams
        return out


def collate_window(batch):
    # batch_size=1 时，DataLoader 会给你一个长度为1的列表
    return batch[0]


class DistributedWindowSampler(Sampler):
    """
    只打乱“窗口顺序”，窗口内部帧保持升序。
    多卡按窗口切分，确保各 rank 样本数一致（配合 drop_last=True）。
    """

    def __init__(self, keys, num_replicas: int, rank: int, shuffle: bool = True, drop_last: bool = True, seed: int = 0):
        self.keys = list(keys)
        self.R = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self._seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self._seed + self._epoch)
        idxs = list(range(len(self.keys)))
        if self.shuffle:
            rng.shuffle(idxs)

        # 对齐长度，保证各 rank 数量一致
        if self.drop_last:
            total = (len(idxs) // self.R) * self.R
            idxs = idxs[:total]
        else:
            total = math.ceil(len(idxs) / self.R) * self.R
            if total > len(idxs):
                idxs += idxs[: (total - len(idxs))]

        per = total // self.R
        start = self.rank * per
        end = start + per
        for i in idxs[start:end]:
            yield i

    def __len__(self):
        if self.drop_last:
            return len(self.keys) // self.R
        return math.ceil(len(self.keys) / self.R)


if __name__ == '__main__':
    base_ds = CameraDataset(dataset_name='zju', views=[1,2,3,4], resolution=(518, 518), max_frame_num=20)
    win_ds = WindowedCameraDataset(base_ds, K=4, stride=2, num_views_per_sample=10)
    print(len(win_ds))
    for i in range(len(win_ds)):
        sample = win_ds[i]
        print(f"Sample {i}:")
        for v, cams in sample.items():
            print(f"  View {v}: {len(cams)} frames")
        if i >= 2:
            break
