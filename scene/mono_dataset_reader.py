from typing import NamedTuple
import os

import math
import numpy as np
import sys
import json
from tqdm import tqdm
from easydict import EasyDict as edict

from scene.dataset_readers import getNerfppNorm, getNerfppNorm_custom

sys.path.append("../..")
sys.path.append("..")
# import torch
# import json
# from pathlib import Path
from plyfile import PlyData, PlyElement
# from ..utils.sh_utils import SH2RGB
from utils.graphics_utils import BasicPointCloud, focal2fov
from utils.general_utils import PILtoTorch
# from tqdm import tqdm
from PIL import Image
from vis import show_tensor_images
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, qvec2rotmat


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


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    data_cameras: list
    ply_path: str
    maxtime: int
    video_cameras: list = None
    nerf_normalization: dict = None


def estimate_normals(points, k=16):
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k))
    normals = np.asarray(pcd.normals)
    return normals


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    try:
        normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    except:
        print(f'ply file {path} has no normal information.')
        normals = estimate_normals(positions)
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def load_cam_params(path):
    with open(path, 'rb') as f:
        cameras = np.load(f, allow_pickle=True)
    return cameras


def read_I3D_human(d_split='ID1_1', train=True, viewnum='01', resolution=(518, 518)):
    dataroot = '/mnt/d/Datasets/I3D-Human'
    print(f'Reading mono video from {dataroot}')
    split_root = os.path.join(dataroot, d_split) + '-train' if train else os.path.join(dataroot, d_split) + '-novelview'
    img_root = os.path.join(split_root, 'images')
    images_dir = os.listdir(img_root)
    images_dir = [f for f in images_dir if f.endswith(f'view_{viewnum}.png')]
    images_dir.sort()
    cam_infos = []
    # read camera parameters
    cameras = load_cam_params(split_root + '/cameras.pkl')

    for idx, image_name in enumerate(images_dir):
        img_path = os.path.join(img_root, image_name)
        image = Image.open(img_path)
        W0, H0 = image.size
        image = PILtoTorch(image, resolution)
        H, W = image.shape[1], image.shape[2]
        # 读取mask，像素值处理为0-1
        mask_path = img_path.replace('images', 'masks')
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
            mask = PILtoTorch(mask, resolution)
            mask = (mask > 0.5).float()
        else:
            mask = None
        intrinsic = cameras[image_name.split('.')[0]]['intrinsics']
        extrinsic = cameras[image_name.split('.')[0]]['extrinsics']
        R_e = extrinsic[:3, :3].astype(np.float32)
        t_e = extrinsic[:3, 3].astype(np.float32)

        # R_wc = R_e.T
        # t_wc = -(R_e.T @ t_e)  # ← C2W -> W2C
        R_wc = R_e
        t_wc = t_e
        # 缩放内参到 (W,H)
        fx0, fy0 = intrinsic[0, 0], intrinsic[1, 1]
        # cx0, cy0 = intrinsic[0, 2], intrinsic[1, 2]
        sx, sy = W / float(W0), H / float(H0)
        fx, fy = fx0 * sx, fy0 * sy
        # cx, cy = cx0 * sx, cy0 * sy

        FovX = 2 * math.atan(W / (2 * fx))
        FovY = 2 * math.atan(H / (2 * fy))
        # 2*math.atan(pixels/(2*focal))
        cam_info = CameraInfo(uid=idx, image=image, image_path=img_path, image_name=image_name,
                              image_width=image.shape[2], image_height=image.shape[1],
                              R=R_wc, T=t_wc, FovY=FovY, FovX=FovX,
                              time=float(idx / len(images_dir)), mask=mask)
        cam_infos.append(cam_info)
    print(f'Loaded {len(cam_infos)} images from {img_root}.')
    ply_path = os.path.join(split_root, 'points.ply')
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None
    scene_info = SceneInfo(point_cloud=pcd,
                           data_cameras=cam_infos,
                           maxtime=len(images_dir),
                           ply_path=ply_path)
    return scene_info


def read_PKU(train=True, view=0, resolution=(518, 518)):
    dataroot = '/mnt/d/Datasets/PKU/part1/1080_Dance_Dunhuang_Single_f14'
    print(f'Reading mono video from {dataroot}')
    img_root = os.path.join(dataroot, f'per_view/cam_{view}', 'images')
    images_dir = os.listdir(img_root)
    images_dir = [f for f in images_dir if f.endswith('.png')]
    images_dir.sort()
    cameras_extrinsic_file = os.path.join(dataroot, "sparse_/images.bin")
    cameras_intrinsic_file = os.path.join(dataroot, "sparse_/cameras.bin")
    cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
    cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    cur_cam = view + 1
    cur_img_info = cam_extrinsics[cur_cam]

    R = np.transpose(qvec2rotmat(cur_img_info.qvec))
    T = np.array(cur_img_info.tvec)
    fx = fy = cam_intrinsics[cur_cam].params[0]
    H, W = cam_intrinsics[cur_cam].height, cam_intrinsics[cur_cam].width
    FovX = focal2fov(fx, W)
    FovY = focal2fov(fy, H)
    cam_infos = []
    for idx, image_name in enumerate(images_dir):
        img_path = os.path.join(img_root, image_name)
        image = Image.open(img_path)
        image = PILtoTorch(image, resolution=resolution)
        # H, W = image.shape[1], image.shape[2]
        mask_path = img_path.replace('images', 'com').replace('.png', '.jpg')
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
            mask = PILtoTorch(mask)
            mask = (mask > 0.5).float()
        else:
            mask = None
        cam_info = CameraInfo(uid=idx, image=image, image_path=img_path, image_name=image_name,
                              image_width=image.shape[2], image_height=image.shape[1],
                              R=R, T=T, FovY=FovY, FovX=FovX,
                              time=float(idx / len(images_dir)), mask=mask)
        cam_infos.append(cam_info)

    # print(f'Loaded {len(images_dir)} images from {img_root}.')
    ply_path = os.path.join(dataroot, 'points3D_multipleview.ply')
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None
    scene_info = SceneInfo(point_cloud=pcd,
                           data_cameras=cam_infos,
                           maxtime=len(images_dir),
                           ply_path=ply_path)
    return scene_info


def read_ZJU_MoCap(train=True, view=1, resolution=(518, 518)):
    dataroot = '/mnt/d/Datasets/ZJU-MoCap/CoreView_313'
    print(f'Reading mono video from {dataroot}')
    img_root = os.path.join(dataroot, f'Camera ({view})')
    images_dir = os.listdir(img_root)
    images_dir.sort(key=lambda x: int(x.split('_')[4]))  # frame id

    annots = json.load(open(os.path.join(dataroot, 'annots.json'), 'r'))
    camera_id_pool = os.listdir(dataroot)
    camera_id_pool = [int(x.split(' ')[1][1:-1]) for x in camera_id_pool if x.startswith('Camera')]
    camera_id_pool.sort()
    cur_view_idx = camera_id_pool.index(view)
    K = np.asarray(annots['cams']['20190823']['K'][cur_view_idx])
    R = np.asarray(annots['cams']['20190823']['R'][cur_view_idx])
    T = np.asarray(annots['cams']['20190823']['T'][cur_view_idx])
    fx, fy = K[0, 0], K[1, 1]
    H = W = 1024
    FovX = focal2fov(fx, W)
    FovY = focal2fov(fy, H)
    cam_infos = []
    for idx, image_name in enumerate(images_dir):
        img_path = os.path.join(img_root, image_name)
        image = Image.open(img_path)
        image = PILtoTorch(image, resolution=resolution)
        mask_path = img_path.replace('images', 'mask_cihp').replace('.jpg', '.png')
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
            mask = PILtoTorch(mask)
            mask = (mask > 0.5).float()
        else:
            mask = None
        cam_infos.append(CameraInfo(uid=idx, image=image, image_path=img_path, image_name=image_name,
                                    image_width=image.shape[2], image_height=image.shape[1],
                                    R=R, T=T, FovY=FovY, FovX=FovX,
                                    time=float(idx / len(images_dir)), mask=mask))
    return cam_infos


def read_ZJU_MoCap_MultiView(views=[1, 2], resolution=(518, 518), max_samples=5):
    dataroot = '/mnt/d/Datasets/ZJU-MoCap/CoreView_313'
    all_cam_infos = []
    print(f'Reading multi-view video from {dataroot}')

    annots = json.load(open(os.path.join(dataroot, 'annots.json'), 'r'))
    cam_date = '20190823'
    cams_K = annots['cams'][cam_date]['K']
    cams_R = annots['cams'][cam_date]['R']
    cams_T = annots['cams'][cam_date]['T']
    H_tgt, W_tgt = resolution
    # samples_by_view = {}
    camera_id_pool = os.listdir(dataroot)
    camera_id_pool = [int(x.split(' ')[1][1:-1]) for x in camera_id_pool if x.startswith('Camera')]
    camera_id_pool.sort()
    cam_infos = []
    for view in views:

        img_root = os.path.join(dataroot, f'Camera ({view})')
        images_dir = os.listdir(img_root)
        images_dir.sort(key=lambda x: int(x.split('_')[4]))  # frame id

        # 取该 view 的标定（靠 camera_id_pool 找索引）
        cur_view_idx = camera_id_pool.index(view)
        K = np.asarray(cams_K[cur_view_idx])
        R = np.asarray(cams_R[cur_view_idx])
        T = np.asarray(cams_T[cur_view_idx]).squeeze()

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

        for idx, image_name in tqdm(enumerate(images_dir), desc=f"View {view}"):
            if max_samples is not None and idx == max_samples:
                break

            img_path = os.path.join(img_root, image_name)
            image = Image.open(img_path)
            image = PILtoTorch(image, resolution=resolution)

            mask_path = os.path.join(dataroot, 'mask_cihp', f'Camera ({view})',
                                     image_name.replace('jpg', 'png'))
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert('L')
                mask = PILtoTorch(mask, resolution)
                mask = (mask > 0).float()
            else:
                mask = None

            cam_info = edict({
                'uid': idx,
                'camera_id': view,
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
            })
            cam_infos.append(cam_info)
        # all_cam_infos.append(cam_infos)
        print(f'View {view}: Loaded {len(cam_infos)} images from {img_root}.')
    # print(f'Loaded {len(images_dir)} images from {img_root}.')
    ply_path = os.path.join('/mnt/d/yunfei/MV_VGGT/examples/ZJU-Mocap/points.ply')
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None
    nerf_normalization = getNerfppNorm_custom(cam_infos)
    scene_info = SceneInfo(
        point_cloud=pcd,
        data_cameras=cam_infos,
        maxtime=max_samples,
        ply_path=ply_path,
        nerf_normalization=nerf_normalization)
    print(f'The scene has done. Max time: {scene_info.maxtime}, #cameras: {len(scene_info.data_cameras)}')
    return scene_info


if __name__ == '__main__':
    # I3D-human
    # dataroot = '/mnt/d/Datasets/I3D-Human'
    # d_split = 'ID1_1'
    # eval = False
    # scene_info = read_I3D_human(dataroot, d_split, train=eval, viewnum='01')
    # print(f'scene_info={scene_info}')

    # PKU
    # dataroot = '/mnt/d/Datasets/PKU/part1/1080_Dance_Dunhuang_Single_f14'
    # scene_info = read_PKU(dataroot, train=True, view=0)
    # read_ZJU_MoCap(train=True, view=1)
    read_ZJU_MoCap_MultiView(train=False, views=[1, 2, 3, 4], resolution=(518, 518))
    print(f'Done.')
