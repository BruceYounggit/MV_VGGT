"""
By Yunfei on 2025-01-12
Downsample the resolution of the image by a factor of 2 for saving memory and computation.
"""
import os
import sys
import torch
from PIL import Image
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

specified_cams = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]


def down_resolution(img_path, save_path, factor=2):
    cam_path_list = sorted(os.listdir(img_path))
    new_cam_index = 1
    for cam_p in cam_path_list:
        if 'cam' not in cam_p and int(cam_p[3:]) not in specified_cams:
            continue
        cam_path = os.path.join(img_path, cam_p)
        frames_list = sorted(os.listdir(cam_path))
        # 补足new_cam_index为cam01，cam02，...，cam09，cam10，...，cam99
        new_cam_p = f'cam{new_cam_index:02d}'
        os.makedirs(os.path.join(save_path, new_cam_p), exist_ok=True)
        new_cam_index += 1
        for frame in tqdm(frames_list):
            frame_path = os.path.join(cam_path, frame)
            img = Image.open(frame_path)
            img = transforms.Resize((img.size[1] // factor, img.size[0] // factor))(img)
            img.save(os.path.join(save_path, cam_p, frame))
            # print(f'Save {os.path.join(save_path, cam_p, frame)}')


if __name__ == '__main__':
    img_path = '/mnt/d/yunfei-174/FourDGaussian/data/multipleview/1080_Dance_Dunhuang_Pair_f14f15'
    save_path = '/mnt/d/yunfei-174/FourDGaussian/data/multipleview/1080_Dance_Dunhuang_Pair_f14f15_low'
    down_resolution(img_path, save_path, factor=2)
    print('Downsample done.')
