"""
检查各个视角相机参数
"""
import numpy as np

came_dir = '/mnt/d/Datasets/I3D-Human/ID1_1-train/cameras.pkl'
with open(came_dir, 'rb') as f:
    cameras = np.load(f,allow_pickle=True)
    print(f'load camera done.')
    existed=[]
    for k, v in cameras.items():
        view_k=k.split('_')[-1].split('.')[0]
        if view_k in existed:
            continue
        print(f'camera: {k},  \nintrinsics:\n, {v["intrinsics"]}, \nextrinsics: \n,{v["extrinsics"]}')
        existed.append(view_k)
pass
