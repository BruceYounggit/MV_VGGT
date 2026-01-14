from torch.utils.data import Dataset
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal, focal2fov
import torch
from utils.camera_utils import loadCam
from utils.graphics_utils import focal2fov


class FourDGSdataset(Dataset):
    def __init__(
            self,
            dataset,
            args,
            dataset_type
    ):
        self.dataset = dataset
        self.args = args
        self.dataset_type = dataset_type

    def __getitem__(self, index):
        # breakpoint()

        if self.dataset_type != "PanopticSports":
            try:
                # image, w2c, time = self.dataset[index]
                data_info = self.dataset[index]

                if self.dataset_type == "MultipleView":
                    image, w2c, time, mask = data_info
                    gt_alpha_mask = True
                else:
                    image, w2c, time = data_info
                    mask = None
                    gt_alpha_mask = False
                R, T = w2c
                FovX = focal2fov(self.dataset.focal[0], image.shape[2])
                FovY = focal2fov(self.dataset.focal[0], image.shape[1])
            except:
                caminfo = self.dataset[index]
                image = caminfo.image
                R = caminfo.R
                T = caminfo.T
                FovX = caminfo.FovX
                FovY = caminfo.FovY
                time = caminfo.time
                mask = caminfo.mask
                gt_alpha_mask = False

            try:
                image_path = self.dataset[index].image_path
                # '/mnt/d/common/Datasets/PKU/part1/1080_Dance_Dunhuang_Single_f14/per_view/cam_0/images/000000.png'
                camera_id = self.dataset[index].camera_id
            except:
                image_path = None
                camera_id = None

            # gt_alpha_mask = True if 'ustom' in self.dataset_type else None
            return Camera(colmap_id=index, R=R, T=T, FovX=FovX, FovY=FovY, image=image, gt_alpha_mask=gt_alpha_mask,
                          image_name=f"{index}", uid=index, data_device=torch.device("cuda"), time=time,
                          mask=mask, image_path=image_path, camera_id=camera_id)


    def __len__(self):

        return len(self.dataset)
