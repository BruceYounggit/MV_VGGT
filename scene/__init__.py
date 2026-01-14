#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import random
import json

# from compared.gsplat.gsplat.strategy.ops import sample_add
# from utils.system_utils import searchForMaxIteration
# from scene.dataset_readers import sceneLoadTypeCallbacks
# from scene.gaussian_model_yf import GaussianModel
from scene.dataset import FourDGSdataset
from scene.gaussian_model import GaussianModel
from scene.mono_dataset_reader import read_I3D_human, read_PKU, read_ZJU_MoCap, read_ZJU_MoCap_MultiView
from custom_datasets.FourDdataset import CameraDataset, WindowedCameraDataset, DistributedWindowSampler
from arguments import ModelParams
# from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
# from torch.utils.data import Dataset
from scene.dataset_readers import add_points
from scene.gaussian_render_yf import render


class Scene:
    gaussians: GaussianModel

    def __init__(self, args: ModelParams, gaussians: GaussianModel, load_iteration=1):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.gaussians = gaussians
        # if load_iteration:
        #     if load_iteration == -1:
        #         self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
        #     else:
        #         self.loaded_iter = load_iteration
        #     print("Loading trained model at iteration {}".format(self.loaded_iter))
        if load_iteration is not None:
            self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        # optimizer

        # if os.path.exists(os.path.join(args.source_path, "sparse")):
        #     scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval, args.llffhold)
        #     dataset_type = "colmap"
        # elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
        #     print("Found transforms_train.json file, assuming Blender data set!")
        #     scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval,
        #                                                    args.extension)
        #     dataset_type = "blender"
        # elif os.path.exists(os.path.join(args.source_path, "poses_bounds.npy")):
        #     scene_info = sceneLoadTypeCallbacks["dynerf"](args.source_path, args.white_background, args.eval)
        #     dataset_type = "dynerf"
        # elif os.path.exists(os.path.join(args.source_path, "dataset.json")):
        #     scene_info = sceneLoadTypeCallbacks["nerfies"](args.source_path, False, args.eval)
        #     dataset_type = "nerfies"
        # elif os.path.exists(os.path.join(args.source_path, "train_meta.json")):
        #     scene_info = sceneLoadTypeCallbacks["PanopticSports"](args.source_path)
        #     dataset_type = "PanopticSports"
        # elif os.path.exists(os.path.join(args.source_path, "points3D_multipleview.ply")):
        #     scene_info = sceneLoadTypeCallbacks["MultipleView"](args.source_path)
        #     dataset_type = "MultipleView"
        # else:
        #     assert False, "Could not recognize scene type!"
        # scene_info=sceneLoadTypeCallbacks['MonoVideo'](args.source_path)
        if 'I3D-Human' in args.source_path:
            train_scene_info = read_I3D_human(args.source_path, d_split='ID1_1', viewnum='01', train=True)
            test_scene_info = read_I3D_human(args.source_path, d_split='ID1_1', viewnum='02', train=False)
        elif 'PKU' in args.source_path:
            train_scene_info = read_PKU(args.source_path, train=True, view=0)
            test_scene_info = read_PKU(args.source_path, train=False, view=1)
        elif 'ZJU-MoCap' in args.source_path:
            views = [1, 3, 4, 12]
            train_scene_info = read_ZJU_MoCap_MultiView(views, resolution=(518, 518))
            test_scene_info = read_ZJU_MoCap_MultiView(views=[23], resolution=(518, 518))

        else:
            assert False, "Could not recognize scene type!"
        self.dataset_type = 'MultipleView'
        self.maxtime = train_scene_info.maxtime
        # self.window_size = args.window_size
        # self.dataset_type = dataset_type
        # self.cameras_extent = scene_info.nerf_normalization["radius"]
        # print("Loading Training Cameras")
        # self.train_camera = FourDGSdataset(scene_info.train_cameras, args, dataset_type)
        # print("Loading Test Cameras")
        # self.test_camera = FourDGSdataset(scene_info.test_cameras, args, dataset_type)
        # print("Loading Video Cameras")
        # self.video_camera = FourDGSdataset(scene_info.video_cameras, args, dataset_type)
        # train_cam_framewise =

        # self.test_cameras = CameraDataset(test_scene_info.data_cameras)
        # self.video_camera = cameraList_from_camInfos(scene_info.video_cameras,-1,args)
        # xyz_max = train_scene_info.point_cloud.points.max(axis=0)
        # xyz_min = train_scene_info.point_cloud.points.min(axis=0)
        self.train_camera = FourDGSdataset(train_scene_info.data_cameras, args, dataset_type=self.dataset_type)
        self.test_camera = FourDGSdataset(test_scene_info.data_cameras, args, dataset_type=self.dataset_type)
        # self.video_camera = cameraList_from_camInfos(scene_info.video_cameras,-1,args)
        self.cameras_extent = train_scene_info.nerf_normalization['radius']
        xyz_max = train_scene_info.point_cloud.points.max(axis=0)
        xyz_min = train_scene_info.point_cloud.points.min(axis=0)
        if args.add_points:
            print("add points.")
            # breakpoint()
            # scene_info = train_scene_info._replace(
            #     point_cloud=add_points(train_scene_info.point_cloud, xyz_max=xyz_max, xyz_min=xyz_min))
            train_scene_info.point_cloud = add_points(train_scene_info.point_cloud, xyz_max, xyz_min)
        self.gaussians._deformation.deformation_net.set_aabb(xyz_max, xyz_min)
        if self.loaded_iter:
            # if there is only a coarse model, load it
            existed_trained_files = os.listdir(self.model_path)
            fine_flag = False
            for file_name in existed_trained_files:
                if "point_cloud/iteration_" + str(self.loaded_iter) in file_name:
                    fine_flag = True
            if not fine_flag:
                print("Only coarse model found, loading coarse model.")
                self.gaussians.load_ply(
                    os.path.join(self.model_path, 'point_cloud/coarse_iteration_3000/point_cloud.ply'))
                self.gaussians.load_model(os.path.join(self.model_path, 'point_cloud/coarse_iteration_3000'))
            else:
                print(f'Loading fine model at iteration {self.loaded_iter}')
                self.gaussians.load_ply(os.path.join(self.model_path,
                                                     "point_cloud",
                                                     "iteration_" + str(self.loaded_iter),
                                                     "point_cloud.ply"))
                self.gaussians.load_model(os.path.join(self.model_path,
                                                       "point_cloud",
                                                       "iteration_" + str(self.loaded_iter),
                                                       ))
        else:
            self.gaussians.create_from_pcd(train_scene_info.point_cloud, self.cameras_extent, self.maxtime)

    def getTrainCameras(self, scale=1.0):
        return self.train_camera

    def getTestCameras(self, scale=1.0):
        return self.test_camera

    # def getVideoCameras(self, scale=1.0):
    #     return self.video_camera
    def save(self, iteration, stage):
        if stage == "coarse":
            point_cloud_path = os.path.join(self.model_path, "point_cloud/coarse_iteration_{}".format(iteration))

        else:
            point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
        self.gaussians.save_deformation(point_cloud_path)
