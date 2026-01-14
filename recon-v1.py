import math
import time

# noinspection PyUnresolvedReferences
import numpy as np
import random
import os
import torch
import torch.backends.cudnn as cudnn

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

from utils.loss_utils import l1_loss, ssim
# from scene import render
import sys
from scene import Scene
from scene.gaussian_render_yf import render
# from utils.general_utils import safe_state
# import uuid
from utils.image_utils import psnr
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
# from utils.timer import Timer
# from utils.loader_utils import FineSampler, get_stamp_list
# import lpips
# from utils.scene_utils import render_training_image
# from time import time
# import copy
from vis import show_tensor_images
# from vggt.models.vggt import VGGT
import datetime
from my_utils.sample_custom import infinite_sampler
from my_utils.loss_fn import l1_loss
from src.vggt.models.vggt import VGGT
from src.streamvggt.models.streamvggt import StreamVGGT

to8b = lambda x: (255 * np.clip(x.cpu().numpy(), 0, 1)).astype(np.uint8)


def isdebugging():
    gettrace = getattr(sys, 'gettrace', None)

    if gettrace is None:
        return False
    else:
        if gettrace():
            return True
        else:
            return False


def training(args):
    devices = ['cuda:0', 'cuda:1']
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = False

    # model = GaussianModel(vggt_pretrain='/mnt/d/Pycharm_jobs/VGGT/checkpoints/model.pt').to(devices[0])
    print(f'Loading models')
    model = StreamVGGT()
    teacher = VGGT()
    ckpt = torch.load(args.pretrained, map_location=devices[0])
    teacher.load_state_dict(ckpt)
    if args.pretrained and not args.resume:
        print(f'Loading pretrained VGGT from {args.pretrained}')
        ckpt_student = torch.load(args.pretrained, map_location=devices[0])
        model.load_state_dict(ckpt_student, strict=False)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    if args.long_context:
        model.fixed_input_length = False

    scene = Scene(args, model, teacher, train=True)
    # # 直接调用stable diffusion模型
    # from stable_diffusion import StableDiffusionModel
    # model = VGGT(enable_track=False)#应嵌入gaussians
    # train_cams = scene.train_cameras
    # test_cams = scene.test_cameras
    time_log = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    if isdebugging():
        logdir = os.path.join(args.model_path, args.expname, 'debug')
    else:
        logdir = os.path.join(args.model_path, args.expname, time_log)
    os.makedirs(logdir, exist_ok=True)
    train_logdir = os.path.join(logdir, 'train')
    print(f'Reconstruction Begin.')
    # hot-start stage
    reconstruction(args, model, scene, logdir=train_logdir, train=True, devices=devices, stage='hot-start')
    print(f'Coarse stage done.')
    # # short window fine stage
    # reconstruction(args, model, scene, logdir=train_logdir, train=True, devices=devices, stage='short-window')
    # # open-loop long window fine stage
    # reconstruction(args, model, scene, logdir=train_logdir, train=True, devices=devices, stage='long-window')


def reconstruction(args, model, teacher, scene, logdir, train=True, stage='coarse', iteration_begin=0,
                   iteration_end=30000,
                   **kwargs):
    devices = kwargs['devices']
    if 'hot-start' in stage:
        iteration_begin = 0
        iteration_end = args.hotstart_iterations
    elif 'short-window' in stage:
        iteration_begin = args.hotstart_iterations
        iteration_end = args.short_window_iterations
    elif 'long-window' in stage:
        iteration_begin = args.short_window_iterations
        iteration_end = args.long_window_iterations
    else:
        raise NotImplementedError(f'Stage {stage} not implemented.')
    model.training_setup(args)
    model.train()
    # if train:
    # dataloader = DataLoader(scene.train_cameras, shuffle=True, batch_size=args.batch_size, num_workers=4,
    #                         drop_last=True)
    train_cams = scene.getTrainCameras()
    # test_cams=scene.getTestCameras()
    # viewpoint_stack = None
    train_loader = infinite_sampler(train_cams, args.batch_size, args.short_window_size, maxtime=train_cams.maxtime)
    # loader = iter(train_loader)
    bg_color = torch.tensor([0.0, 0.0, 0.0]).cuda()
    if 'I3D-Human' in args.source_path:
        bg_color = torch.tensor([0.0, 0.0, 0.0]).cuda()
    t0 = time.time()
    for iteration in range(iteration_begin, iteration_end):
        batch_data = next(train_loader)
        # 每1000次迭代，增加sh的阶数
        if iteration % 1000 == 0:
            model.oneupSHdegree()

        images = []
        gt_images = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        masks = []

        # training
        frame_ts = []
        for vi, viewpoint in enumerate(batch_data):
            frame_ts.append(viewpoint.time)
            render_pkg = render(viewpoint, model, args, bg_color=bg_color, stage=stage)
            image, viewspace_point_tensor, visibility_filter, radii, render_depth, net_depth = (render_pkg["render"],
                                                                                                render_pkg[
                                                                                                    "viewspace_points"],
                                                                                                render_pkg[
                                                                                                    "visibility_filter"],
                                                                                                render_pkg["radii"],
                                                                                                render_pkg[
                                                                                                    'render_depth'],
                                                                                                render_pkg["net_depth"])
            gt_image = viewpoint.original_image.to(image.device)
            images.append(image.unsqueeze(0))
            # masks.append(torch.ones_like(image))
            gt_images.append(gt_image.unsqueeze(0))
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
        """
        这里viewspace_point_tensor的retain_grad本来是True，加入列表后就不是了
        """
        # cat
        image_tensor = torch.cat(images, dim=0).cuda()
        gt_image_tensor = torch.cat(gt_images, dim=0).cuda()
        radii = torch.cat(radii_list, dim=0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list, dim=0).cuda().any(dim=0)
        # viewspace_point_tensor=torch.cat(viewspace_point_tensor_list, dim=0).cuda()

        # save the image
        if iteration % 10 == 0:
            show_tensor_images(image_tensor, save_dir=os.path.join(logdir, f'train_iter{iteration}'))

        lL1 = l1_loss(image_tensor, gt_image_tensor)
        psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
        loss = lL1
        if args.lambda_dssim != 0:
            ssim_loss = ssim(image_tensor, gt_image_tensor)
            loss += args.lambda_dssim * ssim_loss
        loss.backward()
        # 聚合梯度
        viewspace_point_tensor_grad = torch.stack([v.grad for v in viewspace_point_tensor_list], dim=0).sum(0)

        if torch.isnan(loss).any() or torch.isinf(loss).any():
            print(f'loss is nan or inf, skip this iteration')
            continue
        t1 = time.time()
        print(f'iter{iteration}, loss={loss.item()}, l1={lL1.item():.6f}, psnr={psnr_.item():.2f}, '
              f'ssim={ssim_loss.item() if args.lambda_dssim != 0 else 0:.6f}, '
              f'num_prim={model.num_primitives}, '
              f'time:{t1 - t0:.2f}s')
        """
        每隔x次迭代，测试一次
        with torch.no_grad():
        if iteration in args.test_iterations:
            test_logdir = os.path.join(logdir, f'test_iter{iteration}')
        """
        """
        Densification of Gaussians ( splitting, pruning, merging )
        """
        opacity_threshold = args.opacity_threshold_coarse
        grad_threshold = args.densify_grad_threshold_coarse
        size_threshold = 20
        if iteration < args.densify_until_iter:
            # keep track of max raddi in image-space for pruning
            model.max_radii2D[visibility_filter] = torch.max(model.max_radii2D[visibility_filter],
                                                             radii[visibility_filter])
            model.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
            people_num = 1  # for I3D-Human
            s_res = math.sqrt((518 * 518) / (1920 * 1080))
            s_detail = 1.0
            max_prims = int(80000 * people_num * s_res * s_detail)  # 28777
            min_prims = int(0.35 * max_prims)  # 10071

            # if iteration > args.densify_from_iter and iteration % args.densification_interval == 0:
            #     if model.num_primitives < max_prims:
            #         model.densify(grad_threshold, opacity_threshold, scene.camera_extent, mode='clone')
            #         model.densify(grad_threshold, opacity_threshold, scene.camera_extent, mode='split')
            #
            # if iteration > args.pruning_from_iter and iteration % args.pruning_interval == 0 and model.num_primitives > min_prims:
            #     model.prune(opacity_threshold, size_threshold, frame_t=frame_ts[-1])

        """
        reset opacity
        """
        if iteration % args.opacity_reset_interval == 0:
            # model.reset_opacity()
            pass
        """
        optimizer step
        """
        model.optimizer.step()
        model.optimizer.zero_grad()

        """
        save model
        """
        if iteration in args.save_iterations:
            save_logdir = os.path.join(logdir, 'checkpoints')
            os.makedirs(save_logdir, exist_ok=True)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    parser.add_argument('--source_path', type=str,
                        # default='/mnt/d/Datasets/I3D-Human'
                        default='/mnt/d/Datasets/PKU/part1/1080_Dance_Dunhuang_Single_f14'
                        )
    parser.add_argument('--model_path', type=str, default='/mnt/d/Pycharm_jobs/MV_VGGT/log')
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[3000, 7000, 15000])
    parser.add_argument("--save_iterations", nargs="+", type=int,
                        default=[3000, 7000, 15000, 20000, 30000])
    args = parser.parse_args(sys.argv[1:])
    if args.configs:
        # import mmcv
        from mmengine.config import Config
        from utils.params_utils import merge_hparams

        config = Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    training(args)
