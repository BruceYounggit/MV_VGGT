#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
import json
import os
from time import time

import imageio
import matplotlib.pyplot as plt

gpu_id = 6
os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import numpy as np
import random
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from scene.gaussian_render import render
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from tqdm import tqdm
from utils.image_utils import psnr, masked_psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from torch.utils.data import DataLoader
from utils.timer import Timer
from utils.loader_utils import FineSampler, get_stamp_list
# import lpips
from lpipsPyTorch import lpips
import copy
from utils.person_help import vis
from vis import show_tensor_images  # noqa

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Worker using device: {device}")
# 显示当前可用GPU
print(f'Current GPU:{os.environ["CUDA_VISIBLE_DEVICES"]}, Total GPU:{torch.cuda.device_count()}')

to8b = lambda x: (255 * np.clip(x.cpu().numpy(), 0, 1)).astype(np.uint8)

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def scene_reconstruction(args, testing_iterations, saving_iterations,
                         checkpoint_iterations, checkpoint, debug_from,
                         gaussians, scene, stage, tb_writer, train_iter, timer, first_iter=0):
    vis_save_dir = os.path.join(args.model_path, f'{stage}_vis')
    os.makedirs(vis_save_dir, exist_ok=True)
    test_vis_save_dir = os.path.join(vis_save_dir, 'test')
    os.makedirs(test_vis_save_dir, exist_ok=True)
    gaussians.training_setup(args)
    if checkpoint:
        # breakpoint()
        if stage == "coarse" and stage not in checkpoint:
            print("start from fine stage, skip coarse stage.")
            # process is in the coarse stage, but start from fine stage
            return
        if stage in checkpoint:
            (model_params, first_iter) = torch.load(checkpoint)
            gaussians.restore(model_params, args)

    bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # iter_start = torch.cuda.Event(enable_timing=True)
    # iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0

    final_iter = train_iter

    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1
    # lpips_model = lpips.LPIPS(net="alex").cuda()
    # video_cams = scene.getVideoCameras()
    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    # prepare for test
    # test_cam_loader = DataLoader(test_cams, batch_size=1, shuffle=False, num_workers=16, collate_fn=list)

    if not viewpoint_stack and not args.dataloader:
        # dnerf's branch
        viewpoint_stack = [i for i in train_cams]
        temp_list = copy.deepcopy(viewpoint_stack)

    batch_size = args.batch_size
    print("data loading done")
    if args.dataloader:
        viewpoint_stack = scene.getTrainCameras()
        if args.custom_sampler is not None:
            sampler = FineSampler(viewpoint_stack)
            viewpoint_stack_loader = DataLoader(viewpoint_stack, batch_size=batch_size, sampler=sampler, num_workers=4,
                                                collate_fn=list)
            random_loader = False
        else:
            viewpoint_stack_loader = DataLoader(viewpoint_stack, batch_size=batch_size, shuffle=True, num_workers=4,
                                                collate_fn=list)
            random_loader = True
        loader = iter(viewpoint_stack_loader)

    # dynerf, zerostamp_init
    # breakpoint()
    if stage == "coarse" and args.zerostamp_init:
        load_in_memory = True
        # batch_size = 4
        temp_list = get_stamp_list(viewpoint_stack, 0)
        viewpoint_stack = temp_list.copy()
    else:
        load_in_memory = False
    count = 0
    for iteration in range(first_iter, final_iter + 1):
        # if network_gui.conn == None:
        #     network_gui.try_connect()
        # while network_gui.conn != None:
        #     try:
        #         net_image_bytes = None
        #         custom_cam, do_training, args.convert_SHs_python, args.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
        #         if custom_cam != None:
        #             count += 1
        #             viewpoint_index = (count) % len(video_cams)
        #             if (count // (len(video_cams))) % 2 == 0:
        #                 viewpoint_index = viewpoint_index
        #             else:
        #                 viewpoint_index = len(video_cams) - viewpoint_index - 1
        #             # print(viewpoint_index)
        #             viewpoint = video_cams[viewpoint_index]
        #             custom_cam.time = viewpoint.time
        #             # print(custom_cam.time, viewpoint_index, count)
        #             net_image = render(custom_cam, gaussians, args, background, scaling_modifer, stage=stage,
        #                                cam_type=scene.dataset_type)["render"]
        #
        #             net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2,
        #                                                                                                        0).contiguous().cpu().numpy())
        #         network_gui.send(net_image_bytes, dataset.source_path)
        #         if do_training and ((iteration < int(args.iterations)) or not keep_alive):
        #             break
        #     except Exception as e:
        #         print(e)
        #         network_gui.conn = None

        # iter_start.record()
        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

            # Pick a random Camera

        # dynerf's branch
        if args.dataloader and not load_in_memory:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                print("reset dataloader into random dataloader.")
                if not random_loader:
                    viewpoint_stack_loader = DataLoader(viewpoint_stack, batch_size=args.batch_size, shuffle=True,
                                                        num_workers=32, collate_fn=list)
                    random_loader = True
                loader = iter(viewpoint_stack_loader)

        else:
            idx = 0
            viewpoint_cams = []

            while idx < batch_size:

                viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
                if not viewpoint_stack:
                    viewpoint_stack = temp_list.copy()
                viewpoint_cams.append(viewpoint_cam)
                idx += 1
            if len(viewpoint_cams) == 0:
                continue
        # print(len(viewpoint_cams))
        # breakpoint()
        # Render
        if (iteration - 1) == debug_from:
            args.debug = True
        images = []
        gt_images = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        masks = []
        for vi, viewpoint_cam in enumerate(viewpoint_cams):
            render_pkg = render(viewpoint_cam, gaussians, args, background, stage=stage, cam_type=scene.dataset_type)
            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg[
                "viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

            if scene.dataset_type != "PanopticSports":
                gt_image = viewpoint_cam.original_image.cuda()
                mask = (viewpoint_cam.mask).to(image)
                # masked_image = image * mask
                # images.append(masked_image.unsqueeze(0))
                images.append(image.unsqueeze(0))
                masks.append(mask)
            else:
                gt_image = viewpoint_cam['image'].cuda()
                images.append(image.unsqueeze(0))
                masks.append(torch.ones_like(image))

            gt_images.append(gt_image.unsqueeze(0))
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)
            # save the image
            if (iteration % 100 == 0 or iteration == final_iter or iteration == first_iter) and vi == 0:
                cam_id = viewpoint_cam.camera_id
                vis(img_list=[gt_image, image],
                    name_list=[f'itr{iteration}_gt_{cam_id}', f'itr{iteration}_pred_{cam_id}'],
                    save_dir=os.path.join(vis_save_dir, f'_stage{stage}_iter{iteration}_cam{cam_id}.png'))
        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
        image_tensor = torch.cat(images, 0)
        gt_image_tensor = torch.cat(gt_images, 0)
        masks = torch.cat(masks, 0)[:, None, :, :]

        # Loss
        # breakpoint()
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
        # Ll1 = masked_l1_loss(image_tensor, gt_image_tensor, masks)
        psnr_mask = masked_psnr(image_tensor, gt_image_tensor, masks).mean().double()
        # norm

        loss = Ll1
        if stage == "fine" and args.time_smoothness_weight != 0:
            # tv_loss = 0
            tv_loss = gaussians.compute_regulation(args.time_smoothness_weight, args.l1_time_planes,
                                                   args.plane_tv_weight)
            loss += tv_loss
        if args.lambda_dssim != 0:
            ssim_loss = ssim(image_tensor, gt_image_tensor)
            # ssim_loss = masked_ssim(image_tensor, gt_image_tensor, mask=masks)
            loss += args.lambda_dssim * (1.0 - ssim_loss)
        # if args.lambda_lpips !=0:
        #     lpipsloss = lpips_loss(image_tensor,gt_image_tensor,lpips_model)
        #     loss += args.lambda_lpips * lpipsloss

        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        # iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            total_point = gaussians._xyz.shape[0]
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "point": f"{total_point}",
                                          "psnr_mask": f"{psnr_mask:.{2}f}",
                                          "L1": f"{Ll1:.{7}f}",
                                          "ssim": f"{ssim_loss:.{7}f}"})
                progress_bar.update(10)
            if iteration == args.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            # training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end),
            #                 testing_iterations, scene, render, [args, background], stage, scene.dataset_type)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration, stage)
            test_rd = 0
            if iteration % 1000 == 0:
                # 测试其在测试集上的效果，每隔250个样例取样
                # rd = random.randint(0, 10)  # rd：从0到250之间随机取一个数
                total_psnr = total_ssim = total_lpips = 0
                for tview in test_cams:
                    test_render = render(tview, gaussians, args, background, stage=stage, cam_type=scene.dataset_type)
                    test_render = test_render["render"][None]
                    test_gt = tview.original_image.to(test_render)[None]
                    test_mask = tview.mask.to(test_render)
                    test_psnr = masked_psnr(test_render, test_gt, mask=test_mask).mean().double()
                    # test_ssim = masked_ssim(test_render, test_gt, mask=test_mask).mean().double()
                    test_lpips = lpips(test_render, test_gt, net_type='vgg').mean().double()
                    total_psnr += test_psnr
                    # total_ssim += test_ssim
                    total_lpips += test_lpips
                    # save the image
                    cam_id = tview.camera_id
                    vis(img_list=[test_gt[0], test_render[0]],
                        name_list=[f'itr{iteration}_gt_{cam_id}', f'itr{iteration}_pred_{cam_id}'],
                        save_dir=os.path.join(test_vis_save_dir, f'test_cam{cam_id}.png'))
                total_psnr /= len(test_cams)
                total_ssim /= len(test_cams)
                total_lpips /= len(test_cams)

                print(
                    f'psnr: {total_psnr:.4f}, ssim: {total_ssim:.4f}, lpips: {total_lpips:.4f}\n')
                with open(os.path.join(args.model_path, f'{stage}_test.txt'), 'a') as f:
                    f.write(
                        f'iter: {iteration}, psnr: {total_psnr:.4f}, ssim: {total_ssim:.4f}, lpips: {total_lpips:.4f}\n')

            # total_images.append(to8b(temp_image).transpose(1,2,0))
            timer.start()
            # Densification
            if iteration < args.densify_until_iter:  # 10000
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                     radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)

                if stage == "coarse":
                    opacity_threshold = args.opacity_threshold_coarse
                    densify_threshold = args.densify_grad_threshold_coarse
                else:
                    opacity_threshold = args.opacity_threshold_fine_init - iteration * (
                            args.opacity_threshold_fine_init - args.opacity_threshold_fine_after) / (
                                            args.densify_until_iter)
                    densify_threshold = args.densify_grad_threshold_fine_init - iteration * (
                            args.densify_grad_threshold_fine_init - args.densify_grad_threshold_after) / (
                                            args.densify_until_iter)
                if iteration > args.densify_from_iter and iteration % args.densification_interval == 0 and \
                        gaussians.get_xyz.shape[0] < 360000:
                    size_threshold = 20 if iteration > args.opacity_reset_interval else None

                    gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold, 5, 5,
                                      scene.model_path, iteration, stage)
                if iteration > args.pruning_from_iter and iteration % args.pruning_interval == 0 and \
                        gaussians.get_xyz.shape[0] > 200000:
                    size_threshold = 20 if iteration > args.opacity_reset_interval else None

                    gaussians.prune(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)

                # if iteration > args.densify_from_iter and iteration % args.densification_interval == 0 :
                if iteration % args.densification_interval == 0 and gaussians.get_xyz.shape[
                    0] < 360000 and args.add_point:
                    gaussians.grow(5, 5, scene.model_path, iteration, stage)
                    # torch.cuda.empty_cache()
                if iteration % args.opacity_reset_interval == 0:
                    print("reset opacity")
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < args.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if (iteration in checkpoint_iterations) or (iteration == final_iter):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration),
                           scene.model_path + "/chkpnt" + f"_{stage}_" + str(iteration) + ".pth")


def prepare_output_and_logger(expname):
    if not args.model_path:
        # if os.getenv('OAR_JOB_ID'):
        #     unique_str=os.getenv('OAR_JOB_ID')
        # else:
        #     unique_str = str(uuid.uuid4())
        unique_str = expname

        args.model_path = os.path.join("./output/", unique_str)
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


# def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene: Scene, renderFunc,
#                     renderArgs, stage, dataset_type):
#     if tb_writer:
#         tb_writer.add_scalar(f'{stage}/train_loss_patches/l1_loss', Ll1.item(), iteration)
#         tb_writer.add_scalar(f'{stage}/train_loss_patchestotal_loss', loss.item(), iteration)
#         tb_writer.add_scalar(f'{stage}/iter_time', elapsed, iteration)
#
#     # Report test and samples of training set
#     if iteration in testing_iterations:
#         torch.cuda.empty_cache()
#         #
#         validation_configs = ({'name': 'test',
#                                'cameras': [scene.getTestCameras()[idx % len(scene.getTestCameras())] for idx in
#                                            range(10, 5000, 299)]},
#                               {'name': 'train',
#                                'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
#                                            range(10, 5000, 299)]})
#
#         for config in validation_configs:
#             if config['cameras'] and len(config['cameras']) > 0:
#                 l1_test = 0.0
#                 psnr_test = 0.0
#                 for idx, viewpoint in enumerate(config['cameras']):
#                     image = torch.clamp(
#                         renderFunc(viewpoint, scene.gaussians, stage=stage, cam_type=dataset_type, *renderArgs)[
#                             "render"], 0.0, 1.0)
#                     if dataset_type == "PanopticSports":
#                         gt_image = torch.clamp(viewpoint["image"].to("cuda"), 0.0, 1.0)
#                     else:
#                         gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
#                     try:
#                         if tb_writer and (idx < 5):
#                             tb_writer.add_images(
#                                 stage + "/" + config['name'] + "_view_{}/render".format(viewpoint.image_name),
#                                 image[None], global_step=iteration)
#                             if iteration == testing_iterations[0]:
#                                 tb_writer.add_images(
#                                     stage + "/" + config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name),
#                                     gt_image[None], global_step=iteration)
#                     except:
#                         pass
#                     l1_test += l1_loss(image, gt_image).mean().double()
#                     # mask=viewpoint.mask
#
#                     psnr_test += psnr(image, gt_image, mask=None).mean().double()
#                 psnr_test /= len(config['cameras'])
#                 l1_test /= len(config['cameras'])
#                 print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
#                 # print("sh feature",scene.gaussians.get_features.shape)
#                 if tb_writer:
#                     tb_writer.add_scalar(stage + "/" + config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
#                     tb_writer.add_scalar(stage + "/" + config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
#
#         if tb_writer:
#             tb_writer.add_histogram(f"{stage}/scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
#
#             tb_writer.add_scalar(f'{stage}/total_points', scene.gaussians.get_xyz.shape[0], iteration)
#             tb_writer.add_scalar(f'{stage}/deformation_rate',
#                                  scene.gaussians._deformation_table.sum() / scene.gaussians.get_xyz.shape[0], iteration)
#             tb_writer.add_histogram(f"{stage}/scene/motion_histogram",
#                                     scene.gaussians._deformation_accum.mean(dim=-1) / 100, iteration, max_bins=500)
#
#         torch.cuda.empty_cache()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def evaluate(render_image, gt_image, mask=None):
    # if mask is not None:
    # psnr_ = masked_psnr(img1=render_image, img2=gt_image, mask=mask).mean().double()
    # ssim_ = masked_ssim(img1=render_image, img2=gt_image, mask=mask).mean().double()
    # lpips_ = lpips(render_image, gt_image, net_type='vgg').mean().double()
    # else:
    psnr_ = psnr(render_image, gt_image).mean().double()
    ssim_ = ssim(render_image, gt_image).mean().double()
    lpips_ = lpips(render_image, gt_image, net_type='vgg').mean().double()
    return psnr_.item(), ssim_.item(), lpips_.item()


def eval_metrics(save_dir):
    per_views = {'camera_number': 20,
                 'total_ave_psnr': 0,
                 'total_ave_ssim': 0,
                 'total_ave_lpips': 0}
    render_path = os.path.join(save_dir, 'renders')
    gt_path = os.path.join(save_dir, 'gt')
    mask_path = os.path.join(save_dir, 'mask')
    cam_list = sorted(os.listdir(render_path))
    for camera_id in cam_list:
        per_views[camera_id] = {}
        render_cam_path = os.path.join(render_path, camera_id)
        gt_cam_path = os.path.join(gt_path, camera_id)
        mask_cam_path = os.path.join(mask_path, camera_id)
        frame_list = sorted(os.listdir(render_cam_path))
        if camera_id not in per_views:
            per_views[camera_id] = {'ave_psnr': 0, 'ave_ssim': 0, 'ave_lpips': 0}
        for frame_id in frame_list:
            render_image = imageio.v3.imread(os.path.join(render_cam_path, frame_id))
            gt_image = imageio.v3.imread(os.path.join(gt_cam_path, frame_id))
            mask = imageio.v3.imread(os.path.join(mask_cam_path, frame_id))
            render_image = torch.tensor(render_image).to(device).float()
            gt_image = torch.tensor(gt_image).to(device).float()
            mask = torch.tensor(mask).to(device).float()
            psnr_, ssim_, lpips_ = evaluate(render_image, gt_image, mask)
            per_views[camera_id]['ave_psnr'] += psnr_
            per_views[camera_id]['ave_ssim'] += ssim_
            per_views[camera_id]['ave_lpips'] += lpips_
            per_views[camera_id][frame_id] = {'psnr': psnr_, 'ssim': ssim_, 'lpips': lpips_}

            print(f'camera_id: {camera_id}, frame_id: {frame_id},'
                  f' psnr: {psnr_:.4f}, ssim: {ssim_:.4f}, lpips: {lpips_:.4f}')
            if len(per_views[camera_id]) % 50 == 0:
                with open(os.path.join(save_dir, f'results.json'), 'w') as f:
                    json.dump(per_views, f, indent=True)
                print(f'Save results to {save_dir}/results.json')
    # calculate average psnr, ssim, lpips for each camera
    for camera_id in cam_list:
        ave_cam_psnr = per_views[camera_id]['ave_psnr'] / len(per_views[camera_id])
        ave_cam_ssim = per_views[camera_id]['ave_ssim'] / len(per_views[camera_id])
        ave_cam_lpips = per_views[camera_id]['ave_lpips'] / len(per_views[camera_id])
        per_views[camera_id]['ave_psnr'] = ave_cam_psnr
        per_views[camera_id]['ave_ssim'] = ave_cam_ssim
        per_views[camera_id]['ave_lpips'] = ave_cam_lpips
        per_views['total_ave_psnr'] += ave_cam_psnr
        per_views['total_ave_ssim'] += ave_cam_ssim
        per_views['total_ave_lpips'] += ave_cam_lpips
        print(
            f'camera_id: {camera_id}, ave_psnr: {ave_cam_psnr:.4f}, ave_ssim: {ave_cam_ssim:.4f}, ave_lpips: {ave_cam_lpips:.4f}')
    per_views['total_ave_psnr'] /= len(cam_list)
    per_views['total_ave_ssim'] /= len(cam_list)
    per_views['total_ave_lpips'] /= len(cam_list)
    print(
        f'total_ave_psnr: {per_views["total_ave_psnr"]:.4f}, total_ave_ssim: {per_views["total_ave_ssim"]:.4f}, total_ave_lpips: {per_views["total_ave_lpips"]:.4f}')
    with open(os.path.join(save_dir, f'results.json'), 'w') as f:
        json.dump(per_views, f, indent=True)


def render_views(save_dir, views, gaussians, pipeline, background, cam_type, stage='fine'):
    print("point nums:", gaussians._xyz.shape[0])
    # assert sel_views is not None
    # save_dir = os.path.join(model_path, name, f'ours_{iteration}')
    # with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:

    for rid, view in enumerate(views):
        t0 = time()
        if cam_type != "PanopticSports":
            gt = view.original_image[0:3, :, :]
            mask = view.mask
        else:
            gt = view['image'].cuda()
            mask = None
        camera_id = view.camera_id
        # /mnt/d/common/Datasets/PKU/part1/1080_Dance_Dunhuang_Single_f14/per_view/cam_1/images/000000.png
        frame_id = view.image_path.split('/')[-1].split('.')[0]
        gt_save_dir = os.path.join(save_dir, f"gt/cam{camera_id}")
        render_save_dir = os.path.join(save_dir, f"renders/cam{camera_id}")
        mask_save_dir = os.path.join(save_dir, f"mask/cam{camera_id}")
        os.makedirs(gt_save_dir, exist_ok=True)
        os.makedirs(render_save_dir, exist_ok=True)
        os.makedirs(mask_save_dir, exist_ok=True)

        # save
        gt_save_path = os.path.join(gt_save_dir, f"{frame_id}.png")
        render_save_path = os.path.join(render_save_dir, f"{frame_id}.png")
        mask_save_path = os.path.join(mask_save_dir, f"{frame_id}.png")
        # print(f"gt path: {gt_save_path}", f"render path: {render_save_path}")
        if not os.path.exists(gt_save_path):
            imageio.v3.imwrite(gt_save_path, to8b(gt).transpose(1, 2, 0))
            print(f'GT camera_id: {camera_id}, frame_id: {frame_id} saved')
        if not os.path.exists(render_save_path):
            rendered_image = render(view, gaussians, pipeline, background, cam_type=cam_type, stage=stage)[
                "render"].detach()
            imageio.v3.imwrite(render_save_path, to8b(rendered_image).transpose(1, 2, 0))
            print(f'Rendered camera_id: {camera_id}, frame_id: {frame_id} saved')
        if mask is not None and not os.path.exists(mask_save_path):
            plt.imshow(mask.squeeze().cpu().numpy())
            plt.savefig(mask_save_path)
            plt.close()

        torch.cuda.empty_cache()

        t2 = time()
        print(f'rid: {rid}/{len(views)} camera_id: {camera_id}, frame_id: {frame_id} saved, cost time: {t2 - t0:.2f}s')


def training(args, test_iterations, save_iterations, checkpoint_iterations, start_checkpoint, debug_from, expname,
             test_eval):
    tb_writer = None
    # tb_writer = prepare_output_and_logger(expname)
    load_iteration = 1
    gaussians = GaussianModel(args.sh_degree, args)
    args.model_path = args.model_path
    args.white_background = False
    timer = Timer()
    scene = Scene(args, gaussians, load_iteration)
    timer.start()
    if not test_eval:
        # args, testing_iterations, saving_iterations,
        # checkpoint_iterations, checkpoint, debug_from,
        # gaussians, scene, stage, tb_writer, train_iter, timer
        if load_iteration == 0:
            scene_reconstruction(args, test_iterations, save_iterations,
                                 checkpoint_iterations, start_checkpoint, debug_from,
                                 gaussians, scene, "coarse", tb_writer, args.coarse_iterations, timer)
        else:
            scene_reconstruction(args, test_iterations, save_iterations,
                                 checkpoint_iterations, start_checkpoint, debug_from,
                                 gaussians, scene, "fine", tb_writer, args.iterations, timer, first_iter=3000)
    else:  # test and evaluate
        save_dir = os.path.join(args.model_path, f'test/ours_{args.iterations}')
        background = torch.tensor([0, 0, 0], dtype=torch.float32,
                                  device="cuda") if not args.white_background else torch.tensor(
            [1, 1, 1], dtype=torch.float32, device="cuda")
        print(f'Save dir:{save_dir}')
        print(f'Going to Render')
        # render_views(save_dir, views=scene.test_camera, gaussians=scene.gaussians,
        #              pipeline=args, background=background, cam_type=scene.dataset_type, stage='fine')
        # eval
        print(f'Going to eval')
        eval_metrics(save_dir)


if __name__ == "__main__":

    class DevNull:
        def write(self, msg):
            if "Connected:" not in msg:
                sys.__stdout__.write(msg)

        def flush(self):
            sys.__stdout__.flush()


    sys.stdout = DevNull()

    # Set up command line argument parser

    torch.cuda.empty_cache()
    parser = ArgumentParser(description="Training script parameters")
    setup_seed(6666)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    # parser.add_argument('--ip', type=str, default="127.0.0.1")
    # parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[3000, 7000, 15000])
    parser.add_argument("--save_iterations", nargs="+", type=int,
                        default=[3000, 7000, 15000, 20000, 30000, 45000, 60000])
    # parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 14000])
    # parser.add_argument("--save_iterations", nargs="+", type=int, default=[3000, 45000, 60000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int,
                        default=[3000, 10000, 20000, 30000, 45000, 60000])
    parser.add_argument("--start_checkpoint", type=str,
                        default='/mnt/d/yunfei/MV_VGGT/output/multipleview/ZJU/chkpnt_fine_30000.pth')
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--configs", type=str, default="")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    args.configs = "arguments/default.py"

    if args.configs:
        # import mmcv
        from mmengine.config import Config
        from utils.params_utils import merge_hparams

        config = Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    # print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    args.source_path = '/mnt/d/Datasets/ZJU-MoCap/CoreView_313'
    args.expname = "multipleview/ZJU"
    args.model_path = "output/multipleview/ZJU"
    test_eval = False
    # args.custom_sampler = True
    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        args,
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        args.expname,
        test_eval,
    )

    print("\nTraining complete.")
