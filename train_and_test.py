import logging
import os
import sys

sys.path.append('../')
import numpy as np
import random
import torch
import torch.backends.cudnn as cudnn

os.environ["CUDA_VISIBLE_DEVICES"] = "5"

from utils.loss_utils import l1_loss, ssim

from utils.image_utils import psnr
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from torch.utils.data import DataLoader

# accelerate
import builtins
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs, InitProcessGroupKwargs
from datetime import timedelta
from accelerate.logging import get_logger
import torch.multiprocessing

from vis import show_tensor_images
# from vggt.models.vggt import VGGT
import datetime
from my_utils.sample_custom import infinite_sampler
from my_utils.loss_fn import l1_loss
from src.vggt.models.vggt import VGGT
from src.streamvggt.models.streamvggt import StreamVGGT
from src.dust3r.losses import DistillLoss
from lpips import LPIPS
import shutil
import src.croco.utils.misc as misc  # noqa
from scene.mono_dataset_reader import read_I3D_human, read_PKU, read_ZJU_MoCap
from custom_datasets.FourDdataset import CameraDataset, WindowedCameraDataset, DistributedWindowSampler, collate_window
from scene.gaussian_render_yf import render
import lpips
import math
import time
from my_utils.load_model import load_model

to8b = lambda x: (255 * np.clip(x.cpu().numpy(), 0, 1)).astype(np.uint8)

printer = get_logger(__name__, log_level="DEBUG")


def isdebugging():
    gettrace = getattr(sys, 'gettrace', None)

    if gettrace is None:
        return False
    else:
        if gettrace():
            return True
        else:
            return False


def setup_for_distributed(accelerator: Accelerator):
    """
    This function disables printing when not in master process
    """
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        force = force or (accelerator.num_processes > 8)
        if accelerator.is_main_process or force:
            now = datetime.datetime.now().time()
            builtin_print("[{}] ".format(now), end="")  # print with time stamp
            builtin_print(*args, **kwargs)

    builtins.print = print


def save_current_code(outdir):
    now = datetime.datetime.now()  # current date and time
    date_time = now.strftime("%m_%d-%H:%M:%S")
    src_dir = "."
    dst_dir = os.path.join(outdir, "code", "{}".format(date_time))
    shutil.copytree(
        src_dir,
        dst_dir,
        ignore=shutil.ignore_patterns(
            ".vscode*",
            "assets*",
            "example*",
            "checkpoints*",
            "OLD*",
            "logs*",
            "out*",
            "runs*",
            "*.png",
            "*.mp4",
            "*__pycache__*",
            "*.git*",
            "*.idea*",
            "*.zip",
            "*.jpg",
            "compared*",
            "submodules*",
            "demo*",
            "gpu*",
            "src*"  # canceled later.
        ),
        dirs_exist_ok=True,
    )
    return dst_dir


def training(args):
    accelerator = Accelerator(
        gradient_accumulation_steps=args.accum_iter,
        mixed_precision="bf16",
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=True),
            InitProcessGroupKwargs(timeout=timedelta(seconds=6000)),
        ],
    )

    device = accelerator.device
    printer.info('output_dir:' + args.model_path)
    if args.model_path:
        os.makedirs(args.model_path, exist_ok=True)
    logdir = './log'
    if accelerator.is_main_process:
        # dst_dir = save_current_code(args.model_path)
        # printer.info(f'Saving current code to {dst_dir}')
        time_log = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        if isdebugging():
            logdir = os.path.join(args.model_path, args.expname, 'debug')
        else:
            logdir = os.path.join(args.model_path, args.expname, time_log)
        os.makedirs(logdir, exist_ok=True)
        args.logdir = logdir

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(f'{logdir}/log.txt', mode='w', encoding='utf-8'),
        ],
        force=True,
    )
    printer.info(f'hello', main_process_only=False)

    # auto resume
    if args.resume:
        last_ckpt_fname = os.path.join(args.output_dir, f"checkpoint-last.pth")
        args.resume = last_ckpt_fname if os.path.isfile(last_ckpt_fname) else None

    printer.info("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))

    seed = args.seed + accelerator.state.process_index
    printer.info(
        f"Setting seed to {seed} for process {accelerator.state.process_index}"
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True
    cudnn.deterministic = True  # use deterministic algorithms

    printer.info("Building models")
    model = StreamVGGT().cuda()
    teacher = VGGT().cuda()
    # model: PreTrainedModel = eval(args.model)
    printer.info(f"All model parameters: {sum(p.numel() for p in model.parameters())}")

    if args.pretrained_student_dir and not args.resume:
        load_model(model, args.pretrained_student_dir, device, printer)
    if args.pretrained_teacher_dir and not args.resume:
        load_model(teacher, args.pretrained_teacher_dir, device, printer)
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    if args.long_context:
        model.fixed_input_length = False

    if 'PKU' in args.dataset_name:
        train_scene_info = read_PKU(train=True, view=0, resolution=(518, 518))
        model.create_from_pcd(train_scene_info.ply_path)
        base_ds = CameraDataset(train_scene_info)
        win_ds = WindowedCameraDataset(base_ds, K=args.short_window_size, stride=args.short_window_size // 2,
                                       sort_by_time=True)
        sampler = DistributedWindowSampler(win_ds.keys, num_replicas=accelerator.num_processes,
                                           rank=accelerator.process_index, shuffle=True, drop_last=True,
                                           seed=args.seed)
        train_dataloader = DataLoader(win_ds, num_workers=args.num_workers, sampler=sampler,
                                      batch_size=args.batch_size, pin_memory=True,
                                      persistent_workers=(args.num_workers > 0),
                                      collate_fn=collate_window)
    elif 'zju' in args.dataset_name:
        base_ds = CameraDataset(dataset_name=args.dataset_name,
                                # view=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 22, 23],
                                views=[1, 3, 7, 22],
                                resolution=(518, 518), max_frame_num=20)
        win_ds = WindowedCameraDataset(base_ds, K=args.short_window_size, stride=args.short_window_size // 2)
        sampler = DistributedWindowSampler(win_ds.keys, num_replicas=accelerator.num_processes,
                                           rank=accelerator.process_index, shuffle=True, drop_last=True,
                                           seed=args.seed)
        train_dataloader = DataLoader(win_ds, num_workers=args.num_workers, sampler=sampler,
                                      batch_size=args.batch_size, pin_memory=True,
                                      persistent_workers=(args.num_workers > 0),
                                      collate_fn=collate_window)
    else:
        raise Exception("Unknown scene type")

    # freeze
    printer.info("Freezing patch embedding and positional encoding parameters...")
    frozen_params = 0
    total_params = 0
    frozen_param_names = []

    for name, param in model.named_parameters():
        total_params += param.numel()
        param.requires_grad = True

    if hasattr(model, 'aggregator') and hasattr(model.aggregator, 'patch_embed'):
        for param in model.aggregator.patch_embed.parameters():
            if param.requires_grad:
                param.requires_grad = False

    if hasattr(model, 'aggregator') and hasattr(model.aggregator, 'camera_token'):
        model.aggregator.camera_token.requires_grad = False

    if hasattr(model, 'aggregator') and hasattr(model.aggregator, 'register_token'):
        model.aggregator.register_token.requires_grad = False

    for name, p in model.named_parameters():
        if not p.requires_grad:
            frozen_params += p.numel()
            frozen_param_names.append(name)
    printer.info(
        f"Frozen {frozen_params:,} parameters out of {total_params:,} total parameters. ({frozen_params / total_params:.2%})")
    printer.info(
        f"Trainable parameters: {total_params - frozen_params:,} ({(total_params - frozen_params) / total_params:.2%})")
    if frozen_param_names:
        printer.info(
            f"Example frozen parameters: {', '.join(frozen_param_names[:5])}{'...' if len(frozen_param_names) > 5 else ''}")

    # following timm: set wd as 0 for bias and norm layers
    # param_groups = misc.get_parameter_groups(model,
    #                                          args.weight_decay)
    # optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    optimizer = model.training_setup(args)
    loss_scaler = misc.NativeScalerWithGradNormCount(accelerator=accelerator)

    accelerator.even_batches = False
    optimizer, model, data_loader_train = accelerator.prepare(
        optimizer, model, train_dataloader
    )

    def save_model(epoch, fname, best_so_far, data_iter_step):
        misc.save_model(
            accelerator=accelerator,
            args=args,
            model_without_ddp=model,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            epoch=epoch,
            step=data_iter_step,
            fname=fname,
            best_so_far=best_so_far,
        )

    """
    Gaussian Field Initialization
    """
    init_ply_dir = os.path.join(logdir, 'init_pcd.ply')
    if accelerator.is_main_process:
        # Under main process, initialize the gaussian filed from the first frame point cloud inferenced by teacher model (VGGT).
        if not os.path.exists(init_ply_dir):
            first_frame_input = [base_ds.samples[0]]
            teacher.initialize(first_frame_input, save_dir=init_ply_dir)

    model.create_from_pcd(pcd_dir=init_ply_dir)

    criterion_distill = DistillLoss()

    # criterion_lpips = LPIPS()
    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        printer.info(f'Epoch {epoch}/{args.epochs} is starting...')
        """
        coarse stage: Geometry optimization at the first few epochs.
        """
        if epoch < 5:
            stage = 'coarse'
        else:
            stage = 'fine'
        train_one_epoch(args,
                        model,
                        teacher,
                        accelerator,
                        data_loader_train,
                        criterion_distill,
                        optimizer,
                        loss_scaler,
                        epoch=epoch,
                        stage=stage,
                        )

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    printer.info("Training time {}".format(total_time_str))


def train_one_epoch(args,
                    model,
                    teacher,
                    accelerator: Accelerator,
                    dataloader,
                    criterion,
                    optimizer: torch.optim.Optimizer,
                    loss_scaler,
                    epoch: int,
                    log_writer=None,
                    stage='coarse'
                    ):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    accum_iter = args.accum_iter

    # printer.info(f'')
    def save_model(epoch, fname, best_so_far, data_iter_step):
        unwrapped_model = accelerator.unwrap_model(model)
        misc.save_model(
            accelerator=accelerator,
            args=args,
            model_without_ddp=unwrapped_model,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            epoch=epoch,
            step=data_iter_step,
            fname=fname,
            best_so_far=best_so_far,
        )

    if log_writer is not None:
        printer.info("log_dir: {}".format(log_writer.log_dir))

    # reset sampler
    if hasattr(dataloader.sampler, 'set_epoch'):
        dataloader.sampler.set_epoch(epoch)

    optimizer.zero_grad()

    bg_color = torch.tensor([0.0, 0.0, 0.0]).cuda()
    data_iter = metric_logger.log_every(dataloader, args.print_freq, accelerator, header)
    for data_iter_step, batch in enumerate(data_iter):
        with accelerator.accumulate(model):
            batch = [cam.to_device() for cam in batch]  # ensure all data are on the correct device
            epoch_f = epoch + data_iter_step / len(dataloader)
            if data_iter_step % accum_iter == 0:
                misc.adjust_learning_rate(optimizer, epoch_f, args)
            step = int(epoch_f * len(dataloader))
            result = loss_of_one_batch(
                batch,
                model,
                teacher,
                criterion,
                accelerator,
                inference=False,
                bg_color=bg_color,
                use_amp=args.use_amp,
                stage=stage,
            )
            # loss, loss_details = result["coarse"]  # criterion returns two values
            loss_coarse, loss_fine = result['loss']['coarse'], result['loss']['fine']

            loss = loss_coarse[0] + loss_fine
            loss_details = loss_coarse[1]
            loss_value = float(loss)
            if not math.isfinite(loss_value):
                print(
                    f"Loss is {loss_value}, stopping training, loss details: {loss_details}"
                )
                sys.exit(1)
            if not result.get("already_backprop", False):
                loss_scaler(
                    loss,
                    optimizer,
                    parameters=model.parameters(),
                    update_grad=True,
                    clip_grad=1.0,
                )
                optimizer.zero_grad()

            del loss
            lr = optimizer.param_groups[0]["lr"]
            metric_logger.update(lr=lr)
            metric_logger.update(epoch=epoch_f)
            metric_logger.update(step=step)

            metric_logger.update(loss=loss_value, **loss_details)

            # tensorboard log
            """
            
            """
            #  gather the stats from all processes
            metric_logger.synchronize_between_processes(accelerator)
            printer.info(f'Averaged stats: {metric_logger}')


def loss_of_one_batch(batch,
                      model,
                      teacher,
                      criterion,
                      accelerator,
                      ret=None,
                      bg_color=None,
                      inference=False,
                      use_amp=False,
                      stage='coarse'):
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    loss = {}
    with torch.cuda.amp.autocast(enabled=False, dtype=dtype):
        if inference:
            with torch.no_grad():
                output = model.inference(batch)
                preds, batch = output.ress, output.view
                # for i, batch_i in enumerate(batch):
                #     render_out_i = render(batch_i, model, args, bg_color)
                render_output = render(batch, model, args, bg_color)
                result = dict(view=batch, vggt_preds=preds, render_preds=render_output)
                return result[ret] if ret else result
        else:
            output = model(batch)
            preds, batch = output.ress, output.views
            render_output = []
            for i in range(len(batch)):
                ro = render(batch[i], model, args, bg_color=bg_color, stage=stage)
                render_output.append(ro)

        if teacher is not None:
            with torch.no_grad():

                teacher_out = teacher.inference(batch)
                gts, batch = teacher_out.ress, teacher_out.views
            with torch.cuda.amp.autocast(enabled=False):
                loss_vggt = criterion(gts, preds) if criterion is not None else None
        else:
            with torch.cuda.amp.autocast(enabled=False):
                loss_vggt = criterion(batch, preds) if criterion is not None else None  # total, loss_details

    loss['coarse'] = loss_vggt
    loss['fine'] = 0
    if 'coarse' in stage:
        pass
    elif 'fine' in stage:
        loss_fine = 0
        for i in range(len(batch)):
            render_image = render_output[i]['render']
            gt_image = batch[i].image
            loos_l1 = l1_loss(render_image, gt_image)
            loss_ssim = ssim(render_image, gt_image)
            lpips_vgg = lpips.LPIPS(net='vgg')
            loss_lpips = lpips_vgg(render_image, gt_image)
            loss_fine += args.lambda_l1 * loos_l1 + args.lambda_dssim * loss_ssim + args.lambda_lpips * loss_lpips
        loss['fine'] = loss_fine
    result = dict(views=batch, pred=preds, render_preds=render_output, loss=loss)

    return result[ret] if ret else result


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
    np.random.seed()
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    parser.add_argument('--dataset_name', type=str,
                        # default=
                        default='zju-mocap'
                        )
    parser.add_argument('--model_path', type=str, default='/mnt/d/Pycharm_jobs/MV_VGGT/log')
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[3000, 7000, 15000])
    parser.add_argument("--save_iterations", nargs="+", type=int,
                        default=[3000, 7000, 15000, 20000, 30000])
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    if args.configs:
        # import mmcv
        from mmengine.config import Config
        from utils.params_utils import merge_hparams

        config = Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    training(args)
