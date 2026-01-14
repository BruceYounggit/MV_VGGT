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

from argparse import ArgumentParser, Namespace
import sys
import os

from sympy.printing.tests.test_aesaracode import aesara


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self.source_path = ""
        self.model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = True
        self.render_process = False
        self.add_points = False
        self.extension = ".png"
        self.llffhold = 8
        # mine
        self.pretrained_student_dir = '/mnt/d/yunfei/StreamVGGT/checkpoint/checkpoints.pth'
        # '/mnt/d/Pycharm_jobs/StreamVGGT/checkpoint/checkpoints.pth'
        self.pretrained_teacher_dir = '/mnt/d/yunfei/VGGT/checkpoint/model.pt'
        # '/mnt/d/Pycharm_jobs/VGGT/checkpoint/model.pt'
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        for key, value in vars(self).items():
            # print(key, value)
            if key[0] == '_' and key[1:] not in g.__dict__.keys():
                setattr(g, key[1:], value)
            else:
                setattr(g, key, value)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class ModelHiddenParams(ParamGroup):
    def __init__(self, parser):
        self.net_width = 64  # width of deformation MLP, larger will increase the rendering quality and decrase the training/rendering speed.
        self.timebase_pe = 4  # useless
        self.defor_depth = 1  # depth of deformation MLP, larger will increase the rendering quality and decrase the training/rendering speed.
        self.posebase_pe = 10  # useless
        self.scale_rotation_pe = 2  # useless
        self.opacity_pe = 2  # useless
        self.timenet_width = 64  # useless
        self.timenet_output = 32  # useless
        self.bounds = 1.6
        self.plane_tv_weight = 0.0001  # TV loss of spatial grid
        self.time_smoothness_weight = 0.01  # TV loss of temporal grid
        self.l1_time_planes = 0.0001  # TV loss of temporal grid
        self.kplanes_config = {
            'grid_dimensions': 2,
            'input_coordinate_dim': 4,
            'output_coordinate_dim': 32,
            'resolution': [64, 64, 64, 25]
            # [64,64,64]: resolution of spatial grid. 25: resolution of temporal grid, better to be half length of dynamic frames
        }
        self.multires = [1, 2, 4, 8]  # multi resolution of voxel grid
        self.no_dx = False  # cancel the deformation of Gaussians' position
        self.no_grid = False  # cancel the spatial-temporal hexplane.
        self.no_ds = False  # cancel the deformation of Gaussians' scaling
        self.no_dr = False  # cancel the deformation of Gaussians' rotations
        self.no_do = True  # cancel the deformation of Gaussians' opacity
        self.no_dshs = True  # cancel the deformation of SH colors.
        self.empty_voxel = False  # useless
        self.grid_pe = 0  # useless, I was trying to add positional encoding to hexplane's features
        self.static_mlp = False  # useless
        self.apply_rotation = False  # useless

        # mine
        self.short_window_size = 2 # 短窗有教师训练尺寸
        self.long_window_size = 12  # 长窗无教师训练尺寸
        self.gradient_checkpointing = False
        self.long_context = False
        self.accum_iter = 1
        self.print_freq = 10
        self.use_amp = False

        # self.re
        super().__init__(parser, "ModelHiddenParams")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.dataloader = False
        self.zerostamp_init = False
        self.custom_sampler = None
        self.iterations = 30000
        # self.coarse_iterations = 6000
        self.hotstart_iterations = 3000  # 仅优化可渲染表示，不优化位置和变形，采用L1损失，LPIPS，Silhouette损失，加深度监督（如果有深度图的话）。

        self.short_window_iterations = 10000  # 仅优化短窗内的帧，引入增量网络，在短窗内优化t->t+1的增量。引入你的增量网络 Δf，在长度 L=8–12 的随机时间窗内训练“从 t→t+1 的增量”。
        # 教师强制（teacher forcing）：初期 100% 用GT/热启动绝对状态作为上帧输入；随后用计划采样（scheduled sampling）线性把教师概率从 1.0 → 0.3（或 0.0）在 20k 步内衰减。
        # 只在窗口内回传，窗口之间重置隐藏状态（如果有 RNN/Transformer cache）。
        # 不做序列环回：采样起点 t0 ~ U[1, T−L]，靠随机窗口覆盖全序列，而不是“多个 epoch 顺序遍历”。

        self.long_window_iterations = 20000  # 优化长窗内的帧，开环长滚动，加稳态正则：提高 rollout 长度到 L=24–32，窗口内只在第1帧用锚点（或软锚），
        # 其余帧完全用模型预测喂回，检验开环稳定性。加上前向/后向环一致（cycle consistency，见下）与键帧重锚（每 N 帧），抑制时间漂移；如需细节，可加弱 SDS/感知先验（很小权重）。
        self.n_key = 20  # 键帧间隔
        self.early_stopping = 20  # 如果在这么多迭代内验证集误差没有提升，就停止训练
        self.teacher_forcing_ratio = 0.5
        self.teacher_forcing_ratio_final = 0.1

        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 20000
        self.deformation_lr_init = 0.00016
        self.deformation_lr_final = 0.000016
        self.deformation_lr_delay_mult = 0.01
        self.grid_lr_init = 0.0016
        self.grid_lr_final = 0.00016

        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.1
        self.lambda_lpips = 0.1
        self.weight_constraint_init = 1
        self.weight_constraint_after = 0.2
        self.weight_decay_iteration = 5000
        self.opacity_reset_interval = 3000
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold_coarse = 0.0002
        self.densify_grad_threshold_fine_init = 0.0002
        self.densify_grad_threshold_after = 0.0002
        self.pruning_from_iter = 500
        self.pruning_interval = 100
        self.opacity_threshold_coarse = 0.005
        self.opacity_threshold_fine_init = 0.005
        self.add_point = False
        self.opacity_threshold_fine_after = 0.005
        self.batch_size = 1
        self.lr = 1e-5
        self.lambda_l1 = 0.1
        self.seed = 42
        self.num_workers = 4
        self.epochs = 100
        self.min_lr = 1e-7
        self.warmup_epochs = 5
        self.weight_decay = 0.05
        self.world_size = 1
        self.local_rank = -1
        self.rank=0
        self.gpu=0
        self.dist_backend = 'nccl'
        self.distributed=False
        # self.
        super().__init__(parser, "Optimization Parameters")


def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
