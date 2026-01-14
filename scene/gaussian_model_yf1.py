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

import numpy as np
# from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation, strip_symmetric, \
#     build_scaling_rotation
from torch import nn
import open3d as o3d

# from utils.system_utils import mkdir_p
# from plyfile import PlyData, PlyElement
# from random import randint
from utils.sh_utils import RGB2SH
# from simple_knn._C import distCUDA2 # 使用以下纯python实现的KDTree

# from utils.graphics_utils import BasicPointCloud
# from scene.deformation import deform_network
# from scene.regulation import compute_plane_smoothness
from scipy.spatial import KDTree
import torch
# from vggt.models.vggt import VGGT # 网络部件
# from huggingface_hub import PyTorchModelHubMixin  # used for model hub
import torch.nn.functional as F
from src.vggt.models.aggregator import Aggregator
from src.vggt.heads.camera_head import CameraHead
from src.vggt.heads.dpt_head import DPTHead
from src.streamvggt.primitive_head import PrimitiveHead
# from utils.sh_utils import eval_sh
from my_utils.load_model import load_vggt_parts

# from vggt.heads.track_head import TrackHead

def distCUDA2(points):
    points_np = points.detach().cpu().float().numpy()
    dists, inds = KDTree(points_np).query(points_np, k=4)
    meanDists = (dists[:, 1:] ** 2).mean(1)

    return torch.tensor(meanDists, dtype=points.dtype, device=points.device)


class GaussianPrimitive(nn.Module):
    def __init__(self, num_primitives:int=0,sh_degree=3, device=None, dtype=torch.float32):
        P = int(num_primitives)
        device = device if device is not None else torch.device("cpu")

        def p(shape):  # 建立空参数（P 可能为 0）
            return nn.Parameter(torch.empty(*shape, device=device, dtype=dtype))
        super(GaussianPrimitive, self).__init__()
        self.positions    = p((P, 3))          # [N,3]
        self.times        = p((P, 1))          # [N,1]
        self.durations    = p((P, 1))          # [N,1]  (raw)
        self.velocities   = p((P, 3))          # [N,3]
        self.scales       = p((P, 3))          # [N,3]  (raw)
        self.orientations = p((P, 4))          # [N,4]  (unit quat)
        self.opacities    = p((P, 1))          # [N,1]  (raw)
        self.sh_coeffs    = p((P, self.sh_dim, 3))  # [N, (L+1)^2, 3]

        # 球谐系数存储 (固定度数L=3)
        self.sh_degree = 3
        self.sh_dim = (self.sh_degree + 1) ** 2  # (L+1)^2

        # self.original_times = []  # 记录初始时间位置，便于计算位移

        # 当前基元数量
        self.num_primitives = P
        # 各项辅助属性
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)

    def add_primitive(self, position=None, time=None, duration=None,
                      velocity=None, scale=None, orientation=None,
                      opacity=None, sh_coeffs=None):
        """
        添加一个新基元到系统
        """
        # 设置默认值或随机初始化
        position = position if position is not None else torch.randn(3)
        time = time if time is not None else torch.rand(1)
        duration = duration if duration is not None else torch.rand(1)
        velocity = velocity if velocity is not None else torch.randn(3) * 0.1
        scale = scale if scale is not None else torch.randn(3)
        orientation = orientation if orientation is not None else F.normalize(torch.randn(4), dim=0)
        opacity = opacity if opacity is not None else torch.rand(1)

        # 初始化球谐系数
        if sh_coeffs is None:
            sh_coeffs = torch.randn(self.sh_dim, 3)

        # 添加参数到系统
        self.positions.append(nn.Parameter(position))
        self.times.append(nn.Parameter(time))
        self.durations.append(nn.Parameter(duration))
        self.velocities.append(nn.Parameter(velocity))
        self.scales.append(nn.Parameter(scale))
        self.orientations.append(nn.Parameter(orientation))
        self.opacities.append(nn.Parameter(opacity))
        self.sh_coeffs.append(nn.Parameter(sh_coeffs))
        # 添加初始时间
        # self.original_times.append(time)
        new_index = self.num_primitives
        self.num_primitives += 1
        return new_index

    def remove_primitive(self, index):
        """
        移除指定索引的基元
        """
        if index < 0 or index >= self.num_primitives:
            raise IndexError("Primitive index out of range")

        # 从所有ParameterList中移除指定索引的参数
        del self.positions[index]
        del self.times[index]
        del self.durations[index]
        del self.velocities[index]
        del self.scales[index]
        del self.orientations[index]
        del self.opacities[index]
        del self.sh_coeffs[index]

        self.num_primitives -= 1

    @staticmethod
    def quat_to_rotmat(q):
        """
        q: tensor (...,4) assumed (w, x, y, z)
        return: rotation matrix (...,3,3)
        """
        # ensure shape (...,4)
        orig_shape = q.shape[:-1]
        w = q[..., 0]
        x = q[..., 1]
        y = q[..., 2]
        z = q[..., 3]
        # compute components
        ww = w * w
        xx = x * x
        yy = y * y
        zz = z * z
        wx = w * x
        wy = w * y
        wz = w * z
        xy = x * y
        xz = x * z
        yz = y * z

        # 3x3 rotation
        m00 = ww + xx - yy - zz
        m01 = 2 * (xy - wz)
        m02 = 2 * (xz + wy)

        m10 = 2 * (xy + wz)
        m11 = ww - xx + yy - zz
        m12 = 2 * (yz - wx)

        m20 = 2 * (xz - wy)
        m21 = 2 * (yz + wx)
        m22 = ww - xx - yy + zz

        mat = torch.stack([
            torch.stack([m00, m01, m02], dim=-1),
            torch.stack([m10, m11, m12], dim=-1),
            torch.stack([m20, m21, m22], dim=-1),
        ], dim=-2)  # shape (...,3,3)
        return mat

    def _stack_parameters(self, device=None):
        """
        将 ParameterList 堆叠为张量，返回字典（全部 shape: [N, ...]）
        """
        P = self.num_primitives
        if P == 0:
            return None
        device = device if device is not None else next(self.parameters()).device
        pos = torch.stack([p for p in self.positions], dim=0).to(device)  # [N,3]
        times = torch.stack([t for t in self.times], dim=0).to(device)  # [N,1]
        # ori_times = torch.stack([ot for ot in self.original_times], dim=0).to(device)  # [N,1]
        durations = torch.stack([d for d in self.durations], dim=0).to(device)  # [N,1]
        vel = torch.stack([v for v in self.velocities], dim=0).to(device)  # [N,3]
        scales = torch.stack([s for s in self.scales], dim=0).to(device)  # [N,3]
        orients = torch.stack([o for o in self.orientations], dim=0).to(device)  # [N,4]
        opac = torch.stack([o for o in self.opacities], dim=0).to(device)  # [N,1]
        sh = torch.stack([s for s in self.sh_coeffs], dim=0).to(device)  # [N, sh_dim, 3]
        # normalize quaternions and sh
        orients = F.normalize(orients, dim=-1)
        sh = sh.reshape(P, -1)  # [N, sh_dim*3]
        return {
            'pos': pos, 'times': times, 'dur': durations, 'vel': vel, 'scales': scales, 'opacity': opac,
            'orients': orients, 'sh': sh
        }

    def _stack(self, input_tensor: nn.ParameterList):
        """
        将 ParameterList 堆叠为张量，返回字典（全部 shape: [N, ...]）
        """
        P = self.num_primitives
        if P == 0:
            return None
        out = torch.stack([x for x in input_tensor], dim=0)
        # [N,3] or [N,1] or [N,4] or [N,sh_dim,3]
        # if out.ndim == 3:
        #     out = F.normalize(out.reshape(P, -1), dim=-1)  # [N, sh_dim*3]
        return out.cuda()

    # self.positions: 参考时刻 μ_t 下的中心 μ_x
    def compute_positions_at_time(self, frame_t=0.0):
        """
        根据每个基元的存储时间信息计算它们在当前时间下的位置。
        使用向量化操作来计算每个基元的时间位置。
        frame_t: 标量，当前帧时间
        返回：
        - positions: [N, 3] - 每个基元在对应时间下的位置
        """
        mu_x = self._stack(self.positions)  # [N,3]
        mu_t = self._stack(self.times)  # [N,1]
        vel = self._stack(self.velocities)  # [N,3]
        # 统一时间形状
        if not torch.is_tensor(frame_t):
            frame_t = torch.tensor(frame_t, device=mu_x.device, dtype=mu_x.dtype).repeat(mu_x.shape[0], 1)
        assert frame_t.ndim == mu_x.ndim and frame_t.shape[0] == mu_x.shape[
            0], f'frame_t shape: {frame_t.shape} not match positions shape: {mu_x.shape}'
        dt = frame_t - mu_t  # [N,1]
        return mu_x + vel * dt  # [N,3]

    def temporal_gate(self, frame_t):
        """
        时间门控 σ(t) = exp(-0.5 * ((t - μ_t)/s)^2)
        返回: [N,1]
        """
        mu_t = self._stack(self.times)  # [N,1]
        s = F.softplus(self._stack(self.durations)) + 1e-6  # [N,1]
        if not torch.is_tensor(frame_t):
            frame_t = torch.tensor(frame_t, device=mu_t.device, dtype=mu_t.dtype).repeat(mu_t.shape[0], 1)
        return torch.exp(-0.5 * ((frame_t - mu_t) / s) ** 2)  # [N,1]

    def compute_sh_at_time(self):
        """
        sh does not change with time
        """
        sh = self._stack(self.sh_coeffs)
        sh = F.normalize(sh.reshape(1, -1), dim=-1)  # [N, sh_dim*3]
        return sh

    def compute_opacity_xt(self, x_world, frame_t):
        """
        计算位置 x_world、时刻 t 的不透明度 α(x,t)（未做投影，只在3D）。
        x_world: [3] 或 [N,3]（可批量）
        返回: 若 x 为 [N,3]，输出 [N,P]；若 x 为 [3]，输出 [P]
        """

        mu_x_t = self.compute_positions_at_time(frame_t)  # [N,3]
        gate_t = self.temporal_gate(frame_t)  # [N,1]
        sigma0 = torch.sigmoid(self._stack(self.opacities)).squeeze(-1)  # [P]

        # 准备姿态与尺度
        quat = F.normalize(self._stack(self.orientations), dim=-1, eps=1e-9)  # [N,4]
        R = self.quat_to_rotmat(quat)  # [N,3,3]
        a = F.softplus(self._stack(self.scales)) + 1e-6  # [N,3]
        invA2 = 1.0 / (a * a + 1e-12)  # [N,3]

        # 处理 x 的批量形状
        if x_world.dim() == 1:
            x = x_world.view(1, 3)  # [1,3]
        else:
            x = x_world  # [N,3]
        # N = x.shape[0]

        # Δ = x - μx(t)，广播到 [N,N,3]
        delta = x - mu_x_t  # [N,3]

        # 马氏距离：Δ^T Σ^{-1} Δ，其中 Σ^{-1} = R diag(1/a^2) R^T
        # 旋转到局部坐标：R^T * delta  → [N,3]
        Rt_delta = torch.einsum('pij,pj->pi', R.transpose(1, 2), delta)  # [N,3]

        # 马氏距离平方：Δ^T Σ^{-1} Δ，其中 Σ^{-1}=R diag(1/a^2) R^T
        md2 = (Rt_delta * invA2 * Rt_delta).sum(-1)  # [P]

        # 空间高斯项
        spatial = torch.exp(-0.5 * md2)  # [P]

        # 合成不透明度（静态 * 时间门控 * 空间项）
        alpha_t = sigma0.squeeze(-1) * gate_t.squeeze(-1) * spatial  # [P]

        return alpha_t[:, None] if alpha_t.ndim == 1 else alpha_t

    def compute_scales_at_time(self):
        """
        根据每个基元的存储时间信息计算它们在当前时间下的尺度。
        使用向量化操作来计算尺度。

        返回：
        - scales: [N, 3] - 每个基元在对应时间下的尺度
        """
        # 将尺度参数转化为批量张量
        scales = self._stack(self.scales)

        return scales

    def compute_orientations_at_time(self):
        """
        根据每个基元的存储时间信息计算它们在当前时间下的旋转。

        返回：
        - orientations: [N, 4] - 每个基元在对应时间下的旋转（四元数）
        """
        orientations = self._stack(self.orientations)
        orientations = F.normalize(orientations, dim=-1)
        return orientations

    def get_directions(self):
        """
        计算每个基元的方向 d_mu_x
        """
        # 将四元数转换为旋转矩阵
        q = self._stack(self.orientations)  # (P, 4)
        # 假设参考方向是 Z 轴方向 (0, 0, 1)
        directions = self.quaternion_to_rotation_matrix(q).matmul(torch.tensor([0.0, 0.0, 1.0]).to(q.device).view(3, 1))
        return directions.view(self.num_primitives, 3)  # (P, 3)，单位向量

    def quaternion_to_rotation_matrix(self, quaternion):
        """
        将四元数转换为旋转矩阵
        quaternion: 四元数 (P, 4)
        返回旋转矩阵 (P, 3, 3)
        """
        w, x, y, z = quaternion[:, 0], quaternion[:, 1], quaternion[:, 2], quaternion[:, 3]

        R = torch.stack([
            1 - 2 * (y ** 2 + z ** 2), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x ** 2 + z ** 2), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x ** 2 + y ** 2)
        ], dim=-1).view(self.num_primitives, 3, 3)

        return R


"""
Main Gaussian Model Class
"""


class PriorConditioner(nn.Module):
    """
    输入:  [B*S, M, D_in]  (逐基元先验特征)
    输出:  [B*S, M, C]     (与 Aggregator 对齐的 token 嵌入, C=embed_dim)
    """

    def __init__(self, in_dim: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x):  # x: [B*S, M, in_dim]
        return self.proj(x)  # -> [B*S, M, embed_dim]


class GaussianModel(GaussianPrimitive):
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024, device='cuda:0',**kwargs):
        super().__init__(num_primitives=0)
        self.device = device
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # VGGT 网络部件
        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.camera_head = CameraHead(dim_in=2 * embed_dim)
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")
        if kwargs['vggt_pretrain']:
            load_vggt_parts(self, kwargs['vggt_pretrain'],self.device)
            print(f'Loaded pretrained VGGT weights from {kwargs["vggt_pretrain"]}')
        # Time embedding
        from my_utils.embedding import TimeEncoding
        self.time_embed = TimeEncoding(embed_dim=embed_dim)

        # 分组预测头（更精细的控制）
        # self.position_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation='inv_log',
        #                              conf_activation='expp1')  # 位置(3)+置信度(1)
        # self.motion_head = DPTHead(dim_in=2 * embed_dim, output_dim=5, activation="linear",
        #                            conf_activation="sigmoid")  # 速度(3)+时间(1)+置信度(1)
        # self.shape_head = DPTHead(dim_in=2 * embed_dim, output_dim=8, activation="exp",
        #                           conf_activation="expp1")  # 尺度(3)+方向(4)+置信度(1)
        # app_dim = 1 + 16 * 3 + 1  # 不透明度(1)+ 16维SH系数 + 置信度(1)
        # self.appearance_head = DPTHead(dim_in=2 * embed_dim, output_dim=app_dim, activation="sigmoid",
        #                                conf_activation="expp1")
        pos_dim = 3
        vel_dim = 3
        scale_dim = 3
        orient_dim = 4
        opacity_dim = 1
        mu_time_dim = 1
        delta_time_dim = 1
        sigma_time_dim = 1
        sh_dim = 16 * 3
        self.position_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=pos_dim)  # 位置(3)
        self.time_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=mu_time_dim)  # 时间(1)
        self.duration_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=mu_time_dim)  # 持续时间(1)
        self.opacity_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=opacity_dim)  # 不透明度(1)
        self.velocity_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=vel_dim)  # 速度(3)
        self.scale_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=scale_dim)  # 尺度(3)
        self.orientation_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=orient_dim)  # 方向(4)
        self.sh_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=sh_dim)  # SH系数(16*3)
        # self.dpt_head = DPTHead(dim_in=2 * embed_dim, output_dim=2 * embed_dim)
        self.optimizer = None
        prior_dim = pos_dim + vel_dim + scale_dim + orient_dim + opacity_dim + sh_dim + mu_time_dim + delta_time_dim + sigma_time_dim  # 65
        self.prior_conditioner = PriorConditioner(in_dim=prior_dim, embed_dim=embed_dim)

        # state buffer for the prior of next frame
        self.register_buffer("state_pos", torch.empty(0, 3))  # [N,3]
        self.register_buffer("state_mu_t", torch.empty(0, 1))  # [N,1]
        self.register_buffer('state_dur', torch.empty(0, 1))  # [N,1]
        self.register_buffer("state_vel", torch.empty(0, 3))  # [N,3]
        self.register_buffer("state_scale", torch.empty(0, 3))  # [N,3]
        self.register_buffer("state_opc", torch.empty(0, 1))  # [N,1]  (raw)
        self.register_buffer("state_quat", torch.empty(0, 4))  # [N,4]
        self.register_buffer("state_sh", torch.empty(0, 16, 3))  # [N,16,3]

    # output all attributes after forward
    def output(self, view_point, x_world=None):  # for debug easily
        """
        view_point: list of dict
        return: Gaussian parameters dictionary，每个高斯椭球的参数
        """
        predictions, fused = self.forward(view_point, x_world)
        pos, scales, rotations, opacity, shs = fused['pos'], \
            fused['scale'], fused['orient'], fused['opacity'], fused['sh']
        # 将fused存入缓存池
        self.fused = {k: v.detach().cpu() for k, v in fused.items()}
        del fused
        torch.cuda.empty_cache()
        return predictions, pos, scales, rotations, opacity, shs

    def forward(self, view_point, x_world=None):
        """
        view_point: list of dict
        x_world: [N, 3], the 3D points to compute opacity
        return: Gaussian parameters dictionary，每个高斯椭球的参数
        """
        image = view_point.original_image[None, None].cuda()  # [B=1, S=1, 3, H, W]
        time = view_point.time
        prior_feats = self._build_prior_tokens(time).cuda()  # [B*S, 65]
        state_tokens = self.prior_conditioner(
            prior_feats).detach().cuda()  # [B*S, P, embed_dim], not backprop through prior
        aggregated_tokens_list, patch_start_idx = self.aggregator(image, time, state_tokens)
        # aggregated_tokens_list: 24*[1,1, 13647,2048], patch_start_idx: 12278
        """
        IDEA1:
        这里是一个提出idea的地方，关于如何更高效利用aggregated_tokens_list
        1. 直接使用最后一层的token进行预测（目前的做法）
        2. 对所有层的token进行加权平均，得到一个融合后的token
        3. 使用一个小的Transformer对所有层的token进行进一步的融合
        4. 使用注意力机制，根据任务需求动态选择不同层的token进行融合
        """
        token_last = aggregated_tokens_list[-1]  # [1, 1, 13647,2048]
        # B, S, Pt, C = token_last.shape
        R = self.aggregator.register_token.shape[2]
        state_start = 1 + 1 + R
        state_end = patch_start_idx
        state_hid = token_last[:, :, state_start:state_end, :]  # [B, S, P, C]
        """
        IDEA2:
        可以采用深度头，利用aggregated_tokens_list的深度相关信息输出深度图，和后续的渲染出来的深度图进行监督。
        """

        # debug
        predictions = {}
        # dpt_out, d_conf = self.dpt_head(aggregated_tokens_list, images=image, patch_start_idx=patch_start_idx)
        with torch.cuda.amp.autocast(enabled=False):
            pose_pred = self.camera_head(aggregated_tokens_list)  # [B*S, 9]
            depth_pred, depth_conf = self.depth_head(aggregated_tokens_list, images=image,
                                                     patch_start_idx=patch_start_idx)  # [B,S, H, W], [B,S, H, W]
            predictions["pose_pred"] = pose_pred
            predictions["depth_pred"] = depth_pred
            predictions["depth_conf"] = depth_conf

            d_pos = self.position_head(state_hid)
            d_time = self.time_head(state_hid)
            d_duration = self.duration_head(state_hid)
            d_opacity = self.opacity_head(state_hid)
            d_vel = self.velocity_head(state_hid)
            d_scale = self.scale_head(state_hid)
            d_orient = self.orientation_head(state_hid)
            d_sh = self.sh_head(state_hid)

            prior = {
                'pos': self._stack(self.positions),
                'mu_time': self._stack(self.times),
                'dur': self._stack(self.durations),
                'vel': self._stack(self.velocities),
                'orient': self._stack(self.orientations),
                'scale': self._stack(self.scales),
                'opacity': self._stack(self.opacities),
                'sh': self._stack(self.sh_coeffs).reshape(self.num_primitives, -1)  # [N,48]
            }

            # update each primitive
            fused = {}
            fused['pos'] = prior['pos'] + d_pos.squeeze(0).squeeze(0)  # [N,3]
            fused['mu_time'] = prior['mu_time'] + d_time.squeeze(0).squeeze(0)  # [N,1]
            fused['dur'] = torch.abs(d_duration.squeeze(0).squeeze(0)) + 1e-3  # [N,1], ensure positive
            fused['vel'] = prior['vel'] + d_vel.squeeze(0).squeeze(0)  # [N,3]
            fused['opacity'] = torch.clamp(prior['opacity'] + d_opacity.squeeze(0).squeeze(0), 0.0, 1.0)  # [N,1]
            fused['scale'] = torch.clamp(prior['scale'] + d_scale.squeeze(0).squeeze(0),
                                         min=0.01)  # [N,3], avoid too small scale
            fused['orient'] = F.normalize(prior['orient'] + d_orient.squeeze(0).squeeze(0), dim=-1)  # [N,4]
            fused['sh'] = F.normalize(prior['sh'] + d_sh.squeeze(0).squeeze(0), dim=-1).reshape(-1, self.sh_dim,
                                                                                                3)  # [N,16,3]

            # 计算在frame_t时刻的需要特别计算的属性
            fused['pos'] = self.compute_positions_at_time(frame_t=time)  # [N,3]
            fused['opacity'] = self.get_opacity_xt(x_world=x_world, frame_t=time)  # [N,1]
            return predictions, fused

    # From existing pcd file create Gaussian Primitives
    def create_from_pcd(self, pcd_dir):
        pcd = o3d.io.read_point_cloud(pcd_dir)
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)
        if pcd.has_normals():
            normals = np.asarray(pcd.normals)
        else:
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=10))
            normals = np.asarray(pcd.normals)
        num_points = points.shape[0]
        print(f"Creating Gaussian Primitives from {pcd_dir}, total {num_points} points")
        # self. = GaussianPrimitive(0)
        for i in range(num_points):
            position = torch.tensor(points[i], dtype=torch.float32)
            time = torch.tensor([0.0], dtype=torch.float32)  # 默认时间位置为0
            duration = torch.tensor([0.1], dtype=torch.float32)  # 默认持续时间为0.1
            velocity = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)  # 默认速度为0
            scale = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32)  # 默认尺度为0.05
            # 根据法线计算默认方向（四元数）
            normal = normals[i]
            z_axis = np.array([0, 0, 1])
            if np.linalg.norm(normal - z_axis) < 1e-6:
                orientation = torch.tensor([1, 0, 0, 0], dtype=torch.float32)  # 无旋转
            else:
                rotation_axis = np.cross(z_axis, normal)
                rotation_axis /= np.linalg.norm(rotation_axis)
                angle = np.arccos(np.clip(np.dot(z_axis, normal), -1.0, 1.0))
                qw = np.cos(angle / 2)
                qx, qy, qz = rotation_axis * np.sin(angle / 2)
                orientation = torch.tensor([qw, qx, qy, qz], dtype=torch.float32)
            opacity = torch.tensor([1.0], dtype=torch.float32)  # 默认不透明度为1
            # sh_coeffs = torch.tensor(RGB2SH(colors[i]), dtype=torch.float32)  # 使用点颜色初始化SH系数
            sh_coeff = torch.zeros(self.sh_dim, 3, dtype=torch.float32)
            fused_color = RGB2SH(torch.tensor(np.asarray(colors[i])).float())
            sh_coeff[:3, 0] = fused_color
            self.add_primitive(position, time, duration, velocity, scale, orientation, opacity, sh_coeff)
        # other
        self.max_radii2D = torch.zeros(self.num_primitives).cuda()
        self.xyz_gradient_accum = torch.zeros(self.num_primitives).cuda()
        self.denom = torch.zeros(self.num_primitives).cuda()

    @property
    def get_times(self):
        return self._stack('times')

    @property
    def get_scales(self):
        return self.compute_scales_at_time()

    @property
    def get_orientations(self):
        return self.compute_orientations_at_time()

    @property
    def get_shs(self):
        return self.compute_sh_at_time()

    def get_xyz(self, frame_t=0.0):
        return self.compute_positions_at_time(frame_t)

    def get_opacity_xt(self, x_world: torch.Tensor = None, frame_t: float = 0.0):
        if x_world is None:
            # 计算frame_t时刻的位置
            x_world = self.compute_positions_at_time(frame_t)  # [N,3]
        return self.compute_opacity_xt(x_world, frame_t)

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor[update_filter, :2], dim=-1,
                                                             keepdim=True)
        self.denom[update_filter] += 1

    def training_setup(self):
        self.xyz_gradient_accum = torch.zeros((self.num_primitives, 1)).cuda()
        paras_learned = [
            {'params': self.aggregator.parameters(), 'lr': 1e-4, "name": "aggregator"},
            {'params': self.camera_head.parameters(), 'lr': 1e-4, "name": "camera_head"},
            {'params': self.depth_head.parameters(), 'lr': 1e-4, "name": "depth_head"},

            # {'params': self.motion_head.parameters(), 'lr': 1e-3, "name": "motion_head"},
            # {'params': self.shape_head.parameters(), 'lr': 1e-3, "name": "shape_head"},
            # {'params': self.appearance_head.parameters(), 'lr': 1e-3, "name": "appearance_head"},
            {'params': self.position_head.parameters(), 'lr': 1e-3, "name": "position_head"},
            {'params': self.time_head.parameters(), 'lr': 1e-3, "name": "time_head"},
            {'params': self.duration_head.parameters(), 'lr': 1e-3, "name": "duration_head"},
            {'params': self.velocity_head.parameters(), 'lr': 1e-3, "name": "velocity_head"},
            {'params': self.scale_head.parameters(), 'lr': 1e-3, "name": "scale_head"},
            {'params': self.opacity_head.parameters(), 'lr': 1e-3, "name": "opacity_head"},
            {'params': self.orientation_head.parameters(), 'lr': 1e-3, "name": "orientation_head"},
            {'params': self.sh_head.parameters(), 'lr': 1e-3, "name": "sh_head"},

            {'params': self.positions, 'lr': 1e-4, "name": "positions"},
            {'params': self.times, 'lr': 1e-4, "name": "times"},
            {'params': self.durations, 'lr': 1e-4, "name": "durations"},
            {'params': self.velocities, 'lr': 1e-4, "name": "velocities"},

            {'params': self.scales, 'lr': 1e-4, "name": "scales"},
            {'params': self.opacities, 'lr': 1e-4, "name": "opacities"},
            {'params': self.orientations, 'lr': 1e-4, "name": "orientations"},
            {'params': self.sh_coeffs, 'lr': 1e-4, "name": "sh_coeffs"},
        ]
        self.denom = torch.zeros((self.num_primitives, 1)).cuda()
        self.optimizer = torch.optim.Adam(paras_learned, lr=0.0, eps=1e-14)

    @torch.no_grad()
    def _build_prior_tokens(self, time_scalar, cam=None, topM=64):
        # 1) 从 self.* 读“上一帧融合后的参数”，外推到当前时间 t
        # 如果buffer为空，则使用self._stack_parameters()的值
        P_buf = self.get_buffer('state_pos').shape[0]
        if P_buf > 0:
            pos = self.get_buffer('state_pos')  # [N,3]
            mu_t0 = self.get_buffer('state_mu_t')  # [N,1]
            dur_raw = self.get_buffer('state_dur')  # [N,1]
            vel = self.get_buffer('state_vel')  # [N,3]
            scl_raw = self.get_buffer('state_scale')  # [N,3]
            opc_raw = self.get_buffer('state_opc')  # [N,1]
            quat = self.get_buffer('state_quat')  # [N,4]
            sh = self.get_buffer('state_sh').reshape(P_buf, -1)  # [N,48]
        else:
            pos, mu_t0, dur_raw, vel, scl_raw, opc_raw, quat, sh = self._stack_parameters().values()
        scale = F.softplus(scl_raw) + 1e-6
        duration = F.softplus(dur_raw) + 1e-6
        frame_t = torch.as_tensor(time_scalar, device=pos.device, dtype=pos.dtype)[None]
        dt = (frame_t - mu_t0.squeeze(-1))[:, None]  # [N,1]
        mu_x = pos + vel * dt  # μx(t)
        gate = torch.exp(-0.5 * ((frame_t - mu_t0) / duration) ** 2)  # σ(t)

        feats = torch.cat([
            mu_x,  # 3
            vel,  # 3
            scale,  # 3
            quat,  # 4
            opc_raw,  # 1
            mu_t0,  # 1
            dt,  # 1
            gate,  # 1
            sh,  # 48
        ], dim=1)[None]  # [1, P, 65]
        return feats

    def write_back2buffer(self):
        """
        将当前融合后的基元参数写回到 buffer 中，作为下一帧的 prior
        fused: dict, 包含 'pos', 'mu_time', 'dur', 'vel', 'scale', 'orient', 'opacity', 'sh'
        """

        with torch.no_grad():
            self.state_pos = self.fused['pos'].to(self.device)
            self.state_mu_t = self.fused['mu_time'].to(self.device)
            self.state_dur = self.fused['dur'].to(self.device)
            self.state_vel = self.fused['vel'].to(self.device)
            self.state_scale = self.fused['scale'].to(self.device)
            self.state_opc = self.fused['opacity'].to(self.device)
            self.state_quat = self.fused['orient'].to(self.device)
            self.state_sh = self.fused['sh'].to(self.device)

    # 将新增的基元参数加入到优化器中
    def cat_tensors_to_optimizer(self, index: int):
        """
        将新增的基元参数加入到优化器self.optimizer中
        indexes: 新增基元的索引
        """
        for param_group in self.optimizer.param_groups:
            name = param_group.get("name", "")
            if name == "positions":
                param_group['params'].append(self.positions[index])
            elif name == "times":
                param_group['params'].append(self.times[index])
            elif name == "durations":
                param_group['params'].append(self.durations[index])
            elif name == "velocities":
                param_group['params'].append(self.velocities[index])
            elif name == "scales":
                param_group['params'].append(self.scales[index])
            elif name == "orientations":
                param_group['params'].append(self.orientations[index])
            elif name == "opacities":
                param_group['params'].append(self.opacities[index])
            elif name == "sh_coeffs":
                param_group['params'].append(self.sh_coeffs[index])

    # 将删除的基元参数从优化器中移除
    def remove_tensors_from_optimizer(self, index):
        """
        将删除的基元参数从优化器self.optimizer中移除
        indexes: 删除基元的索引
        """
        for param_group in self.optimizer.param_groups:
            name = param_group.get("name", "")
            if name == "positions":
                param_group['params'].pop(index)
            elif name == "times":
                param_group['params'].pop(index)
            elif name == "durations":
                param_group['params'].pop(index)
            elif name == "velocities":
                param_group['params'].pop(index)
            elif name == "scales":
                param_group['params'].pop(index)
            elif name == "orientations":
                param_group['params'].pop(index)
            elif name == "opacities":
                param_group['params'].pop(index)
            elif name == "sh_coeffs":
                param_group['params'].pop(index)

    def _clone(self, index):
        """
        克隆指定索引的基元，创建一个新的基元，参数与原基元相同，位置稍微扰动
        """
        if index < 0 or index >= self.num_primitives:
            raise IndexError("Primitive index out of range")
        # 获取原基元参数
        position = self.positions[index].data.clone() + torch.randn(3) * 0.01
        time = self.times[index].data.clone()
        duration = self.durations[index].data.clone()
        velocity = self.velocities[index].data.clone()
        scale = self.scales[index].data.clone()
        orientation = self.orientations[index].data.clone()
        opacity = self.opacities[index].data.clone()
        sh_coeffs = self.sh_coeffs[index].data.clone()

        # 添加新的基元
        new_index = self.add_primitive(position, time, duration, velocity, scale, orientation, opacity, sh_coeffs)
        self.cat_tensors_to_optimizer(new_index)

    def _split(self, index, k=2, scale_shrink=0.75):
        """
        分裂指定索引的基元，创建2个新的基元，尺寸减半，位置稍微扰动
        """
        if index < 0 or index >= self.num_primitives:
            raise IndexError("Primitive index out of range")

        # 获取原基元参数
        position = self.positions[index].data.clone()
        time = self.times[index].data.clone()
        duration = self.durations[index].data.clone()
        velocity = self.velocities[index].data.clone()
        scale = self.scales[index].data.clone() * scale_shrink
        orientation = self.orientations[index].data.clone()
        opacity = self.opacities[index].data.clone() / k  # 不透明度减半
        sh_coeffs = self.sh_coeffs[index].data.clone()

        for i in range(k):
            # 添加新的基元，位置稍微扰动
            new_position = position + torch.randn(3) * 0.01
            new_ind = self.add_primitive(new_position, time, duration, velocity, scale, orientation, opacity, sh_coeffs)
            self.cat_tensors_to_optimizer(new_ind)
        # 移除原有基元
        self.remove_tensors_from_optimizer(index)
        self.remove_primitive(index)

    def _merge(self, index1, index2):
        """
        合并两个基元，创建一个新的基元，参数为两个基元参数的平均值
        """
        if index1 < 0 or index1 >= self.num_primitives or index2 < 0 or index2 >= self.num_primitives:
            raise IndexError("Primitive index out of range")
        if index1 == index2:
            raise ValueError("Cannot merge the same primitive")

        # 获取两个基元参数
        position = (self.positions[index1].data + self.positions[index2].data) / 2
        time = (self.times[index1].data + self.times[index2].data) / 2
        duration = (self.durations[index1].data + self.durations[index2].data) / 2
        velocity = (self.velocities[index1].data + self.velocities[index2].data) / 2
        scale = (self.scales[index1].data + self.scales[index2].data) / 2
        orientation = F.normalize((self.orientations[index1].data + self.orientations[index2].data) / 2, dim=0)
        opacity = (self.opacities[index1].data + self.opacities[index2].data) / 2
        sh_coeffs = (self.sh_coeffs[index1].data + self.sh_coeffs[index2].data) / 2

        # 添加新的基元
        new_ind = self.add_primitive(position, time, duration, velocity, scale, orientation, opacity, sh_coeffs)
        self.cat_tensors_to_optimizer(new_ind)

        # 移除原有基元（先移除较大索引以避免索引变化）
        self.remove_tensors_from_optimizer(max(index1, index2))
        self.remove_tensors_from_optimizer(min(index1, index2))
        self.remove_primitive(max(index1, index2))
        self.remove_primitive(min(index1, index2))

    # densification related
    def densify(self, grad_threshold, opacity_threshold, extent, mode='clone'):
        grads = self.xyz_gradient_accum / self.denom
        grads[torch.isnan(grads)] = 0.0
        """
        克隆那些梯度较大且密度较低的基元
        """
        grads_accum_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)

        # selected_pts_mask = torch.logical_and(grads_accum_mask,
        #                                       torch.max(self.get_scales,
        #                                                 dim=1).values <= self.percent_dense * extent)
        selected_pts_mask = torch.logical_and(grads_accum_mask, torch.max(self.get_scales,
                                                                          dim=1).values <= 0.5 * extent)  # 解释：这是因为基元的尺度不应过大，避免过度覆盖场景
        clone_indices = torch.nonzero(selected_pts_mask)
        num_clones = clone_indices.shape[0]
        if num_clones:
            print(f"{mode} {num_clones} primitives due to high gradient and low density")

        for idx in clone_indices:
            if mode == 'clone':
                self._clone(idx.item())
            else:
                self._split(idx.item(), k=2, scale_shrink=0.75)

    def prune(self, opacity_threshold=0.01, size_threshold=50, frame_t=None):
        """
        移除那些不透明度较低或尺寸过大的基元
        """
        opacities = self.get_opacity_xt(None, frame_t)  # [N,1]
        scales = self.get_scales  # [N,3]
        size = torch.max(scales, dim=1).values  # [P]

        prune_mask = torch.logical_or(opacities[:, 0] < opacity_threshold, size > size_threshold)
        prune_indices = torch.nonzero(prune_mask).squeeze(1)
        num_pruned = prune_indices.shape[0]
        if num_pruned:
            print(f"Pruning {num_pruned} primitives due to low opacity or large size")

        # 从后向前移除以避免索引变化
        for idx in sorted(prune_indices.tolist(), reverse=True):
            self.remove_tensors_from_optimizer(idx)
            self.remove_primitive(idx)

        torch.cuda.empty_cache()

    def _normalize_quat(self, q):  # (...,4)
        return q / (q.norm(dim=-1, keepdim=True) + 1e-9)

    def _quat_mul(self, q1, q2):
        # Hamilton product, [w,x,y,z]
        w1, x1, y1, z1 = q1.unbind(-1)
        w2, x2, y2, z2 = q2.unbind(-1)
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        return torch.stack([w, x, y, z], dim=-1)

    def _slerp(self, q_from, q_to, t):  # t in [0,1], broadcastable
        q_from = self._normalize_quat(q_from)
        q_to = self._normalize_quat(q_to)
        # ensure shortest path
        dot = (q_from * q_to).sum(-1, keepdim=True)
        q_to = torch.where(dot < 0, -q_to, q_to)
        dot = dot.abs().clamp(-1 + 1e-6, 1 - 1e-6)

        theta = torch.acos(dot)
        sin_t = torch.sin(theta)
        w1 = torch.sin((1 - t) * theta) / sin_t
        w2 = torch.sin(t * theta) / sin_t
        return self._normalize_quat(w1 * q_from + w2 * q_to)

    def _paramlist_assign(self, plist, new_tensor):  # plist: ParameterList of shape (N, D...), new_tensor: (N, D...)
        # 安全回写到已有基元（不改变数量、不扩展优化器状态）
        assert len(plist) == new_tensor.shape[0], "mismatch in N while assign"
        for i, p in enumerate(plist):
            p.data.copy_(new_tensor[i].detach())


if __name__ == '__main__':
    pcd_dir = '/mnt/d/Datasets/I3D-Human/ID1_1-train/points.ply'
    model = GaussianModel()
    model.create_from_pcd(pcd_dir)
    print("Number of Gaussian Primitives:", model.num_primitives)
    viewpoint = {
        'original_image': torch.randn(1, 1, 3, 518, 518),
        'time': 0.0
    }


    class ViewPoint:
        def __init__(self):
            self.original_image = torch.randn(1, 1, 3, 518, 518)
            self.time = 0.0


    vp = ViewPoint()
    fused = model.output(vp)
    print("Fused parameters:", {k: v.shape for k, v in fused.items()})
