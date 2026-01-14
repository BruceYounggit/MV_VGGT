import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import open3d as o3d
from scipy.spatial import KDTree

from src.vggt.models.aggregator import Aggregator
from src.vggt.heads.camera_head import CameraHead
from src.vggt.heads.dpt_head import DPTHead
from src.streamvggt.primitive_head import PrimitiveHead
from utils.sh_utils import RGB2SH
from my_utils.load_model import load_vggt_parts
from utils.general_utils import inverse_sigmoid

def distCUDA2(points):
    points_np = points.detach().cpu().float().numpy()
    dists, inds = KDTree(points_np).query(points_np, k=4)
    meanDists = (dists[:, 1:] ** 2).mean(1)
    return torch.tensor(meanDists, dtype=points.dtype, device=points.device)


# =============================== #
#           Primitives            #
# =============================== #
class GaussianPrimitive(nn.Module):
    def __init__(self, num_primitives: int = 0, sh_degree=3, device=None, dtype=torch.float32):
        super().__init__()
        P = int(num_primitives)
        device = device or torch.device("cpu")

        # SH 先定义（避免下方用到 self.sh_dim 时未初始化）
        self.sh_degree = int(sh_degree)
        self.sh_dim = (self.sh_degree + 1) ** 2  # (L+1)^2

        def p(shape):  # 单块参数（P=0 也允许）
            return nn.Parameter(torch.empty(*shape, device=device, dtype=dtype))

        # ---- 大张量参数 ----
        self.positions = p((P, 3))  # [N,3]      μx(μ_t)
        self.times = p((P, 1))  # [N,1]      μ_t
        self.durations = p((P, 1))  # [N,1]      raw s
        self.velocities = p((P, 3))  # [N,3]      v
        self.scales = p((P, 3))  # [N,3]      raw a
        self.orientations = p((P, 4))  # [N,4]      quat(wxyz)
        self.opacities = p((P, 1))  # [N,1]      raw σ0
        self.sh_coeffs = p((P, self.sh_dim, 3))  # [N,16,3]   SH

        self.num_primitives = P

        # ---- 辅助统计 buffer ----
        self.register_buffer("max_radii2D", torch.zeros(P, device=device, dtype=dtype))
        self.register_buffer("xyz_gradient_accum", torch.zeros(P, device=device, dtype=dtype))
        self.register_buffer("denom", torch.zeros(P, device=device, dtype=dtype))

    # ---------- 旋转工具 ----------
    @staticmethod
    def _normalize_quat(q):  # (...,4)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-9)
        # 统一符号，避免跳变
        flip = q[..., 0] < 0
        q[flip] = -q[flip]
        return q

    @staticmethod
    def quat_to_rotmat(q):
        """
        q: (...,4) (w,x,y,z)
        return: (...,3,3)
        """
        q = GaussianPrimitive._normalize_quat(q)
        w, x, y, z = q.unbind(-1)
        ww, xx, yy, zz = w * w, x * x, y * y, z * z
        wx, wy, wz = w * x, w * y, w * z
        xy, xz, yz = x * y, x * z, y * z

        m00 = ww + xx - yy - zz
        m01 = 2 * (xy - wz)
        m02 = 2 * (xz + wy)
        m10 = 2 * (xy + wz)
        m11 = ww - xx + yy - zz
        m12 = 2 * (yz - wx)
        m20 = 2 * (xz - wy)
        m21 = 2 * (yz + wx)
        m22 = ww - xx - yy + zz

        return torch.stack([
            torch.stack([m00, m01, m02], dim=-1),
            torch.stack([m10, m11, m12], dim=-1),
            torch.stack([m20, m21, m22], dim=-1),
        ], dim=-2)

    # ---------- 扩容/追加/删除 ----------
    def _ensure_capacity_(self, new_P: int):
        """把全部参数/buffer 尺寸改为 new_P（保留前缀值，其余置零）"""
        if new_P == self.num_primitives:
            return

        def _grow_param(param: nn.Parameter, tail_shape):
            old = param.data
            P_old = old.shape[0]
            if new_P <= P_old:
                new = old[:new_P].clone()
            else:
                new = old.new_zeros((new_P, *tail_shape))
                if P_old > 0:
                    new[:P_old].copy_(old)
            param.set_(new)

        def _grow_buffer(buf: torch.Tensor, tail_shape):
            old = buf.data
            P_old = old.shape[0]
            if new_P <= P_old:
                new = old[:new_P].clone()
            else:
                new = old.new_zeros((new_P, *tail_shape))
                if P_old > 0:
                    new[:P_old].copy_(old)
            buf.resize_(0)
            buf.data = new

        _grow_param(self.positions, (3,))
        _grow_param(self.times, (1,))
        _grow_param(self.durations, (1,))
        _grow_param(self.velocities, (3,))
        _grow_param(self.scales, (3,))
        _grow_param(self.orientations, (4,))
        _grow_param(self.opacities, (1,))
        _grow_param(self.sh_coeffs, (self.sh_dim, 3))

        _grow_buffer(self.max_radii2D, ())
        _grow_buffer(self.xyz_gradient_accum, ())
        _grow_buffer(self.denom, ())

        self.num_primitives = new_P

    @torch.no_grad()
    def _append_params_(self, **kwargs):
        """在末尾追加一批基元；kwargs 键：pos,t,dur,vel,scale,quat,opc,sh"""
        keys = ["pos", "t", "dur", "vel", "scale", "quat", "opc", "sh"]
        req = {k: kwargs[k] for k in keys if kwargs.get(k) is not None}
        assert len(req) > 0, "no tensors to append"
        n_new = next(iter(req.values())).shape[0]
        for k, v in req.items(): assert v.shape[0] == n_new, f"{k} batch mismatch"

        P_old = self.num_primitives
        P_new = P_old + n_new
        self._ensure_capacity_(P_new)

        if "pos" in req: self.positions.data[P_old:P_new].copy_(req["pos"])
        if "t" in req: self.times.data[P_old:P_new].copy_(req["t"])
        if "dur" in req: self.durations.data[P_old:P_new].copy_(req["dur"])
        if "vel" in req: self.velocities.data[P_old:P_new].copy_(req["vel"])
        if "scale" in req: self.scales.data[P_old:P_new].copy_(req["scale"])
        if "quat" in req: self.orientations.data[P_old:P_new].copy_(self._normalize_quat(req["quat"]))
        if "opc" in req: self.opacities.data[P_old:P_new].copy_(req["opc"])
        if "sh" in req: self.sh_coeffs.data[P_old:P_new].copy_(req["sh"])

    @torch.no_grad()
    def add_primitives(self, position=None, time=None, duration=None, velocity=None,
                       scale=None, orientation=None, opacity=None, sh_coeffs=None):
        """批量新增（缺省会按合理分布初始化）"""
        # 推断批大小
        N = None
        for v in [position, time, duration, velocity, scale, orientation, opacity, sh_coeffs]:
            if v is not None: N = int(v.shape[0]); break
        N = 1 if N is None else N

        dev, dtp = self.positions.device, self.positions.dtype

        def _ens(x, shape):
            if x is None: return torch.zeros((N, *shape), device=dev, dtype=dtp)
            return x.to(device=dev, dtype=dtp)

        pos = _ens(position, (3,))
        t = _ens(time, (1,))
        t.uniform_(0, 1) if time is None else None
        dur = _ens(duration, (1,))
        dur.uniform_(0, 1) if duration is None else None
        vel = _ens(velocity, (3,))
        vel.normal_(0.0, 0.1) if velocity is None else None
        scl = _ens(scale, (3,))
        scl.normal_(0.0, 1.0) if scale is None else None
        quat = _ens(orientation, (4,))
        quat.normal_()
        quat = self._normalize_quat(quat) if orientation is None else None
        opc = _ens(opacity, (1,))
        opc.uniform_(0, 1) if opacity is None else None
        sh = _ens(sh_coeffs, (self.sh_dim, 3))
        sh.normal_() if sh_coeffs is None else None

        self._append_params_(pos=pos, t=t, dur=dur, vel=vel, scale=scl, quat=quat, opc=opc, sh=sh)
        start = self.num_primitives - N
        return torch.arange(start, self.num_primitives, device=dev)

    @torch.no_grad()
    def add_primitive(self, **kw):
        idx = self.add_primitives(**{k: (v.unsqueeze(0) if v is not None else None) for k, v in kw.items()})
        return int(idx.item())

    @torch.no_grad()
    def remove_primitives(self, remove_idx: torch.Tensor):
        """批量删除（index_select 保留）"""
        P = self.num_primitives
        if remove_idx.numel() == 0: return
        keep_mask = torch.ones(P, dtype=torch.bool, device=self.positions.device)
        keep_mask[remove_idx.long()] = False
        keep_idx = keep_mask.nonzero(as_tuple=False).squeeze(-1)

        def _idx_param(p: nn.Parameter): p.set_(p.data.index_select(0, keep_idx))

        def _idx_buf(b: torch.Tensor):   b.resize_(0); b.data = b.index_select(0, keep_idx)

        _idx_param(self.positions)
        _idx_param(self.times)
        _idx_param(self.durations)
        _idx_param(self.velocities)
        _idx_param(self.scales)
        _idx_param(self.orientations)
        _idx_param(self.opacities)
        _idx_param(self.sh_coeffs)
        _idx_buf(self.max_radii2D)
        _idx_buf(self.xyz_gradient_accum)
        _idx_buf(self.denom)

        self.num_primitives = int(keep_idx.numel())

    @torch.no_grad()
    def remove_primitive(self, index: int):
        self.remove_primitives(torch.tensor([index], device=self.positions.device, dtype=torch.long))

    # ---------- 时刻相关 ----------
    @torch.no_grad()
    def compute_positions_at_time(self, frame_t=0.0):
        mu_x = self.positions  # [N,3]
        mu_t = self.times.squeeze(-1)  # [P]
        v = self.velocities  # [N,3]
        if not torch.is_tensor(frame_t):
            frame_t = torch.tensor(frame_t, device=mu_x.device, dtype=mu_x.dtype)
        dt = (frame_t.squeeze() - mu_t).unsqueeze(-1)  # [N,1]
        return mu_x + v * dt

    @torch.no_grad()
    def temporal_gate(self, frame_t):
        mu_t = self.times  # [N,1]
        s = F.softplus(self.durations) + 1e-6
        if not torch.is_tensor(frame_t):
            frame_t = torch.tensor(frame_t, device=mu_t.device, dtype=mu_t.dtype)
        frame_t = frame_t.view(1, 1).to(mu_t.device).to(mu_t.dtype)
        return torch.exp(-0.5 * ((frame_t - mu_t) / s) ** 2)  # [N,1]

    @torch.no_grad()
    def compute_scales_at_time(self):
        return self.scales

    @torch.no_grad()
    def compute_orientations_at_time(self):
        return self._normalize_quat(self.orientations)

    @torch.no_grad()
    def compute_sh_at_time(self):
        return self.sh_coeffs  # SH 系数本身与 t 无关

    def compute_opacity_xt(self, x_world: torch.Tensor, frame_t):
        """
        α(x,t) = sigmoid(σ0) * σ(t) * exp(-0.5 * MD^2(x μx(t), Σ))
        pairwise 版本：x_world 为 [N,3]，与各基元一一对应
        """
        mu_x_t = self.compute_positions_at_time(frame_t)  # [N,3]
        gate_t = self.temporal_gate(frame_t).squeeze(-1)  # [P]
        sigma0 = torch.sigmoid(self.opacities).squeeze(-1)  # [P]

        quat = self._normalize_quat(self.orientations)  # [N,4]
        R = self.quat_to_rotmat(quat)  # [N,3,3]
        a = F.softplus(self.scales) + 1e-6  # [N,3]
        invA2 = 1.0 / (a * a + 1e-12)  # [N,3]

        # pairwise Δ
        if x_world.dim() == 1: x_world = x_world.view(1, 3).expand_as(mu_x_t)
        delta = x_world - mu_x_t  # [N,3]
        Rt_delta = torch.einsum('pij,pj->pi', R.transpose(1, 2), delta)  # [N,3]
        md2 = (Rt_delta * invA2 * Rt_delta).sum(-1)  # [P]
        spatial = torch.exp(-0.5 * md2)  # [P]
        alpha = sigma0 * gate_t * spatial  # [P]
        return alpha.unsqueeze(-1)  # [N,1]

    def _fused_pos_and_opacity_at_time(
            self,
            fused: dict,
            frame_t,
            x_world: torch.Tensor = None,
            opacity_is_raw: bool = False,  # 若 fused['opacity'] 仍是 raw，请设 True
            scale_is_raw: bool = True,  # 若 fused['scale'] 是 raw（需 softplus），设 True
            duration_is_raw: bool = False,  # 若 fused['dur'] 是 raw（需 softplus），设 True
    ):
        """
        统一计算 (pos_t, opacity_t)；避免重复算 dt / gate / R / a 等。
        返回:
          pos_t:     [N,3]
          opacity_t: [N,1]  在 x_world 处（若 x_world=None，则在 pos_t 处）
        """
        mu_x0 = fused['pos']  # [N,3]
        mu_t0 = fused['mu_time']  # [N,1]
        vel = fused['vel']  # [N,3]
        quat = F.normalize(fused['orient'], dim=-1)  # [N,4]
        R = self.quat_to_rotmat(quat)  # [N,3,3]

        # 时间参数
        if not torch.is_tensor(frame_t):
            frame_t = torch.tensor(frame_t, device=mu_x0.device, dtype=mu_x0.dtype)
        frame_t = frame_t.view(1).to(mu_x0.device, mu_x0.dtype)

        if duration_is_raw:
            s = F.softplus(fused['dur']) + 1e-6
        else:
            s = fused['dur'].clamp_min(1e-6)  # [N,1]

        # dt & μx(t)
        dt = (frame_t - mu_t0.squeeze(-1)).unsqueeze(-1)  # [N,1]
        pos_t = mu_x0 + vel * dt  # [N,3]

        # 基础不透明度（0..1）
        if opacity_is_raw:
            sigma0 = torch.sigmoid(fused['opacity']).squeeze(-1)  # [P]
        else:
            sigma0 = fused['opacity'].clamp(0, 1).squeeze(-1)  # [P]

        # 时间门控
        gate = torch.exp(-0.5 * ((frame_t - mu_t0) / s) ** 2).squeeze(-1)  # [P]

        # 尺度（各向异性）
        if scale_is_raw:
            a = F.softplus(fused['scale']) + 1e-6  # [N,3]
        else:
            a = fused['scale'].clamp_min(1e-6)

        invA2 = 1.0 / (a * a + 1e-12)  # [N,3]

        # 选择评估位置：x_world 或自身中心
        x = pos_t if x_world is None else x_world
        if x.dim() == 1:
            x = x.view(1, 3).expand_as(pos_t)  # broadcast 到 [N,3]

        # 马氏距离（R^T (x - μx(t)))
        delta = x - pos_t  # [N,3]
        Rt_delta = torch.einsum('pij,pj->pi', R.transpose(1, 2), delta)  # [N,3]
        md2 = (Rt_delta * invA2 * Rt_delta).sum(-1)  # [P]
        spatial = torch.exp(-0.5 * md2)  # [P]

        opacity_t = (sigma0 * gate * spatial).unsqueeze(-1)  # [N,1]
        return pos_t, opacity_t


# =============================== #
#          Main Model             #
# =============================== #
class PriorConditioner(nn.Module):
    """[B*S, M, D_in] -> [B*S, M, C]"""

    def __init__(self, in_dim: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x): return self.proj(x)


class GaussianModel(GaussianPrimitive):
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024, device='cuda:0', **kwargs):
        super().__init__(num_primitives=0, device=torch.device(device))
        self.device = device
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # graphics
        self.max_sh_degree=3

        # VGGT
        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.camera_head = CameraHead(dim_in=2 * embed_dim)
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")

        if kwargs.get('vggt_pretrain'):
            load_vggt_parts(self, kwargs['vggt_pretrain'], self.device)
            print(f'Loaded pretrained VGGT weights from {kwargs["vggt_pretrain"]}')

        # time embedding
        from my_utils.embedding import TimeEncoding
        self.time_embed = TimeEncoding(embed_dim=embed_dim)

        # 逐基元属性头
        pos_dim, vel_dim, scale_dim, orient_dim = 3, 3, 3, 4
        opacity_dim, mu_time_dim, delta_time_dim, sigma_time_dim = 1, 1, 1, 1
        sh_dim = 16 * 3
        self.position_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=pos_dim)
        self.time_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=mu_time_dim)
        self.duration_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=mu_time_dim)
        self.opacity_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=opacity_dim)
        self.velocity_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=vel_dim)
        self.scale_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=scale_dim)
        self.orientation_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=orient_dim)
        self.sh_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=sh_dim)

        prior_dim = pos_dim + vel_dim + scale_dim + orient_dim + opacity_dim + sh_dim + mu_time_dim + delta_time_dim + sigma_time_dim
        self.prior_conditioner = PriorConditioner(in_dim=prior_dim, embed_dim=embed_dim)

        # # 状态缓存（下一帧先验）
        # self.register_buffer("state_pos", torch.empty(0, 3, device=self.positions.device))
        # self.register_buffer("state_mu_t", torch.empty(0, 1, device=self.positions.device))
        # self.register_buffer("state_dur", torch.empty(0, 1, device=self.positions.device))
        # self.register_buffer("state_vel", torch.empty(0, 3, device=self.positions.device))
        # self.register_buffer("state_scale", torch.empty(0, 3, device=self.positions.device))
        # self.register_buffer("state_opc", torch.empty(0, 1, device=self.positions.device))
        # self.register_buffer("state_quat", torch.empty(0, 4, device=self.positions.device))
        # self.register_buffer("state_sh", torch.empty(0, self.sh_dim, 3, device=self.positions.device))

        self.optimizer = None

    # ---------- 前向 / 输出 ----------
    def output(self, view_point, x_world=None):
        preds, fused = self.forward(view_point, x_world)
        # 缓存（供写回）
        self.fused = {k: v.detach().cpu() for k, v in fused.items()}
        torch.cuda.empty_cache()
        # 返回与原接口相容
        return preds, fused['pos'], fused['scale'], fused['orient'], fused['opacity'], fused['sh']

    def forward(self, view_point, x_world=None):
        """
        view_point.original_image: [B,S,3,H,W] 或 [3,H,W]（自动补维）
        view_point.time:           标量或 [B,S,1]
        """
        imgs = view_point.original_image
        if imgs.dim() == 3: imgs = imgs.unsqueeze(0).unsqueeze(0)  # -> [1,1,3,H,W]
        imgs = imgs.to(self.positions.device)

        time = view_point.time
        # 先验 tokens（来自 buffers 优先，空则用参数）
        prior_feats = self._build_prior_tokens(time).to(imgs.device)  # [1,N,65]
        state_tokens = self.prior_conditioner(prior_feats).detach()  # [1,N,C]

        aggregated_tokens_list, patch_start_idx = self.aggregator(imgs, time, state_tokens)
        token_last = aggregated_tokens_list[-1]  # [B,S,Pt,2C]
        R = self.aggregator.register_token.shape[2]
        state_start = 1 + 1 + R
        state_end = patch_start_idx
        state_hid = token_last[:, :, state_start:state_end, :]  # [B,S,N,2C]

        preds = {}
        with torch.cuda.amp.autocast(enabled=False):
            preds["pose_pred"] = self.camera_head(aggregated_tokens_list)[-1]  # [B*S,9]
            depth_pred, depth_conf = self.depth_head(aggregated_tokens_list, images=imgs,
                                                     patch_start_idx=patch_start_idx)
            preds["depth_pred"] = depth_pred
            preds["depth_conf"] = depth_conf

            d_pos = self.position_head(state_hid).squeeze(0).squeeze(0)  # [N,3]
            d_time = self.time_head(state_hid).squeeze(0).squeeze(0)  # [N,1]
            d_dur = self.duration_head(state_hid).squeeze(0).squeeze(0)  # [N,1]
            d_opc = self.opacity_head(state_hid).squeeze(0).squeeze(0)  # [N,1]
            d_vel = self.velocity_head(state_hid).squeeze(0).squeeze(0)  # [N,3]
            d_scale = self.scale_head(state_hid).squeeze(0).squeeze(0)  # [N,3]
            d_orient = self.orientation_head(state_hid).squeeze(0).squeeze(0)  # [N,4]
            d_sh = self.sh_head(state_hid).squeeze(0).squeeze(0)  # [N,48]

            # prior 直接来自参数（可导）
            prior = {
                'pos': self.positions,
                'mu_time': self.times,
                'dur': self.durations,
                'vel': self.velocities,
                'orient': self.orientations,
                'scale': self.scales,
                'opacity': self.opacities,
                'sh': self.sh_coeffs.reshape(self.num_primitives, -1)  # [N,48]
            }

            # 融合（不使用 conf：简单加/约束）
            fused = {}
            fused['pos'] = prior['pos'] + d_pos
            fused['mu_time'] = prior['mu_time'] + d_time
            fused['dur'] = torch.clamp(torch.abs(d_dur), min=1e-3)  # 正数
            fused['vel'] = prior['vel'] + d_vel
            fused['opacity'] = torch.clamp(prior['opacity'] + d_opc, 0.0, 1.0)
            fused['scale'] = torch.clamp(prior['scale'] + d_scale, min=1e-2)
            fused['orient'] = self._normalize_quat(prior['orient'] + d_orient)
            fused['sh'] = F.normalize(prior['sh'] + d_sh, dim=-1).reshape(-1, self.sh_dim, 3)

            # 运行时（时刻 t）派生量：中心位置/不透明度
            fused['pos_t'], fused['opacity_t'] = self._fused_pos_and_opacity_at_time(
                fused, time, x_world=x_world, opacity_is_raw=False, scale_is_raw=True, duration_is_raw=False)
            return preds, fused

    # ---------- prior tokens ----------
    @torch.no_grad()
    def _build_prior_tokens(self, time_scalar, topM=None):
        pos = self.positions
        mu_t0 = self.times
        dur_raw = self.durations
        vel = self.velocities
        scl_raw = self.scales
        opc_raw = self.opacities
        quat = self.orientations
        sh = self.sh_coeffs.reshape(self.num_primitives, -1)

        scale = F.softplus(scl_raw) + 1e-6
        duration = F.softplus(dur_raw) + 1e-6
        frame_t = torch.as_tensor(time_scalar, device=pos.device, dtype=pos.dtype)[None]
        dt = (frame_t - mu_t0.squeeze(-1))[:, None]  # [N,1]
        mu_x = pos + vel * dt  # μx(t)
        gate = torch.exp(-0.5 * ((frame_t - mu_t0) / duration) ** 2)

        feats = torch.cat([mu_x, vel, scale, quat, opc_raw, mu_t0, dt, gate, sh], dim=1)[None]  # [1,N,65]
        return feats

    # ---------- 写回缓存（下一帧先验） ----------
    @torch.no_grad()
    def _resize_state_buffers_(self, P: int, device=None, dtype=None):
        device = device or self.positions.device
        dtype = dtype or self.positions.dtype

        def _mk(t, shape):
            if list(t.shape) == list(shape): return t
            new = torch.zeros(*shape, device=device, dtype=dtype)
            if t.numel() > 0:
                sl = tuple(slice(0, min(a, b)) for a, b in zip(t.shape, shape))
                new[sl] = t[sl]
            return new


    # @torch.no_grad()
    # def write_back2buffer(self):
    #     """把 self.fused 写到 state_*（供下一帧 prior 使用）"""
    #     fused = self.fused
    #     P = fused['pos'].shape[0]
    #     self._resize_state_buffers_(P, device=self.positions.device, dtype=self.positions.dtype)
    #
    #     self.state_pos.copy_(fused['pos'].to(self.state_pos))
    #     self.state_mu_t.copy_(fused['mu_time'].to(self.state_mu_t))
    #     self.state_dur.copy_(fused['dur'].to(self.state_dur))
    #     self.state_vel.copy_(fused['vel'].to(self.state_vel))
    #     self.state_scale.copy_(fused['scale'].to(self.state_scale))
    #     self.state_opc.copy_(fused['opacity'].to(self.state_opc))
    #     self.state_quat.copy_(fused['orient'].to(self.state_quat))
    #     self.state_sh.copy_(fused['sh'].to(self.state_sh))

    # ---------- densify / prune ----------
    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor[update_filter, :2], dim=-1,
                                                             keepdim=False)
        self.denom[update_filter] += 1

    def densify(self, grad_threshold, opacity_threshold, extent, mode='clone'):
        grads = self.xyz_gradient_accum / (self.denom.clamp_min(1.0))
        grads[torch.isnan(grads)] = 0.0

        selected = torch.logical_and(
            grads >= grad_threshold,
            torch.max(self.compute_scales_at_time(), dim=1).values <= 0.5 * extent
        )
        idx = selected.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0: return

        if mode == 'clone':
            # 克隆：复制再微扰
            pos = self.positions[idx] + torch.randn_like(self.positions[idx]) * 0.01
            t = self.times[idx]
            dur = self.durations[idx]
            vel = self.velocities[idx]
            scl = self.scales[idx]
            quat = self.orientations[idx]
            opc = self.opacities[idx]
            sh = self.sh_coeffs[idx]
            self._append_params_(pos=pos, t=t, dur=dur, vel=vel, scale=scl, quat=quat, opc=opc, sh=sh)
        else:
            # split：缩放、位置微扰、透明度按 k 均分
            k = 2
            shrink = 0.75
            base = idx
            pos = self.positions[base].repeat(k, 1) + torch.randn((base.numel() * k, 3)) * 0.01
            t = self.times[base].repeat(k, 1)
            dur = self.durations[base].repeat(k, 1)
            vel = self.velocities[base].repeat(k, 1)
            scl = self.scales[base].repeat(k, 1) * shrink
            quat = self.orientations[base].repeat(k, 1)
            opc = self.opacities[base].repeat(k, 1) / float(k)
            sh = self.sh_coeffs[base].repeat(k, 1, 1)
            self._append_params_(pos=pos, t=t, dur=dur, vel=vel, scale=scl, quat=quat, opc=opc, sh=sh)

    def prune(self, opacity_threshold=0.01, size_threshold=50, frame_t=None):
        alpha = self.compute_opacity_xt(self.compute_positions_at_time(frame_t), frame_t)[:, 0]  # [P]
        size = torch.max(self.compute_scales_at_time(), dim=1).values
        mask = torch.logical_or(alpha < opacity_threshold, size > size_threshold)
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0: return
        # 从后往前删（已在 remove_primitives 内部处理为一次性 index_select）
        self.remove_primitives(idx)

    # ---------- 训练参数 ----------
    def training_setup(self):
        dev = self.positions.device
        self.xyz_gradient_accum = torch.zeros((self.num_primitives,), device=dev)
        self.denom = torch.zeros((self.num_primitives,), device=dev)

        params = [
            {'params': self.aggregator.parameters(), 'lr': 1e-4, "name": "aggregator"},
            {'params': self.camera_head.parameters(), 'lr': 1e-4, "name": "camera_head"},
            {'params': self.depth_head.parameters(), 'lr': 1e-4, "name": "depth_head"},

            {'params': self.position_head.parameters(), 'lr': 1e-3, "name": "position_head"},
            {'params': self.time_head.parameters(), 'lr': 1e-3, "name": "time_head"},
            {'params': self.duration_head.parameters(), 'lr': 1e-3, "name": "duration_head"},
            {'params': self.velocity_head.parameters(), 'lr': 1e-3, "name": "velocity_head"},
            {'params': self.scale_head.parameters(), 'lr': 1e-3, "name": "scale_head"},
            {'params': self.opacity_head.parameters(), 'lr': 1e-3, "name": "opacity_head"},
            {'params': self.orientation_head.parameters(), 'lr': 1e-3, "name": "orientation_head"},
            {'params': self.sh_head.parameters(), 'lr': 1e-3, "name": "sh_head"},

            # 大张量参数（单个 Parameter 含全部基元）
            {'params': [self.positions], 'lr': 1e-4, "name": "positions"},
            {'params': [self.times], 'lr': 1e-4, "name": "times"},
            {'params': [self.durations], 'lr': 1e-4, "name": "durations"},
            {'params': [self.velocities], 'lr': 1e-4, "name": "velocities"},
            {'params': [self.scales], 'lr': 1e-4, "name": "scales"},
            {'params': [self.opacities], 'lr': 1e-4, "name": "opacities"},
            {'params': [self.orientations], 'lr': 1e-4, "name": "orientations"},
            {'params': [self.sh_coeffs], 'lr': 1e-4, "name": "sh_coeffs"},
        ]
        self.optimizer = torch.optim.Adam(params, lr=0.0, eps=1e-14)

    # ---------- I/O ----------
    def create_from_pcd(self, pcd_dir, spatial_lr_scale=1.0):
        self.spatial_lr_scale=spatial_lr_scale
        pcd = o3d.io.read_point_cloud(pcd_dir)
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)
        if pcd.has_normals():
            normals = np.asarray(pcd.normals)
        else:
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=10))
            normals = np.asarray(pcd.normals)
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        num_points = points.shape[0]
        print(f"Creating Gaussian Primitives from {pcd_dir}, total {num_points} points")
        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1
        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        #
        # pos_list, t_list, dur_list, vel_list, scl_list, quat_list, opc_list, sh_list = [], [], [], [], [], [], [], []
        # # print("Number of points at initialisation : ",
        # for i in range(num_points):
        #     position = torch.tensor(points[i], dtype=torch.float32, device=self.positions.device)
        #     time = torch.tensor([0.0], dtype=torch.float32, device=self.positions.device)
        #     duration = torch.tensor([0.1], dtype=torch.float32, device=self.positions.device)
        #     velocity = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=self.positions.device)
        #     scale = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32, device=self.positions.device)
        #
        #     normal = normals[i]
        #     z = np.array([0, 0, 1], dtype=np.float32)
        #     if np.linalg.norm(normal - z) < 1e-6:
        #         orientation = torch.tensor([1, 0, 0, 0], dtype=torch.float32, device=self.positions.device)
        #     else:
        #         axis = np.cross(z, normal)
        #         axis = axis / (np.linalg.norm(axis) + 1e-9)
        #         angle = np.arccos(np.clip(np.dot(z, normal), -1.0, 1.0))
        #         qw = np.cos(angle / 2)
        #         qx, qy, qz = axis * np.sin(angle / 2)
        #         orientation = torch.tensor([qw, qx, qy, qz], dtype=torch.float32, device=self.positions.device)
        #
        #     opacity = torch.tensor([1.0], dtype=torch.float32, device=self.positions.device)
        #
        #     sh_coeff = torch.zeros(self.sh_dim, 3, dtype=torch.float32, device=self.positions.device)
        #     fused_color = RGB2SH(torch.tensor(colors[i]).float()).to(self.positions.device)
        #     sh_coeff[0, :] = fused_color
        #
        #     pos_list.append(position)
        #     t_list.append(time)
        #     dur_list.append(duration)
        #     vel_list.append(velocity)
        #     scl_list.append(scale)
        #     quat_list.append(orientation)
        #     opc_list.append(opacity)
        #     sh_list.append(sh_coeff)

        # self.add_primitives(
        #     position=torch.stack(pos_list, dim=0),
        #     time=torch.stack(t_list, dim=0),
        #     duration=torch.stack(dur_list, dim=0),
        #     velocity=torch.stack(vel_list, dim=0),
        #     scale=torch.stack(scl_list, dim=0),
        #     orientation=torch.stack(quat_list, dim=0),
        #     opacity=torch.stack(opc_list, dim=0),
        #     sh_coeffs=torch.stack(sh_list, dim=0),
        # )

        self.max_radii2D = torch.zeros(self.num_primitives, device=self.positions.device)
        self.xyz_gradient_accum = torch.zeros(self.num_primitives, device=self.positions.device)
        self.denom = torch.zeros(self.num_primitives, device=self.positions.device)

    # ---------- 便捷接口 ----------
    @property
    def get_times(self):
        return self.times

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

    def get_opacity_xt(self, x_world=None, frame_t=0.0):
        if x_world is None: x_world = self.compute_positions_at_time(frame_t)
        return self.compute_opacity_xt(x_world, frame_t)


class ViewPoint:
    def __init__(self, image: torch.Tensor, time_scalar: float):
        """
        image: [3,H,W] 或 [B,S,3,H,W] (本 demo 用单帧单图)
        time_scalar: float 标量时间
        """
        self.original_image = image  # GaussianModel.forward 会自己补维到 [1,1,3,H,W]
        self.time = float(time_scalar)


def build_synthetic_primitives(model, N=128, seed=42):
    torch.manual_seed(seed)
    dev = next(model.parameters()).device
    # 位置：小盒子
    pos = torch.empty(N, 3, device=dev).uniform_(-0.5, 0.5)
    # 参考时间 μ_t、持续 s
    t = torch.zeros(N, 1, device=dev)  # 都设为 0
    dur = torch.full((N, 1), 0.2, device=dev)  # 0.2
    # 速度：小值
    vel = torch.empty(N, 3, device=dev).normal_(0, 0.02)
    # 尺度 raw（渲染里会 softplus）
    scl = torch.empty(N, 3, device=dev).normal_(0.0, 0.5)
    # 方向：单位四元数（w,x,y,z）
    quat = torch.empty(N, 4, device=dev).normal_()
    quat = quat / (quat.norm(dim=-1, keepdim=True) + 1e-9)
    # 不透明度 raw
    opc = torch.empty(N, 1, device=dev).normal_(0.0, 1.0)
    # SH：只给 DC 分量一点颜色（其余 0）
    sh = torch.zeros(N, model.sh_dim, 3, device=dev)
    sh[:, 0, :] = torch.tensor([0.5, 0.5, 0.5], device=dev)  # DC

    model.add_primitives(position=pos, time=t, duration=dur, velocity=vel,
                         scale=scl, orientation=quat, opacity=opc, sh_coeffs=sh)
    print(f"[demo] created {model.num_primitives} synthetic primitives.")


def maybe_load_pcd(model, pcd_path: str):
    if pcd_path and os.path.exists(pcd_path):
        print(f"[demo] loading PCD from {pcd_path}")
        model.create_from_pcd(pcd_path)
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--H", type=int, default=518)
    parser.add_argument("--W", type=int, default=518)
    parser.add_argument("--pcd", type=str, default="/mnt/d/Datasets/I3D-Human/ID1_1-train/points.ply")
    parser.add_argument("--vggt_pretrain", type=str,
                        default="/mnt/d/Pycharm_jobs/VGGT/checkpoints/model.pt")  # 可选：VGGT 权重路径
    parser.add_argument("--num_prims", type=int, default=1280)  # 合理小一些，防止 token 过多
    args = parser.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[demo] using device: {dev}")

    # 构建模型
    kwargs = {}
    if args.vggt_pretrain:
        kwargs["vggt_pretrain"] = args.vggt_pretrain

    model = GaussianModel(img_size=args.H, patch_size=14, embed_dim=1024, device=str(dev), **kwargs).to(dev)
    model.eval()  # demo 先 eval 跑一遍

    # 初始化基元：优先 PCD，否则合成
    ok = maybe_load_pcd(model, args.pcd)
    if not ok:
        build_synthetic_primitives(model, N=args.num_prims)

    # （可选）训练设置
    model.training_setup()

    # 构造一帧随机图像与时间
    img = torch.rand(3, args.H, args.W, device=dev)  # 单帧单图
    t_scalar = 0.0  # 当前时刻
    vp = ViewPoint(img, t_scalar)

    # 前向一次
    with torch.no_grad():
        preds, pos, scales, rots, opacity, shs = model.output(vp)

    # 打印关键输出形状
    print("=== forward outputs ===")
    print("pos:", tuple(pos.shape))
    print("scales:", tuple(scales.shape))
    print("rots (quat):", tuple(rots.shape))
    print("opacity:", tuple(opacity.shape))
    print("shs:", tuple(shs.shape))
    if "depth_pred" in preds:
        print("depth_pred:", tuple(preds["depth_pred"].shape))
    if "pose_pred" in preds:
        print("pose_pred:", tuple(preds["pose_pred"].shape))

    # 写回缓存，供“下一帧先验”
    model.write_back2buffer()
    print("[demo] wrote fused params back to state_* buffers.")

    # 演示：在中心处取 α(t)
    alpha_center = model.get_opacity_xt(None, t_scalar)  # [N,1]
    print("alpha_center:", tuple(alpha_center.shape), "min/max=",
          float(alpha_center.min()), float(alpha_center.max()))

    print("[demo] done.")


if __name__ == "__main__":
    main()
