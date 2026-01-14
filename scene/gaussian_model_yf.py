import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.sh_utils import RGB2SH
import open3d as o3d
from scipy.spatial import KDTree

from src.streamvggt.primitive_head import PrimitiveHead
from utils.general_utils import inverse_sigmoid, build_scaling_rotation, strip_symmetric


def distCUDA2(points):
    points_np = points.detach().cpu().float().numpy()
    dists, inds = KDTree(points_np).query(points_np, k=4)
    meanDists = (dists[:, 1:] ** 2).mean(1)
    return torch.tensor(meanDists, dtype=points.dtype, device=points.device)


# =============================== #
#           Primitives            #
# =============================== #
# class GaussianPrimitive(nn.Module):
#     def __init__(self, num_primitives: int = 0, sh_degree=3, device=None, dtype=torch.float32):
#         super().__init__()
#         P = int(num_primitives)
#         # device = device or torch.device("cpu")
#
#         # SH 先定义（避免下方用到 self.sh_dim 时未初始化）
#         # self.sh_degree = int(sh_degree)
#         # self.sh_dim = (self.sh_degree + 1) ** 2  # (L+1)^2
#         #
#         # def p(shape):  # 单块参数（P=0 也允许）
#         #     return nn.Parameter(torch.empty(*shape, device=device, dtype=dtype))
#
#         # # ---- 大张量参数 ----
#         # self._xyz = p((P, 3))  # [N,3]      μx(μ_t)
#         # self._time = p((P, 1))  # [N,1]      μ_t
#         # self._duration = p((P, 1))  # [N,1]      raw s
#         # self._velocity = p((P, 3))  # [N,3]      v
#         # self._scaling = p((P, 3))  # [N,3]      raw a
#         # self._rotation = p((P, 4))  # [N,4]      quat(wxyz)
#         # self._opacity = p((P, 1))  # [N,1]      raw σ0
#         # self._featuress = p((P, self.sh_dim, 3))  # [N,16,3]   SH
#
#         self.num_primitives = P
#         #
#         # # ---- 辅助统计 buffer ----
#         # self.register_buffer("max_radii2D", torch.zeros(P, device=device, dtype=dtype))
#         # self.register_buffer("xyz_gradient_accum", torch.zeros(P, device=device, dtype=dtype))
#         # self.register_buffer("denom", torch.zeros(P, device=device, dtype=dtype))
#
#     # ---------- 旋转工具 ----------
#     @staticmethod
#     def _normalize_quat(q):  # (...,4)
#         q = q / (q.norm(dim=-1, keepdim=True) + 1e-9)
#         # 统一符号，避免跳变
#         flip = q[..., 0] < 0
#         q[flip] = -q[flip]
#         return q
#
#     @staticmethod
#     def quat_to_rotmat(q):
#         """
#         q: (...,4) (w,x,y,z)
#         return: (...,3,3)
#         """
#         q = GaussianPrimitive._normalize_quat(q)
#         w, x, y, z = q.unbind(-1)
#         ww, xx, yy, zz = w * w, x * x, y * y, z * z
#         wx, wy, wz = w * x, w * y, w * z
#         xy, xz, yz = x * y, x * z, y * z
#
#         m00 = ww + xx - yy - zz
#         m01 = 2 * (xy - wz)
#         m02 = 2 * (xz + wy)
#         m10 = 2 * (xy + wz)
#         m11 = ww - xx + yy - zz
#         m12 = 2 * (yz - wx)
#         m20 = 2 * (xz - wy)
#         m21 = 2 * (yz + wx)
#         m22 = ww - xx - yy + zz
#
#         return torch.stack([
#             torch.stack([m00, m01, m02], dim=-1),
#             torch.stack([m10, m11, m12], dim=-1),
#             torch.stack([m20, m21, m22], dim=-1),
#         ], dim=-2)
#
#     # ---------- 扩容/追加/删除 ----------
#     def _ensure_capacity_(self, new_P: int):
#         """把全部参数/buffer 尺寸改为 new_P（保留前缀值，其余置零）"""
#         if new_P == self.num_primitives:
#             return
#
#         def _grow_param(param: nn.Parameter, tail_shape):
#             old = param.data
#             P_old = old.shape[0]
#             if new_P <= P_old:
#                 new = old[:new_P].clone()
#             else:
#                 new = old.new_zeros((new_P, *tail_shape))
#                 if P_old > 0:
#                     new[:P_old].copy_(old)
#             param.set_(new)
#
#         def _grow_buffer(buf: torch.Tensor, tail_shape):
#             old = buf.data
#             P_old = old.shape[0]
#             if new_P <= P_old:
#                 new = old[:new_P].clone()
#             else:
#                 new = old.new_zeros((new_P, *tail_shape))
#                 if P_old > 0:
#                     new[:P_old].copy_(old)
#             buf.resize_(0)
#             buf.data = new
#
#         _grow_param(self.positions, (3,))
#         _grow_param(self._time, (1,))
#         _grow_param(self._duration, (1,))
#         _grow_param(self._velocity, (3,))
#         _grow_param(self._scaling, (3,))
#         _grow_param(self._rotation, (4,))
#         _grow_param(self._opacity, (1,))
#         _grow_param(self._featuress, (self.sh_dim, 3))
#
#         _grow_buffer(self.max_radii2D, ())
#         _grow_buffer(self.xyz_gradient_accum, ())
#         _grow_buffer(self.denom, ())
#
#         self.num_primitives = new_P
#
#     @torch.no_grad()
#     def _append_params_(self, **kwargs):
#         """在末尾追加一批基元；kwargs 键：pos,t,dur,vel,scale,quat,opc,sh"""
#         keys = ["pos", "t", "dur", "vel", "scale", "quat", "opc", "sh"]
#         req = {k: kwargs[k] for k in keys if kwargs.get(k) is not None}
#         assert len(req) > 0, "no tensors to append"
#         n_new = next(iter(req.values())).shape[0]
#         for k, v in req.items(): assert v.shape[0] == n_new, f"{k} batch mismatch"
#
#         P_old = self.num_primitives
#         P_new = P_old + n_new
#         self._ensure_capacity_(P_new)
#
#         if "pos" in req: self._xyz.data[P_old:P_new].copy_(req["pos"])
#         if "t" in req: self._time.data[P_old:P_new].copy_(req["t"])
#         if "dur" in req: self._duration.data[P_old:P_new].copy_(req["dur"])
#         if "vel" in req: self._velocity.data[P_old:P_new].copy_(req["vel"])
#         if "scale" in req: self._scaling.data[P_old:P_new].copy_(req["scale"])
#         if "quat" in req: self._rotation.data[P_old:P_new].copy_(self._normalize_quat(req["quat"]))
#         if "opc" in req: self._opacity.data[P_old:P_new].copy_(req["opc"])
#         if "sh" in req: self._featuress.data[P_old:P_new].copy_(req["sh"])
#
#     @torch.no_grad()
#     def add_primitives(self, position=None, time=None, duration=None, velocity=None,
#                        scale=None, rotation=None, opacity=None, sh_coeffs=None):
#         """批量新增（缺省会按合理分布初始化）"""
#         # 推断批大小
#         N = None
#         for v in [position, time, duration, velocity, scale, rotation, opacity, sh_coeffs]:
#             if v is not None: N = int(v.shape[0]); break
#         N = 1 if N is None else N
#
#         dev, dtp = self._xyz.device, self._xyz.dtype
#
#         def _ens(x, shape):
#             if x is None: return torch.zeros((N, *shape), device=dev, dtype=dtp)
#             return x.to(device=dev, dtype=dtp)
#
#         pos = _ens(position, (3,))
#         t = _ens(time, (1,))
#         t.uniform_(0, 1) if time is None else None
#         dur = _ens(duration, (1,))
#         dur.uniform_(0, 1) if duration is None else None
#         vel = _ens(velocity, (3,))
#         vel.normal_(0.0, 0.1) if velocity is None else None
#         scl = _ens(scale, (3,))
#         scl.normal_(0.0, 1.0) if scale is None else None
#         quat = _ens(rotation, (4,))
#         quat.normal_()
#         quat = self._normalize_quat(quat) if rotation is None else None
#         opc = _ens(opacity, (1,))
#         opc.uniform_(0, 1) if opacity is None else None
#         sh = _ens(sh_coeffs, (self.sh_dim, 3))
#         sh.normal_() if sh_coeffs is None else None
#
#         self._append_params_(pos=pos, t=t, dur=dur, vel=vel, scale=scl, quat=quat, opc=opc, sh=sh)
#         start = self.num_primitives - N
#         return torch.arange(start, self.num_primitives, device=dev)
#
#     @torch.no_grad()
#     def add_primitive(self, **kw):
#         idx = self.add_primitives(**{k: (v.unsqueeze(0) if v is not None else None) for k, v in kw.items()})
#         return int(idx.item())
#
#     @torch.no_grad()
#     def remove_primitives(self, remove_idx: torch.Tensor):
#         """批量删除（index_select 保留）"""
#         P = self.num_primitives
#         if remove_idx.numel() == 0: return
#         keep_mask = torch.ones(P, dtype=torch.bool, device=self.positions.device)
#         keep_mask[remove_idx.long()] = False
#         keep_idx = keep_mask.nonzero(as_tuple=False).squeeze(-1)
#
#         def _idx_param(p: nn.Parameter): p.set_(p.data.index_select(0, keep_idx))
#
#         def _idx_buf(b: torch.Tensor):   b.resize_(0); b.data = b.index_select(0, keep_idx)
#
#         _idx_param(self.positions)
#         _idx_param(self._time)
#         _idx_param(self._duration)
#         _idx_param(self._velocity)
#         _idx_param(self._scaling)
#         _idx_param(self._rotation)
#         _idx_param(self._opacity)
#         _idx_param(self._featuress)
#         _idx_buf(self.max_radii2D)
#         _idx_buf(self.xyz_gradient_accum)
#         _idx_buf(self.denom)
#
#         self.num_primitives = int(keep_idx.numel())
#
#     @torch.no_grad()
#     def remove_primitive(self, index: int):
#         self.remove_primitives(torch.tensor([index], device=self.positions.device, dtype=torch.long))
#
#     def _fused_pos_and_opacity_at_time(
#             self,
#             fused: dict,
#             frame_t,
#             x_world: torch.Tensor = None,
#             opacity_is_raw: bool = False,  # 若 fused['opacity'] 仍是 raw，请设 True
#             scale_is_raw: bool = True,  # 若 fused['scale'] 是 raw（需 softplus），设 True
#             duration_is_raw: bool = False,  # 若 fused['dur'] 是 raw（需 softplus），设 True
#     ):
#         """
#         统一计算 (pos_t, opacity_t)；避免重复算 dt / gate / R / a 等。
#         返回:
#           pos_t:     [N,3]
#           opacity_t: [N,1]  在 x_world 处（若 x_world=None，则在 pos_t 处）
#         """
#         mu_x0 = fused['pos']  # [N,3]
#         mu_t0 = fused['mu_time']  # [N,1]
#         vel = fused['vel']  # [N,3]
#         quat = F.normalize(fused['orient'], dim=-1)  # [N,4]
#         R = self.quat_to_rotmat(quat)  # [N,3,3]
#
#         # 时间参数
#         if not torch.is_tensor(frame_t):
#             frame_t = torch.tensor(frame_t, device=mu_x0.device, dtype=mu_x0.dtype)
#         frame_t = frame_t.view(1).to(mu_x0.device, mu_x0.dtype)
#
#         if duration_is_raw:
#             s = F.softplus(fused['dur']) + 1e-6
#         else:
#             s = fused['dur'].clamp_min(1e-6)  # [N,1]
#
#         # dt & μx(t)
#         dt = (frame_t - mu_t0.squeeze(-1)).unsqueeze(-1)  # [N,1]
#         pos_t = mu_x0 + vel * dt  # [N,3]
#
#         # 基础不透明度（0..1）
#         if opacity_is_raw:
#             sigma0 = torch.sigmoid(fused['opacity']).squeeze(-1)  # [P]
#         else:
#             sigma0 = fused['opacity'].clamp(0, 1).squeeze(-1)  # [P]
#
#         # 时间门控
#         gate = torch.exp(-0.5 * ((frame_t - mu_t0) / s) ** 2).squeeze(-1)  # [P]
#
#         # 尺度（各向异性）
#         if scale_is_raw:
#             a = F.softplus(fused['scale']) + 1e-6  # [N,3]
#         else:
#             a = fused['scale'].clamp_min(1e-6)
#
#         invA2 = 1.0 / (a * a + 1e-12)  # [N,3]
#
#         # 选择评估位置：x_world 或自身中心
#         x = pos_t if x_world is None else x_world
#         if x.dim() == 1:
#             x = x.view(1, 3).expand_as(pos_t)  # broadcast 到 [N,3]
#
#         # 马氏距离（R^T (x - μx(t)))
#         delta = x - pos_t  # [N,3]
#         Rt_delta = torch.einsum('pij,pj->pi', R.transpose(1, 2), delta)  # [N,3]
#         md2 = (Rt_delta * invA2 * Rt_delta).sum(-1)  # [P]
#         spatial = torch.exp(-0.5 * md2)  # [P]
#
#         opacity_t = (sigma0 * gate * spatial).unsqueeze(-1)  # [N,1]
#         return pos_t, opacity_t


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


class GaussianModel(nn.Module):
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, img_size=518, patch_size=14, embed_dim=1024, model=None, teacher=None, device='cuda:0',
                 **kwargs):
        super().__init__(num_primitives=0, device=torch.device(device))
        self.device = device
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # 4DGS
        self.active_sh_degree = 0
        self.max_sh_degree = kwargs['sh_degree'] if kwargs.get('sh_degree') is not None else 3
        self.sh_dim = (self.max_sh_degree + 1) ** 2  # (L+1)^2=16
        self._xyz = torch.empty(0)  # [N,3]
        self._time = torch.empty(0)  # [N,1]
        self._duration = torch.empty(0)  # [N,1]
        self._velocity = torch.empty(0)  # [N,3]
        # self._deformation = deform_network(args)

        self._scaling = torch.empty(0)  # [N,3]
        self._opacity = torch.empty(0)  # [N,1]
        self._rotation = torch.empty(0)  # [N,4]
        self._features_dc = torch.empty(0)  # [N,1,3]
        self._features_rest = torch.empty(0)  # [N,15,3]
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        # self._deformation_table = torch.empty(0)
        self.setup_functions()

        # # StreamVGGT backbone
        # pre_dir = '/mnt/d/Pycharm_jobs/VGGT/checkpoints/model.pt'
        # self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        # self.camera_head = CameraHead(dim_in=2 * embed_dim)
        # self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")
        # pre_state = torch.load(pre_dir,map_location=device)
        # # 尝试从 checkpoint 中加载对应模块的参数（兼容多种 checkpoint 格式）
        # ckpt = pre_state.get('state_dict', pre_state) if isinstance(pre_state, dict) else pre_state

        # def _load_part(module, ckpt, name):
        #     # 1) checkpoint 中以子字典形式存在
        #     if isinstance(ckpt, dict) and name in ckpt and isinstance(ckpt[name], dict):
        #         try:
        #             module.load_state_dict(ckpt[name], strict=False)
        #             return True
        #         except Exception:
        #             pass
        #     # 2) keys 以 "name." 为前缀
        #     if isinstance(ckpt, dict):
        #         filtered = {k[len(name) + 1:]: v for k, v in ckpt.items() if k.startswith(name + '.')}
        #         if filtered:
        #             try:
        #                 module.load_state_dict(filtered, strict=False)
        #                 return True
        #             except Exception:
        #                 pass
        #     # 3) 回退：查找包含 name 的 key 并去掉前缀部分
        #     if isinstance(ckpt, dict):
        #         candidates = {}
        #         for k, v in ckpt.items():
        #             parts = k.split('.')
        #             if name in parts:
        #                 idx = parts.index(name)
        #                 subkey = '.'.join(parts[idx + 1:]) if idx + 1 < len(parts) else ''
        #                 if subkey:
        #                     candidates[subkey] = v
        #         if candidates:
        #             try:
        #                 module.load_state_dict(candidates, strict=False)
        #                 return True
        #             except Exception:
        #                 pass
        #     return False

        # _loaded_agg = _load_part(self.aggregator, ckpt, 'aggregator')
        # _loaded_cam = _load_part(self.camera_head, ckpt, 'camera_head')
        # _loaded_dpt = _load_part(self.depth_head, ckpt, 'depth_head')
        # teacher model
        # print(f'Loading pretrained VGGT as teacher model...')
        # self.teacher = VGGT()
        # # load pretrained weights
        # self.teacher.load_state_dict(ckpt)
        # for p in self.teacher.parameters():
        #     p.requires_grad = False
        # self.teacher.eval()
        # del ckpt

        # time embedding
        self.model = model
        self.teacher = teacher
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
        self.rotation_head = PrimitiveHead(dim_in=2 * embed_dim, dim_out=orient_dim)
        self.sh_head_dc = PrimitiveHead(dim_in=2 * embed_dim, dim_out=sh_dim)
        self.sh_head_rest = PrimitiveHead(dim_in=2 * embed_dim, dim_out=sh_dim)

        prior_dim = pos_dim + vel_dim + scale_dim + orient_dim + opacity_dim + sh_dim + mu_time_dim + delta_time_dim + sigma_time_dim
        self.prior_conditioner = PriorConditioner(in_dim=prior_dim, embed_dim=embed_dim)

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            # self._deformation.state_dict(),
            # self._deformation_table,
            # self.grid,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )

    # ---------- 前向 / 输出 ----------
    # def output(self, view_point):
    #     preds, fused = self.forward(view_point)
    #     # 缓存（供写回）
    #     self.fused = {k: v.detach().cpu() for k, v in fused.items()}
    #     torch.cuda.empty_cache()
    #     # 返回与原接口相容
    #     return preds, fused['pos'], fused['scale'], fused['orient'], fused['opacity'], fused['sh']
    def _output(self, view_point):
        teacher_out = self.teacher(view_point)  # depth, camera paras, point maps
        student_out = self.forward(view_point)  # depth, camera paras, deformation (embedded in the class attributes)
        return teacher_out, student_out

    def cross_attn(self, query, key, value):
        """
        To attend the image feature for solve the attributes of gaussians.
        """
        attn_weights = torch.bmm(query, key.transpose(1, 2))  # [B,M,S*N]
        attn_weights = F.softmax(attn_weights, dim=-1)
        attended = torch.bmm(attn_weights, value)
        return attended

    def gaussian_embed(self):
        """
        Embed the gaussian feature, concatenate all the attributes that will be computed soon.
        :return: [M,D], where M is the number of Gaussian primitives and D is the dimension of the embedding.
        """
        # 你已有的高斯场属性
        xyz = self._xyz  # [N, 3]
        time = self._time  # [N, 1]
        duration = self._duration  # [N, 1]
        velocity = self._velocity  # [N, 3]
        scaling = self._scaling  # [N, 3]
        opacity = self._opacity  # [N, 1]
        rotation = self._rotation  # [N, 4]
        features_dc = self._features_dc  # [N, 1, 3]
        features_rest = self._features_rest  # [N, 15, 3]

        # 将所有属性拼接为一个大的向量 [N, D]，这里的 D 取决于属性的维度总和
        gaussian_embedding = torch.cat([
            xyz,  # [N, 3]
            time,  # [N, 1]
            duration,  # [N, 1]
            velocity,  # [N, 3]
            scaling,  # [N, 3]
            opacity,  # [N, 1]
            rotation,  # [N, 4]
            features_dc.view(-1, 3),  # [N, 3]
            features_rest.view(-1, 45)  # [N, 45]
        ], dim=-1)  # 结果是 [N, D]，D 是拼接后的维度

        return gaussian_embedding  # [M, D]

    def forward(self, view_point):
        """
        view_point.original_image: [B,S,3,H,W] 或 [3,H,W]（自动补维）
        view_point.time:           标量或 [B,S,1]
        """
        imgs = view_point.original_image
        if imgs.dim() == 3: imgs = imgs.unsqueeze(0).unsqueeze(0)  # -> [1,1,3,H,W]
        imgs = imgs.to(self._xyz.device)

        time = view_point.time
        # 先验 tokens（来自 buffers 优先，空则用参数）
        prior_feats = self._build_prior_tokens(time).to(imgs.device)  # [1,N,65]
        state_tokens = self.prior_conditioner(prior_feats).detach()  # [1,N,C]

        aggregated_tokens_list, patch_start_idx = self.model.aggregator(imgs, time, state_tokens)
        token_last = aggregated_tokens_list[-1]  # [B,S,Pt,2C]
        R = self.model.aggregator.register_token.shape[2]
        state_start = 1 + 1 + R
        state_end = patch_start_idx
        state_hid = token_last[:, :, state_start:state_end, :]  # [B,S,N,2C]

        B, S, N, D = state_hid.shape
        kv = state_hid.view(B, S * N, D)
        q = self.gaussian_embed()
        f_gauss = self.cross_attn(query=q,
                                  key=kv,
                                  value=kv)

        preds = {}

        with torch.cuda.amp.autocast(enabled=False):
            preds["pose_pred"] = self.model.camera_head(aggregated_tokens_list)[-1]  # [B*S,9]
            depth_pred, depth_conf = self.model.depth_head(aggregated_tokens_list, images=imgs,
                                                           patch_start_idx=patch_start_idx)
            preds["depth_pred"] = depth_pred
            preds["depth_conf"] = depth_conf

            d_pos = self.position_head(f_gauss).squeeze(0).squeeze(0)  # [N,3]
            d_time = self.time_head(f_gauss).squeeze(0).squeeze(0)  # [N,1]
            d_dur = self.duration_head(f_gauss).squeeze(0).squeeze(0)  # [N,1]
            d_opc = self.opacity_head(f_gauss).squeeze(0).squeeze(0)  # [N,1]
            d_vel = self.velocity_head(f_gauss).squeeze(0).squeeze(0)  # [N,3]
            d_scale = self.scale_head(f_gauss).squeeze(0).squeeze(0)  # [N,3]
            d_orient = self.rotation_head(f_gauss).squeeze(0).squeeze(0)  # [N,4]
            d_sh_dc = self.sh_head_dc(f_gauss).squeeze(0).squeeze(0)  # [N,3]
            d_sh_rest = self.sh_head_rest(f_gauss).squeeze(0).squeeze(0)  # [N,45]

            self._time = self._time + d_time
            self._duration = self._duration + d_dur
            self._velocity = self._velocity + d_vel
            self._xyz = self._xyz + d_pos
            self._opacity = self._opacity + d_opc
            self._scaling = self._scaling + d_scale
            self._rotation = self._rotation + d_orient
            self._features_dc = self._features_dc + d_sh_dc[None]
            self._features_rest = self._features_rest + d_sh_rest[None]
            return preds

    def inference(self, view_point):  #
        """
        view_point.original_image: [B,S,3,H,W] 或 [3,H,W]（自动补维）
        view_point.time:           标量或 [B,S,1]
        """
        # imgs = view_point.original_image
        # if imgs.dim() == 3: imgs = imgs.unsqueeze(0).unsqueeze(0)  # -> [1,1,3,H,W]
        # imgs = imgs.to(self.positions.device)
        #
        # time = view_point.time
        # # 先验 tokens（来自 buffers 优先，空则用参数）
        # prior_feats = self._build_prior_tokens(time).to(imgs.device)  # [1,N,65]
        # state_tokens = self.prior_conditioner(prior_feats).detach()  # [1,N,C]
        #
        # aggregated_tokens_list, patch_start_idx = self.model.aggregator(imgs, time, state_tokens)
        #
        # preds = {}
        # with torch.cuda.amp.autocast(enabled=False):
        #     preds["pose_pred"] = self.camera_head(aggregated_tokens_list)[-1]  # [B*S,9]
        #     depth_pred, depth_conf = self.depth_head(aggregated_tokens_list, images=imgs,
        #                                              patch_start_idx=patch_start_idx)
        #     preds["depth_pred"] = depth_pred
        #     preds["depth_conf"] = depth_conf
        #
        #     return preds
        return self.model.inference(view_point)

    @torch.no_grad()
    def _build_prior_tokens(self, time_scalar, topM=None):
        pos = self._xyz
        mu_t0 = self._time
        dur_raw = self._duration
        vel = self._velocity
        scl_raw = self._scaling
        opc_raw = self._opacity
        quat = self._rotation
        sh = self.get_features

        scale = F.softplus(scl_raw) + 1e-6
        duration = F.softplus(dur_raw) + 1e-6
        frame_t = torch.as_tensor(time_scalar, device=pos.device, dtype=pos.dtype)[None]
        dt = (frame_t - mu_t0.squeeze(-1))[:, None]  # [N,1]
        mu_x = pos + vel * dt  # μx(t)
        gate = torch.exp(-0.5 * ((frame_t - mu_t0) / duration) ** 2)

        feats = torch.cat([mu_x, vel, scale, quat, opc_raw, mu_t0, dt, gate, sh], dim=1)[None]  # [1,N,65]
        return feats

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        try:
            self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor[update_filter, :2], dim=-1,
                                                                 keepdim=False)
            self.denom[update_filter] += 1
        except:
            pass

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
            pos = self._xyz[idx] + torch.randn_like(self.positions[idx]) * 0.01
            t = self._time[idx]
            dur = self._duration[idx]
            vel = self._velocity[idx]
            scl = self._scaling[idx]
            quat = self._rotation[idx]
            opc = self._opacity[idx]
            sh = self._featuress[idx]
            self._append_params_(pos=pos, t=t, dur=dur, vel=vel, scale=scl, quat=quat, opc=opc, sh=sh)
        else:
            # split：缩放、位置微扰、透明度按 k 均分
            k = 2
            shrink = 0.75
            base = idx
            pos = self._xyz[base].repeat(k, 1) + torch.randn((base.numel() * k, 3)) * 0.01
            t = self._time[base].repeat(k, 1)
            dur = self._duration[base].repeat(k, 1)
            vel = self._velocity[base].repeat(k, 1)
            scl = self._scaling[base].repeat(k, 1) * shrink
            quat = self._rotation[base].repeat(k, 1)
            opc = self._opacity[base].repeat(k, 1) / float(k)
            sh = self._featuress[base].repeat(k, 1, 1)
            self._append_params_(pos=pos, t=t, dur=dur, vel=vel, scale=scl, quat=quat, opc=opc, sh=sh)

    def prune(self, opacity_threshold=0.01, size_threshold=50, frame_t=None):
        alpha = self.compute_opacity_xt(self.compute_positions_at_time(frame_t), frame_t)[:, 0]  # [P]
        size = torch.max(self.compute_scales_at_time(), dim=1).values
        mask = torch.logical_or(alpha < opacity_threshold, size > size_threshold)
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0: return
        # 从后往前删（已在 remove_primitives 内部处理为一次性 index_select）
        self.remove_primitives(idx)

    # ---------- 便捷接口 ----------
    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_times(self):
        return self._time

    @property
    def get_scales(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    # ---------- 时刻相关 ----------
    @torch.no_grad()
    def compute_positions_at_time(self, frame_t=0.0):
        mu_x = self._xyz  # [N,3]
        mu_t = self._time.squeeze(-1)  # [P]
        v = self._velocity  # [N,3]
        if not torch.is_tensor(frame_t):
            frame_t = torch.tensor(frame_t, device=mu_x.device, dtype=mu_x.dtype)
        dt = (frame_t.squeeze() - mu_t).unsqueeze(-1)  # [N,1]
        return mu_x + v * dt

    @torch.no_grad()
    def temporal_gate(self, frame_t):
        mu_t = self._time  # [N,1]
        s = F.softplus(self._duration) + 1e-6
        if not torch.is_tensor(frame_t):
            frame_t = torch.tensor(frame_t, device=mu_t.device, dtype=mu_t.dtype)
        frame_t = frame_t.view(1, 1).to(mu_t.device).to(mu_t.dtype)
        return torch.exp(-0.5 * ((frame_t - mu_t) / s) ** 2)  # [N,1]

    @torch.no_grad()
    def compute_scales_at_time(self):
        return self._scaling

    @torch.no_grad()
    def compute_rotations_at_time(self):
        return self.rotation_activation(self._rotation)

    def compute_opacity_xt(self, x_world: torch.Tensor, frame_t):
        """
        α(x,t) = sigmoid(σ0) * σ(t) * exp(-0.5 * MD^2(x μx(t), Σ))
        pairwise 版本：x_world 为 [N,3]，与各基元一一对应
        """
        mu_x_t = self.compute_positions_at_time(frame_t)  # [N,3]
        gate_t = self.temporal_gate(frame_t).squeeze(-1)  # [P]
        sigma0 = torch.sigmoid(self._opacity).squeeze(-1)  # [P]

        quat = self._normalize_quat(self._rotation)  # [N,4]
        R = self.quat_to_rotmat(quat)  # [N,3,3]
        a = F.softplus(self._scaling) + 1e-6  # [N,3]
        invA2 = 1.0 / (a * a + 1e-12)  # [N,3]

        # pairwise Δ
        if x_world.dim() == 1: x_world = x_world.view(1, 3).expand_as(mu_x_t)
        delta = x_world - mu_x_t  # [N,3]
        Rt_delta = torch.einsum('pij,pj->pi', R.transpose(1, 2), delta)  # [N,3]
        md2 = (Rt_delta * invA2 * Rt_delta).sum(-1)  # [P]
        spatial = torch.exp(-0.5 * md2)  # [P]
        alpha = sigma0 * gate_t * spatial  # [P]
        return alpha.unsqueeze(-1)  # [N,1]

    # ---------- I/O ----------
    def create_from_pcd(self, pcd_dir, spatial_lr_scale=1.0):
        self.spatial_lr_scale = spatial_lr_scale
        pcd = o3d.io.read_point_cloud(pcd_dir)
        points = np.asarray(pcd.points)
        # colors = np.asarray(pcd.colors)
        # if pcd.has_normals():
        #     normals = np.asarray(pcd.normals)
        # else:
        #     pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=10))
        #     normals = np.asarray(pcd.normals)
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
        times = torch.zeros((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda")
        durations = torch.zeros((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda") + 1e-2  # 预设持续时间
        velocities = torch.zeros((fused_point_cloud.shape[0], 3), dtype=torch.float, device="cuda")

        # 3,1,1,3,3,1,4,16
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._times = nn.Parameter(times.requires_grad_(True))
        self._durations = nn.Parameter(durations.requires_grad_(True))
        self._velocities = nn.Parameter(velocities.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))

        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        xyz_max = fused_point_cloud.max(dim=0)[0]
        xyz_min = fused_point_cloud.min(dim=0)[0]
        self.camera_extent = max((xyz_max - xyz_min))

    # ---------- 训练参数 ----------
    def training_setup(self, training_args):
        dev = self._xyz.device
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        params = [
            {'params': self.model.aggregator.parameters(), 'lr': 1e-4, "name": "aggregator"},
            {'params': self.model.camera_head.parameters(), 'lr': 1e-4, "name": "camera_head"},
            {'params': self.model.depth_head.parameters(), 'lr': 1e-4, "name": "depth_head"},

            {'params': self.position_head.parameters(), 'lr': 1e-3, "name": "position_head"},
            {'params': self.time_head.parameters(), 'lr': 1e-3, "name": "time_head"},
            {'params': self.duration_head.parameters(), 'lr': 1e-3, "name": "duration_head"},
            {'params': self.velocity_head.parameters(), 'lr': 1e-3, "name": "velocity_head"},
            {'params': self.scale_head.parameters(), 'lr': 1e-3, "name": "scale_head"},
            {'params': self.opacity_head.parameters(), 'lr': 1e-3, "name": "opacity_head"},
            {'params': self.rotation_head.parameters(), 'lr': 1e-3, "name": "rotation_head"},
            {'params': self.sh_head_dc.parameters(), 'lr': 1e-3, "name": "sh_head"},
            {'params': self.sh_head_rest.parameters(), 'lr': 1e-3, "name": "sh_head_rest"},
            {'params': self.prior_conditioner.parameters(), 'lr': 1e-3, "name": "prior_conditioner"},

            {'params': [self._xyz], 'lr': 1e-4, "name": "position"},
            {'params': [self._time], 'lr': 1e-4, "name": "times"},
            {'params': [self._duration], 'lr': 1e-4, "name": "duration"},
            {'params': [self._velocity], 'lr': 1e-4, "name": "velocitie"},
            {'params': [self._scaling], 'lr': 1e-4, "name": "scaling"},
            {'params': [self._opacity], 'lr': 1e-4, "name": "opacitiy"},
            {'params': [self._rotation], 'lr': 1e-4, "name": "rotation"},
            {'params': [self._features_dc], 'lr': 1e-4, "name": "sh"},
            {'params': [self._features_rest], 'lr': 1e-4, "name": "sh_rest"},
        ]
        self.optimizer = torch.optim.Adam(params, lr=0.0, eps=1e-14)

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"]) > 1:
                continue
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"]) > 1: continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)),
                                                    dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                                                       dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling,
                              new_rotation, new_deformation_table):
        d = {"xyz": new_xyz,
             "f_dc": new_features_dc,
             "f_rest": new_features_rest,
             "opacity": new_opacities,
             "scaling": new_scaling,
             "rotation": new_rotation,
             # "deformation": new_deformation
             }

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        # self._deformation = optimizable_tensors["deformation"]
        # self._deformation_table = torch.cat([self._deformation_table, new_deformation_table], -1)
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self._deformation_accum = torch.zeros((self.get_xyz.shape[0], 3), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")


class ViewPoint:
    def __init__(self, image: torch.Tensor, time_scalar: float):
        """
        image: [3,H,W] 或 [B,S,3,H,W] (本 demo 用单帧单图)
        time_scalar: float 标量时间
        """
        self.original_image = image  # GaussianModel.forward 会自己补维到 [1,1,3,H,W]
        self.time = float(time_scalar)


def maybe_load_pcd(model, pcd_path: str):
    if pcd_path and os.path.exists(pcd_path):
        print(f"[demo] loading PCD from {pcd_path}")
        model.create_from_pcd(pcd_path)
        return True
    return False

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--device", type=str, default="cuda:1")
#     parser.add_argument("--H", type=int, default=518)
#     parser.add_argument("--W", type=int, default=518)
#     parser.add_argument("--pcd", type=str, default="/mnt/d/Datasets/I3D-Human/ID1_1-train/points.ply")
#     parser.add_argument("--vggt_pretrain", type=str,
#                         default="/mnt/d/Pycharm_jobs/VGGT/checkpoints/model.pt")  # 可选：VGGT 权重路径
#     parser.add_argument("--num_prims", type=int, default=1280)  # 合理小一些，防止 token 过多
#     args = parser.parse_args()
#
#     dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
#     print(f"[demo] using device: {dev}")
#
#     # 构建模型
#     kwargs = {}
#     if args.vggt_pretrain:
#         kwargs["vggt_pretrain"] = args.vggt_pretrain
#
#     model = GaussianModel(img_size=args.H, patch_size=14, embed_dim=1024, device=str(dev), **kwargs).to(dev)
#     model.eval()  # demo 先 eval 跑一遍
#
#     # 初始化基元：优先 PCD，否则合成
#     ok = maybe_load_pcd(model, args.pcd)
#     if not ok:
#         build_synthetic_primitives(model, N=args.num_prims)
#
#     # （可选）训练设置
#     model.training_setup()
#
#     # 构造一帧随机图像与时间
#     img = torch.rand(3, args.H, args.W, device=dev)  # 单帧单图
#     t_scalar = 0.0  # 当前时刻
#     vp = ViewPoint(img, t_scalar)
#
#     # 前向一次
#     with torch.no_grad():
#         preds, pos, scales, rots, opacity, shs = model.output(vp)
#
#     # 打印关键输出形状
#     print("=== forward outputs ===")
#     print("pos:", tuple(pos.shape))
#     print("scales:", tuple(scales.shape))
#     print("rots (quat):", tuple(rots.shape))
#     print("opacity:", tuple(opacity.shape))
#     print("shs:", tuple(shs.shape))
#     if "depth_pred" in preds:
#         print("depth_pred:", tuple(preds["depth_pred"].shape))
#     if "pose_pred" in preds:
#         print("pose_pred:", tuple(preds["pose_pred"].shape))
#
#     # 写回缓存，供“下一帧先验”
#     model.write_back2buffer()
#     print("[demo] wrote fused params back to state_* buffers.")
#
#     # 演示：在中心处取 α(t)
#     alpha_center = model.get_opacity_xt(None, t_scalar)  # [N,1]
#     print("alpha_center:", tuple(alpha_center.shape), "min/max=",
#           float(alpha_center.min()), float(alpha_center.max()))
#
#     print("[demo] done.")


# if __name__ == "__main__":
#     main()
