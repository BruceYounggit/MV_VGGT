import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from src.streamvggt.models.aggregator import Aggregator
from src.streamvggt.heads.camera_head import CameraHead
from src.streamvggt.heads.dpt_head import DPTHead
from src.streamvggt.primitive_head import PrimitiveHead
from transformers.file_utils import ModelOutput
from typing import Optional, List
from dataclasses import dataclass
from utils.general_utils import inverse_sigmoid, build_scaling_rotation, strip_symmetric
from scipy.spatial import KDTree
import open3d as o3d
import numpy as np
from utils.sh_utils import RGB2SH
# from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
# from utils.sh_utils import eval_sh
import math
import torch.nn.functional as F


@dataclass
class StreamVGGTOutput(ModelOutput):
    ress: Optional[List[dict]] = None
    views: Optional[torch.Tensor] = None


class MLPDown2048to512(nn.Module):
    def __init__(self, in_dim=2048, mid_dim=1024, out_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, mid_dim, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, out_dim, bias=True),
            nn.Dropout(dropout),
        )

        # 更好的初始化（可选但推荐）
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (..., 2048) 例如 [B,S,T,2048] 或 [T,2048]
        return self.net(x)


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


def distCUDA2(points):
    points_np = points.detach().cpu().float().numpy()
    dists, inds = KDTree(points_np).query(points_np, k=4)
    meanDists = (dists[:, 1:] ** 2).mean(1)
    return torch.tensor(meanDists, dtype=points.dtype, device=points.device)


class StreamVGGT(nn.Module, PyTorchModelHubMixin):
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

    def __init__(self, img_size=518, patch_size=14, embed_dim=1024, **kwargs):
        super().__init__()
        self.model_dim = 512
        self.orig_dim = 2 * embed_dim
        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.camera_head = CameraHead(dim_in=self.orig_dim)
        self.point_head = DPTHead(dim_in=self.orig_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
        self.depth_head = DPTHead(dim_in=self.orig_dim, output_dim=2, activation="exp", conf_activation="expp1")
        # self.track_head = TrackHead(dim_in=self.orig_dim, patch_size=patch_size)
        self.track_head = None

        # 4DGS
        self.active_sh_degree = 0
        self.max_sh_degree = kwargs['sh_degree'] if kwargs.get('sh_degree') is not None else 3
        self.sh_dim = (self.max_sh_degree + 1) ** 2  # (L+1)^2=16
        self._xyz = torch.empty(0).cuda()  # [N,3]
        self._time = torch.empty(0).cuda()  # [N,1]
        self._duration = torch.empty(0).cuda()  # [N,1]
        self._velocity = torch.empty(0).cuda()  # [N,3]
        # self._deformation = deform_network(args)

        self._scaling = torch.empty(0).cuda()  # [N,3]
        self._opacity = torch.empty(0).cuda()  # [N,1]
        self._rotation = torch.empty(0).cuda()  # [N,4]
        self._features_dc = torch.empty(0).cuda()  # [N,1,3]
        self._features_rest = torch.empty(0).cuda()  # [N,15,3]
        self.max_radii2D = torch.empty(0).cuda()
        self.radii2D = torch.empty(0).cuda()
        self.xyz_gradient_accum = torch.empty(0).cuda()
        self.denom = torch.empty(0).cuda()
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        # self._deformation_table = torch.empty(0)
        self.setup_functions()
        from my_utils.embedding import TimeEncoding
        self.time_embed = TimeEncoding(embed_dim=embed_dim)
        # 逐基元属性头
        pos_dim, vel_dim, scale_dim, orient_dim = 3, 3, 3, 4
        opacity_dim, mu_time_dim, delta_time_dim, sigma_time_dim = 1, 1, 1, 1
        sh_dim = 16 * 3
        self.position_head = PrimitiveHead(dim_in=self.model_dim, dim_out=pos_dim)
        self.time_head = PrimitiveHead(dim_in=self.model_dim, dim_out=mu_time_dim)
        self.duration_head = PrimitiveHead(dim_in=self.model_dim, dim_out=mu_time_dim)
        self.opacity_head = PrimitiveHead(dim_in=self.model_dim, dim_out=opacity_dim)
        self.velocity_head = PrimitiveHead(dim_in=self.model_dim, dim_out=vel_dim)
        self.scale_head = PrimitiveHead(dim_in=self.model_dim, dim_out=scale_dim)
        self.rotation_head = PrimitiveHead(dim_in=self.model_dim, dim_out=orient_dim)
        self.sh_head_dc = PrimitiveHead(dim_in=self.model_dim, dim_out=3)
        self.sh_head_rest = PrimitiveHead(dim_in=self.model_dim, dim_out=sh_dim - 3)

        prior_dim = pos_dim + vel_dim + scale_dim + orient_dim + opacity_dim + sh_dim + mu_time_dim + delta_time_dim + sigma_time_dim
        self.prior_conditioner = PriorConditioner(in_dim=prior_dim, embed_dim=embed_dim)
        # change the model dimension
        self.attr_dim = 64
        self.to_high = nn.Linear(self.attr_dim, self.model_dim)
        self.to_low = nn.Linear(512, self.attr_dim)
        # aggregator feature 2048 -> 512
        self.proj = MLPDown2048to512(in_dim=2048, mid_dim=1024, out_dim=512, dropout=0.1)

    def _output(self, view_point):  # depth, camera paras, point maps
        student_out = self.forward(view_point)  # depth, camera paras, deformation (embedded in the class attributes)
        return student_out

    def _build_prior_tokens(self, times: torch.Tensor) -> torch.Tensor:
        """
        Build prior tokens from current Gaussian attributes and time scalar.
        :param times: Current time tensor of shape [S, 1], S is the sequence length.
        :return: Prior tokens tensor of shape [S,
        """
        xyz = self._xyz  # [N,3]
        mu_t0 = self._time  # [N,1]
        dur = self._duration  # [N,1]
        vel = self._velocity  # [N,3]
        scale = self.get_scales  # [N,3]
        orient = self.get_rotation  # [N,4]
        opacity = self.get_opacity  # [N,1]
        shs = self.get_features  # [N,48]

        dt = (times.unsqueeze(1) - mu_t0.unsqueeze(0))  # [S,N,1]
        mu_x = xyz.unsqueeze(0) + vel.unsqueeze(0) * dt  # [S,N,3]
        prior_tokens = torch.cat([
            mu_x,  # [S,N,3]
            mu_t0.unsqueeze(0).repeat(times.shape[0], 1, 1),  # [S,N,1]
            dur.unsqueeze(0).repeat(times.shape[0], 1, 1),  # [S,N,1]
            vel.unsqueeze(0).repeat(times.shape[0], 1, 1),  # [S,N,3]
            scale.unsqueeze(0).repeat(times.shape[0], 1, 1),  # [S,N,3]
            orient.unsqueeze(0).repeat(times.shape[0], 1, 1),  # [S,N,4]
            opacity.unsqueeze(0).repeat(times.shape[0], 1, 1),  # [S,N,1]
            shs.unsqueeze(0).repeat(times.shape[0], 1, 1),  # [S,N,48]
        ], dim=-1)  # [S,N,64]
        #
        # prior_tokens=prior_tokens.view()
        return prior_tokens

    def select_topM(self, cam_params, M=1000, min_radius2D=4.0):
        """
        Select top-M Gaussians based on scores.
        :param cam_params: Camera parameters for projection.
        :param M: Number of Gaussians to select.
        :param min_radius2D: Minimum 2D radius threshold.
        """
        # Compute projected 2D radii based on camera parameters
        # Placeholder for actual projection logic
        projected_radii2D = self.radii2D  # [N]

    def cross_attn(self, query, key, value):
        """
        To attend the image feature for solve the attributes of gaussians.
        :param query: Query tensor of shape [B, M, D], B=1 always
        :param key: Key tensor of shape [B, N, D]
        :param value: Value tensor of shape [B, N, D]

        """
        chunk = 8192
        out = []
        B, N, D = key.shape
        kt = key.transpose(1, 2).contiguous()  # B, D, N
        scale = 1.0 / math.sqrt(D)
        for i in range(0, query.shape[1], chunk):
            q = query[:, i:i + chunk]
            attn = torch.bmm(q, kt) * scale
            attn = F.softmax(attn, dim=-1)
            ctx = torch.bmm(attn, value)
            out.append(ctx)
        ctx_all = torch.cat(out, dim=1)

        return ctx_all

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
        # 升维
        gaussian_embedding = self.to_high(gaussian_embedding)
        return gaussian_embedding  # [M, D]

    def forward(
            self,
            views,
            query_points: torch.Tensor = None,
            history_info: Optional[dict] = None,
            past_key_values=None,
            use_cache=False,
            past_frame_idx=0
    ):
        # images = torch.stack(
        #     [view.image for view in views], dim=0
        # ).permute(1, 0, 2, 3, 4)  # B S C H W ,B=1
        images = torch.stack([view.image for view in views], dim=0).to(views[0].data_device)  # S C H W
        times = torch.tensor([view.time for view in views], dtype=torch.float32, device=images.device).unsqueeze(
            1)  # S,1
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)  # B, S, C, H, W
        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        if history_info is None:
            history_info = {"token": None}

        time_token = self.time_embed(times)  # S, embed_dim

        aggregated_tokens_list, patch_start_idx = self.aggregator(images, time_token, history_info['token'])
        token_last = aggregated_tokens_list[-1]  # [B,S,Pt,2C]
        R = self.aggregator.register_token.shape[2]
        # state_start = 1 + R  # While the time token is embedded, state_start=1+1+R
        # state_end = patch_start_idx
        state_hid = token_last[:, :, patch_start_idx:, :]  # [B,S,N,2C]
        predictions = {}
        B, S, N, D = state_hid.shape
        kv = state_hid.reshape(B, S * N, D)
        kv = self.proj(kv)
        q = self.gaussian_embed()
        f_gauss = self.cross_attn(query=q[None],
                                  key=kv,
                                  value=kv)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last ite ration

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

            if self.track_head is not None and query_points is not None:
                track_list, vis, conf = self.track_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, query_points=query_points
                )
                predictions["track"] = track_list[-1]  # track of the last iteration
                predictions["vis"] = vis
                predictions["conf"] = conf

            # Gaussian attributes prediction
            if self.position_head is not None:  # 这里出现了问题： state_hid为状态空间特征，没有和高思椭球基元对应上
                d_pos = self.position_head(f_gauss).squeeze(0).squeeze(0)  # [N,3]
                d_time = self.time_head(f_gauss).squeeze(0).squeeze(0)  # [N,1]
                d_dur = self.duration_head(f_gauss).squeeze(0).squeeze(0)  # [N,1]
                d_opc = self.opacity_head(f_gauss).squeeze(0).squeeze(0)  # [N,1]
                d_vel = self.velocity_head(f_gauss).squeeze(0).squeeze(0)  # [N,3]
                d_scale = self.scale_head(f_gauss).squeeze(0).squeeze(0)  # [N,3]
                d_orient = self.rotation_head(f_gauss).squeeze(0).squeeze(0)  # [N,4]
                d_sh_dc = self.sh_head_dc(f_gauss).squeeze().reshape(d_pos.shape[0], 1, 3)  # [N,1, 3]
                d_sh_rest = self.sh_head_rest(f_gauss).squeeze().reshape(d_pos.shape[0], 15, 3)  # [N,15,3]
                """
                这里设置伪监督，来监督delta变量。2025-12-25
                """
                # self._xyz = self._xyz + d_pos
                # self._time = self._time + d_time
                # self._duration = self._duration + d_dur
                # self._velocity = self._velocity + d_vel
                # self._opacity = self._opacity + d_opc
                # self._scaling = self._scaling + d_scale
                # self._rotation = self._rotation + d_orient
                # self._features_dc = self._features_dc + d_sh_dc[None]
                # self._features_rest = self._features_rest + d_sh_rest[None]
                self._xyz.data.add_(d_pos)
                self._time.data.add_(d_time)
                self._duration.data.add_(d_dur)
                self._velocity.data.add_(d_vel)
                self._opacity.data.add_(d_opc)
                self._scaling.data.add_(d_scale)
                self._rotation.data.add_(d_orient)
                self._features_dc.data.add_(d_sh_dc)
                self._features_rest.data.add_(d_sh_rest)

            predictions["images"] = images

            B, S = images.shape[:2]
            ress = []

            for s in range(S):
                res = {
                    'pts3d_in_other_view': predictions['world_points'][:, s],  # [B, H, W, 3]
                    'conf': predictions['world_points_conf'][:, s],  # [B, H, W]
                    'gs': {'xyz': self._xyz, 'time': self._time, 'duration': self._duration,
                           'velocity': self._velocity, 'opacity': self.get_opacity,
                           'scale': self.get_scales, 'rotation': self.get_rotation,
                           'sh': self.get_features},
                    'depth': predictions['depth'][:, s],  # [B, H, W, 1]
                    'depth_conf': predictions['depth_conf'][:, s],  # [B, H, W]
                    'camera_pose': predictions['pose_enc'][:, s, :],  # [B, 9]
                }
                if views[s].valid_mask is not None:
                    res['valid_mask'] = views[s].valid_mask.bool()
                # **({'valid_mask': views[s].valid_mask}
                #    if views[s].valid_mask is not None else {}),  # [B, H, W]

                # **({'track': predictions['track'][:, s],  # [B, N, 2]
                #     'vis': predictions['vis'][:, s],  # [B, N]
                #     'track_conf': predictions['conf'][:, s]}
                #    if 'track' in predictions else {})
                # }
                ress.append(res)
            return StreamVGGTOutput(ress=ress, views=views)  # [S] [B, C, H, W]

    def inference(self, frames, query_points: torch.Tensor = None, past_key_values=None):
        """
        Inference function for streaming input frames.
        :param frames: The list of input frames, each frame is a dict containing 'img' and optional 'valid_mask'.
        :param query_points: The query points for tracking head.
        :param past_key_values: The past key values for the aggregator.
        :return: StreamVGGTOutput containing results and processed frames.
        """
        past_key_values = [None] * self.aggregator.depth
        past_key_values_camera = [None] * self.camera_head.trunk_depth

        all_ress = []
        processed_frames = []

        for i, frame in enumerate(frames):
            images = frame["image"].unsqueeze(0)
            aggregator_output = self.aggregator(
                images,
                past_key_values=past_key_values,
                use_cache=True,
                past_frame_idx=i
            )
            token_last = aggregator_output[0][-1]
            R = self.aggregator.register_token.shape[2]
            state_start = 1 + R
            state_end = patch_start_idx
            state_hid = token_last[:, :, state_start:state_end, :]

            if isinstance(aggregator_output, tuple) and len(aggregator_output) == 3:
                aggregated_tokens, patch_start_idx, past_key_values = aggregator_output  # update past_key_values
            else:
                aggregated_tokens, patch_start_idx = aggregator_output

            with torch.cuda.amp.autocast(enabled=False):
                if self.camera_head is not None:
                    pose_enc, past_key_values_camera = self.camera_head(aggregated_tokens,
                                                                        past_key_values_camera=past_key_values_camera,
                                                                        use_cache=True)
                    pose_enc = pose_enc[-1]
                    camera_pose = pose_enc[:, 0, :]

                if self.depth_head is not None:
                    depth, depth_conf = self.depth_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx
                    )
                    depth = depth[:, 0]
                    depth_conf = depth_conf[:, 0]

                if self.point_head is not None:
                    pts3d, pts3d_conf = self.point_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx
                    )
                    pts3d = pts3d[:, 0]
                    pts3d_conf = pts3d_conf[:, 0]

                if self.track_head is not None and query_points is not None:
                    track_list, vis, conf = self.track_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx, query_points=query_points
                    )
                    track = track_list[-1][:, 0]
                    query_points = track
                    vis = vis[:, 0]
                    track_conf = conf[:, 0]
                if self.position_head is not None:
                    d_pos = self.position_head(state_hid).squeeze(0).squeeze(0)  # [N,3]
                    d_time = self.time_head(state_hid).squeeze(0).squeeze(0)  # [N,1]
                    d_dur = self.duration_head(state_hid).squeeze(0).squeeze(0)  # [N,1]
                    d_opc = self.opacity_head(state_hid).squeeze(0).squeeze(0)  # [N,1]
                    d_vel = self.velocity_head(state_hid).squeeze(0).squeeze(0)  # [N,3]
                    d_scale = self.scale_head(state_hid).squeeze(0).squeeze(0)  # [N,3]
                    d_orient = self.rotation_head(state_hid).squeeze(0).squeeze(0)  # [N,4]
                    d_sh_dc = self.sh_head_dc(state_hid).squeeze(0).squeeze(0)  # [N,3]
                    d_sh_rest = self.sh_head_rest(state_hid).squeeze(0).squeeze(0)  # [N,45]
                    self._xyz.data.add_(d_pos)
                    self._time.data.add_(d_time)
                    self._duration.data.add_(d_dur)
                    self._velocity.data.add_(d_vel)
                    self._opacity.data.add_(d_opc)
                    self._scaling.data.add_(d_scale)
                    self._rotation.data.add_(d_orient)
                    self._features_dc.data.add_(d_sh_dc[None])
                    self._features_rest.data.add_(d_sh_rest[None])

            all_ress.append({
                'pts3d_in_other_view': pts3d,
                'conf': pts3d_conf,
                'gs': {'xyz': self._xyz, 'time': self._time, 'duration': self._duration,
                       'velocity': self._velocity, 'opacity': self.get_opacity,
                       'scale': self.get_scales, 'rotation': self.get_rotation,
                       'sh': self.get_features},
                'depth': depth,
                'depth_conf': depth_conf,
                'camera_pose': camera_pose,
                **({'valid_mask': frame.valid_mask}
                   if frame.valid_mask is not None else {}),

                # **({'track': track,
                #     'vis': vis,
                #     'track_conf': track_conf}
                #    if query_points is not None else {})
            })
            processed_frames.append(frame)

        output = StreamVGGTOutput(ress=all_ress, views=processed_frames)
        return output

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

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    @property
    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    @torch.no_grad()
    def compute_positions_at_time(self, frame_t=0.0):
        mu_x = self._xyz  # [N,3]
        mu_t = self._time.squeeze(-1)  # [P]
        v = self._velocity  # [N,3]
        if not torch.is_tensor(frame_t):
            frame_t = torch.tensor(frame_t, device=mu_x.device, dtype=mu_x.dtype)
        dt = (frame_t.squeeze() - mu_t).unsqueeze(-1)  # [N,1]
        return mu_x + v * dt

    def create_from_pcd(self, pcd_dir, spatial_lr_scale=1.0):
        self.spatial_lr_scale = spatial_lr_scale
        pcd = o3d.io.read_point_cloud(pcd_dir)
        points = np.asarray(pcd.points)
        colors = np.ones((points.shape[0], 3), dtype=np.uint8)
        pcd.colors = o3d.utility.Vector3dVector(colors)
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
        self._time = nn.Parameter(times.requires_grad_(True))
        self._duration = nn.Parameter(durations.requires_grad_(True))
        self._velocity = nn.Parameter(velocities.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))

        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        xyz_max = fused_point_cloud.max(dim=0)[0]
        xyz_min = fused_point_cloud.min(dim=0)[0]
        self.camera_extent = max((xyz_max - xyz_min))

    def training_setup(self, training_args):
        dev = self._xyz.device
        N = self.get_xyz.shape[0]

        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((N, 1), device=dev, dtype=self._xyz.dtype)
        self.denom = torch.zeros((N, 1), device=dev, dtype=self._xyz.dtype)

        # 为不同类参数设置不同的 weight_decay
        wd_head = getattr(training_args, "wd_head", 0.01)
        wd_field_feat = getattr(training_args, "wd_field_feat", 1e-4)  # SH 可少量衰减
        wd_field_geom = 0.0  # 几何/约束参数不做衰减

        params = [
            # --- 网络头/骨干（可衰减） ---
            {'params': self.aggregator.parameters(), 'lr': 1e-5, 'weight_decay': wd_head, "name": "aggregator"},
            {'params': self.camera_head.parameters(), 'lr': 1e-5, 'weight_decay': wd_head, "name": "camera_head"},
            {'params': self.depth_head.parameters(), 'lr': 1e-5, 'weight_decay': wd_head, "name": "depth_head"},

            {'params': self.position_head.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "position_head"},
            {'params': self.time_head.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "time_head"},
            {'params': self.duration_head.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "duration_head"},
            {'params': self.velocity_head.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "velocity_head"},
            {'params': self.scale_head.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "scale_head"},
            {'params': self.opacity_head.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "opacity_head"},
            {'params': self.rotation_head.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "rotation_head"},
            {'params': self.sh_head_dc.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "sh_head_dc"},
            {'params': self.sh_head_rest.parameters(), 'lr': 1e-6, 'weight_decay': wd_head, "name": "sh_head_rest"},
            {'params': self.prior_conditioner.parameters(), 'lr': 1e-6, 'weight_decay': wd_head,
             "name": "prior_conditioner"},

            # --- 场参数（几何/外观）---
            {'params': [self._xyz], 'lr': 1e-5, 'weight_decay': wd_field_geom, "name": "xyz"},
            {'params': [self._time], 'lr': 1e-5, 'weight_decay': wd_field_geom, "name": "time"},
            {'params': [self._duration], 'lr': 1e-5, 'weight_decay': wd_field_geom, "name": "duration"},
            {'params': [self._velocity], 'lr': 1e-5, 'weight_decay': wd_field_geom, "name": "velocity"},
            {'params': [self._scaling], 'lr': 1e-5, 'weight_decay': wd_field_geom, "name": "scaling"},
            {'params': [self._opacity], 'lr': 1e-5, 'weight_decay': wd_field_geom, "name": "opacity"},
            {'params': [self._rotation], 'lr': 1e-5, 'weight_decay': wd_field_geom, "name": "rotation"},
            {'params': [self._features_dc], 'lr': 1e-5, 'weight_decay': wd_field_feat, "name": "sh_dc"},
            {'params': [self._features_rest], 'lr': 1e-5, 'weight_decay': wd_field_feat, "name": "sh_rest"},
        ]

        # 选择：要么完全依赖各组 lr（推荐把全局lr去掉），要么保留全局 lr 但不在组里写 lr
        optimizer = torch.optim.AdamW(
            params,
            lr=training_args.lr,  # 若你已在每组写了 lr，这个值不会覆盖分组
            betas=(0.9, 0.999),
            eps=1e-8,
            # fused=True,  # GPU 支持时可打开
        )
        return optimizer
