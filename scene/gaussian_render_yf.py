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

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from src.streamvggt.models.streamvggt import StreamVGGT
from vis import show_tensor_images
from utils.sh_utils import eval_sh

# from time import time as get_time
from my_utils.easydict import Easydict


def render(viewpoint_camera, model: StreamVGGT, args, scaling_modifier=1.0, bg_color: torch.Tensor = None,
           override_color=None, stage='coarse'):
    means3D = model.get_xyz.data
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(means3D, dtype=means3D.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass
    # viewpoint_camera=Easydict(viewpoint_camera)
    # FOV
    tanfovx = math.tan(float(viewpoint_camera.FovX) * 0.5)
    tanfovy = math.tan(float(viewpoint_camera.FovY) * 0.5)

    # render set
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        # viewmatrix=new_identity.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),  # projection_matrix, full_proj_transform.cuda(),
        sh_degree=model.active_sh_degree,
        campos=viewpoint_camera.camera_center.cuda(),
        prefiltered=False,
        debug=args.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means2D = screenspace_points
    opacity = model.get_opacity.to(means3D.device)
    shs = model.get_features.to(means3D.device)
    scales = model.get_scales.to(means3D.device)
    rotations = model.get_rotation.to(means3D.device)
    # scales = None
    # rotations = None
    conv3D_precomp = None
    # net_depth_pred = None
    if args.compute_cov3D_python:
        conv3D_precomp = model.get_covariance(scaling_modifier=scaling_modifier)

    colors_precomp = None
    if override_color is None:
        if args.convert_SHs_python:
            shs_view = model.get_features.transpose(1, 2).view(-1, 3, (model.max_sh_degree + 1) ** 2)  # [N, 3, 16]
            dir_pp = (model.get_xyz - viewpoint_camera.camera_center.cuda().repeat(model.get_features.shape[0],
                                                                                   1))  # [N, 3]
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)  # [N, 3]
            sh2rgb = eval_sh(model.active_sh_degree, shs_view, dir_pp_normalized)  # [N, 3]
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)  # [N, 3]
        else:
            pass
    else:
        colors_precomp = override_color
    rendered_image, radii, depth = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=conv3D_precomp
    )

    return {
        "render": rendered_image,
        "viewspace_points": means2D,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": depth,
    }
