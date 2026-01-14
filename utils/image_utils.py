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


def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)


@torch.no_grad()
def psnr(img1, img2, mask=None):
    if mask is not None:
        img1 = img1.flatten(1)
        img2 = img2.flatten(1)

        mask = mask.flatten(1).repeat(3, 1).reshape(1, -1)
        mask = torch.where(mask != 0, True, False)
        img1 = img1[mask]
        img2 = img2[mask]

        mse = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)

    else:
        mse = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse.float()))
    if mask is not None:
        if torch.isinf(psnr).any():
            print(mse.mean(), psnr.mean())
            psnr = 20 * torch.log10(1.0 / torch.sqrt(mse.float()))
            psnr = psnr[~torch.isinf(psnr)]

    return psnr


@torch.no_grad()
def masked_psnr(img1, img2, mask=None, max_val=1.0):
    """
    计算 PSNR，只考虑 mask 区域。
    :param img1: 预测图像，大小为 [batch_size, channels, height, width]
    :param img2: 真实图像 (GT)，大小为 [batch_size, channels, height, width]
    :param mask: 计算 PSNR 时使用的 mask，大小为 [batch_size, height, width] 或 [batch_size, channels, height, width]
    :param max_val: 图像像素的最大值，通常是 255 或 1.0（浮点图像）
    :return: PSNR 值
    """
    # 如果没有 mask，直接计算 MSE
    if mask is not None:
        # 将 mask 扩展到所有通道（如果 mask 是单通道）
        if mask.ndimension() == 3:  # [batch_size, height, width]
            mask = mask.unsqueeze(1)  # [batch_size, 1, height, width]
        mask = mask.expand_as(img1)  # [batch_size, channels, height, width]

        # 计算 MSE，只针对 mask 区域
        mse = (((img1 - img2) ** 2) * mask).reshape(img1.shape[0], -1).sum(1) / mask.reshape(img1.shape[0], -1).sum(1)
    else:
        mse = (((img1 - img2) ** 2)).reshape(img1.shape[0], -1).mean(1)

    # 计算 PSNR
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse.float()))

    # 如果计算过程中存在无穷值 (inf)，则排除它们
    if torch.isinf(psnr).any():
        print(f"MSE: {mse.mean()}, PSNR: {psnr.mean()}")
        psnr = psnr[~torch.isinf(psnr)]  # 排除 inf 值
    return psnr
