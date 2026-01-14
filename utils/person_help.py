import torch
from matplotlib import pyplot as plt
import torch.nn as nn
import torch.nn.init as init
from matplotlib.colors import LinearSegmentedColormap
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
plt.rcParams['font.family'] = 'DejaVu Sans'

import os


def purevis(x):
    # color_map = 'gray_r'
    plt.imshow(x.detach().cpu().squeeze().numpy())
    plt.xticks([])
    plt.yticks([])
    plt.show()


def c3vis(x):
    # x is a iamge with 3 channels, and the shape is [3, H, W]
    x = x.detach().cpu().numpy()
    plt.imshow(x.transpose(1, 2, 0))
    # plt.xticks([])
    # plt.yticks([])
    plt.show()


def pred_gt_c3vis_save(pred, gt, save_dir):
    # pred and gt are images with 3 channels, and the shape is [3, H, W]
    pred = pred.detach().cpu().numpy().transpose(1, 2, 0)
    gt = gt.detach().cpu().numpy().transpose(1, 2, 0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(pred)
    # ax[0].set_title('pred')
    # ax[0].axis('off')
    ax[1].imshow(gt)
    # ax[1].set_title('gt')
    # ax[1].axis('off')
    plt.savefig(save_dir)
    plt.close()


def savefeatvis(fmap, save):
    fmap = fmap.detach().squeeze()
    plt.imshow(torch.norm(fmap, dim=0).cpu().numpy())
    plt.savefig(save)


def vis(
    img_list,
    name_list=None,
    ticks=False,
    colorbar=False,
    cmap='viridis',
    save_dir=None
):
    assert name_list is None or len(img_list) == len(name_list)

    fig, ax = plt.subplots(1, len(img_list), figsize=(5 * len(img_list), 5))
    if len(img_list) == 1:
        ax = [ax]  # 统一成 list，避免索引问题

    # 先统一转换，便于计算 vmin / vmax
    proc_imgs = []
    for im in img_list:
        if isinstance(im, torch.Tensor):
            im = im.detach().cpu()

        if im.ndim == 3:
            c, h, w = im.shape
            if c == 1:
                im = im.squeeze(0)          # [1,H,W] -> [H,W]
            elif c == 3:
                im = im.permute(1, 2, 0)    # [3,H,W] -> [H,W,3]
            else:
                raise ValueError(f"Unsupported channel number: {c}")

        proc_imgs.append(im.numpy() if isinstance(im, torch.Tensor) else im)

    # 统一色域（仅对非 RGB 生效）
    gray_imgs = [im for im in proc_imgs if im.ndim == 2]
    if gray_imgs:
        vmax = max(im.max() for im in gray_imgs)
        vmin = min(im.min() for im in gray_imgs)
    else:
        vmin = vmax = None

    for i, im in enumerate(proc_imgs):
        if im.ndim == 2:
            im_plot = ax[i].imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
        else:  # RGB
            im_plot = ax[i].imshow(im)

        if ticks:
            ax[i].set_xticks([])
            ax[i].set_yticks([])

        if colorbar and i == len(proc_imgs) - 1 and im.ndim == 2:
            fig.colorbar(im_plot, ax=ax[i])

        if name_list is not None:
            ax[i].set_title(name_list[i])

    if save_dir is not None:
        os.makedirs(os.path.dirname(save_dir), exist_ok=True)
        plt.savefig(save_dir, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def Initialize_net(net, mode='equal'):
    for layer in net.modules():
        if isinstance(layer, nn.Conv2d):
            if mode == 'equal':
                init.constant_(layer.weight, 1 / (layer.out_channels))
            else:
                init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            if layer.bias is not None:
                init.constant_(layer.bias, 0)
        elif isinstance(layer, nn.Linear):
            init.xavier_uniform_(layer.weight)
            init.constant_(layer.bias, 0.1)


if __name__ == '__main__':
    x = torch.randn(1, 1, 256, 256)
    img_list = [x, x]
    save_dir = '1.png'
    # import matplotlib.font_manager as fm

    # available_fonts = fm.findSystemFonts(fontpaths=None, fontext='ttf')
    # print(available_fonts)

    vis(img_list, name_list=['gt', 'pred'], save_dir=save_dir, colorbar=True)
    pass
