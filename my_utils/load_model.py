import torch
from collections import OrderedDict


def _extract_submodule(state_dict, prefix):
    """
    提取指定前缀（如 'aggregator.'）的参数，并去掉前缀。
    """
    prefix = prefix + "."
    sub_dict = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith(prefix):
            sub_dict[k[len(prefix):]] = v
    return sub_dict


def load_vggt_parts(model, ckpt_path, device='cpu'):
    """
    从 VGGT checkpoint 加载部分模块（aggregator, camera_head, depth_head）。

    Args:
        model: 包含这三个子模块的对象
        ckpt_path (str): .pth/.pt 文件路径
        device: torch 设备，如 'cuda' 或 'cpu'
    """
    print(f"[INFO] Loading VGGT checkpoint from: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)

    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint 文件不是字典格式，请检查是否为 torch.save(state_dict) 保存的。")

    # 如果顶层键类似 'aggregator.xxx'，说明这是完整的 state_dict
    state_dict = ckpt

    # 支持加载的模块
    parts = {
        "aggregator": model.aggregator,
        "camera_head": getattr(model, "camera_head", None),
        "depth_head": getattr(model, "depth_head", None),
    }

    for name, module in parts.items():
        if module is None:
            continue

        sub_sd = _extract_submodule(state_dict, name)
        if len(sub_sd) == 0:
            print(f"[WARN] checkpoint 中没有 '{name}.' 开头的键，跳过。")
            continue

        missing, unexpected = module.load_state_dict(sub_sd, strict=False)
        print(f"[INFO] 模块 '{name}' 加载完成: {len(sub_sd)} tensors")
        if missing:
            print(f"  -> Missing keys: {missing}")
        if unexpected:
            print(f"  -> Unexpected keys: {unexpected}")

    print("[INFO] VGGT partial load finished.\n")
    del ckpt
    return model


import os


@torch.no_grad()
def load_model(
        model: torch.nn.Module,
        ckpt_path: str,
        map_location: str = 'cpu',
        printer=None,
):
    assert os.path.isfile(ckpt_path), f"Checkpoint not found: {ckpt_path}"
    try:
        raw_sd = torch.load(ckpt_path, map_location=map_location)
    except RuntimeError as e:
        raise RuntimeError(f'Failed to load checkpoint {ckpt_path}') from e
    to_load = {}
    # size_mismatch = {}
    model_sd = model.state_dict()
    for k, v in raw_sd.items():
        if not isinstance(v, (torch.Tensor, torch.nn.Parameter)):
            continue
        if k in model_sd:
            to_load[k] = v
        # else:
        #     size_mismatch[k] = (tuple(v.shape), tuple(model_sd[k].shape))

    # only load matched keys
    model.load_state_dict(to_load, strict=False)
    if printer is not None:
        printer.info(f'Loaded checkpoint {ckpt_path}.')
        # printer.info(f'Size mismatch: {size_mismatch}')
    del raw_sd
    return model


if __name__ == '__main__':
    model_dir = '/mnt/d/Pycharm_jobs/VGGT/checkpoints/model.pt'
    from src.vggt.models.vggt import VGGT

    model = VGGT()
    load_vggt_parts(model, model_dir, device='cpu')
