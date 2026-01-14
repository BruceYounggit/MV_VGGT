import torch
import torch.nn.functional as F
import lpips
def l1_loss(pred, target, mask=None):
    if mask is not None:
        loss = torch.sum(torch.abs(pred - target) * mask) / torch.sum(mask)
    else:
        loss = torch.mean(torch.abs(pred - target))
    return loss

# smooth L1 loss (Huber loss)
def charbonnier_loss(pred, target, mask=None, epsilon=1e-3):
    diff = pred - target
    if mask is not None:
        loss = torch.sum(torch.sqrt(diff**2 + epsilon**2) * mask) / torch.sum(mask)
    else:
        loss = torch.mean(torch.sqrt(diff**2 + epsilon**2))
    return loss

def lpips_loss(pred, target, device='cuda'):
    loss_fn = lpips.LPIPS(net='alex').to(device)  # 使用AlexNet模型
    pred_tensor = pred.permute(2, 0, 1).unsqueeze(0).to(device)  # 转换格式为[1, 3, H, W]
    target_tensor = target.permute(2, 0, 1).unsqueeze(0).to(device)
    loss = loss_fn(pred_tensor, target_tensor)
    return loss

def silhouette_loss(pred_mask, true_mask):
    intersection = torch.sum(pred_mask * true_mask)
    union = torch.sum(pred_mask) + torch.sum(true_mask)
    iou = intersection / (union + 1e-6)  # 防止除零错误
    return 1 - iou  # IoU 越大损失越小

def depth_consistency_loss(pred_depth, target_depth, mask=None):
    if mask is not None:
        loss = torch.sum(torch.abs(pred_depth - target_depth) * mask) / torch.sum(mask)
    else:
        loss = torch.mean(torch.abs(pred_depth - target_depth))
    return loss
