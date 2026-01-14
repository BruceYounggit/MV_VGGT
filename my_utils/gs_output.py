import torch

gaussian_output = {
    'positions': torch.Tensor,  # [B, S, N, 3] 位置坐标
    'scales': torch.Tensor,  # [B, S, N, 3] 尺度参数
    'rotations': torch.Tensor,  # [B, S, N, 4] 四元数旋转
    'opacities': torch.Tensor,  # [B, S, N, 1] 不透明度
    'sh_coeffs': torch.Tensor,  # [B, S, N, 3*(degree+1)^2] 球谐系数
    'velocities': torch.Tensor,  # [B, S, N, 3] 运动速度
    'dynamic_mask': torch.Tensor,  # [B, S, N] 动态对象标识
    'creation_times': torch.Tensor,  # [B, S, N] 高斯创建时间戳
}
