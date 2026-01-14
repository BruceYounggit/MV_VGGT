import torch


def quaternion_slerp(q1, q2, t):
    """
    计算四元数的球面线性插值（Slerp）。
    q1 和 q2 是四元数，t 是插值因子 [0, 1]。
    """
    # 计算四元数的点积
    dot = torch.sum(q1 * q2, dim=-1)

    # 如果点积小于 0，我们反转其中一个四元数以保持插值的一致性
    if dot < 0.0:
        q2 = -q2
        dot = -dot

    # 如果点积接近 1，则采用线性插值
    if dot > 0.9995:
        result = q1 + t * (q2 - q1)
        result = result / torch.norm(result, dim=-1, keepdim=True)
        return result

    # 计算插值角度
    theta_0 = torch.acos(dot)
    theta = theta_0 * t

    # 计算插值四元数
    q2 = q2 - q1 * dot
    q2 = q2 / torch.norm(q2, dim=-1, keepdim=True)

    # 返回插值四元数
    return q1 * torch.cos(theta) + q2 * torch.sin(theta)



