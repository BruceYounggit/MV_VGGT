import torch

import random


def sample_window(T=250, L=12, reverse_p=0.5, skip_p=0.2):
    t0 = torch.randint(1, T - L + 1, (1,)).item()
    idx = list(range(t0, t0 + L))
    if torch.rand(1).item() < skip_p:
        idx = idx[::2]  # 跳帧
    if torch.rand(1).item() < reverse_p:
        idx = idx[::-1]
    return idx  # 返回时间索引序列


def infinite_sampler(train_cams, batch_size, short_window_size, maxtime):
    """
    无限采样器：每次迭代随机选择一个时间窗口，不重复使用相同的帧序列
    :param train_cams: 训练集中的相机数据
    :param batch_size: 每次训练的批量大小
    :param short_window_size: 每个时间窗口的大小
    :param maxtime: 训练数据的最大时间长度
    :return: 无限循环的批量数据
    """
    while True:
        # 随机选择一个起始时间点 t0
        t0 = torch.randint(0, maxtime - short_window_size + 1, (1,)).item() # 从 0 到 maxtime - short_window_size 范围内随机选择
        # 采样当前时间窗口
        idx = list(range(t0, t0 + short_window_size))

        # 按照选定的时间窗口从训练数据中提取帧
        sampled_data = [train_cams[i] for i in idx]

        # 将采样数据封装成batch，按batch_size进行切分
        for i in range(0, len(sampled_data), batch_size):
            yield sampled_data[i:i + batch_size]  # 每次返回一个batch的数据
