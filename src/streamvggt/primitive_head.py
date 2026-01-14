import torch.nn as nn


class PrimitiveHead(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in),
            nn.Linear(dim_in, dim_in),
            nn.GELU(),
            nn.Linear(dim_in, dim_out),
        )

    def forward(self, x):  # x: [B,S,M, C2]
        y = self.net(x)
        return y
