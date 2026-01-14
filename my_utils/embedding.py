import torch
# import torch.nn.functional as F
from torch import nn


# Temporal encoding: E(t_i)[k]=
class TimeEncoding(nn.Module):
    def __init__(self, embed_dim, max_freq=10.0, num_freqs=8):
        super().__init__()
        self.freqs = nn.Parameter(torch.linspace(1., max_freq, num_freqs), requires_grad=False)
        self.proj = nn.Linear(2 * num_freqs, embed_dim)

    def forward(self, t):  # t: [B, 1] timestamps in seconds
        # shape: [B, num_freqs]
        angles = t * self.freqs[None, :]
        enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.proj(enc)


if __name__ == '__main__':
    images = torch.randn(1, 4, 3, 518, 518).cuda() # B,S,C,H,W
    image_times=torch.tensor([[0.0], [0.33], [0.66], [1.0]]).cuda()
    time_encoder = TimeEncoding(embed_dim=32).cuda()
    time_embeds = time_encoder(image_times)  # [B, 32]
    print(time_embeds.shape)

