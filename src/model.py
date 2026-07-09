"""简单的 MLP 膜厚反演网络。"""

import torch
from torch import nn


class ThicknessMLP(nn.Module):
    """把反射率光谱映射为限定范围内的 SiO2 膜厚。"""

    def __init__(self, input_dim=512, d_min=50.0, d_max=500.0):
        super().__init__()
        self.d_min = float(d_min)
        self.d_max = float(d_max)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        raw = self.net(x)

        # sigmoid 把网络原始输出限制到 0-1，再映射到 [d_min, d_max]。
        return self.d_min + torch.sigmoid(raw) * (self.d_max - self.d_min)


class MultiThicknessMLP(nn.Module):
    """多层膜厚度反演网络。

    每个输出通道对应一个膜层厚度，例如双层膜输出：
    [d_SiO2, d_TiO2]
    """

    def __init__(self, input_dim=512, d_min=(50.0, 50.0), d_max=(500.0, 500.0)):
        super().__init__()
        # d_min/d_max 作为 buffer 保存，会跟随模型一起移动到 CPU 或 GPU，
        # 但它们不是需要训练的网络参数。
        self.register_buffer("d_min", torch.tensor(d_min, dtype=torch.float32).view(1, -1))
        self.register_buffer("d_max", torch.tensor(d_max, dtype=torch.float32).view(1, -1))
        # 输出维度由膜层数量决定。双层膜时 output_dim=2。
        output_dim = len(d_min)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        raw = self.net(x)
        # 每个输出通道都先经过 sigmoid 限制到 0-1，
        # 再分别映射到对应膜层的厚度范围。
        return self.d_min + torch.sigmoid(raw) * (self.d_max - self.d_min)
