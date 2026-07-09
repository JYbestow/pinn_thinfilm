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
        # x: [batch_size, 512]，表示一条反射率光谱的 512 个采样点。
        raw = self.net(x)

        # sigmoid 把网络原始输出限制到 0-1，再映射到 [d_min, d_max]。
        # 返回形状为 [batch_size, 1]，单位 nm。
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
        # x: [batch_size, num_wavelengths]。
        # 双层膜时返回 d_pred: [batch_size, 2]，
        # 两列依次是 [d_SiO2, d_TiO2]，单位 nm。
        raw = self.net(x)
        # 每个输出通道都先经过 sigmoid 限制到 0-1，
        # 再分别映射到对应膜层的厚度范围。
        return self.d_min + torch.sigmoid(raw) * (self.d_max - self.d_min)


class SpectrumCNN1D(nn.Module):
    """用于光谱反演的简单 1D-CNN。

    MLP 会把 512 个光谱点当成普通特征向量。
    1D-CNN 会沿波长方向做卷积，更强调相邻波长点之间的局部形状变化。
    双层膜时输出 [d_SiO2, d_TiO2]。
    """

    def __init__(self, input_dim=512, d_min=(50.0, 50.0), d_max=(500.0, 500.0)):
        super().__init__()
        self.register_buffer("d_min", torch.tensor(d_min, dtype=torch.float32).view(1, -1))
        self.register_buffer("d_max", torch.tensor(d_max, dtype=torch.float32).view(1, -1))
        output_dim = len(d_min)
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        # 输入 x 原本是 [batch_size, 512]，Conv1d 需要 [batch_size, channels, length]。
        # 这里 channels=1，length=num_wavelengths，卷积沿波长方向提取局部光谱特征。
        x = x.unsqueeze(1)
        raw = self.head(self.features(x))
        # 输出形状和 MultiThicknessMLP 一样，双层膜时为 [batch_size, 2]。
        return self.d_min + torch.sigmoid(raw) * (self.d_max - self.d_min)
