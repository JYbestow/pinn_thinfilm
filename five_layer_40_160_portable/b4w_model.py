"""5 层薄膜反演使用的 B4-W 一维卷积网络。

这个文件故意只依赖 PyTorch：它可以和 ``run_five_layer_b4w.py`` 一起
复制到另一台电脑运行，而不需要导入原项目的 ``src`` 目录。

网络沿用 Stage41B 中表现最好的“仅加宽” B4-W 主干；唯一任务级变化是
输出从 20 个独立厚度改为 5 个独立厚度。输入仍为 ``[B, 2, 2048]``：

* 通道 0：400--900 nm 的反射率；
* 通道 1：同一位置的归一化波长（-1 到 1）。

输出先是 5 个无界 logit，再经 sigmoid 映射到 [40, 160) nm。这样网络
不会预测出训练分布之外的非物理厚度，但不会把真实标签裁剪到边界。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn
from torch.nn import functional as F


THICKNESS_MIN_NM: Final[float] = 40.0
THICKNESS_SPAN_NM: Final[float] = 120.0
INPUT_POINTS: Final[int] = 2048


def thickness_from_logits(
    logits: Tensor,
    *,
    thickness_min_nm: float = THICKNESS_MIN_NM,
    thickness_span_nm: float = THICKNESS_SPAN_NM,
) -> Tensor:
    """将网络 logit 映射为物理厚度（单位：nm）。"""

    return thickness_min_nm + thickness_span_nm * torch.sigmoid(logits)


def _check_input(x: Tensor) -> None:
    """尽早报告输入 shape 错误，避免把错误数据送入卷积网络。"""

    if x.ndim != 3 or x.shape[1] != 2 or x.shape[2] != INPUT_POINTS:
        raise ValueError(
            "B4-W 五层模型需要输入 [batch, 2, 2048]，"
            f"实际得到 {tuple(x.shape)}。"
        )


class ResInceptionDilatedBlock(nn.Module):
    """B4-W 的五分支一维 Res-Inception 残差块。

    五条分支分别观察不同的局部波段尺度：3 点卷积、7 点卷积、两条空洞卷积，
    以及 MaxPool 后的 1×1 卷积。拼接后由 1×1 卷积融合；shortcut 让训练更
    稳定，0.2 缩放避免新分支在训练早期过强地扰动已有特征。
    """

    def __init__(self, in_channels: int, out_channels: int, residual_scale: float = 0.2) -> None:
        super().__init__()
        branch_channels = max(out_channels // 4, 8)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(in_channels, branch_channels, 3, padding=1), nn.SiLU()),
                nn.Sequential(nn.Conv1d(in_channels, branch_channels, 7, padding=3), nn.SiLU()),
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_channels, 5, padding=4, dilation=2), nn.SiLU()
                ),
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_channels, 5, padding=8, dilation=4), nn.SiLU()
                ),
                nn.Sequential(
                    nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
                    nn.Conv1d(in_channels, branch_channels, 1),
                    nn.SiLU(),
                ),
            ]
        )
        self.fuse = nn.Conv1d(branch_channels * len(self.branches), out_channels, 1)
        self.shortcut: nn.Module = (
            nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, 1)
        )
        self.activation = nn.SiLU()
        self.residual_scale = float(residual_scale)

    def forward(self, x: Tensor) -> Tensor:
        branch = self.fuse(torch.cat([part(x) for part in self.branches], dim=1))
        return self.activation(self.shortcut(x) + self.residual_scale * branch)


class ResidualMLPBlock(nn.Module):
    """回归头中的单层残差 MLP：Linear → LayerNorm → SiLU。"""

    def __init__(self, hidden_dim: int, residual_scale: float = 0.2) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.SiLU()
        self.residual_scale = float(residual_scale)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.residual_scale * self.activation(self.norm(self.linear(x)))


@dataclass(frozen=True)
class B4WConfig:
    """Stage41B B4-W 已筛选出的固定结构超参数。"""

    stem_channels: int = 32
    stage_channels: tuple[int, int, int, int] = (48, 72, 112, 160)
    stage_blocks: tuple[int, int, int, int] = (1, 2, 2, 2)
    projection_channels: int = 40
    projector_hidden_dim: int = 512
    regression_hidden_dim: int = 256
    regression_blocks: int = 6
    residual_scale: float = 0.2


class B4WBackbone(nn.Module):
    """B4-W 光谱编码器与四级多尺度池化聚合。"""

    # 每一级投影后的 adaptive average pooling bin。总长度为 16+(16+8)+
    # (16+8+4)+(16+8+4+2+1)=99，因此 40 通道投影后的总特征维度是 3960。
    stage_pool_bins: Final[tuple[tuple[int, ...], ...]] = (
        (16,),
        (16, 8),
        (16, 8, 4),
        (16, 8, 4, 2, 1),
    )

    def __init__(self, config: B4WConfig) -> None:
        super().__init__()
        self.config = config
        c1, c2, c3, c4 = config.stage_channels
        b1, b2, b3, b4 = config.stage_blocks
        self.stem = nn.Sequential(
            nn.Conv1d(2, config.stem_channels, kernel_size=7, padding=3), nn.SiLU()
        )
        self.stage1 = self._make_stage(config.stem_channels, c1, b1, downsample=True)
        self.stage2 = self._make_stage(c1, c2, b2, downsample=True)
        self.stage3 = self._make_stage(c2, c3, b3, downsample=True)
        self.stage4 = self._make_stage(c3, c4, b4, downsample=False)
        self.stage_projections = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(channels, config.projection_channels, 1), nn.SiLU())
                for channels in config.stage_channels
            ]
        )
        self.output_dim = config.projection_channels * sum(
            sum(bins) for bins in self.stage_pool_bins
        )

    def _make_stage(self, in_channels: int, out_channels: int, blocks: int, *, downsample: bool) -> nn.Sequential:
        layers: list[nn.Module] = [
            ResInceptionDilatedBlock(in_channels, out_channels, self.config.residual_scale)
        ]
        layers.extend(
            ResInceptionDilatedBlock(out_channels, out_channels, self.config.residual_scale)
            for _ in range(blocks - 1)
        )
        if downsample:
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward_stage_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self.stem(x)
        stage1 = self.stage1(x)  # [B, 48, 1024]
        stage2 = self.stage2(stage1)  # [B, 72, 512]
        stage3 = self.stage3(stage2)  # [B, 112, 256]
        stage4 = self.stage4(stage3)  # [B, 160, 256]
        return stage1, stage2, stage3, stage4

    def forward(self, x: Tensor) -> Tensor:
        pooled: list[Tensor] = []
        for stage, projection, bins in zip(
            self.forward_stage_features(x), self.stage_projections, self.stage_pool_bins
        ):
            projected = projection(stage)
            pooled.extend(F.adaptive_avg_pool1d(projected, output_size=bin_count).flatten(1) for bin_count in bins)
        return torch.cat(pooled, dim=1)


class FiveLayerB4W(nn.Module):
    """完整的五层 B4-W 回归网络。

    保留 B4-W 的主干、宽度、池化和回归头；只把最后一层的输出数改为五层。
    没有 BatchNorm 或 Dropout，所以可安全使用梯度累积且不会引入微批统计偏差。
    """

    output_init_std: Final[float] = 1e-3

    def __init__(self, output_dim: int = 5) -> None:
        super().__init__()
        if output_dim != 5:
            raise ValueError("这个可移植实验固定为 5 个独立膜厚输出。")
        self.config = B4WConfig()
        self.backbone = B4WBackbone(self.config)
        self.projector = nn.Sequential(
            nn.Linear(self.backbone.output_dim, self.config.projector_hidden_dim),
            nn.LayerNorm(self.config.projector_hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.projector_hidden_dim, self.config.regression_hidden_dim),
            nn.LayerNorm(self.config.regression_hidden_dim),
            nn.SiLU(),
        )
        self.hidden_blocks = nn.ModuleList(
            [
                ResidualMLPBlock(self.config.regression_hidden_dim, self.config.residual_scale)
                for _ in range(self.config.regression_blocks)
            ]
        )
        self.output_layer = nn.Linear(self.config.regression_hidden_dim, output_dim)
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=self.output_init_std)
        nn.init.zeros_(self.output_layer.bias)

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        """返回真实前向 shape，供 smoke 审计和报告使用。"""

        _check_input(x)
        stage1, stage2, stage3, stage4 = self.backbone.forward_stage_features(x)
        return {
            "stage1": tuple(stage1.shape),
            "stage2": tuple(stage2.shape),
            "stage3": tuple(stage3.shape),
            "stage4": tuple(stage4.shape),
            "pooled_feature": (int(x.shape[0]), self.backbone.output_dim),
        }

    def forward_features(self, x: Tensor) -> Tensor:
        _check_input(x)
        features = self.projector(self.backbone(x))
        for block in self.hidden_blocks:
            features = block(features)
        return features

    def forward_logits(self, x: Tensor) -> Tensor:
        return self.output_layer(self.forward_features(x))

    def forward_normalized(self, x: Tensor) -> Tensor:
        """返回 [0, 1] 的五个归一化厚度，用于监督 MSE。"""

        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回 [B, 5] 的物理厚度（nm）。"""

        return thickness_from_logits(self.forward_logits(x))


def count_trainable_parameters(model: nn.Module) -> int:
    """统计 requires_grad=True 的参数总数。"""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

