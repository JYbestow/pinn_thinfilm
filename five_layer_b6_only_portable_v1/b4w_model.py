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


class B4WGatedFPNBackbone(B4WBackbone):
    """B6: 在 B4-W 四级投影之后加入受限的自顶向下特征融合。

    这不是完整 U-Net：最终任务是预测五个全局厚度，而不是对 2048 个波长点
    逐点分割。这里仅让深层的干涉上下文回流到浅层局部谱峰特征。三个门均从
    0 初始化，因此新模型在初始时严格退化为 B4-W；训练只会在数据支持时打开
    相应的融合通路。
    """

    # ``0.2 * tanh(logit)`` 使每条融合支路的系数始终落在 (-0.2, 0.2)，
    # 防止未经验证的 top-down 特征在训练早期压过原有的 B4-W 投影特征。
    top_down_gate_bound: Final[float] = 0.2

    def __init__(self, config: B4WConfig) -> None:
        # 先完整构造 B4-W，以保持相同随机种子下所有共享层的初始化顺序不变。
        super().__init__(config)
        # 顺序依次对应 P4->P3、P3->P2、P2->P1；zeros 不消耗随机数。
        self.top_down_gate_logits = nn.Parameter(torch.zeros(3))

    def bounded_top_down_gates(self) -> Tensor:
        """返回三个实际融合系数，而不是未约束的可训练 logit。"""

        return self.top_down_gate_bound * torch.tanh(self.top_down_gate_logits)

    @staticmethod
    def _resize_top_down(source: Tensor, target: Tensor) -> Tensor:
        """将较深层特征线性插值到当前浅层长度。"""

        return F.interpolate(source, size=target.shape[-1], mode="linear", align_corners=False)

    def forward_pyramid_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回融合后的 P1、P2、P3、P4，通道数均为 40。"""

        stage1, stage2, stage3, stage4 = self.forward_stage_features(x)
        p1 = self.stage_projections[0](stage1)
        p2 = self.stage_projections[1](stage2)
        p3 = self.stage_projections[2](stage3)
        p4 = self.stage_projections[3](stage4)

        gate_43, gate_32, gate_21 = self.bounded_top_down_gates()
        p3 = p3 + gate_43 * self._resize_top_down(p4, p3)
        p2 = p2 + gate_32 * self._resize_top_down(p3, p2)
        p1 = p1 + gate_21 * self._resize_top_down(p2, p1)
        return p1, p2, p3, p4

    def forward(self, x: Tensor) -> Tensor:
        """沿用 B4-W 的多尺度池化；仅池化前的四级投影被门控融合。"""

        pooled: list[Tensor] = []
        for pyramid_feature, bins in zip(self.forward_pyramid_features(x), self.stage_pool_bins):
            pooled.extend(
                F.adaptive_avg_pool1d(pyramid_feature, output_size=bin_count).flatten(1)
                for bin_count in bins
            )
        return torch.cat(pooled, dim=1)


class FiveLayerB4WGatedFPN(nn.Module):
    """B6 五层回归模型：B4-W 回归头 + 零初始化门控 FPN 光谱骨干。

    与 ``FiveLayerB4W`` 保持相同的主干宽度、池化 bins、MLP 深度、输出映射和
    初始化顺序。唯一增加的可训练参数是三个 top-down gate logit。
    """

    output_init_std: Final[float] = FiveLayerB4W.output_init_std

    def __init__(self, output_dim: int = 5) -> None:
        super().__init__()
        if output_dim != 5:
            raise ValueError("B6 可移植实验固定为 5 个独立膜厚输出。")
        self.config = B4WConfig()
        self.backbone = B4WGatedFPNBackbone(self.config)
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
        """返回原始四级编码 shape，便于与 B4-W 使用同一审计口径。"""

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
        """返回 [0, 1] 归一化厚度，用于保持与 B4-W 相同的监督 MSE。"""

        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回 [B, 5] 的物理厚度（nm）。"""

        return thickness_from_logits(self.forward_logits(x))


class FiveLayerB4WGatedFPNPerLayer(nn.Module):
    """B7：在 B6 共享特征上追加逐层条件残差校正头。

    该类保留 ``FiveLayerB4WGatedFPN``（即 B6）的全部主干和共享回归头。
    对每一层厚度，额外使用该层自己的 32 维可学习 embedding 和一个小 MLP，
    给 B6 的对应 logit 加一个缩放后的残差修正。每个校正头的最后线性层以零
    初始化，因此刚创建时 B7 与 B6 输出完全一致；训练只在此基线上学习逐层修正。

    保留此实现是为了能够加载主机导回的 ``b7_per_layer`` checkpoint；它与 B8
    并存，二者互不覆盖。
    """

    correction_scale: Final[float] = 0.1

    def __init__(self, output_dim: int = 5) -> None:
        super().__init__()
        if output_dim != 5:
            raise ValueError("B7 portable experiment is fixed to five thickness outputs.")

        # B6 主干只计算一次，供基础预测与五个逐层校正头共享。
        self.base = FiveLayerB4WGatedFPN(output_dim=output_dim)
        self.layer_embeddings = nn.Parameter(torch.randn(output_dim, 32) * 0.02)
        self.correction_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(256 + 32, 128),
                    nn.SiLU(),
                    nn.Linear(128, 1),
                )
                for _ in range(output_dim)
            ]
        )

        # 零初始化确保 B7 的起点与 B6 相同，而不是从另一套随机预测开始。
        for head in self.correction_heads:
            final_linear = head[-1]
            nn.init.zeros_(final_linear.weight)
            nn.init.zeros_(final_linear.bias)

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        return self.base.stage_shapes(x)

    def forward_features(self, x: Tensor) -> Tensor:
        return self.base.forward_features(x)

    def forward_logits(self, x: Tensor) -> Tensor:
        _check_input(x)
        features = self.base.forward_features(x)
        base_logits = self.base.output_layer(features)
        batch_size = features.shape[0]

        deltas: list[Tensor] = []
        for layer_index in range(5):
            embedding = self.layer_embeddings[layer_index].unsqueeze(0).expand(batch_size, -1)
            layer_input = torch.cat([features, embedding], dim=1)
            deltas.append(self.correction_heads[layer_index](layer_input))
        delta_logits = torch.cat(deltas, dim=1)
        return base_logits + self.correction_scale * delta_logits

    def forward_normalized(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        return thickness_from_logits(self.forward_logits(x))


class FiveLayerB8LayerQueryDecoder(nn.Module):
    """B8：以“输出层查询”从四级光谱特征中读取信息的五层回归网络。

    B4-W/B6 均先将 3960 维多尺度特征混合为同一个 256 维向量，最后用一
    个 ``256 -> 5`` 线性层同时给出五层厚度。B8 保留完全相同的 Res-Inception
    主干、四级投影、池化 bins 和共享 MLP；仅在最后读出时新增两件事：

    1. 把 P1--P4 的池化结果保留为四个 stage token，而非立即全部混为一个向量；
    2. 用 5 个可训练的层位置 query 分别读取这四个 token，再用很小的
       self-attention 交换层间信息。

    这使第 3 层可学习与其他层不同的尺度读取方式，但没有创建五个独立 CNN，
    因而主干计算量和数据协议仍与 B4-W 相同。该结构是层感知读出的候选，
    并非对任何文献网络的逐字复现。
    """

    output_init_std: Final[float] = FiveLayerB4W.output_init_std
    attention_heads: Final[int] = 4

    def __init__(self, output_dim: int = 5) -> None:
        super().__init__()
        if output_dim != 5:
            raise ValueError("B8 可移植实验固定为 5 个独立膜厚输出。")
        self.config = B4WConfig()
        self.backbone = B4WBackbone(self.config)
        hidden = self.config.regression_hidden_dim
        self.projector = nn.Sequential(
            nn.Linear(self.backbone.output_dim, self.config.projector_hidden_dim),
            nn.LayerNorm(self.config.projector_hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.projector_hidden_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.hidden_blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden, self.config.residual_scale) for _ in range(self.config.regression_blocks)]
        )

        # 每一级的池化长度不同：16、24、28、31；先投影到同一 256 维 token 空间。
        stage_feature_dims = [
            self.config.projection_channels * sum(bins) for bins in self.backbone.stage_pool_bins
        ]
        self.stage_token_projections = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(feature_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
                for feature_dim in stage_feature_dims
            ]
        )
        # 固定的层顺序已经包含材料顺序 SiO2/TiO2/SiO2/TiO2/SiO2；位置嵌入让五个
        # query 能学习不同的读取偏好，而不把材料标签当作额外测量信息。
        self.layer_queries = nn.Parameter(torch.empty(output_dim, hidden))
        nn.init.normal_(self.layer_queries, mean=0.0, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden, num_heads=self.attention_heads, batch_first=True, dropout=0.0
        )
        self.cross_norm = nn.LayerNorm(hidden)
        self.layer_attention = nn.MultiheadAttention(
            embed_dim=hidden, num_heads=self.attention_heads, batch_first=True, dropout=0.0
        )
        self.layer_norm = nn.LayerNorm(hidden)
        self.token_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.token_norm = nn.LayerNorm(hidden)
        self.output_layer = nn.Linear(hidden, 1)
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=self.output_init_std)
        nn.init.zeros_(self.output_layer.bias)

    def _pooled_stage_vectors(self, x: Tensor) -> tuple[list[Tensor], Tensor]:
        """一次前向同时取得四个 stage 向量及与 B4-W 相同的 3960 维拼接特征。"""

        stage_vectors: list[Tensor] = []
        for stage, projection, bins in zip(
            self.backbone.forward_stage_features(x),
            self.backbone.stage_projections,
            self.backbone.stage_pool_bins,
        ):
            projected = projection(stage)
            pooled = [F.adaptive_avg_pool1d(projected, output_size=size).flatten(1) for size in bins]
            stage_vectors.append(torch.cat(pooled, dim=1))
        return stage_vectors, torch.cat(stage_vectors, dim=1)

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        """维持与 B4-W/B6 相同的 shape 审计口径。"""

        _check_input(x)
        stage1, stage2, stage3, stage4 = self.backbone.forward_stage_features(x)
        return {
            "stage1": tuple(stage1.shape),
            "stage2": tuple(stage2.shape),
            "stage3": tuple(stage3.shape),
            "stage4": tuple(stage4.shape),
            "pooled_feature": (int(x.shape[0]), self.backbone.output_dim),
            "stage_tokens": (int(x.shape[0]), 4, self.config.regression_hidden_dim),
            "layer_tokens": (int(x.shape[0]), 5, self.config.regression_hidden_dim),
        }

    def forward_logits(self, x: Tensor) -> Tensor:
        _check_input(x)
        stage_vectors, pooled_feature = self._pooled_stage_vectors(x)
        shared = self.projector(pooled_feature)
        for block in self.hidden_blocks:
            shared = block(shared)

        stage_tokens = torch.stack(
            [projection(vector) for projection, vector in zip(self.stage_token_projections, stage_vectors)], dim=1
        )
        layer_tokens = shared.unsqueeze(1) + self.layer_queries.unsqueeze(0)
        cross_update, _ = self.cross_attention(layer_tokens, stage_tokens, stage_tokens, need_weights=False)
        layer_tokens = self.cross_norm(layer_tokens + self.config.residual_scale * cross_update)
        layer_update, _ = self.layer_attention(layer_tokens, layer_tokens, layer_tokens, need_weights=False)
        layer_tokens = self.layer_norm(layer_tokens + self.config.residual_scale * layer_update)
        layer_tokens = self.token_norm(layer_tokens + self.config.residual_scale * self.token_mlp(layer_tokens))
        return self.output_layer(layer_tokens).squeeze(-1)

    def forward_normalized(self, x: Tensor) -> Tensor:
        """返回训练所用的 [0, 1] 五层归一化厚度。"""

        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回 [B, 5] 的物理厚度（nm）。"""

        return thickness_from_logits(self.forward_logits(x))


class FiveLayerB9PerLayerQueryDecoder(nn.Module):
    """B9：B7 的逐层残差校正与 B8 的层查询读出相结合。

    B7 的优点是保留 B6 的稳定基础预测，并让每层拥有一个独立的小校正头；
    B8 的优点是让每层从四级多尺度特征中读取不同信息。B9 只合并这两点：

    1. 仍使用 B6 的零初始化门控 FPN 主干和共享基础预测；
    2. 将四级 FPN 池化结果保留为 stage token；
    3. 每层 query 由层编号、归一化深度和固定材料顺序共同构成；
    4. query 读取 stage token，并只在 5 个层 token 之间交换信息；
    5. 每层独立残差头对 B6 logit 作小幅校正。

    残差头的最后线性层全部零初始化。因此刚创建时 B9 与 B6 严格同输出，
    训练增益可以归因于层查询校正分支，而不是另一套随机的基础预测。
    """

    correction_scale: Final[float] = 0.1
    attention_heads: Final[int] = 4

    def __init__(self, output_dim: int = 5) -> None:
        super().__init__()
        if output_dim != 5:
            raise ValueError("B9 portable experiment is fixed to five thickness outputs.")

        self.base = FiveLayerB4WGatedFPN(output_dim=output_dim)
        hidden = self.base.config.regression_hidden_dim
        stage_feature_dims = [
            self.base.config.projection_channels * sum(bins)
            for bins in self.base.backbone.stage_pool_bins
        ]
        self.stage_token_projections = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(feature_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
                for feature_dim in stage_feature_dims
            ]
        )

        # 固定位置和固定材料顺序都是已知结构信息，不是额外测量通道。
        positions = torch.linspace(-1.0, 1.0, output_dim).unsqueeze(1)
        position_features = torch.cat(
            [positions, torch.sin(torch.pi * positions), torch.cos(torch.pi * positions)], dim=1
        )
        self.register_buffer("position_features", position_features, persistent=False)
        self.register_buffer("material_ids", torch.tensor([0, 1, 0, 1, 0]), persistent=False)
        self.position_encoder = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32))
        self.material_embedding = nn.Embedding(2, 32)
        self.layer_embeddings = nn.Parameter(torch.randn(output_dim, 32) * 0.02)
        self.query_projection = nn.Sequential(
            nn.Linear(32 + 32 + 32, hidden), nn.LayerNorm(hidden), nn.SiLU()
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden, num_heads=self.attention_heads, batch_first=True, dropout=0.0
        )
        self.cross_norm = nn.LayerNorm(hidden)
        self.layer_attention = nn.MultiheadAttention(
            embed_dim=hidden, num_heads=self.attention_heads, batch_first=True, dropout=0.0
        )
        self.layer_norm = nn.LayerNorm(hidden)
        self.token_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.token_norm = nn.LayerNorm(hidden)
        self.correction_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden + 32, 128), nn.SiLU(), nn.Linear(128, 1))
                for _ in range(output_dim)
            ]
        )
        for head in self.correction_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        _check_input(x)
        stage1, stage2, stage3, stage4 = self.base.backbone.forward_stage_features(x)
        return {
            "stage1": tuple(stage1.shape),
            "stage2": tuple(stage2.shape),
            "stage3": tuple(stage3.shape),
            "stage4": tuple(stage4.shape),
            "pooled_feature": (int(x.shape[0]), self.base.backbone.output_dim),
            "stage_tokens": (int(x.shape[0]), 4, self.base.config.regression_hidden_dim),
            "layer_tokens": (int(x.shape[0]), 5, self.base.config.regression_hidden_dim),
        }

    def _shared_features_and_tokens(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """一次 FPN 前向同时得到 B6 共享特征和四个多尺度 stage token。"""

        pyramid_features = self.base.backbone.forward_pyramid_features(x)
        stage_vectors: list[Tensor] = []
        for pyramid_feature, bins in zip(pyramid_features, self.base.backbone.stage_pool_bins):
            pooled = [F.adaptive_avg_pool1d(pyramid_feature, output_size=size).flatten(1) for size in bins]
            stage_vectors.append(torch.cat(pooled, dim=1))
        pooled_feature = torch.cat(stage_vectors, dim=1)
        features = self.base.projector(pooled_feature)
        for block in self.base.hidden_blocks:
            features = block(features)
        stage_tokens = torch.stack(
            [projection(vector) for projection, vector in zip(self.stage_token_projections, stage_vectors)], dim=1
        )
        return features, stage_tokens

    def forward_logits(self, x: Tensor) -> Tensor:
        _check_input(x)
        features, stage_tokens = self._shared_features_and_tokens(x)
        base_logits = self.base.output_layer(features)

        position = self.position_encoder(self.position_features)
        material = self.material_embedding(self.material_ids)
        query_condition = torch.cat([self.layer_embeddings, position, material], dim=1)
        layer_tokens = features.unsqueeze(1) + self.query_projection(query_condition).unsqueeze(0)
        cross_update, _ = self.cross_attention(layer_tokens, stage_tokens, stage_tokens, need_weights=False)
        layer_tokens = self.cross_norm(layer_tokens + self.base.config.residual_scale * cross_update)
        layer_update, _ = self.layer_attention(layer_tokens, layer_tokens, layer_tokens, need_weights=False)
        layer_tokens = self.layer_norm(layer_tokens + self.base.config.residual_scale * layer_update)
        layer_tokens = self.token_norm(layer_tokens + self.base.config.residual_scale * self.token_mlp(layer_tokens))

        deltas = [
            head(torch.cat([layer_tokens[:, index, :], self.layer_embeddings[index].expand(x.shape[0], -1)], dim=1))
            for index, head in enumerate(self.correction_heads)
        ]
        return base_logits + self.correction_scale * torch.cat(deltas, dim=1)

    def forward_normalized(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        return thickness_from_logits(self.forward_logits(x))


def count_trainable_parameters(model: nn.Module) -> int:
    """统计 requires_grad=True 的参数总数。"""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
