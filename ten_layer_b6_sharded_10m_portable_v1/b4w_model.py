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
        if output_dim < 1:
            raise ValueError(f"output_dim 必须为正数，得到 {output_dim}。")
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
        if output_dim < 1:
            raise ValueError(f"output_dim 必须为正数，得到 {output_dim}。")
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
    """B7 五层回归模型：B6 基础 + 轻量逐层条件残差校正头。

    严格沿用 B6 的 1D Res-Inception 主干、三级门控 FPN 和共享 256 维回归特征。
    唯一新增是五个互相独立的"逐层校正头"，每个头专为某一膜层设计：

    - 5 个可学习 32 维 layer embedding，编码各层的材料身份和物理位置；
    - 对第 i 层，将共享 256 维特征与第 i 个 embedding 拼接为 288 维；
    - 经独立小 MLP：288 → 128 → 1（SiLU 激活）输出 delta_logit_i；
    - 最终层权重和 bias 全零初始化，缩放因子 0.1；
    - 最终 logits = B6_base_logits + 0.1 * delta_logits。

    零初始化保证的关键设计：
    1. 每个 correction head 的最后一层 Linear(128, 1) 的 weight 用 ``torch.zeros_``、
       bias 用 ``torch.zeros_`` 显式归零；
    2. 校正输出在 forward 中乘以 0.1，确保即使训练早期 gradient 意外非零，
       校正项也不会显著扰动 B6 已有特征；
    3. 相同随机种子下，B7 初始输出必须与 B6 完全一致（max abs diff ≤ 1e-7）。

    参数量增量约 185k（B6 ~1.2M → B7 ~1.39M），增幅 ~15%。
    """

    # 防止校正头在训练早期过度扰动 B6 共享特征。
    correction_scale: Final[float] = 0.1

    def __init__(self, output_dim: int = 5) -> None:
        super().__init__()
        if output_dim < 1:
            raise ValueError(f"output_dim 必须为正数，得到 {output_dim}。")

        # ── B6 完整主干（共享所有 B6 权重和初始化顺序） ──
        self.base = FiveLayerB4WGatedFPN(output_dim=output_dim)

        # ── 逐层可学习 embedding：每个膜层 32 维身份向量 ──
        # 小标准差随机初始化，不破坏零初始化保证（校正头最终层仍为零）。
        self.layer_embeddings = nn.Parameter(torch.randn(output_dim, 32) * 0.02)
        # shape: [5, 32]

        # ── 5 个独立轻量校正 MLP：288 → 128 → 1 ──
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

        # ── 零初始化：每个校正头最终层的 weight 和 bias 全归零 ──
        for head in self.correction_heads:
            final_linear = head[-1]  # nn.Linear(128, 1)
            nn.init.zeros_(final_linear.weight)
            nn.init.zeros_(final_linear.bias)

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        """委托给 B6 基类，保持审计口径一致。"""
        return self.base.stage_shapes(x)

    def forward_features(self, x: Tensor) -> Tensor:
        """返回共享 256 维回归特征（来自 B6 骨干）。"""
        return self.base.forward_features(x)

    def forward_logits(self, x: Tensor) -> Tensor:
        """B6 base logits + 逐层校正 delta_logits。

        流程：
        1. 只调用一次 forward_features 得到共享 256 维特征，避免主干重复计算；
        2. base_logits 直接从特征的 output_layer 投影得到；
        3. 对第 i 层：拼接 features 与 layer_embedding[i]，经独立 MLP 得到 delta；
        4. 最终 logits = base_logits + 0.1 * stacked_deltas。
        """
        _check_input(x)
        features = self.base.forward_features(x)           # [B, 256] — 只算一次主干
        base_logits = self.base.output_layer(features)     # [B, 5]
        batch_size = features.shape[0]

        num_layers = self.layer_embeddings.shape[0]  # 支持 5 层或 10 层
        deltas: list[Tensor] = []
        for i in range(num_layers):
            # 将层 embedding 扩展到 batch 维度
            emb = self.layer_embeddings[i].unsqueeze(0).expand(batch_size, -1)  # [B, 32]
            # 拼接共享特征 + 层身份 → [B, 288]
            combined = torch.cat([features, emb], dim=1)
            # 经独立校正 MLP → [B, 1]
            delta = self.correction_heads[i](combined)
            deltas.append(delta)

        # 堆叠为 [B, num_layers]，与 base_logits 对齐
        delta_tensor = torch.cat(deltas, dim=1)  # [B, num_layers]

        return base_logits + self.correction_scale * delta_tensor

    def forward_normalized(self, x: Tensor) -> Tensor:
        """返回 [0, 1] 归一化厚度，用于监督 MSE。"""
        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回 [B, 5] 物理厚度（nm）。"""
        return thickness_from_logits(self.forward_logits(x))


def count_trainable_parameters(model: nn.Module) -> int:
    """统计 requires_grad=True 的参数总数。"""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
