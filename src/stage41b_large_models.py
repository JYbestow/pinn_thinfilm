"""Stage 41B 的大型一维光谱回归模型。

本文件不在运行时导入队友项目。B0 是从
``神经网络/CNN拟合/scripts/common.py`` 的 ``ThicknessCNNV2Large``
最小化移植而来：保留四层卷积、多尺度平均池化、projector、10 个
残差 MLP block、LayerNorm、SiLU、residual scale 和输出层初始化；
只把输出改成 20 层的物理厚度（nm）。

B1 是本阶段新增的 1D ResNet-50 风格编码器、全局多尺度融合、深层
残差 MLP 和逐层 expert head。二者均接收 [B, 2, 2048]，并输出
[B, 20] 的厚度，范围严格为 (40, 160) nm。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn
from torch.nn import functional as F


THICKNESS_MIN_NM: Final[float] = 40.0
THICKNESS_SPAN_NM: Final[float] = 120.0


def _check_spectrum_input(x: Tensor) -> None:
    """在模型入口尽早报告输入通道错误，避免悄悄把非光谱张量送入卷积。"""

    if x.ndim != 3 or x.shape[1] != 2:
        raise ValueError(
            "Stage41B 模型要求输入 shape 为 [batch, 2, wavelength_points]，"
            f"实际得到 {tuple(x.shape)}。"
        )


def thickness_from_logits(
    logits: Tensor,
    *,
    thickness_min_nm: float = THICKNESS_MIN_NM,
    thickness_span_nm: float = THICKNESS_SPAN_NM,
) -> Tensor:
    """将无界 logit 映射为本项目固定厚度范围内的物理厚度（nm）。"""

    return thickness_min_nm + thickness_span_nm * torch.sigmoid(logits)


class TeammateMLPResidualBlock(nn.Module):
    """队友 cnn_v2_large 的原始残差 MLP block。

    原始顺序是 ``Linear -> LayerNorm -> SiLU -> shortcut + scale * branch``，
    这里刻意保留，不改写成 pre-norm 或两层 MLP。
    """

    def __init__(self, hidden_dim: int, residual_scale: float = 1.0) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.SiLU()
        self.residual_scale = float(residual_scale)

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.linear(x)
        x = self.norm(x)
        x = self.activation(x)
        return shortcut + self.residual_scale * x


class TeammateMultiScaleConvBackbone(nn.Module):
    """队友 cnn_v2_large 的四层 Conv1d + 自适应平均池化主干。

    Conv1d 的实际配置依次为：
    2->16 (k=5,p=2) -> MaxPool/2 -> 16->32 (k=5,p=2) -> MaxPool/2
    -> 32->64 (k=3,p=1) -> MaxPool/2 -> 64->128 (k=3,p=1)。
    最后对同一末级特征做 16、8、4、2、1 bin 的 AdaptiveAvgPool1d 并拼接。
    因此输入长度从 4096 改成 2048 不会改变 projector 的输入维度。
    """

    def __init__(self, channels: tuple[int, int, int, int] = (16, 32, 64, 128)) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("cnn_v2_large 需要恰好四个卷积通道数。")
        self.features = nn.Sequential(
            nn.Conv1d(2, channels[0], kernel_size=5, padding=2, stride=1),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(channels[0], channels[1], kernel_size=5, padding=2, stride=1),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(channels[1], channels[2], kernel_size=3, padding=1, stride=1),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(channels[2], channels[3], kernel_size=3, padding=1, stride=1),
            nn.SiLU(),
        )
        self.output_channels = channels[-1]
        self.pool_bins: tuple[int, ...] = (16, 8, 4, 2, 1)

    @property
    def output_dim(self) -> int:
        return self.output_channels * sum(self.pool_bins)

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        pooled = [F.adaptive_avg_pool1d(x, output_size=bin_count).flatten(1) for bin_count in self.pool_bins]
        return torch.cat(pooled, dim=1)


class B0TeammateCNNV2Large(nn.Module):
    """从队友 ``ThicknessCNNV2Large`` 精确移植的 20 层厚度版本。

    除输出层维度及物理厚度映射外，网络结构和初始化保持队友 cnn_v2_large
    的原始实现。``forward_normalized`` 返回 [0,1] 的归一化输出；通常训练/
    评估应调用 ``forward``，其返回 40--160 nm 的厚度。
    """

    def __init__(
        self,
        *,
        output_dim: int = 20,
        conv_channels: tuple[int, int, int, int] = (16, 32, 64, 128),
        residual_scale: float = 0.1,
        output_init_std: float = 1e-3,
        thickness_min_nm: float = THICKNESS_MIN_NM,
        thickness_span_nm: float = THICKNESS_SPAN_NM,
    ) -> None:
        super().__init__()
        self.backbone = TeammateMultiScaleConvBackbone(channels=conv_channels)
        self.residual_scale = float(residual_scale)
        self.thickness_min_nm = float(thickness_min_nm)
        self.thickness_span_nm = float(thickness_span_nm)

        # 队友原始 V2 projector：3968 -> 2048 -> 1000，且每层 Linear 后接 LN + SiLU。
        self.projector = nn.Sequential(
            nn.Linear(self.backbone.output_dim, 2048),
            nn.LayerNorm(2048),
            nn.SiLU(),
            nn.Linear(2048, 1000),
            nn.LayerNorm(1000),
            nn.SiLU(),
        )
        self.hidden_blocks = nn.ModuleList(
            [
                TeammateMLPResidualBlock(1000, residual_scale=self.residual_scale)
                for _ in range(10)
            ]
        )
        self.output_layer = nn.Linear(1000, output_dim)
        # 原始代码明确用极小正态分布初始化输出层，避免初期 sigmoid 过饱和。
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=output_init_std)
        nn.init.zeros_(self.output_layer.bias)

    def forward_features(self, x: Tensor) -> Tensor:
        """返回最终 1000 维共享特征，供结构审计使用。"""

        _check_spectrum_input(x)
        x = self.backbone(x)
        x = self.projector(x)
        for block in self.hidden_blocks:
            x = block(x)
        return x

    def forward_logits(self, x: Tensor) -> Tensor:
        return self.output_layer(self.forward_features(x))

    def forward_normalized(self, x: Tensor) -> Tensor:
        """返回与队友原模型相同的 sigmoid 归一化厚度。"""

        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回 [B,20] 的物理厚度，单位 nm。"""

        return thickness_from_logits(
            self.forward_logits(x),
            thickness_min_nm=self.thickness_min_nm,
            thickness_span_nm=self.thickness_span_nm,
        )


class ResNet1DBottleneck(nn.Module):
    """标准 bottleneck 的一维版本，扩张倍率固定为 4。

    采用 1x1 -> 3x1 -> 1x1 卷积。仅在 stage 的第一个 block 使用 projection
    shortcut，以正确处理通道数或谱轴长度变化；其余 block 为恒等 shortcut。
    """

    expansion: Final[int] = 4

    def __init__(self, in_channels: int, planes: int, *, stride: int = 1) -> None:
        super().__init__()
        out_channels = planes * self.expansion
        self.conv1 = nn.Conv1d(in_channels, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv3 = nn.Conv1d(planes, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.activation = nn.SiLU()

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        shortcut = self.shortcut(x)
        x = self.activation(self.bn1(self.conv1(x)))
        x = self.activation(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        return self.activation(x + shortcut)


class DeepResidualMLPBlock(nn.Module):
    """B1 固定的深层 residual MLP：LN -> 1024→2048→1024 -> 0.1 残差。"""

    def __init__(self, hidden_dim: int = 1024, expansion_dim: int = 2048, residual_scale: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.expand = nn.Linear(hidden_dim, expansion_dim)
        self.activation = nn.SiLU()
        self.project = nn.Linear(expansion_dim, hidden_dim)
        self.residual_scale = float(residual_scale)

    def forward(self, x: Tensor) -> Tensor:
        branch = self.norm(x)
        branch = self.expand(branch)
        branch = self.activation(branch)
        branch = self.project(branch)
        return x + self.residual_scale * branch


class LayerExpertHead(nn.Module):
    """单层厚度 expert；20 个 head 仅共享 B1 的全局光谱表征。"""

    def __init__(self, feature_dim: int = 1024, hidden_dim: int = 256) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


class B1LargeResNetExpertNetwork(nn.Module):
    """大型 1D ResNet-50 + Residual MLP + 20 个 expert 的厚度回归网络。

    编码器严格采用 [3,4,6,3] 个 bottleneck block，输出通道为
    256/512/1024/2048。stage2--stage4 各做一次 stride=2 下采样，总下采样
    次数为三次（长度 2048 -> 1024 -> 512 -> 256），没有输入端 MaxPool，
    以保留密集干涉条纹。四个 stage 均保留并做 GAP+GMP；这只提供全局
    多尺度统计量，并不把某个波长位置强行对应到某一层膜。

    注意：用户指定的 12 个 1024->2048->1024 独立 residual MLP 已经单独
    带来约 5,000 万参数。因此严格按该结构实现的总参数量会高于“35--50M”
    的建议范围；本类不通过删减深度或共享权重来伪造较小参数量。
    """

    stage_planes: Final[tuple[int, int, int, int]] = (64, 128, 256, 512)
    stage_blocks: Final[tuple[int, int, int, int]] = (3, 4, 6, 3)
    stage_channels: Final[tuple[int, int, int, int]] = (256, 512, 1024, 2048)

    def __init__(
        self,
        *,
        output_dim: int = 20,
        dropout: float = 0.1,
        mlp_bottleneck_dim: int = 2048,
        thickness_min_nm: float = THICKNESS_MIN_NM,
        thickness_span_nm: float = THICKNESS_SPAN_NM,
    ) -> None:
        super().__init__()
        if output_dim != 20:
            raise ValueError("Stage41B B1 按任务定义固定输出 20 个独立膜层。")
        if mlp_bottleneck_dim < 1:
            raise ValueError("Residual MLP 的瓶颈宽度必须为正整数。")
        self.thickness_min_nm = float(thickness_min_nm)
        self.thickness_span_nm = float(thickness_span_nm)
        # 默认 2048 保留既有 B1_XL 的结构与参数量；Stage41B 的 50M 候选
        # 仅通过该参数把每个独立 MLP block 改为 1024→瓶颈→1024。
        self.mlp_bottleneck_dim = int(mlp_bottleneck_dim)

        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        # stage1 不下采样；stage2-4 每级只下采样一次，合计三次。
        self.stage1 = self._make_stage(64, planes=64, block_count=3, stride=1)
        self.stage2 = self._make_stage(256, planes=128, block_count=4, stride=2)
        self.stage3 = self._make_stage(512, planes=256, block_count=6, stride=2)
        self.stage4 = self._make_stage(1024, planes=512, block_count=3, stride=2)

        # 每个 stage 的 GAP 与 GMP 均被拼接：2*(256+512+1024+2048)=7680。
        self.fusion = nn.Sequential(
            nn.Linear(7680, 2048),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            nn.Linear(2048, 1024),
        )
        self.hidden_blocks = nn.ModuleList(
            [
                DeepResidualMLPBlock(expansion_dim=self.mlp_bottleneck_dim, residual_scale=0.1)
                for _ in range(12)
            ]
        )
        self.expert_heads = nn.ModuleList([LayerExpertHead() for _ in range(output_dim)])
        self.global_correction = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 512),
            nn.SiLU(),
            nn.Linear(512, output_dim),
        )

    @staticmethod
    def _make_stage(in_channels: int, *, planes: int, block_count: int, stride: int) -> nn.Sequential:
        if block_count < 1:
            raise ValueError("每个 ResNet stage 至少需要一个 bottleneck block。")
        layers: list[nn.Module] = [ResNet1DBottleneck(in_channels, planes, stride=stride)]
        out_channels = planes * ResNet1DBottleneck.expansion
        for _ in range(block_count - 1):
            layers.append(ResNet1DBottleneck(out_channels, planes, stride=1))
        return nn.Sequential(*layers)

    def forward_stage_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回四个 stage 特征，供结构/shape 审计使用。"""

        _check_spectrum_input(x)
        x = self.stem(x)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        return s1, s2, s3, s4

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        """以真实一次前向的结果返回四个 stage shape，供 smoke 审计调用。"""

        s1, s2, s3, s4 = self.forward_stage_features(x)
        return {
            "stage1": tuple(s1.shape),
            "stage2": tuple(s2.shape),
            "stage3": tuple(s3.shape),
            "stage4": tuple(s4.shape),
        }

    @staticmethod
    def _gap_gmp(stage: Tensor) -> Tensor:
        average = F.adaptive_avg_pool1d(stage, output_size=1).flatten(1)
        maximum = F.adaptive_max_pool1d(stage, output_size=1).flatten(1)
        return torch.cat((average, maximum), dim=1)

    def forward_features(self, x: Tensor) -> Tensor:
        """返回经过融合和 12 个 residual MLP 后的 1024 维共享特征。"""

        stages = self.forward_stage_features(x)
        features = torch.cat([self._gap_gmp(stage) for stage in stages], dim=1)
        features = self.fusion(features)
        for block in self.hidden_blocks:
            features = block(features)
        return features

    def forward_logits(self, x: Tensor) -> Tensor:
        features = self.forward_features(x)
        expert_logits = torch.cat([head(features) for head in self.expert_heads], dim=1)
        global_logits = self.global_correction(features)
        return expert_logits + 0.1 * global_logits

    def forward_normalized(self, x: Tensor) -> Tensor:
        """返回 [0,1] 的归一化厚度，便于与归一化标签 MSE 直接比较。"""

        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回 [B,20] 的物理厚度，单位 nm。"""

        return thickness_from_logits(
            self.forward_logits(x),
            thickness_min_nm=self.thickness_min_nm,
            thickness_span_nm=self.thickness_span_nm,
        )


class B1_50M(B1LargeResNetExpertNetwork):
    """Stage41B 的正式 pilot 候选：约 49.09M 参数的 B1。

    它与 ``B1LargeResNetExpertNetwork``（即保留的 B1_XL_90M）完全共享
    ResNet-50 式 [3,4,6,3] 骨干、四级特征 shape、GAP+GMP 融合、1024 维
    共享特征、12 个**互不共享权重**的 residual MLP、20 个 expert head、
    global correction head 和 0.1 residual scale。唯一变化是每个 MLP 的
    内部线性层从 ``1024→2048→1024`` 改为 ``1024→384→1024``。

    对允许的 320/352/384 三个宽度进行参数预审计后，384 是不超过 50M 且
    最接近 50M 的唯一选择；不要在此类中再改变其它结构来追求参数量。
    """

    mlp_bottleneck_dim: Final[int] = 384

    def __init__(
        self,
        *,
        output_dim: int = 20,
        dropout: float = 0.1,
        thickness_min_nm: float = THICKNESS_MIN_NM,
        thickness_span_nm: float = THICKNESS_SPAN_NM,
    ) -> None:
        super().__init__(
            output_dim=output_dim,
            dropout=dropout,
            mlp_bottleneck_dim=self.mlp_bottleneck_dim,
            thickness_min_nm=thickness_min_nm,
            thickness_span_nm=thickness_span_nm,
        )


# B1_XL 是原 90M 实现的明确名称；原类名继续保留，避免破坏既有 smoke / 审计脚本。
B1_XL_90M = B1LargeResNetExpertNetwork


class B2InceptionDilatedResidualBlock(nn.Module):
    """B2 的五分支一维 Res-Inception block。

    输入为 ``[B, C_in, L]``，五条支路分别提取 k=3、k=7、k=5/d=2、
    k=5/d=4 和池化后的谱域模式；拼接后以 1x1 卷积融合为
    ``[B, C_out, L]``。当通道数改变时，shortcut 也用 1x1 投影，
    最终采用 ``shortcut + 0.2 * branch`` 的残差连接。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        residual_scale: float = 0.2,
    ) -> None:
        super().__init__()
        branch_channels = max(out_channels // 4, 8)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1), nn.SiLU()),
                nn.Sequential(nn.Conv1d(in_channels, branch_channels, kernel_size=7, padding=3), nn.SiLU()),
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_channels, kernel_size=5, padding=4, dilation=2),
                    nn.SiLU(),
                ),
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_channels, kernel_size=5, padding=8, dilation=4),
                    nn.SiLU(),
                ),
                nn.Sequential(
                    nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
                    nn.Conv1d(in_channels, branch_channels, kernel_size=1),
                    nn.SiLU(),
                ),
            ]
        )
        self.fuse = nn.Conv1d(branch_channels * len(self.branches), out_channels, kernel_size=1)
        self.shortcut: nn.Module = (
            nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.activation = nn.SiLU()
        self.residual_scale = float(residual_scale)

    def forward(self, x: Tensor) -> Tensor:
        shortcut = self.shortcut(x)
        branch_features = torch.cat([branch(x) for branch in self.branches], dim=1)
        branch_features = self.fuse(branch_features)
        return self.activation(shortcut + self.residual_scale * branch_features)


class B2LightResInceptionPoolBackbone(nn.Module):
    """B2 的轻量谱域编码器与四级池化聚合。

    对当前 ``[B, 2, 2048]`` 输入，stem 后为 ``[B, 24, 2048]``；前三个
    stage 在末尾各进行一次 2 倍 MaxPool，因此四级特征形状依次为
    ``[B, 32, 1024]``、``[B, 48, 512]``、``[B, 64, 256]`` 和
    ``[B, 96, 256]``。每级先经 1x1 投影到 32 通道，再按指定 bins
    自适应平均池化并拼接，得到 ``[B, 3168]``。
    """

    stem_channels: Final[int] = 24
    stage_channels: Final[tuple[int, int, int, int]] = (32, 48, 64, 96)
    stage_blocks: Final[tuple[int, int, int, int]] = (1, 2, 2, 2)
    projection_channels: Final[int] = 32
    stage_pool_bins: Final[tuple[tuple[int, ...], ...]] = (
        (16,),
        (16, 8),
        (16, 8, 4),
        (16, 8, 4, 2, 1),
    )

    def __init__(self, *, residual_scale: float = 0.2) -> None:
        super().__init__()
        c1, c2, c3, c4 = self.stage_channels
        b1, b2, b3, b4 = self.stage_blocks
        self.stem = nn.Sequential(
            nn.Conv1d(2, self.stem_channels, kernel_size=7, padding=3),
            nn.SiLU(),
        )
        self.stage1 = self._make_stage(
            self.stem_channels,
            c1,
            block_count=b1,
            residual_scale=residual_scale,
            downsample=True,
        )
        self.stage2 = self._make_stage(c1, c2, block_count=b2, residual_scale=residual_scale, downsample=True)
        self.stage3 = self._make_stage(c2, c3, block_count=b3, residual_scale=residual_scale, downsample=True)
        self.stage4 = self._make_stage(c3, c4, block_count=b4, residual_scale=residual_scale, downsample=False)
        self.stage_projections = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(channels, self.projection_channels, kernel_size=1), nn.SiLU())
                for channels in self.stage_channels
            ]
        )
        self.output_dim = self.projection_channels * sum(
            sum(pool_bins) for pool_bins in self.stage_pool_bins
        )

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        *,
        block_count: int,
        residual_scale: float,
        downsample: bool,
    ) -> nn.Sequential:
        if block_count < 1:
            raise ValueError("每个 B2 stage 至少需要一个 Res-Inception block。")
        layers: list[nn.Module] = [
            B2InceptionDilatedResidualBlock(in_channels, out_channels, residual_scale=residual_scale)
        ]
        layers.extend(
            B2InceptionDilatedResidualBlock(out_channels, out_channels, residual_scale=residual_scale)
            for _ in range(block_count - 1)
        )
        if downsample:
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward_stage_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回池化前的四级特征，便于核验每个 stage 的张量形状。"""

        x = self.stem(x)
        stage1 = self.stage1(x)
        stage2 = self.stage2(stage1)
        stage3 = self.stage3(stage2)
        stage4 = self.stage4(stage3)
        return stage1, stage2, stage3, stage4

    def forward(self, x: Tensor) -> Tensor:
        pooled_features: list[Tensor] = []
        for stage, projection, pool_bins in zip(
            self.forward_stage_features(x),
            self.stage_projections,
            self.stage_pool_bins,
        ):
            projected_stage = projection(stage)
            pooled_features.extend(
                F.adaptive_avg_pool1d(projected_stage, output_size=bin_count).flatten(1)
                for bin_count in pool_bins
            )
        return torch.cat(pooled_features, dim=1)


class B2LightMLPResidualBlock(nn.Module):
    """B2 projector 后的 256 宽残差 MLP：Linear -> LayerNorm -> SiLU。"""

    def __init__(self, hidden_dim: int = 256, residual_scale: float = 0.2) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.SiLU()
        self.residual_scale = float(residual_scale)

    def forward(self, x: Tensor) -> Tensor:
        branch = self.activation(self.norm(self.linear(x)))
        return x + self.residual_scale * branch


class B2LightResInceptionPoolNetwork(nn.Module):
    """B2 轻量 1D Res-Inception 多 stage 池化聚合厚度回归模型。

    编码器将 ``[B, 2, 2048]`` 光谱聚合为 ``[B, 3168]``；projector 按
    ``3168 -> 512 -> 256`` 变换，随后经过 6 个 256 宽、scale=0.2 的
    residual MLP，最后产生 ``[B, 20]`` logits。``forward`` 使用项目统一的
    ``thickness_from_logits``，严格将输出映射至 40--160 nm。
    """

    output_init_std: Final[float] = 1e-3

    def __init__(
        self,
        *,
        output_dim: int = 20,
        thickness_min_nm: float = THICKNESS_MIN_NM,
        thickness_span_nm: float = THICKNESS_SPAN_NM,
    ) -> None:
        super().__init__()
        if output_dim != 20:
            raise ValueError("Stage41B B2 按任务定义固定输出 20 个膜层厚度。")
        self.thickness_min_nm = float(thickness_min_nm)
        self.thickness_span_nm = float(thickness_span_nm)
        self.backbone = B2LightResInceptionPoolBackbone(residual_scale=0.2)
        self.projector = nn.Sequential(
            nn.Linear(self.backbone.output_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.hidden_blocks = nn.ModuleList(
            [B2LightMLPResidualBlock(hidden_dim=256, residual_scale=0.2) for _ in range(6)]
        )
        self.output_layer = nn.Linear(256, output_dim)
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=self.output_init_std)
        nn.init.zeros_(self.output_layer.bias)

    def forward_stage_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回四级特征，分别对应 B2 的 1024/512/256/256 谱点尺度。"""

        _check_spectrum_input(x)
        return self.backbone.forward_stage_features(x)

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        """以真实前向结果报告四个 stage 的 shape，供最小审计脚本复用。"""

        stage1, stage2, stage3, stage4 = self.forward_stage_features(x)
        return {
            "stage1": tuple(stage1.shape),
            "stage2": tuple(stage2.shape),
            "stage3": tuple(stage3.shape),
            "stage4": tuple(stage4.shape),
        }

    def forward_features(self, x: Tensor) -> Tensor:
        """返回 6 个 residual MLP 后的 ``[B, 256]`` 共享特征。"""

        _check_spectrum_input(x)
        features = self.backbone(x)
        features = self.projector(features)
        for block in self.hidden_blocks:
            features = block(features)
        return features

    def forward_logits(self, x: Tensor) -> Tensor:
        return self.output_layer(self.forward_features(x))

    def forward_normalized(self, x: Tensor) -> Tensor:
        """返回 ``[B, 20]`` 的 [0, 1] 归一化厚度。"""

        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回 ``[B, 20]`` 的物理厚度，单位为 nm。"""

        return thickness_from_logits(
            self.forward_logits(x),
            thickness_min_nm=self.thickness_min_nm,
            thickness_span_nm=self.thickness_span_nm,
        )


# 供训练脚本以更短标签引用的 B2 同义名。
class B5TopDownGatedFPNBackbone(B2LightResInceptionPoolBackbone):
    """B5：B2 的真正自顶向下门控特征金字塔。

    B2 的四级谱特征会独立投影、独立池化后拼接；因此深层的大感受野特征
    不会在池化前参与浅层局部峰谷的表示。B5 保留 B2 的所有卷积、投影、
    pooling bins 和回归头，只增加 ``P4 -> P3 -> P2 -> P1`` 的三条门控
    top-down 路径。

    三个门从零开始，并用 ``0.2 * tanh(theta)`` 限制其幅度。门为零时，
    四个 pyramid 特征严格等于 B2 的四个 lateral 投影，因此 B5 初始前向
    结果可与 B2 做逐元素一致性审计；这不是以更多容量换取效果的结构。
    """

    top_down_residual_scale: Final[float] = 0.2

    def __init__(self, *, residual_scale: float = 0.2) -> None:
        # 先完全按 B2 顺序创建卷积与投影；随后加全零门，torch.zeros 不消耗 RNG。
        super().__init__(residual_scale=residual_scale)
        self.top_down_gate_logits = nn.Parameter(torch.zeros(3))

    def bounded_top_down_gates(self) -> Tensor:
        """依次返回 P4->P3、P3->P2、P2->P1 的受限融合系数。"""

        return self.top_down_residual_scale * torch.tanh(self.top_down_gate_logits)

    @staticmethod
    def _resize_to(source: Tensor, target: Tensor) -> Tensor:
        """仅改变谱轴长度，不增加卷积、平滑层或其他可训练参数。"""

        if source.shape[-1] == target.shape[-1]:
            return source
        return F.interpolate(source, size=target.shape[-1], mode="linear", align_corners=False)

    def forward_pyramid_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回融合后的 ``(P1, P2, P3, P4)``，shape 与 B2 对应级别一致。"""

        stage1, stage2, stage3, stage4 = self.forward_stage_features(x)
        lateral1, lateral2, lateral3, lateral4 = (
            projection(stage)
            for stage, projection in zip(
                (stage1, stage2, stage3, stage4), self.stage_projections
            )
        )
        gate_43, gate_32, gate_21 = self.bounded_top_down_gates()

        # 不在相加后加激活：门为零时正好恢复 B2 的独立 lateral 特征。
        pyramid4 = lateral4
        pyramid3 = lateral3 + gate_43 * self._resize_to(pyramid4, lateral3)
        pyramid2 = lateral2 + gate_32 * self._resize_to(pyramid3, lateral2)
        pyramid1 = lateral1 + gate_21 * self._resize_to(pyramid2, lateral1)
        return pyramid1, pyramid2, pyramid3, pyramid4

    def forward(self, x: Tensor) -> Tensor:
        """沿用 B2 的 99 个 adaptive pooling bins，输出仍为 ``[B, 3168]``。"""

        pooled_features: list[Tensor] = []
        for feature_map, pool_bins in zip(
            self.forward_pyramid_features(x), self.stage_pool_bins
        ):
            pooled_features.extend(
                F.adaptive_avg_pool1d(feature_map, output_size=bin_count).flatten(1)
                for bin_count in pool_bins
            )
        return torch.cat(pooled_features, dim=1)


class B5TopDownGatedFPNNetwork(nn.Module):
    """B5：B2 + 3 个零初始化 top-down 门的受控跨尺度融合候选。

    ``[B,2,2048] -> B2 Res-Inception stages -> P4/P3/P2/P1 -> 99-bin pool``
    ``-> 3168->512->256 -> 6 个 residual MLP -> 20 个厚度。``

    除三条无参数外的插值路径与三个门外，B5 的训练目标、输出范围、主干和
    回归头均与 B2 相同：没有 BatchNorm、Dropout、逐层 expert、TMM 或物理损失。
    """

    output_init_std: Final[float] = B2LightResInceptionPoolNetwork.output_init_std

    def __init__(
        self,
        *,
        output_dim: int = 20,
        thickness_min_nm: float = THICKNESS_MIN_NM,
        thickness_span_nm: float = THICKNESS_SPAN_NM,
    ) -> None:
        super().__init__()
        if output_dim != 20:
            raise ValueError("Stage41B B5 is fixed to 20 thickness outputs.")
        self.thickness_min_nm = float(thickness_min_nm)
        self.thickness_span_nm = float(thickness_span_nm)
        # 保持 B2 的模块创建顺序，令相同随机种子下的继承权重保持一致。
        self.backbone = B5TopDownGatedFPNBackbone(residual_scale=0.2)
        self.projector = nn.Sequential(
            nn.Linear(self.backbone.output_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.hidden_blocks = nn.ModuleList(
            [B2LightMLPResidualBlock(hidden_dim=256, residual_scale=0.2) for _ in range(6)]
        )
        self.output_layer = nn.Linear(256, output_dim)
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=self.output_init_std)
        nn.init.zeros_(self.output_layer.bias)

    def forward_stage_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回未融合的 B2 stage 特征，供 shape 审计使用。"""

        _check_spectrum_input(x)
        return self.backbone.forward_stage_features(x)

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        """报告 B2 不变的四级 feature map shape 与 B5 的池化特征维度。"""

        stage1, stage2, stage3, stage4 = self.forward_stage_features(x)
        return {
            "stage1": tuple(stage1.shape),
            "stage2": tuple(stage2.shape),
            "stage3": tuple(stage3.shape),
            "stage4": tuple(stage4.shape),
            "pooled_feature": (int(stage4.shape[0]), self.backbone.output_dim),
        }

    def forward_features(self, x: Tensor) -> Tensor:
        """返回共同的 256 维回归特征；这里刻意不引入 B3 的逐层专家头。"""

        _check_spectrum_input(x)
        features = self.backbone(x)
        features = self.projector(features)
        for block in self.hidden_blocks:
            features = block(features)
        return features

    def forward_logits(self, x: Tensor) -> Tensor:
        return self.output_layer(self.forward_features(x))

    def forward_normalized(self, x: Tensor) -> Tensor:
        """返回范围为 ``[0, 1]`` 的 20 维归一化厚度。"""

        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回严格映射到 ``[40,160)`` nm 的 20 层厚度。"""

        return thickness_from_logits(
            self.forward_logits(x),
            thickness_min_nm=self.thickness_min_nm,
            thickness_span_nm=self.thickness_span_nm,
        )


class B3B0B1HybridExpertNetwork(nn.Module):
    """B3：B0 光谱编码器与轻量 B1 逐层专家解码器的受控混合模型。

    B3 隔离的研究问题是：保留 B0 的四层 Conv1d 和多尺度平均池化编码器后，
    B1 的逐层专家输出是否比 B0 的单一回归头更适合 20 层膜厚反演。

    * 编码器完全沿用 B0：``[B,2,2048] -> [B,3968]``；
    * 桥接层把 3968 维池化特征映射为 B1 解码器的 1024 维接口；
    * 解码器使用 B1_50M 的 12 个独立 ``1024 -> 384 -> 1024`` 残差 MLP、
      20 个逐层专家头和全局校正头；
    * 不使用 B1 的 ResNet-50 主干、BatchNorm 或 Dropout，避免把实时
      microbatch=8 的 BN 统计和正则化差异混入 B0--B3 的比较。

    这是一种轻量化 B1 解码器，而不是重新命名 B2。输出仍严格映射至
    冻结 Stage41B 的 40--160 nm 厚度范围。
    """

    def __init__(
        self,
        *,
        output_dim: int = 20,
        thickness_min_nm: float = THICKNESS_MIN_NM,
        thickness_span_nm: float = THICKNESS_SPAN_NM,
    ) -> None:
        super().__init__()
        if output_dim != 20:
            raise ValueError("Stage41B B3 按任务定义固定输出 20 个独立膜层厚度。")
        self.thickness_min_nm = float(thickness_min_nm)
        self.thickness_span_nm = float(thickness_span_nm)

        # B0 编码器不作结构修改：四次 Conv1d 与 16/8/4/2/1-bin 池化输出 [B,3968]。
        self.encoder = TeammateMultiScaleConvBackbone()
        # 直接接入 B1 解码器所需的 1024 维接口；不再引入 B1 的 ResNet-50 主干。
        self.bridge = nn.Sequential(
            nn.Linear(self.encoder.output_dim, 1024),
            nn.SiLU(),
        )
        # 12 个 block 不共享权重，瓶颈宽度 384 与 B1_50M 一致。
        self.hidden_blocks = nn.ModuleList(
            [DeepResidualMLPBlock(hidden_dim=1024, expansion_dim=384, residual_scale=0.1) for _ in range(12)]
        )
        # B1 的逐层专家机制：各层拥有独立小回归头，共享前面的光谱特征。
        self.expert_heads = nn.ModuleList([LayerExpertHead(feature_dim=1024, hidden_dim=256) for _ in range(output_dim)])
        self.global_correction = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 512),
            nn.SiLU(),
            nn.Linear(512, output_dim),
        )

    def encoder_stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        """返回 B0 编码器每次池化后的真实形状，供 B3 smoke 审计。"""

        _check_spectrum_input(x)
        # features 的固定顺序是 Conv/SiLU/Pool 重复三次，最后为 Conv/SiLU。
        layers = self.encoder.features
        x = layers[2](layers[1](layers[0](x)))
        stage1 = x
        x = layers[5](layers[4](layers[3](x)))
        stage2 = x
        x = layers[8](layers[7](layers[6](x)))
        stage3 = x
        stage4 = layers[10](layers[9](x))
        return {
            "conv_pool1": tuple(stage1.shape),
            "conv_pool2": tuple(stage2.shape),
            "conv_pool3": tuple(stage3.shape),
            "conv4": tuple(stage4.shape),
            "multiscale_pool": (int(stage4.shape[0]), self.encoder.output_dim),
        }

    # 与 B2 同名，方便复用候选审计脚本；这里是 B0 的四级卷积编码特征。
    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        return self.encoder_stage_shapes(x)

    def forward_features(self, x: Tensor) -> Tensor:
        """输出经过 B0 编码、桥接和 12 个 B1 残差 MLP 后的 [B,1024] 特征。"""

        _check_spectrum_input(x)
        features = self.bridge(self.encoder(x))
        for block in self.hidden_blocks:
            features = block(features)
        return features

    def forward_logits(self, x: Tensor) -> Tensor:
        features = self.forward_features(x)
        expert_logits = torch.cat([head(features) for head in self.expert_heads], dim=1)
        # 与 B1 相同：专家预测为主体，global head 只提供 0.1 倍小修正。
        return expert_logits + 0.1 * self.global_correction(features)

    def forward_normalized(self, x: Tensor) -> Tensor:
        """返回 [0,1] 归一化厚度，供监督 MSE 审计使用。"""

        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        """返回 [B,20] 物理厚度，单位 nm。"""

        return thickness_from_logits(
            self.forward_logits(x),
            thickness_min_nm=self.thickness_min_nm,
            thickness_span_nm=self.thickness_span_nm,
        )


# 供训练脚本以更短标签引用的 B2/B3 同义名。
@dataclass(frozen=True)
class B4ScaleConfig:
    """B4 中唯一允许变化的 CNN/FPN 与回归头宽深配置。

    三个候选共享 B2 的五分支 Res-Inception block、四级多尺度池化、输入/输出
    映射和纯厚度监督任务，因此可以分离宽度、深度和二者中等组合的影响。
    """

    name: str
    stem_channels: int
    stage_channels: tuple[int, int, int, int]
    stage_blocks: tuple[int, int, int, int]
    projection_channels: int
    projector_hidden_dim: int
    regression_hidden_dim: int
    regression_blocks: int
    residual_scale: float


# 不将 2.36M 的 B2 直接跳到约 20M 的大模型。三个结构构成以 B2 为第四格
# 的 2×2 阶梯：分别测宽度、深度和二者组合；回归 MLP 不随 CNN 加宽而变大。
B4_SCALE_CONFIGS: Final[dict[str, B4ScaleConfig]] = {
    # 仅加宽：block 数和 B2 相同，测试谱形特征通道是否是主要瓶颈。
    "b4_width": B4ScaleConfig(
        name="B4_width_only",
        stem_channels=32,
        stage_channels=(48, 72, 112, 160),
        stage_blocks=(1, 2, 2, 2),
        projection_channels=40,
        projector_hidden_dim=512,
        regression_hidden_dim=256,
        regression_blocks=6,
        residual_scale=0.2,
    ),
    # 仅加深：保持 B2 宽度和回归头，测试更多非线性组合是否有益。
    "b4_depth": B4ScaleConfig(
        name="B4_depth_only",
        stem_channels=24,
        stage_channels=(32, 48, 64, 96),
        stage_blocks=(1, 2, 3, 3),
        projection_channels=32,
        projector_hidden_dim=512,
        regression_hidden_dim=256,
        regression_blocks=6,
        residual_scale=0.2,
    ),
    # 宽度+深度：只在宽度候选出现有效信号后才进入 50 epoch pilot。
    # 仍保留 B2 的 512->256 小回归头，不复制队友约 20M 的大模型。
    "b4_width_depth": B4ScaleConfig(
        name="B4_width_depth",
        stem_channels=32,
        stage_channels=(48, 72, 112, 160),
        stage_blocks=(1, 2, 3, 3),
        projection_channels=40,
        projector_hidden_dim=512,
        regression_hidden_dim=256,
        regression_blocks=6,
        residual_scale=0.2,
    ),
}


def get_b4_scale_config(variant: str) -> B4ScaleConfig:
    """按稳定的 B4 标签取配置，避免训练脚本私自改动结构超参数。"""

    normalized = variant.strip().lower()
    try:
        return B4_SCALE_CONFIGS[normalized]
    except KeyError as error:
        choices = ", ".join(B4_SCALE_CONFIGS)
        raise ValueError(f"Unknown B4 variant {variant!r}; choose one of {choices}.") from error


class B4ScalableResInceptionPoolBackbone(nn.Module):
    """B2 多尺度骨干的可审计宽度/深度版本。

    不改变五个卷积分支、三个 Pool/2 位置或每级池化 bin；因此 B4 屏幕实验
    只归因于配置表中的宽度和 block 数，不会悄悄换掉特征机制。
    """

    stage_pool_bins: Final[tuple[tuple[int, ...], ...]] = B2LightResInceptionPoolBackbone.stage_pool_bins

    def __init__(self, config: B4ScaleConfig) -> None:
        super().__init__()
        self.config = config
        c1, c2, c3, c4 = config.stage_channels
        b1, b2, b3, b4 = config.stage_blocks
        self.stem = nn.Sequential(
            nn.Conv1d(2, config.stem_channels, kernel_size=7, padding=3),
            nn.SiLU(),
        )
        self.stage1 = self._make_stage(config.stem_channels, c1, b1, config.residual_scale, downsample=True)
        self.stage2 = self._make_stage(c1, c2, b2, config.residual_scale, downsample=True)
        self.stage3 = self._make_stage(c2, c3, b3, config.residual_scale, downsample=True)
        self.stage4 = self._make_stage(c3, c4, b4, config.residual_scale, downsample=False)
        self.stage_projections = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(channels, config.projection_channels, kernel_size=1), nn.SiLU())
                for channels in config.stage_channels
            ]
        )
        self.output_dim = config.projection_channels * sum(sum(pool_bins) for pool_bins in self.stage_pool_bins)

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        block_count: int,
        residual_scale: float,
        *,
        downsample: bool,
    ) -> nn.Sequential:
        if block_count < 1:
            raise ValueError("Each B4 stage needs at least one Res-Inception block.")
        layers: list[nn.Module] = [
            B2InceptionDilatedResidualBlock(in_channels, out_channels, residual_scale=residual_scale)
        ]
        layers.extend(
            B2InceptionDilatedResidualBlock(out_channels, out_channels, residual_scale=residual_scale)
            for _ in range(block_count - 1)
        )
        if downsample:
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward_stage_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self.stem(x)
        stage1 = self.stage1(x)
        stage2 = self.stage2(stage1)
        stage3 = self.stage3(stage2)
        stage4 = self.stage4(stage3)
        return stage1, stage2, stage3, stage4

    def forward(self, x: Tensor) -> Tensor:
        pooled_features: list[Tensor] = []
        for stage, projection, pool_bins in zip(
            self.forward_stage_features(x), self.stage_projections, self.stage_pool_bins
        ):
            projected_stage = projection(stage)
            pooled_features.extend(
                F.adaptive_avg_pool1d(projected_stage, output_size=bin_count).flatten(1)
                for bin_count in pool_bins
            )
        return torch.cat(pooled_features, dim=1)


class B4ScaledResInceptionPoolNetwork(nn.Module):
    """B4：以 B2 为基线的受控 CNN/FPN 宽度、深度结构筛选网络。

    输出仍为 20 个独立厚度并严格映射到 [40, 160) nm。没有 BatchNorm、
    Dropout、TMM、物理损失或逐层专家头，以免和 B0/B2 基线协议混淆。
    """

    output_init_std: Final[float] = 1e-3

    def __init__(
        self,
        variant: str,
        *,
        output_dim: int = 20,
        thickness_min_nm: float = THICKNESS_MIN_NM,
        thickness_span_nm: float = THICKNESS_SPAN_NM,
    ) -> None:
        super().__init__()
        if output_dim != 20:
            raise ValueError("Stage41B B4 is fixed to 20 independent thickness outputs.")
        self.config = get_b4_scale_config(variant)
        self.variant = variant.strip().lower()
        self.thickness_min_nm = float(thickness_min_nm)
        self.thickness_span_nm = float(thickness_span_nm)
        self.backbone = B4ScalableResInceptionPoolBackbone(self.config)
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
                B2LightMLPResidualBlock(
                    hidden_dim=self.config.regression_hidden_dim,
                    residual_scale=self.config.residual_scale,
                )
                for _ in range(self.config.regression_blocks)
            ]
        )
        self.output_layer = nn.Linear(self.config.regression_hidden_dim, output_dim)
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=self.output_init_std)
        nn.init.zeros_(self.output_layer.bias)

    def forward_stage_features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        _check_spectrum_input(x)
        return self.backbone.forward_stage_features(x)

    def stage_shapes(self, x: Tensor) -> dict[str, tuple[int, ...]]:
        stage1, stage2, stage3, stage4 = self.forward_stage_features(x)
        return {
            "stage1": tuple(stage1.shape),
            "stage2": tuple(stage2.shape),
            "stage3": tuple(stage3.shape),
            "stage4": tuple(stage4.shape),
            "pooled_feature": (int(stage4.shape[0]), self.backbone.output_dim),
        }

    def forward_features(self, x: Tensor) -> Tensor:
        _check_spectrum_input(x)
        features = self.projector(self.backbone(x))
        for block in self.hidden_blocks:
            features = block(features)
        return features

    def forward_logits(self, x: Tensor) -> Tensor:
        return self.output_layer(self.forward_features(x))

    def forward_normalized(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.forward_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        return thickness_from_logits(
            self.forward_logits(x),
            thickness_min_nm=self.thickness_min_nm,
            thickness_span_nm=self.thickness_span_nm,
        )


B2LightResInception = B2LightResInceptionPoolNetwork
B3B0B1HybridExpert = B3B0B1HybridExpertNetwork


# 语义清晰的别名，供 Stage41B 训练脚本通过模型标签构建。
TeammateCNNV2Large = B0TeammateCNNV2Large
LargeResNetExpertNetwork = B1LargeResNetExpertNetwork
LargeResNetExpert = B1LargeResNetExpertNetwork


def build_stage41b_model(model_name: str, *, dropout: float = 0.1) -> nn.Module:
    """按 Stage41B 的 B0/B1/B2 标签构建模型，不引入跨项目运行时依赖。"""

    normalized_name = model_name.strip().lower()
    if normalized_name in {"b0", "teammate_cnn_v2_large", "cnn_v2_large"}:
        return B0TeammateCNNV2Large()
    if normalized_name in {"b1", "large_resnet_expert", "resnet_expert"}:
        return B1LargeResNetExpertNetwork(dropout=dropout)
    if normalized_name in {"b1_50m", "b1-50m", "resnet_expert_50m"}:
        return B1_50M(dropout=dropout)
    if normalized_name in {"b2", "light_res_inception", "light_res_inception_pool"}:
        return B2LightResInceptionPoolNetwork()
    if normalized_name in {"b5", "b5_tdgf", "gated_true_fpn", "top_down_gated_fpn"}:
        return B5TopDownGatedFPNNetwork()
    if normalized_name in {"b3", "b0_b1_hybrid", "hybrid_expert"}:
        return B3B0B1HybridExpertNetwork()
    if normalized_name in B4_SCALE_CONFIGS:
        return B4ScaledResInceptionPoolNetwork(normalized_name)
    raise ValueError(f"未知的 Stage41B 模型名称：{model_name!r}。可用值为 B0、B1、B2、B3 或 B4 配置。")


def count_trainable_parameters(model: nn.Module) -> int:
    """返回所有 ``requires_grad=True`` 参数元素总数，供参数审计复用。"""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


__all__ = [
    "B0TeammateCNNV2Large",
    "B1_50M",
    "B1_XL_90M",
    "B1LargeResNetExpertNetwork",
    "B2InceptionDilatedResidualBlock",
    "B2LightMLPResidualBlock",
    "B2LightResInception",
    "B2LightResInceptionPoolBackbone",
    "B2LightResInceptionPoolNetwork",
    "B5TopDownGatedFPNBackbone",
    "B5TopDownGatedFPNNetwork",
    "B4ScaleConfig",
    "B4_SCALE_CONFIGS",
    "B4ScalableResInceptionPoolBackbone",
    "B4ScaledResInceptionPoolNetwork",
    "B3B0B1HybridExpert",
    "B3B0B1HybridExpertNetwork",
    "LargeResNetExpert",
    "LargeResNetExpertNetwork",
    "TeammateCNNV2Large",
    "TeammateMLPResidualBlock",
    "TeammateMultiScaleConvBackbone",
    "ResNet1DBottleneck",
    "DeepResidualMLPBlock",
    "LayerExpertHead",
    "THICKNESS_MIN_NM",
    "THICKNESS_SPAN_NM",
    "build_stage41b_model",
    "count_trainable_parameters",
    "get_b4_scale_config",
    "thickness_from_logits",
]
