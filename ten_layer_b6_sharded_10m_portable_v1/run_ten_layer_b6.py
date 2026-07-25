"""10 层 SiO2/TiO2 交替膜厚反演 — B6-LR, 10M 训练集。

膜系: Air / SiO2 / TiO2 / SiO2 / TiO2 / SiO2 / TiO2 / SiO2 / TiO2 / SiO2 / TiO2 / Si
十个厚度独立均匀采样于 [40, 160) nm；输入 400--900 nm、2048 点反射率 + 归一化波长。
训练只有归一化厚度 MSE，不含 TMM 物理损失。
使用 B6 门控 FPN + cosine warmup LR，复用五层实验的全部基础设施。

用法:
    python run_ten_layer_b6.py [--epochs 10] [--train-size 10000000] ...
"""

from __future__ import annotations

import sys
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
# 0. 确定 10 层实验的全局常量，然后 monkey-patch 基础设施模块
# ═══════════════════════════════════════════════════════════════

TEN_LAYERS = 10
# 双层材料交替: SiO2/TiO2 重复 5 次 = 10 层
TEN_LAYER_MATERIALS = ("SiO2", "TiO2") * 5

PACKAGE_ROOT = Path(__file__).resolve().parent
MATERIAL_DIR = PACKAGE_ROOT / "materials"

# 覆写 run_five_layer_b4w 中的模块级常量（必须在任何函数调用之前完成）
import run_five_layer_b4w as _rt

_rt.PACKAGE_ROOT = PACKAGE_ROOT
_rt.CODE_VERSION = "ten-layer-b6-lr-portable-v1"
_rt.LAYERS = TEN_LAYERS
_rt.LAYER_MATERIALS = TEN_LAYER_MATERIALS
_rt.THICKNESS_MAX_NM = _rt.THICKNESS_MIN_NM + _rt.THICKNESS_SPAN_NM

# 模型注册表：所有 output_dim 改为 10
from b4w_model import FiveLayerB4W, FiveLayerB4WGatedFPN, FiveLayerB4WGatedFPNPerLayer


def _make_b4w_10():
    return FiveLayerB4W(output_dim=TEN_LAYERS)


def _make_b6_10():
    return FiveLayerB4WGatedFPN(output_dim=TEN_LAYERS)


def _make_b7_10():
    return FiveLayerB4WGatedFPNPerLayer(output_dim=TEN_LAYERS)


_rt.MODEL_BUILDERS = {
    "b4w": _make_b4w_10,
    "b6_gated_fpn": _make_b6_10,
    "b7_per_layer": _make_b7_10,
}
_rt.MODEL_LABELS = {
    "b4w": "B4-W 多尺度池化 CNN (10 layers)",
    "b6_gated_fpn": "B6 零初始化门控 FPN CNN (10 layers)",
    "b7_per_layer": "B7 逐层条件残差解码器 (10 layers)",
}
_rt.MODEL_DESCRIPTIONS = {
    "b4w": "10 层 B4-W 基线。",
    "b6_gated_fpn": "10 层 B6 门控 FPN。",
    "b7_per_layer": "10 层 B7 逐层校正。",
}

# 修复 expected_cache_manifest 中对 LAYER_MATERIALS 的引用：
# 它在 run_five_layer_b4w.py 中是模块级函数，引用的是模块级常量，
# 我们已经在上面覆写了 _rt.LAYER_MATERIALS，所以无需额外处理。
# 但 cache_is_valid 比较协议时会用到，必须确保材料文件一致（它们就是一致的，
# 因为 10 层用的还是同样的 SiO2.txt / TiO2-Rutile.txt / Si.txt）。

# ═══════════════════════════════════════════════════════════════
# 1. 命令行入口（复用原脚本的解析器和 main）
# ═══════════════════════════════════════════════════════════════

def _patch_argparse_defaults():
    """调整 argparse 默认值适配 10 层 / 10M 实验。"""
    parser = _rt.build_parser()
    # 修改默认值
    for action in parser._actions:
        if action.dest == "cache_train_size":
            action.default = 10_000_000
        elif action.dest == "train_size":
            action.default = 10_000_000
        elif action.dest == "epochs":
            action.default = 10
        elif action.dest == "microbatch":
            action.default = 256
        elif action.dest == "accumulation":
            action.default = 2
        elif action.dest == "eval_batch":
            action.default = 1024
        elif action.dest == "generation_batch":
            action.default = 4096
        elif action.dest == "learning_rate":
            action.default = 1e-3
        elif action.dest == "lr_schedule" and not hasattr(action, 'default'):
            pass  # keep existing
    return parser


def _patch_cache_dir(args):
    """为 10 层实验生成独立的缓存和结果目录。"""
    if args.cache_dir is None:
        args.cache_dir = str(PACKAGE_ROOT.parent / "five_layer_40_160_portable" / "data_cache_10layer_v1_10M")
    if args.results_dir is None:
        model_short = args.model.replace("_", "")
        args.results_dir = str(PACKAGE_ROOT / "results" / f"ten_{model_short}_10M_seed{args.seed}_ep{args.epochs}")


# ═══════════════════════════════════════════════════════════════
# 2. 主入口
# ═══════════════════════════════════════════════════════════════

def _has_arg(name: str) -> bool:
    return any(i < len(sys.argv) - 1 and sys.argv[i] == name for i in range(len(sys.argv)))


if __name__ == "__main__":
    print("=" * 70)
    print("10 层 SiO2/TiO2 交替膜厚反演 — B6-LR + 10M 训练集")
    print(f"膜系: Air / {' / '.join(TEN_LAYER_MATERIALS)} / Si")
    print(f"输出维度: {TEN_LAYERS}")
    print("=" * 70)

    # 注入 10 层默认参数到 sys.argv（main 内部会重新解析）
    # 仅在用户未显式指定时注入

    if not _has_arg("--model"):
        sys.argv.insert(1, "--model")
        sys.argv.insert(2, "b6_gated_fpn")
        print("默认: --model b6_gated_fpn")

    if not _has_arg("--lr-schedule"):
        sys.argv.insert(1, "--lr-schedule")
        sys.argv.insert(2, "cosine_warmup")
        print("默认: --lr-schedule cosine_warmup")

    if not _has_arg("--cache-train-size"):
        sys.argv.insert(1, "--cache-train-size")
        sys.argv.insert(2, "10000000")
        print("默认: --cache-train-size 10000000 (10M)")

    if not _has_arg("--train-size"):
        sys.argv.insert(1, "--train-size")
        sys.argv.insert(2, "10000000")
        print("默认: --train-size 10000000 (10M)")

    if not _has_arg("--epochs"):
        sys.argv.insert(1, "--epochs")
        sys.argv.insert(2, "10")
        print("默认: --epochs 10")

    if not _has_arg("--microbatch"):
        sys.argv.insert(1, "--microbatch")
        sys.argv.insert(2, "256")

    if not _has_arg("--accumulation"):
        sys.argv.insert(1, "--accumulation")
        sys.argv.insert(2, "2")

    if not _has_arg("--eval-batch"):
        sys.argv.insert(1, "--eval-batch")
        sys.argv.insert(2, "1024")

    if not _has_arg("--generation-batch"):
        sys.argv.insert(1, "--generation-batch")
        sys.argv.insert(2, "4096")

    # Smoke 模式覆盖
    is_smoke = _has_arg("--smoke")

    if not _has_arg("--cache-dir"):
        if is_smoke:
            cache_default = str(PACKAGE_ROOT / "_smoke_cache_10layer")
        else:
            cache_default = str(PACKAGE_ROOT / "data_cache_10layer_v1_10M")
        sys.argv.insert(1, "--cache-dir")
        sys.argv.insert(2, cache_default)

    if not _has_arg("--results-dir"):
        if is_smoke:
            results_default = str(PACKAGE_ROOT / "_smoke_results_10layer")
        else:
            # 用临时解析获取 seed
            results_default = str(PACKAGE_ROOT / "results" / "ten_b6gated_fpn_10M_seed5101_ep10")
        sys.argv.insert(1, "--results-dir")
        sys.argv.insert(2, results_default)

    if is_smoke:
        if not _has_arg("--reset-cache"):
            sys.argv.insert(1, "--reset-cache")
        print(">>> SMOKE MODE <<<")

    # 调用原 main，它会重新解析 sys.argv
    _rt.main()
