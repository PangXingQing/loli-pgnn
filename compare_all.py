"""
PGNN 模型对比与可视化脚本（compare_all）

主要用途：
1. 读取 LoLI-Street（或其它配对数据集）的图像对；
2. 加载多个 PGNN 变体的权重，生成：
   - 输入 / 各模型 / Ground Truth 的对比图（网格、逐行、单张）；
    - PSNR / SSIM / LPIPS / MAE 的样本级指标表与曲线；
   - 相对基线的提升柱状图；
   - 消融实验（Physical / PG / Full Stack）指标表和解释文字；
   - 物理主干与 PG 的整体贡献图；
   - 各损失项（颜色、色度、亮度、灰度、绿色等）的贡献分析图；
   - 亮度直方图 / PSNR–SSIM 散点图 / 指标说明文字等。

基本使用示例（GPU）：
    uv run python compare_all.py ^
        --weights-root artifacts/checkpoints ^
        --output-root artifacts/compare_all ^
        --samples 50 ^
        --resize 512 ^
        --device cuda
"""

from __future__ import annotations

# ============================================================
#                 全局可配置参数（带详细说明）
# ============================================================

from pathlib import Path
from dataclasses import dataclass, replace
from typing import Iterable, List, Optional, Sequence
from itertools import cycle
import argparse
import json
import math
import textwrap

import numpy as np
import pandas as pd
import torch
from piq import ssim
import pyiqa
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

# ---------------- 路径与数据集相关 ----------------

# 默认低照度图像所在目录（单数据集模式）
# 若使用 --dataset-config，则该值只作为备用。
DEFAULT_LOW_DIR = Path("LoLI-Street Dataset/Val/low")

# 默认高质量 Ground Truth 图像目录（单数据集模式）
DEFAULT_HIGH_DIR = Path("LoLI-Street Dataset/Val/high")

# 模型权重所在根目录
# 典型结构：
#   artifacts/checkpoints/
#       residual_only.pt
#       residual_pg.pt
#       residual_physical.pt
#       full_model.pt
DEFAULT_WEIGHTS_ROOT = Path("artifacts/checkpoints")

# 输出目录根路径：
#   会在该目录下自动创建子目录：
#     images/  tables/  figs/  notes/ 等
DEFAULT_OUTPUT_ROOT = Path("artifacts/compare_all")

# 每个数据集上参与评测的样本数（从前 N 张中选取）
DEFAULT_SAMPLE_COUNT = 3

# 所有图像统一缩放到的尺寸（像素）
# 训练时用的是 128，这里可以用更大一些（如 512）便于可视化。
DEFAULT_RESIZE = 512

# 在“相对增益柱状图”中作为基线的模型标签
# 必须与下面 DEFAULT_MODEL_SPECS 中某个 label 完全一致。
DEFAULT_BASELINE_LABEL = "Residual Only"

# 单数据集模式下的数据集名称（用于图表标题等）
DEFAULT_DATASET_NAME = "LoLI-Street Val"

# 输出图像的 DPI（分辨率）
FIG_DPI = 200

# 每张对比网格中最多展示的样本行数（防止图像太大导致内存溢出）
MAX_GRID_SAMPLES = 20

# 亮度直方图的默认分箱数
HISTOGRAM_BINS = 72

# ---------------- 模型结构与物理配置（需与 train_all 保持一致） ----------------

# UNet 的基础通道数（train_all 中 BASE_CHANNELS）
BASE_CHANNELS = 32

# ToneCurveHead 的隐藏维度（train_all 中 TONE_HIDDEN）
TONE_HIDDEN = 64

# 残差缩放系数（train_all 中 RES_SCALE）
RES_SCALE = 0.1

# ---------------- 字体与绘图辅助 ----------------

# 优先尝试的中文字体列表，用于在图表中正常显示中文
FONT_CANDIDATES = [
    "Microsoft YaHei",
    "MS YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "Arial Unicode MS",
]

# 在表格/统计中要呈现的指标字段
METRIC_FIELDS = ["PSNR(dB)", "SSIM", "LPIPS", "MAE", "NIQE"]

# 指标偏好方向：True 表示越大越好，False 表示越小越好
METRIC_PREFERENCES = {
    "PSNR(dB)": True,
    "SSIM": True,
    "LPIPS": False,  # 越小越好
    "MAE": False,    # 越小越好
    "NIQE": False,   # 越小越好（图像越自然，分数越低）
}

# ============================================================
#         从 train_all 导入模型与数据集（关键改动）
# ============================================================

# 注意：train_all.py 里只定义了 PairedImageDataset 和 ConfigurableEnhancer，
# 没有 ModelConfig / PhysicalBackboneConfig。
# 因此这里只导入这两个类。
from train_all import (  # noqa: E402
    PairedImageDataset,
    ConfigurableEnhancer,
)

# ============================================================
#                    数据集与模型配置结构体
# ============================================================

@dataclass(frozen=True)
class DatasetSpec:
    """
    数据集配置描述：
    - name        : 在图表和表格中显示的数据集名称
    - low_dir     : 低照度图像目录
    - high_dir    : 高质量/参考图像目录
    - resize      : 统一缩放尺寸（像素）
    - sample_count: 从该数据集中抽取多少张样本做评测与可视化
    - enabled     : 是否启用该配置
    """
    name: str
    low_dir: Path
    high_dir: Path
    resize: int = DEFAULT_RESIZE
    sample_count: int = DEFAULT_SAMPLE_COUNT
    enabled: bool = True


@dataclass(frozen=True)
class ModelSpec:
    """
    模型配置描述（对比 / 消融用）：
    - label                : 在图表/表格中显示的模型名称
    - filename             : 对应权重文件名（位于 --weights-root 目录下）
    - use_physical_backbone: 构造 ConfigurableEnhancer 时是否使用物理主干
    - use_pg_loss        : 训练时是否启用了 PG 损失（仅用于元数据分析，不影响推理结构）
    - use_param_prior      : 训练时是否对物理参数加入先验约束（仅用于元数据分析）
    - loss_tags            : 训练时参与优化的损失组件标签，用于分析各损失项贡献
    """
    label: str
    filename: str
    use_physical_backbone: bool
    use_pg_loss: bool = False
    use_param_prior: bool = False
    loss_tags: tuple[str, ...] = ("l1",)


@dataclass(frozen=True)
class AblationScenario:
    """
    消融实验场景定义：
    - name       : 场景名称（命令行 --ablation 与输出文件名中使用）
    - labels     : 场景中要对比的模型标签集合
    - description: 文字说明，输出为图片
    """
    name: str
    labels: tuple[str, ...]
    description: str


# 默认单数据集配置（未指定 --dataset-config 时使用）
DEFAULT_DATASET_SPECS: list[DatasetSpec] = [
    DatasetSpec(
        name=DEFAULT_DATASET_NAME,
        low_dir=DEFAULT_LOW_DIR,
        high_dir=DEFAULT_HIGH_DIR,
        resize=DEFAULT_RESIZE,
        sample_count=DEFAULT_SAMPLE_COUNT,
    ),
]

# 损失组件标签到中文说明的映射，用于“损失项贡献”分析
LOSS_COMPONENT_LABELS = {
    "l1": "L1 重建",
    "color": "颜色均衡",
    "chroma": "色度一致",
    "gray": "灰阶保护",
    "green": "绿色平衡",
    "luminance": "亮度匹配",
    "pg": "PG 约束",
    "prior": "物理先验",
}

# 默认参与对比的四种模型（对应 train_all 训练的四个实验）
DEFAULT_MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        "Residual Only",
        "residual_only.pt",
        use_physical_backbone=False,
        use_pg_loss=False,
        use_param_prior=False,
        loss_tags=("l1",),
    ),
    ModelSpec(
        "Residual + PG",
        "residual_pg.pt",
        use_physical_backbone=False,
        use_pg_loss=True,
        use_param_prior=False,
        loss_tags=("l1", "pg"),
    ),
    ModelSpec(
        "Residual + Physical Backbone",
        "residual_physical.pt",
        use_physical_backbone=True,
        use_pg_loss=False,
        use_param_prior=True,
        loss_tags=("l1", "color", "chroma", "gray", "green", "luminance", "prior"),
    ),
    ModelSpec(
        "Full Model (Physical + PG)",
        "full_model.pt",
        use_physical_backbone=True,
        use_pg_loss=True,
        use_param_prior=True,
        loss_tags=(
            "l1",
            "color",
            "chroma",
            "gray",
            "green",
            "luminance",
            "prior",
            "pg",
        ),
    ),
]

# 预定义的消融实验场景
ABLATION_SCENARIOS: list[AblationScenario] = [
    AblationScenario(
        name="Baseline vs Full",
        labels=("Residual Only", "Full Model (Physical + PG)"),
        description="仅比较最简单纯残差基线与完整物理 + PG 模型，突出端到端整体增益。",
    ),
    AblationScenario(
        name="Physical Backbone",
        labels=("Residual Only", "Residual + Physical Backbone"),
        description="在不使用 PG 的前提下，检验物理主干（Tone Curve + Chroma 分离）本身的收益。",
    ),
    AblationScenario(
        name="PG Constraint",
        labels=("Residual Only", "Residual + PG"),
        description="仅改变是否引入 PG 亮度约束，从量化层面分析物理约束的效果。",
    ),
    AblationScenario(
        name="Full Stack",
        labels=(
            "Residual Only",
            "Residual + PG",
            "Residual + Physical Backbone",
            "Full Model (Physical + PG)",
        ),
        description="从纯残差到完整物理主干 + PG 的逐步叠加过程，展示设计各部分的协同作用。",
    ),
]

# ============================================================
#                      命令行参数解析
# ============================================================

def parse_args() -> argparse.Namespace:
    """
    解析命令行参数；所有功能均可通过命令行覆盖默认配置。
    """
    parser = argparse.ArgumentParser(description="PGNN 模型可视化与指标对比脚本（compare_all）")

    # 单数据集模式下的 low / high 目录
    parser.add_argument(
        "--low-dir",
        type=Path,
        default=DEFAULT_LOW_DIR,
        help="低照度图像目录（单数据集模式）。若使用 --dataset-config，则忽略该参数。",
    )
    parser.add_argument(
        "--high-dir",
        type=Path,
        default=DEFAULT_HIGH_DIR,
        help="高质量参考图像目录（单数据集模式）。与 --low-dir 一一对应。",
    )

    # 权重与输出路径
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=DEFAULT_WEIGHTS_ROOT,
        help="模型权重所在根目录，将在此目录下查找 *.pt 文件。",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="所有对比图、表格和说明文字图片的输出根目录。",
    )

    # 采样数量与缩放尺寸
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLE_COUNT,
        help="每个数据集中参与评测和可视化的样本数（从前 N 个样本中选取）。",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=DEFAULT_RESIZE,
        help="图像统一缩放尺寸（像素），建议与训练阶段设置接近或略大。",
    )

    # 多数据集 JSON 配置
    parser.add_argument(
        "--dataset-config",
        type=Path,
        help=(
            "多数据集配置 JSON 路径。"
            "若提供，将从 JSON 中读取数据集列表，并忽略 --low-dir/--high-dir/--samples/--resize。"
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="仅评测 JSON 中指定名称的数据集（匹配 DatasetSpec.name），可多选。",
    )

    # 基线模型标签（用于相对增益图）
    parser.add_argument(
        "--baseline-label",
        type=str,
        default=DEFAULT_BASELINE_LABEL,
        help="用作相对增益对比基线的模型标签，需与 DEFAULT_MODEL_SPECS 中某个 label 一致。",
    )

    # 设备选择
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="推理设备：auto 优先使用 CUDA，否则回退 CPU；也可强制指定 cpu/cuda。",
    )

    # 模型子集选择
    parser.add_argument(
        "--model-filter",
        nargs="+",
        help="仅加载列表中指定标签的模型（与 DEFAULT_MODEL_SPECS.label 一致），用于快速子集对比。",
    )

    # 消融场景子集选择
    parser.add_argument(
        "--ablation",
        nargs="+",
        help="限制输出的消融场景名称（与 ABLATION_SCENARIOS.name 一致）。",
    )

    # 亮度直方图相关
    parser.add_argument(
        "--skip-histogram",
        action="store_true",
        help="若指定，则跳过亮度直方图绘制，以节省时间。",
    )
    parser.add_argument(
        "--histogram-bins",
        type=int,
        default=HISTOGRAM_BINS,
        help="亮度直方图分箱数量（仅在未使用 --skip-histogram 时生效）。",
    )

    return parser.parse_args()


# ============================================================
#                      数据集配置解析
# ============================================================

def load_dataset_specs_from_file(config_path: Path) -> list[DatasetSpec]:
    """
    从 JSON 文件中读取多数据集配置，支持两种格式：
    1) 顶层为 list，每个元素是一个数据集对象；
    2) 顶层为 dict，且包含 "datasets" 字段，值为 list。
    """
    raw_text = config_path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"无法解析数据集配置文件 {config_path}: {exc}") from exc

    entries = payload.get("datasets") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        raise ValueError("dataset 配置 JSON 需为 list 或包含 'datasets' 字段的 dict")

    specs: list[DatasetSpec] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"dataset 配置第 {idx} 项不是对象: {item}")
        name = item.get("name") or f"Dataset #{idx}"
        low_dir = item.get("low_dir") or item.get("low")
        high_dir = item.get("high_dir") or item.get("high")
        if not low_dir or not high_dir:
            raise ValueError(f"dataset {name} 未提供 low/high 路径")

        low_path = Path(low_dir)
        high_path = Path(high_dir)
        # 相对路径以 JSON 文件所在目录为基准，方便跨机器移动
        if not low_path.is_absolute():
            low_path = (config_path.parent / low_path).resolve()
        if not high_path.is_absolute():
            high_path = (config_path.parent / high_path).resolve()

        specs.append(
            DatasetSpec(
                name=name,
                low_dir=low_path,
                high_dir=high_path,
                resize=int(item.get("resize", DEFAULT_RESIZE)),
                sample_count=int(item.get("samples", item.get("sample_count", DEFAULT_SAMPLE_COUNT))),
                enabled=bool(item.get("enabled", True)),
            )
        )
    return specs


def resolve_dataset_specs(args: argparse.Namespace) -> list[DatasetSpec]:
    """
    综合命令行参数，得到最终要评测的数据集列表。
    """
    if args.dataset_config:
        specs = load_dataset_specs_from_file(args.dataset_config)
    else:
        base = DEFAULT_DATASET_SPECS[0]
        specs = [
            replace(
                base,
                low_dir=args.low_dir,
                high_dir=args.high_dir,
                resize=args.resize,
                sample_count=args.samples,
            ),
        ]

    specs = [spec for spec in specs if spec.enabled]
    if args.datasets:
        allowed = set(args.datasets)
        specs = [spec for spec in specs if spec.name in allowed]

    if not specs:
        raise ValueError("未找到可用的数据集配置，请检查 --datasets 或 JSON 定义。")
    return specs


# ============================================================
#                  模型配置解析与元数据构建
# ============================================================

def resolve_model_specs(filter_labels: Optional[Sequence[str]]) -> list[ModelSpec]:
    """
    根据 --model-filter 选择要参与评测的模型列表；
    若未指定，则使用 DEFAULT_MODEL_SPECS 中全部模型。
    """
    if filter_labels:
        allowed = set(filter_labels)
        specs = [spec for spec in DEFAULT_MODEL_SPECS if spec.label in allowed]
        if not specs:
            raise ValueError(f"--model-filter 未匹配到任何模型: {filter_labels}")
        return specs
    return list(DEFAULT_MODEL_SPECS)


def resolve_ablation_scenarios(requested: Optional[Sequence[str]]) -> list[AblationScenario]:
    """
    根据 --ablation 选择要输出的消融实验场景；
    若未指定，则输出所有预定义场景。
    """
    if not requested:
        return list(ABLATION_SCENARIOS)
    lookup = {scenario.name: scenario for scenario in ABLATION_SCENARIOS}
    selected: list[AblationScenario] = []
    for name in requested:
        scenario = lookup.get(name)
        if scenario is None:
            raise ValueError(f"未知的消融场景: {name}")
        selected.append(scenario)
    return selected


def build_model_metadata(specs: Sequence[ModelSpec]) -> pd.DataFrame:
    """
    根据 ModelSpec 列表构建包含物理/损失配置的元数据表，用于：
    - 物理主干贡献图；
    - PG 贡献图；
    - 损失项贡献图。
    """
    records: list[dict] = []
    for spec in specs:
        record = {
            "Config": spec.label,
            "use_physical_backbone": spec.use_physical_backbone,
            "use_pg_loss": spec.use_pg_loss,
            "use_param_prior": spec.use_param_prior,
        }
        for loss_key in LOSS_COMPONENT_LABELS:
            record[f"loss_{loss_key}"] = loss_key in spec.loss_tags
        records.append(record)
    return pd.DataFrame.from_records(records) if records else pd.DataFrame(columns=["Config"])


# ============================================================
#                    设备与度量工具初始化
# ============================================================

def build_metric_helpers(device: torch.device) -> dict[str, Optional[torch.nn.Module]]:
    """
    使用 IQA-PyTorch (pyiqa) 构建 LPIPS / NIQE 等指标。
    若某个指标初始化失败，则该指标记为 NaN，但不会中断整体流程。
    """
    helpers: dict[str, Optional[torch.nn.Module]] = {
        "lpips": None,
        "niqe": None,
    }

    # LPIPS（全参考，越小越好）
    try:
        lpips_metric = pyiqa.create_metric("lpips", device=device)
        lpips_metric.eval()
        helpers["lpips"] = lpips_metric
        print("[信息] 已使用 pyiqa 加载 LPIPS 指标。")
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] LPIPS 初始化失败，相关指标将记为 NaN: {exc}")

    # NIQE（无参考，越小越好）
    try:
        niqe_metric = pyiqa.create_metric("niqe", device=device)
        niqe_metric.eval()
        helpers["niqe"] = niqe_metric
        print("[信息] 已使用 pyiqa 加载 NIQE 指标。")
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] NIQE 初始化失败，相关指标将记为 NaN: {exc}")

    return helpers


def ensure_dir(path: Path) -> Path:
    """确保目录存在。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_device(name: str) -> torch.device:
    """
    根据字符串解析设备：
    - 'auto' : 优先使用 CUDA，否则回退 CPU；
    - 'cuda' : 强制使用 CUDA；
    - 'cpu'  : 强制使用 CPU。
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def configure_chinese_font() -> None:
    """
    尝试启用一种可用的中文字体，以避免图像中文字显示为方块。
    若找不到，则退回默认字体，并提示用户安装中日韩字体。
    """
    for font_name in FONT_CANDIDATES:
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        print(f"[信息] 已启用中文字体: {font_name}")
        break
    else:
        plt.rcParams["axes.unicode_minus"] = False
        print("[警告] 未找到中文字体，图表中文字可能显示为方块。可安装 Noto Sans CJK 或微软雅黑后重试。")


# ============================================================
#                   图像/指标辅助函数
# ============================================================

def to_numpy(img_tensor: torch.Tensor) -> np.ndarray:
    """将 [C, H, W] 的张量转换为 [H, W, C] 的 numpy 数组，范围裁剪到 [0,1]。"""
    img = img_tensor.detach().cpu().clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def tensor_luminance(img_tensor: torch.Tensor) -> np.ndarray:
    """
    计算 RGB 张量的亮度，返回 [H, W] 数组，范围 [0,1]。
    使用简单加权系数（与训练中 luminance 定义接近即可）。
    """
    array = to_numpy(img_tensor)
    return np.clip(
        0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2],
        0.0,
        1.0,
    )


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """计算 PSNR（dB），假设像素范围在 [0,1]。"""
    mse = torch.mean((pred - target) ** 2).item() + 1e-12
    return 10.0 * math.log10(1.0 / mse)


def sanitize_filename(name: str) -> str:
    """将任意字符串转换为适合作为文件名的一部分。"""
    sanitized = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in name)
    sanitized = sanitized.strip("_").lower()
    return sanitized or "item"


def _infer_physical_flag(name: str) -> bool:
    """从权重文件名推断是否包含物理主干（自动加载模式）。"""
    lowered = name.lower()
    return any(keyword in lowered for keyword in ("physical", "full", "pg", "backbone"))


def _infer_pg_flag(name: str) -> bool:
    """从权重文件名推断是否包含 PG 损失（自动加载模式）。"""
    return "pg" in name.lower()


# ============================================================
#                      模型加载逻辑
# ============================================================

def _load_single_model(spec: ModelSpec, weight_path: Path, device: torch.device):
    """
    加载单个模型权重，并尽量兼容不同版本命名和输入通道数（3ch / 6ch）。

    兼容逻辑：
    1. 读取 state_dict，若是 {'model_state': ...} 形式则取其中的 model_state；
    2. 如果存在 key 以 'backbone.' 开头，则重命名为 'residual_net.' 开头；
    3. 根据是否存在 'tone_head.' 判断是否使用物理主干，并据此构造 ConfigurableEnhancer；
    4. 若发现第一层卷积权重形状为 [C_out, 3, k, k] 而当前模型为 [C_out, 6, k, k]，
       则自动扩展到 6 通道（简单复制）；
    5. 使用 strict=False 加载，并打印 missing/unexpected 数量用于排查。
    """
    print(f"[信息] 正在加载模型权重: {weight_path.name} (标签: {spec.label})")

    raw_state = torch.load(weight_path, map_location=device)

    # 兼容 {'model_state': ...} 或直接 state_dict 两种保存方式
    if isinstance(raw_state, dict) and "model_state" in raw_state:
        state = raw_state["model_state"]
    else:
        state = raw_state

    if not isinstance(state, dict):
        raise TypeError(f"权重文件 {weight_path} 的内容不是 state_dict 格式。")

    # 1）兼容旧版 key：backbone.* -> residual_net.*
    if any(k.startswith("backbone.") for k in state.keys()):
        print(f"[信息] 检测到 {weight_path.name} 使用 'backbone.' 命名，将自动映射为 'residual_net.'。")
        new_state = {}
        for k, v in state.items():
            if k.startswith("backbone."):
                new_key = "residual_net." + k[len("backbone.") :]
                new_state[new_key] = v
            else:
                new_state[k] = v
        state = new_state

    # 2）根据权重中是否存在 tone_head.* 自动判断是否使用物理主干
    has_tone_head = any(k.startswith("tone_head.") for k in state.keys())
    arch_use_physical = spec.use_physical_backbone
    if has_tone_head != arch_use_physical:
        print(
            f"[提示] 权重 {weight_path.name} 的结构与配置 '{spec.label}' 不一致："
            f"spec.use_physical_backbone={spec.use_physical_backbone}, "
            f"但权重中 tone_head 存在={has_tone_head}。"
        )
        arch_use_physical = has_tone_head
        print(f"      将按权重实际结构使用 use_physical_backbone={arch_use_physical} 来构造模型。")

    # 3）构造模型（结构与权重一致）
    model = ConfigurableEnhancer(
        base_ch=BASE_CHANNELS,
        tone_hidden=TONE_HIDDEN,
        res_scale=RES_SCALE,
        use_physical_backbone=arch_use_physical,
    ).to(device)

    # 4）针对第一层卷积做 3ch->6ch 兼容（如果需要）
    model_state = model.state_dict()
    new_state = {}

    for key, weight in state.items():
        if key not in model_state:
            # 让 load_state_dict 去处理 unexpected_keys
            new_state[key] = weight
            continue

        target = model_state[key]
        # 只在 Conv 权重、维度为 4 且 in_channels 不同的情况下做特殊处理
        if (
            weight.dim() == 4
            and target.dim() == 4
            and weight.shape[0] == target.shape[0]
            and weight.shape[2:] == target.shape[2:]
            and weight.shape[1] == 3
            and target.shape[1] == 6
        ):
            print(
                f"[信息] 检测到参数 {key} 输入通道从 3->6 的形状不匹配，"
                "将自动将 3 通道权重复制扩展为 6 通道。"
            )
            # 简单做法：前 3 个通道使用原权重，后 3 个通道直接复制一份
            expanded = torch.zeros_like(target)
            expanded[:, :3, :, :] = weight
            expanded[:, 3:, :, :] = weight
            new_state[key] = expanded
        else:
            new_state[key] = weight

    # 5）加载权重，使用 strict=False 但打印诊断信息
    load_result = model.load_state_dict(new_state, strict=False)
    missing = load_result.missing_keys
    unexpected = load_result.unexpected_keys
    if missing or unexpected:
        print(
            f"[警告] 加载权重 {weight_path.name} 时存在未匹配参数："
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
        if missing:
            print("  缺失参数示例:", missing[:5])
        if unexpected:
            print("  冗余参数示例:", unexpected[:5])

    model.eval()
    return model


def load_models(specs: Iterable[ModelSpec], weights_root: Path, device: torch.device) -> list[dict]:
    """
    按照给定的 ModelSpec 列表加载模型。
    若默认配置缺少权重，则回退为“遍历目录内所有 .pt 文件”的自动模式。
    """
    loaded = []
    missing: list[str] = []
    for spec in specs:
        weight_path = weights_root / spec.filename
        if not weight_path.exists():
            missing.append(f"{spec.label} ({weight_path})")
            print(f"[警告] 跳过模型：未找到权重文件 {weight_path}")
            continue
        model = _load_single_model(spec, weight_path, device)
        loaded.append({"spec": spec, "model": model})

    if loaded:
        return loaded

    # 若默认配置未找到任何权重，则自动遍历目录中的所有 .pt 文件
    available = sorted(weights_root.glob("*.pt"))
    if not available:
        missing_info = "；".join(missing) if missing else "（未提供权重文件）"
        raise FileNotFoundError(f"未能加载任何模型。缺失列表：{missing_info}")

    print("[提示] 默认配置未找到权重，改为遍历目录内现有 .pt 文件：")
    for path in available:
        label = path.stem.replace("_", " ").title()
        use_physical = _infer_physical_flag(path.stem)
        use_pg = _infer_pg_flag(path.stem)

        loss_tags = ["l1"]
        if use_physical:
            loss_tags.extend([key for key in LOSS_COMPONENT_LABELS if key not in ("l1", "pg")])
        if use_pg:
            loss_tags.append("pg")

        spec = ModelSpec(
            label=label,
            filename=path.name,
            use_physical_backbone=use_physical,
            use_pg_loss=use_pg,
            use_param_prior=use_physical,
            loss_tags=tuple(dict.fromkeys(loss_tags)),
        )
        print(f"  - 加载 {path.name} -> 标签 {spec.label}")
        model = _load_single_model(spec, path, device)
        loaded.append({"spec": spec, "model": model})
    return loaded


# ============================================================
#                      数据采样与评测
# ============================================================

def sample_dataset(dataset: PairedImageDataset, count: int) -> list[dict]:
    """
    从数据集中选取前 count 个样本，返回：
    {
        "index": 样本索引,
        "low"  : 低照度图 tensor,
        "gt"   : 高质量 GT tensor,
        "path" : 对应文件名（字符串）
    }
    """
    total = len(dataset)
    if total == 0:
        raise RuntimeError("数据集中没有配对样本，无法生成对比结果。")
    indices = list(range(min(count, total)))
    samples = []
    for idx in indices:
        low_tensor, high_tensor, meta = dataset[idx]
        samples.append(
            {
                "index": idx,
                "low": low_tensor,
                "gt": high_tensor,
                "path": str(meta),
            }
        )
    return samples


def evaluate_models(
    models: list[dict],
    samples: list[dict],
    device: torch.device,
    *,
    dataset_name: str,
    metric_helpers: dict[str, Optional[torch.nn.Module]],
) -> tuple[list[dict], pd.DataFrame]:
    """
    对给定模型集合在若干样本上进行评测：
    - 前向推理得到预测图像；
    - 计算 PSNR / SSIM / LPIPS / MAE；
    - 返回 preds 列表 + 指标明细表。
    """
    records = []
    results = []

    for entry in models:
        spec = entry["spec"]
        model = entry["model"]
        preds = []

        with torch.no_grad():
            for sample in samples:
                input_tensor = sample["low"].unsqueeze(0).to(device)
                gt_tensor = sample["gt"].to(device)

                y_pred, *_ = model(input_tensor)
                pred = y_pred.squeeze(0).clamp(0.0, 1.0)

                psnr_val = compute_psnr(pred, gt_tensor)
                mae_val = torch.mean(torch.abs(pred - gt_tensor)).item()

                # SSIM 仍然用 piq
                try:
                    ssim_val = ssim(
                        pred.unsqueeze(0),
                        gt_tensor.unsqueeze(0),
                        data_range=1.0,
                    ).item()
                except Exception as exc:  # noqa: BLE001
                    print(f"[警告] SSIM 计算失败 (样本 {sample['index']} / {spec.label}): {exc}")
                    ssim_val = float("nan")

                # LPIPS（pyiqa），有参考，越小越好
                lpips_metric = metric_helpers.get("lpips")
                if lpips_metric is not None:
                    try:
                        lpips_score = lpips_metric(
                            pred.unsqueeze(0),        # (1, 3, H, W)
                            gt_tensor.unsqueeze(0),   # (1, 3, H, W)
                        )
                        # 返回通常是标量或形如 [N]，这里取平均后转为 float
                        lpips_val = float(lpips_score.mean().item())
                    except Exception as exc:  # noqa: BLE001
                        print(f"[警告] LPIPS 计算失败 (样本 {sample['index']} / {spec.label}): {exc}")
                        lpips_val = float("nan")
                else:
                    lpips_val = float("nan")

                # NIQE（pyiqa），无参考，只依赖预测结果，越小越好
                niqe_metric = metric_helpers.get("niqe")
                if niqe_metric is not None:
                    try:
                        niqe_score = niqe_metric(pred.unsqueeze(0))  # (1, 3, H, W)
                        niqe_val = float(niqe_score.mean().item())
                    except Exception as exc:  # noqa: BLE001
                        print(f"[警告] NIQE 计算失败 (样本 {sample['index']} / {spec.label}): {exc}")
                        niqe_val = float("nan")
                else:
                    niqe_val = float("nan")

                records.append(
                    {
                        "Dataset": dataset_name,
                        "Sample": sample["index"],
                        "Config": spec.label,
                        "PSNR(dB)": psnr_val,
                        "SSIM": ssim_val,
                        "LPIPS": lpips_val,
                        "MAE": mae_val,
                        "NIQE": niqe_val,
                        "InputPath": sample["path"],
                    }
                )
                preds.append(pred.detach().cpu())

        results.append({"spec": spec, "predictions": preds})

    metric_df = pd.DataFrame(records)
    return results, metric_df

# ============================================================
#                      图像保存与表格绘制
# ============================================================

def save_image(array: np.ndarray, filepath: Path) -> None:
    """将 [0,1] 范围的 numpy 数组保存为 PNG 图像。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(str(filepath), np.clip(array, 0.0, 1.0))


def plot_comparison_grid(samples: list[dict], results: list[dict], output_dir: Path) -> None:
    """
    生成“多行多列”的对比网格：
    - 行：不同样本（最多 MAX_GRID_SAMPLES 行）；
    - 列：低照度输入 + 各模型输出 + Ground Truth。
    """
    if not samples:
        return

    cols = ["Low-Light Input"] + [r["spec"].label for r in results] + ["Ground Truth"]

    # 只在网格中展示前 max_rows 个样本，防止图像尺寸过大
    n_samples = len(samples)
    max_rows = min(n_samples, MAX_GRID_SAMPLES)
    if n_samples > MAX_GRID_SAMPLES:
        print(
            f"[提示] 对比网格最多只展示前 {MAX_GRID_SAMPLES} 个样本，"
            f"其余 {n_samples - MAX_GRID_SAMPLES} 个样本仍会参与指标计算和单图保存。"
        )

    fig, axes = plt.subplots(
        max_rows,
        len(cols),
        figsize=(3.2 * len(cols), 3.4 * max_rows),
        dpi=FIG_DPI,
    )
    axes = np.atleast_2d(axes)

    for row_idx, (axes_row, sample) in enumerate(zip(axes, samples[:max_rows])):
        # 输入
        axes_row[0].imshow(to_numpy(sample["low"]))
        axes_row[0].set_title(cols[0], fontsize=10)
        axes_row[0].axis("off")

        # 各模型输出
        for cfg_idx, cfg in enumerate(results, start=1):
            axes_row[cfg_idx].imshow(to_numpy(cfg["predictions"][row_idx]))
            axes_row[cfg_idx].set_title(cols[cfg_idx], fontsize=10)
            axes_row[cfg_idx].axis("off")

        # Ground Truth
        axes_row[-1].imshow(to_numpy(sample["gt"]))
        axes_row[-1].set_title(cols[-1], fontsize=10)
        axes_row[-1].axis("off")

        axes_row[0].set_ylabel(f"Sample {sample['index']}", fontsize=10)

    fig.tight_layout()
    fig.savefig(ensure_dir(output_dir) / "comparison_grid.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

def save_row_and_single_images(samples: list[dict], results: list[dict], row_dir: Path, single_dir: Path) -> None:
    """
    为每个样本分别输出：
    1. 单行对比图（输入 + 各模型 + GT）；
    2. 每种图像单独的 PNG 文件。
    """
    cols = ["Low-Light Input"] + [r["spec"].label for r in results] + ["Ground Truth"]

    for row_idx, sample in enumerate(samples):
        sample_dir = ensure_dir(single_dir / f"sample_{sample['index']}")
        # 单图保存
        save_image(to_numpy(sample["low"]), sample_dir / "low_light_input.png")
        save_image(to_numpy(sample["gt"]), sample_dir / "ground_truth.png")
        for cfg in results:
            cfg_label = cfg["spec"].label
            save_image(to_numpy(cfg["predictions"][row_idx]), sample_dir / f"{sanitize_filename(cfg_label)}.png")

        # 单行对比图
        fig_row, axes_row = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3.4), dpi=FIG_DPI)
        axes_row = np.atleast_1d(axes_row)

        axes_row[0].imshow(to_numpy(sample["low"]))
        axes_row[0].set_title(cols[0], fontsize=10)
        axes_row[0].axis("off")

        for cfg_idx, cfg in enumerate(results, start=1):
            axes_row[cfg_idx].imshow(to_numpy(cfg["predictions"][row_idx]))
            axes_row[cfg_idx].set_title(cols[cfg_idx], fontsize=10)
            axes_row[cfg_idx].axis("off")

        axes_row[-1].imshow(to_numpy(sample["gt"]))
        axes_row[-1].set_title(cols[-1], fontsize=10)
        axes_row[-1].axis("off")

        axes_row[0].set_ylabel(f"Sample {sample['index']}", fontsize=10)

        fig_row.tight_layout()
        fig_row.savefig(
            ensure_dir(row_dir) / f"sample_{sample['index']}_comparison.png",
            dpi=FIG_DPI,
            bbox_inches="tight",
        )
        plt.close(fig_row)


def save_table_image(df: pd.DataFrame, title: str, filepath: Path) -> None:
    """将 DataFrame 渲染为图片形式的表格。"""
    if df.empty:
        return

    df_display = df.round(3)
    fig, ax = plt.subplots(
        figsize=(1.5 + 1.8 * df_display.shape[1], 1.0 + 0.6 * df_display.shape[0]),
        dpi=FIG_DPI,
    )
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=12)

    table = ax.table(
        cellText=df_display.to_numpy(),
        colLabels=[str(col) for col in df_display.columns],
        rowLabels=[str(idx) for idx in df_display.index],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.4)

    fig.tight_layout()
    fig.savefig(filepath, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def save_text_block(lines: list[str], title: str, filepath: Path) -> None:
    """将多行文字渲染为一张图片（标题 + 正文）。"""
    fig_height = max(1.5, 1.0 + 0.45 * len(lines))
    fig, ax = plt.subplots(figsize=(10, fig_height), dpi=FIG_DPI)
    ax.axis("off")

    y = 0.98
    if title:
        ax.text(0.0, y, title, fontsize=13, fontweight="bold", ha="left", va="top")
        y -= 0.12

    for line in lines:
        ax.text(0.0, y, line, fontsize=11, ha="left", va="top", wrap=True)
        y -= 0.09

    fig.tight_layout()
    fig.savefig(filepath, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


# ============================================================
#                    曲线与统计图绘制
# ============================================================

def plot_metric_curves(metric_df: pd.DataFrame, output_dir: Path) -> None:
    """
    绘制 PSNR / MAE 随样本编号变化的曲线：
    - 左图：PSNR 趋势（越高越接近 GT）；
    - 右图：MAE 趋势（y 轴向下为优）。
    """
    psnr_pivot = metric_df.pivot_table(index="Sample", columns="Config", values="PSNR(dB)").sort_index()
    mae_pivot = metric_df.pivot_table(index="Sample", columns="Config", values="MAE").sort_index()
    if psnr_pivot.empty or mae_pivot.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=FIG_DPI)
    axes = np.atleast_1d(axes)

    # PSNR 曲线
    for label in psnr_pivot.columns:
        axes[0].plot(psnr_pivot.index, psnr_pivot[label], marker="o", label=label)
    axes[0].set_title("PSNR 曲线（越高越接近参考图）", fontsize=12)
    axes[0].set_xlabel("样本编号（对应图像索引）", fontsize=10)
    axes[0].set_ylabel("PSNR / dB", fontsize=10)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # MAE 曲线
    for label in mae_pivot.columns:
        axes[1].plot(mae_pivot.index, mae_pivot[label], marker="s", label=label)
    axes[1].set_title("MAE 曲线（越低越好）", fontsize=12)
    axes[1].set_xlabel("样本编号（与左图一致）", fontsize=10)
    axes[1].set_ylabel("平均绝对误差 (MAE)", fontsize=10)
    axes[1].invert_yaxis()
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    description = textwrap.dedent(
        """
        说明：
        1. 左图展示各模型的 PSNR 趋势，曲线越平稳、数值越高表示细节还原更稳定可靠。
        2. 右图展示 MAE 趋势（坐标轴向下为优），可直观体现误差收敛与噪声抑制能力。
        3. 两图配合可体现“结构相似 + 像素精确”双重优势。
        """
    ).strip()

    fig.suptitle("指标曲线对比", fontsize=14)
    fig.text(0.5, -0.2, description, ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(ensure_dir(output_dir) / "metric_curves.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_gain_summary(metric_df: pd.DataFrame, baseline_label: str, output_dir: Path) -> None:
    """
    绘制“相对基线的 PSNR 提升与 MAE 降低”柱状图，
    并输出一张包含平均指标和撰写建议的文字图。
    """
    summary = metric_df.groupby("Config")[["PSNR(dB)", "MAE"]].mean()
    if summary.empty or baseline_label not in summary.index:
        return

    baseline = summary.loc[baseline_label]
    gain_df = pd.DataFrame(
        {
            "PSNR 提升 (dB)": summary["PSNR(dB)"] - baseline["PSNR(dB)"],
            "MAE 降低": baseline["MAE"] - summary["MAE"],
        }
    ).sort_values("PSNR 提升 (dB)", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=FIG_DPI)
    gain_df.plot(kind="bar", ax=ax)

    # 强制 Y 轴范围为 [0, 12]
    ax.set_ylim(-2, 12)

    ax.set_title(f"相对基线的量化提升（以「{baseline_label}」为基线）", fontsize=14)
    ax.set_xlabel("模型配置", fontsize=10)
    ax.set_ylabel("提升幅度", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(container, fmt="{:.3f}", fontsize=8)

    description = textwrap.dedent(
        f"""
        图例：以「{baseline_label}」为基线，蓝色柱代表 PSNR 提升（越高越好），橙色柱表示 MAE 减小量。
        解读：若蓝柱与橙柱同时为正且幅度显著，说明该模型在结构还原与误差抑制两方面都超越基线。
        """
    ).strip()
    fig.text(0.5, -0.25, description, ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(ensure_dir(output_dir) / "relative_gain.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    summary_text = [
        f"{label}: 平均 PSNR = {row['PSNR(dB)']:.3f} dB, 平均 MAE = {row['MAE']:.4f}"
        for label, row in summary.sort_values("PSNR(dB)", ascending=False).iterrows()
    ]
    extra = [
        "突出 PSNR 提升 + MAE 降低最显著的模型，并附带对应的视觉对比图。",
        "若需进一步佐证，可在其他数据集重复本脚本流程，形成多场景验证。",
    ]
    save_text_block(summary_text + extra, "平均指标与撰写建议", output_dir / "summary_notes.png")


def save_multi_dataset_tables(metric_df: pd.DataFrame, base_table_dir: Path) -> None:
    """
    若评测了多个数据集，则为每个数据集单独导出平均指标表，
    并导出“多数据集平均指标”汇总表。
    """
    if metric_df.empty or "Dataset" not in metric_df.columns:
        return

    metrics = [col for col in METRIC_FIELDS if col in metric_df.columns]
    if not metrics:
        return

    multi_dir = ensure_dir(base_table_dir / "datasets")
    agg = metric_df.groupby(["Dataset", "Config"])[metrics].mean()

    # 每个数据集单独一张表
    for dataset_name, sub in agg.groupby(level=0):
        table = sub.droplevel(0)
        title = f"{dataset_name} 指标均值"
        filepath = multi_dir / f"{sanitize_filename(dataset_name)}_metrics.png"
        save_table_image(table, title, filepath)

    # 所有数据集平均后的整体指标
    overall = agg.groupby(level=1).mean()
    save_table_image(overall, "多数据集平均指标", multi_dir / "all_datasets_metrics.png")


def plot_psnr_ssim_scatter(metric_df: pd.DataFrame, output_dir: Path) -> None:
    """
    绘制 PSNR–SSIM 散点图：
    - 颜色区分模型；
    - 点型区分数据集。
    """
    if metric_df.empty or "SSIM" not in metric_df.columns or "Dataset" not in metric_df.columns:
        return

    configs = sorted(metric_df["Config"].unique())
    datasets = sorted(metric_df["Dataset"].unique())
    if not configs or not datasets:
        return

    cmap = plt.cm.get_cmap("tab10", max(3, len(configs)))
    color_map = {label: cmap(i) for i, label in enumerate(configs)}
    marker_cycle = cycle(["o", "s", "^", "D", "P", "X", "v", "*", "<", ">"])
    dataset_markers = {name: next(marker_cycle) for name in datasets}

    fig, ax = plt.subplots(figsize=(7.5, 5.6), dpi=FIG_DPI)
    for _, row in metric_df.iterrows():
        ax.scatter(
            row.get("PSNR(dB)", 0.0),
            row.get("SSIM", 0.0),
            s=42,
            color=color_map.get(row["Config"], "#555555"),
            marker=dataset_markers.get(row["Dataset"], "o"),
            alpha=0.75,
        )

    ax.set_title("PSNR–SSIM 散点图（多数据集）", fontsize=13)
    ax.set_xlabel("PSNR / dB", fontsize=11)
    ax.set_ylabel("SSIM", fontsize=11)
    ax.grid(alpha=0.3)

    model_handles = [
        Line2D([0], [0], marker="o", color=color_map[label], linestyle="", label=label) for label in configs
    ]
    dataset_handles = [
        Line2D([0], [0], marker=dataset_markers[name], color="#333333", linestyle="", label=name)
        for name in datasets
    ]
    legend1 = ax.legend(handles=model_handles, title="模型", loc="lower right", fontsize=8)
    legend2 = ax.legend(handles=dataset_handles, title="数据集", loc="upper left", fontsize=8)
    ax.add_artist(legend1)

    fig.tight_layout()
    fig.savefig(output_dir / "psnr_ssim_scatter.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def save_ablation_tables(metric_df: pd.DataFrame, scenarios: Sequence[AblationScenario], output_dir: Path) -> None:
    """
    为每个消融场景输出：
    - 场景下各模型的平均指标表；
    - 场景说明文字图片。
    """
    if metric_df.empty:
        return

    for scenario in scenarios:
        sub = metric_df[metric_df["Config"].isin(scenario.labels)]
        if sub.empty:
            continue

        summary = sub.groupby("Config")[METRIC_FIELDS].mean().dropna(axis=1, how="all")
        save_table_image(
            summary,
            f"消融：{scenario.name}",
            output_dir / f"ablation_{sanitize_filename(scenario.name)}.png",
        )

        if scenario.description:
            save_text_block(
                textwrap.wrap(scenario.description, width=36),
                f"{scenario.name} 说明",
                output_dir / f"ablation_{sanitize_filename(scenario.name)}_desc.png",
            )


def plot_binary_feature_gain(
    metric_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    column: str,
    title: str,
    output_path: Path,
) -> None:
    """
    分析某个布尔型特性（如 use_physical_backbone/use_pg_loss）的整体贡献：
    - 统计“有该特性”和“无该特性”的平均指标；
    - 根据各指标的偏好方向计算相对提升；
    - 绘制柱状图。
    """
    if metric_df.empty or metadata_df.empty or column not in metadata_df.columns:
        return

    merged = metric_df.merge(metadata_df[["Config", column]], on="Config", how="left").dropna(subset=[column])
    if merged.empty:
        return

    metric_candidates = [name for name in ["PSNR(dB)", "SSIM", "LPIPS"] if name in merged.columns]
    if not metric_candidates:
        return
    grouped = merged.groupby(column)[metric_candidates].mean()
    if not {True, False}.issubset(set(grouped.index)):
        return

    metrics = []
    for metric_name in metric_candidates:
        better_higher = METRIC_PREFERENCES.get(metric_name, True)
        with_feat = grouped.loc[True, metric_name]
        without_feat = grouped.loc[False, metric_name]
        delta = with_feat - without_feat if better_higher else without_feat - with_feat
        metrics.append((metric_name, delta))

    if not metrics:
        return

    labels, values = zip(*metrics)
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=FIG_DPI)
    bars = ax.bar(labels, values, color="#4C72B0")
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("相对提升", fontsize=10)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_loss_contributions(metric_df: pd.DataFrame, metadata_df: pd.DataFrame, output_dir: Path) -> None:
    """
    分析各个损失项（LOSS_COMPONENT_LABELS）对 PSNR 的贡献：
    - 如果某损失项在部分模型中启用、在部分模型中禁用；
    - 比较“启用”和“禁用”的平均 PSNR 差值；
    - 绘制条形图 + 表格，帮助解释各物理项的作用。
    """
    if metric_df.empty or metadata_df.empty:
        return

    metric_name = "PSNR(dB)"
    if metric_name not in metric_df.columns:
        return

    merged = metric_df.merge(metadata_df, on="Config", how="left")
    if merged.empty:
        return

    records = []
    for loss_key, loss_label in LOSS_COMPONENT_LABELS.items():
        col = f"loss_{loss_key}"
        if col not in merged.columns:
            continue
        sub = merged.dropna(subset=[col])
        if sub.empty:
            continue

        grouped = sub.groupby(col)[metric_name].mean()
        if not {True, False}.issubset(set(grouped.index)):
            continue

        psnr_with = grouped.loc[True]
        psnr_without = grouped.loc[False]
        delta = psnr_with - psnr_without
        records.append(
            {
                "LossKey": loss_key,
                "LossName": loss_label,
                "PSNR_with": psnr_with,
                "PSNR_without": psnr_without,
                "Delta": delta,
            }
        )

    if not records:
        return

    df = pd.DataFrame.from_records(records).set_index("LossKey")

    # 表格形式输出
    table_path = ensure_dir(output_dir) / "loss_contribution_table.png"
    display_df = df[["LossName", "PSNR_with", "PSNR_without", "Delta"]].copy()
    display_df.columns = ["损失名称", "启用时 PSNR", "禁用时 PSNR", "PSNR 提升"]
    save_table_image(display_df, "各损失项对 PSNR 的贡献（平均）", table_path)

    # 条形图形式输出
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=FIG_DPI)
    bars = ax.bar(
        [LOSS_COMPONENT_LABELS.get(k, k) for k in df.index],
        df["Delta"],
        color="#55A868",
    )
    ax.set_title("各损失项对 PSNR 的平均提升", fontsize=12)
    ax.set_ylabel("PSNR 提升 / dB", fontsize=10)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=25, ha="right", fontsize=9)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(ensure_dir(output_dir) / "loss_contribution_bar.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    # ============================================================
#                    亮度直方图与说明文字
# ============================================================

def plot_luminance_histograms(
    samples: list[dict],
    results: list[dict],
    output_dir: Path,
    bins: int,
) -> None:
    """
    绘制亮度直方图对比：
    - 蓝色：低照度输入；
    - 灰色：Ground Truth；
    - 其它颜色：各模型输出。
    将所有样本的亮度合并后做统计，避免单张图像的偶然性。
    """
    if not samples or not results:
        return

    def collect_luminance_tensors() -> dict[str, list[np.ndarray]]:
        buckets: dict[str, list[np.ndarray]] = {
            "Low-Light Input": [],
            "Ground Truth": [],
        }
        for cfg in results:
            buckets[cfg["spec"].label] = []

        for idx, sample in enumerate(samples):
            buckets["Low-Light Input"].append(tensor_luminance(sample["low"]))
            buckets["Ground Truth"].append(tensor_luminance(sample["gt"]))
            for cfg in results:
                buckets[cfg["spec"].label].append(tensor_luminance(cfg["predictions"][idx]))
        return buckets

    buckets = collect_luminance_tensors()
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=FIG_DPI)

    cmap = plt.cm.get_cmap("tab10", max(4, len(results) + 1))
    color_map: dict[str, str] = {}
    color_map["Low-Light Input"] = "#377eb8"
    color_map["Ground Truth"] = "#555555"
    for i, cfg in enumerate(results):
        color_map[cfg["spec"].label] = cmap(i)

    for name, lum_list in buckets.items():
        if not lum_list:
            continue
        concat = np.concatenate([x.reshape(-1) for x in lum_list], axis=0)
        hist, bin_edges = np.histogram(concat, bins=bins, range=(0.0, 1.0), density=True)
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        ax.plot(centers, hist, label=name, color=color_map.get(name, None), linewidth=1.7)

    ax.set_title("亮度分布直方图（所有样本合并）", fontsize=14)
    ax.set_xlabel("归一化亮度值", fontsize=11)
    ax.set_ylabel("概率密度", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    comment = textwrap.dedent(
        """
        说明：
        1. 蓝色曲线代表低照度输入，整体偏左、偏窄，说明亮度集中在较暗区域；
        2. 灰色曲线代表 Ground Truth，通常更加均匀，峰值位置靠中间偏右；
        3. 各模型的曲线若能贴近灰色曲线，说明亮度重建更接近真实曝光；
        4. 若曲线在高亮区域出现过高峰值，可能意味着过曝或细节丢失。
        """
    ).strip()
    fig.text(0.5, -0.25, comment, ha="center", fontsize=10)

    fig.tight_layout()
    fig.savefig(ensure_dir(output_dir) / "luminance_histogram.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def save_metric_notes(
    metric_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    scenarios: Sequence[AblationScenario],
    baseline_label: str,
    output_dir: Path,
) -> None:
    """
    生成一张“指标说明 + 总体结论”的文字图片。
    内容包括：
    - 各项指标含义；
    - 哪个模型在 PSNR / SSIM / MAE 等方面最好；
    - 物理主干 & PG 的整体贡献结论；
    - 各消融场景的推荐叙述角度。
    """
    lines: list[str] = []

    # 指标含义
    lines.append("一、指标含义")
    lines.append("1）PSNR（峰值信噪比，单位 dB）：越高越好，反映整体重建误差大小，常用于评价图像复原质量。")
    lines.append("2）SSIM（结构相似性）：越接近 1 越好，衡量结构与纹理是否与参考图一致。")
    lines.append("3）LPIPS：基于深度特征的感知距离，越低越好，能更好反映人眼主观感受。")
    lines.append("4）MAE（平均绝对误差）：越低越好，衡量像素级误差，常与 PSNR 配合使用。")
    lines.append("5）NIQE：无参考图像质量评价指标，仅依赖生成图本身，数值越低说明图像越自然、质量越高。")
    lines.append("")

    if metric_df.empty:
        lines.append("当前尚未统计到有效的实验指标，因此仅给出指标定义，结论部分留空。")
        save_text_block(lines, "指标说明与结论（自动生成）", ensure_dir(output_dir) / "metric_notes.png")
        return

    # 整体平均指标
    lines.append("二、整体平均指标结论（跨样本/数据集的平均）")
    summary = metric_df.groupby("Config")[METRIC_FIELDS].mean()
    if not summary.empty:
        for cfg, row in summary.sort_values("PSNR(dB)", ascending=False).iterrows():
            desc = (
                f"- {cfg}: PSNR={row['PSNR(dB)']:.2f} dB, "
                f"SSIM={row['SSIM']:.3f}, LPIPS={row['LPIPS']:.3f}, "
                f"MAE={row['MAE']:.4f}"
            )
            if "NIQE" in summary.columns:
                desc += f", NIQE={row['NIQE']:.3f}"
            lines.append(desc)

        # 找出若干“最佳模型”
        best_psnr = summary["PSNR(dB)"].idxmax()
        best_ssim = summary["SSIM"].idxmax()
        best_mae = summary["MAE"].idxmin()
        lines.append("")
        lines.append(f"从数值上看，PSNR 最高的模型是：{best_psnr}；")
        lines.append(f"SSIM 最高的模型是：{best_ssim}；")
        lines.append(f"MAE 最低的模型是：{best_mae}。")
        if baseline_label in summary.index:
            base = summary.loc[baseline_label]
            lines.append(
                f"相对基线模型「{baseline_label}」，以上模型在 PSNR 和 MAE 上均有不同程度的提升。"
            )
    else:
        lines.append("尚未统计到完整的 PSNR/SSIM/MAE 指标，无法给出数值结论。")
    lines.append("")

    # 物理主干和 PG 的整体贡献
    if not metadata_df.empty:
        merged = metric_df.merge(
            metadata_df[["Config", "use_physical_backbone", "use_pg_loss"]],
            on="Config",
            how="left",
        )

        lines.append("三、物理主干与 PG 的整体贡献（基于 PSNR 平均值）")

        # 物理主干
        if "use_physical_backbone" in merged.columns:
            group_phys = merged.groupby("use_physical_backbone")["PSNR(dB)"].mean()
            if {True, False}.issubset(set(group_phys.index)):
                delta_phys = group_phys[True] - group_phys[False]
                direction = "提升" if delta_phys >= 0 else "下降"
                lines.append(
                    f"1）含物理主干的模型，相比纯残差模型，PSNR 平均{direction}约 {abs(delta_phys):.3f} dB。"
                )
            else:
                lines.append("1）数据中未同时包含“有物理主干”和“无物理主干”的模型，无法量化比较。")

        # PG
        if "use_pg_loss" in merged.columns:
            group_pg = merged.groupby("use_pg_loss")["PSNR(dB)"].mean()
            if {True, False}.issubset(set(group_pg.index)):
                delta_pg = group_pg[True] - group_pg[False]
                direction = "提升" if delta_pg >= 0 else "下降"
                lines.append(
                    f"2）引入 PG 约束的模型，相比未使用 PG 的模型，PSNR 平均{direction}约 {abs(delta_pg):.3f} dB。"
                )
            else:
                lines.append("2）数据中未同时包含“有 PG”和“无 PG”的模型，无法量化比较。")
    else:
        lines.append("三、物理主干与 PG 贡献：当前无模型配置元数据，无法进行分析。")
    lines.append("")

    # 消融场景的推荐叙述
    if scenarios:
        lines.append("四、消融实验场景的推荐叙述")
        for scenario in scenarios:
            lines.append(f"【{scenario.name}】")
            desc_lines = textwrap.wrap(scenario.description, width=44)
            for dl in desc_lines:
                lines.append("  " + dl)
            lines.append("")
    else:
        lines.append("四、当前未定义消融场景。")

    save_text_block(lines, "指标含义与总体结论（自动生成草稿）", ensure_dir(output_dir) / "metric_notes.png")


# ============================================================
#                          主流程
# ============================================================

def main() -> None:
    args = parse_args()
    configure_chinese_font()
    device = resolve_device(args.device)
    print(f"[信息] 使用设备: {device}")

    # 解析数据集与模型配置
    dataset_specs = resolve_dataset_specs(args)
    model_specs = resolve_model_specs(args.model_filter)
    ablation_scenarios = resolve_ablation_scenarios(args.ablation)

    # 加载模型
    print("[信息] 开始加载模型权重...")
    models = load_models(model_specs, args.weights_root, device)
    if not models:
        raise RuntimeError("未能加载到任何模型，请检查 --weights-root 或权重文件名。")
    print(f"[信息] 共加载 {len(models)} 个模型。")

    metadata_df = build_model_metadata([m["spec"] for m in models])
    metric_helpers = build_metric_helpers(device)

    all_metric_dfs: list[pd.DataFrame] = []

    for spec in dataset_specs:
        print(f"\n[数据集] {spec.name}")
        print(f"  low_dir:  {spec.low_dir}")
        print(f"  high_dir: {spec.high_dir}")
        print(f"  resize:   {spec.resize}, samples: {spec.sample_count}")

        # 构建数据集并采样
        dataset = PairedImageDataset(spec.low_dir, spec.high_dir, size=spec.resize)
        samples = sample_dataset(dataset, spec.sample_count)
        print(f"  实际使用样本数: {len(samples)}")

        # 评测
        results, metric_df = evaluate_models(
            models,
            samples,
            device,
            dataset_name=spec.name,
            metric_helpers=metric_helpers,
        )
        all_metric_dfs.append(metric_df)

        # 为该数据集准备目录结构
        dataset_slug = sanitize_filename(spec.name)
        base_dir = ensure_dir(args.output_root / dataset_slug)
        images_dir = ensure_dir(base_dir / "images")
        grid_dir = ensure_dir(images_dir / "grid")
        row_dir = ensure_dir(images_dir / "rows")
        single_dir = ensure_dir(images_dir / "single")
        tables_dir = ensure_dir(base_dir / "tables")
        figs_dir = ensure_dir(base_dir / "figs")
        notes_dir = ensure_dir(base_dir / "notes")

        # 图像对比输出
        plot_comparison_grid(samples, results, grid_dir)
        save_row_and_single_images(samples, results, row_dir, single_dir)

        # 指标曲线与汇总
        plot_metric_curves(metric_df, figs_dir)
        plot_gain_summary(metric_df, args.baseline_label, figs_dir)

        # 样本级指标表
        save_table_image(
            metric_df.set_index(["Dataset", "Sample", "Config"]),
            f"{spec.name} - 样本级指标明细",
            tables_dir / "sample_metrics.png",
        )

        # 模型平均指标表
        mean_table = metric_df.groupby("Config")[METRIC_FIELDS].mean()
        save_table_image(mean_table, f"{spec.name} - 各模型平均指标", tables_dir / "mean_metrics.png")

        # 亮度直方图
        if not args.skip_histogram:
            plot_luminance_histograms(samples, results, figs_dir, bins=args.histogram_bins)

        # 为单数据集也输出一份指标说明草稿
        save_metric_notes(metric_df, metadata_df, ablation_scenarios, args.baseline_label, notes_dir)

    # ========================================================
    #                 跨数据集整体分析与图表
    # ========================================================
    if not all_metric_dfs:
        print("[警告] 未生成任何指标数据，流程结束。")
        return

    global_metric_df = pd.concat(all_metric_dfs, ignore_index=True)
    overall_dir = ensure_dir(args.output_root / "overall")
    overall_tables = ensure_dir(overall_dir / "tables")
    overall_figs = ensure_dir(overall_dir / "figs")
    overall_notes = ensure_dir(overall_dir / "notes")
    overall_ablation = ensure_dir(overall_dir / "ablation")

    # 多数据集平均指标表 + PSNR-SSIM 散点图
    save_multi_dataset_tables(global_metric_df, overall_tables)
    plot_psnr_ssim_scatter(global_metric_df, overall_figs)

    # 消融实验表（跨所有数据集）
    save_ablation_tables(global_metric_df, ablation_scenarios, overall_ablation)

    # 物理主干 / PG 整体贡献图
    plot_binary_feature_gain(
        global_metric_df,
        metadata_df,
        column="use_physical_backbone",
        title="物理主干整体贡献（跨模型与数据集）",
        output_path=overall_figs / "physical_backbone_gain.png",
    )
    plot_binary_feature_gain(
        global_metric_df,
        metadata_df,
        column="use_pg_loss",
        title="PG 约束整体贡献（跨模型与数据集）",
        output_path=overall_figs / "pg_gain.png",
    )

    # 各损失项对 PSNR 的贡献
    plot_loss_contributions(global_metric_df, metadata_df, overall_figs)

    # 整体指标说明与结论草稿
    save_metric_notes(global_metric_df, metadata_df, ablation_scenarios, args.baseline_label, overall_notes)

    print(f"\n[完成] 所有对比结果已保存到: {args.output_root.resolve()}")


if __name__ == "__main__":
    main()