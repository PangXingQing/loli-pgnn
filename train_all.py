import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset, DataLoader
from torchvision import transforms


# ===================== 路径与基础配置 =====================

# 本机数据集根目录（按你的说明）
ROOT_DIR = r"D:\PGNN\LoLI-Street Dataset"

# 训练 / 验证 路径
train_high_path = os.path.join(ROOT_DIR, "Train", "high")
train_low_path = os.path.join(ROOT_DIR, "Train", "low")
val_high_path = os.path.join(ROOT_DIR, "Val", "high")
val_low_path = os.path.join(ROOT_DIR, "Val", "low")

train_low_dir = Path(train_low_path)
train_high_dir = Path(train_high_path)
val_low_dir = Path(val_low_path)
val_high_dir = Path(val_high_path)

# 训练默认使用 Train 目录
low_dir = train_low_dir
gt_dir = train_high_dir

# 基本检查
for p in [train_low_dir, train_high_dir, val_low_dir, val_high_dir]:
    assert p.exists(), f"路径不存在: {p}"

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))

print("训练 low_dir:", low_dir)
print("训练 gt_dir :", gt_dir)
print("验证  low_dir:", val_low_dir)
print("验证  gt_dir :", val_high_dir)

print("路径与基础配置完成。\n")


# ===================== 实验配置开关 =====================

# 1. 纯残差（Residual Only）
# 2. 残差 + PINN（Residual + PINN）
# 3. 残差 + 物理主干（Residual + Physical Backbone）
# 4. 残差 + 物理主干 + PINN（Full Model）

USE_PHYSICAL_BACKBONE = False   # 是否使用物理主干（tone curve + chroma 分离）
USE_PINN_LOSS = True          # 是否使用 PINN 物理约束损失
USE_PARAM_PRIOR = False         # 是否使用参数先验正则（仅当 USE_PHYSICAL_BACKBONE=True 时有效）


def get_experiment_name() -> str:
    parts = []
    if USE_PHYSICAL_BACKBONE:
        parts.append("Phys")
    parts.append("Res")
    if USE_PINN_LOSS:
        parts.append("PINN")
    return "+".join(parts) if parts else "Baseline"


EXPERIMENT_NAME = get_experiment_name()


# ===================== 超参数配置 =====================

SEED = 42

TRAIN_SAMPLE_LIMIT = 2000 # 限制训练样本数，None 表示使用全部
IMAGE_SIZE = 128

BATCH_SIZE = 96
NUM_WORKERS = 0
PIN_MEMORY = torch.cuda.is_available()

BASE_CHANNELS = 32

LR = 5e-4
FINETUNE_LR = 1e-4

EPOCHS = 200          # 主训练 epoch 数
FINETUNE_EPOCHS = 50 # 微调 epoch 数

RES_SCALE = 0.5
TONE_HIDDEN = 64

GAMMA_MIN = 0.3
GAMMA_MAX = 1.5
K_MIN = 0.5
K_MAX = 2.0
PRIOR_MARGIN = 0.3

EPS_TONE = 1e-6
EPS_CHROMA = 1e-3
EPS_CHROMA_LOSS = 1e-3
GRAY_THRESHOLD = 0.08
GREEN_MARGIN = 0.01

W_MSE = 1.0
W_PINN = 0.5 if USE_PINN_LOSS else 0.0
W_PARAM_PRIOR = 0.05 if (USE_PHYSICAL_BACKBONE and USE_PARAM_PRIOR) else 0.0
W_COLOR = 0.3      # 全局颜色均衡损失权重
W_CHROMA = 0.12    # 色度一致性损失权重
W_GRAY = 0.08      # 中性区域保真损失权重
W_GREEN = 0.05     # 绿色溢出抑制损失权重
W_LUMINANCE = 0.15 # 亮度一致性损失权重

GRAD_CLIP = 1.0

# Early Stopping 配置（基于 total loss）
EARLY_STOP_PATIENCE = 5   # 连续多少个 epoch 没有明显改善就停止
EARLY_STOP_DELTA = 1e-4   # “明显变化”的阈值

# 模型保存路径：保存在根目录下
SAVE_PATH = os.path.join(
    ROOT_DIR,
    f"loli_{EXPERIMENT_NAME.lower().replace('+', '_')}.pt"
)

print("模型将保存到:", SAVE_PATH)


# ===================== 随机性与设备 =====================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("使用设备:", device)


# ===================== 工具函数 =====================

def format_seconds(seconds: float) -> str:
    """
    将秒数格式化为 h m s 的组合，例如：
    65 -> '1m 5s'
    3661 -> '1h 1m 1s'
    """
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h > 0:
        parts.append(f"{h}h")
    if m > 0 or h > 0:
        parts.append(f"{m}m")
    parts.append(f"{s}s")
    return " ".join(parts)


# ===================== 数据集定义 =====================

class PairedImageDataset(Dataset):
    """
    简单的配对图像数据集：
    - low_dir 中是低照度图片
    - high_dir 中是对应的高质量图片
    - 通过文件名一一对应
    """
    def __init__(self, low_dir: Path, high_dir: Path, size: int = 128):
        self.low_dir = Path(low_dir)
        self.high_dir = Path(high_dir)
        self.size = size

        exts = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
        low_files = [
            f for f in os.listdir(self.low_dir)
            if os.path.splitext(f.lower())[1] in exts
        ]
        low_files = sorted(low_files)

        self.pairs = []
        for fname in low_files:
            low_path = self.low_dir / fname
            high_path = self.high_dir / fname
            if high_path.exists():
                self.pairs.append((low_path, high_path))

        if len(self.pairs) == 0:
            raise RuntimeError("未找到任何配对图片，请检查 Train/Val 目录和文件名是否一致。")

        self.transform = transforms.Compose([
            transforms.Resize((self.size, self.size)),
            transforms.ToTensor(),  # 转为 [0,1] 的 float tensor, CxHxW
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        low_path, high_path = self.pairs[idx]
        low_img = Image.open(low_path).convert("RGB")
        high_img = Image.open(high_path).convert("RGB")

        low_tensor = self.transform(low_img)
        high_tensor = self.transform(high_img)

        # 返回第三个值为图像名，方便调试
        return low_tensor, high_tensor, os.path.basename(low_path)


# ===================== 颜色空间与物理先验工具 =====================

def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    low = x / 12.92
    high = ((x + 0.055) / 1.055).pow(2.4)
    return torch.where(x <= 0.04045, low, high).clamp(0.0, 1.0)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    low = x * 12.92
    high = 1.055 * torch.pow(x.clamp(min=1e-8), 1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, low, high).clamp(0.0, 1.0)


def luminance(img_lin: torch.Tensor) -> torch.Tensor:
    r, g, b = img_lin[:, 0:1], img_lin[:, 1:2], img_lin[:, 2:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return lum.squeeze(1).clamp(1e-8, 1.0)


def tone_curve(y_in: torch.Tensor, gamma: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    gamma_eff = gamma.clamp(GAMMA_MIN, GAMMA_MAX + PRIOR_MARGIN)
    k_eff = k.clamp(K_MIN, K_MAX + PRIOR_MARGIN)
    y_safe = y_in.clamp(EPS_TONE, 1.0)
    tone = torch.pow(y_safe, gamma_eff.unsqueeze(-1))
    tone = k_eff.unsqueeze(-1) * tone
    return tone.clamp(0.0, 1.0)


# ===================== 各种损失函数 =====================

def loss_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def loss_param_prior(gamma: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    gamma_upper = F.relu(gamma - GAMMA_MAX)
    gamma_lower = F.relu(GAMMA_MIN - gamma)
    k_upper = F.relu(k - K_MAX)
    k_lower = F.relu(K_MIN - k)
    penalty = gamma_upper.pow(2) + gamma_lower.pow(2) + k_upper.pow(2) + k_lower.pow(2)
    return penalty.mean()


def loss_color_balance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_mean = pred.mean(dim=[2, 3])
    target_mean = target.mean(dim=[2, 3])
    pred_norm = pred_mean / (pred_mean.sum(dim=1, keepdim=True) + 1e-6)
    target_norm = target_mean / (target_mean.sum(dim=1, keepdim=True) + 1e-6)
    return F.l1_loss(pred_norm, target_norm)


def loss_chroma_consistency(pred_lin: torch.Tensor, target_lin: torch.Tensor) -> torch.Tensor:
    pred_lum = luminance(pred_lin)
    target_lum = luminance(target_lin)
    pred_chroma = pred_lin / (pred_lum.unsqueeze(1) + EPS_CHROMA_LOSS)
    target_chroma = target_lin / (target_lum.unsqueeze(1) + EPS_CHROMA_LOSS)
    pred_chroma = pred_chroma.clamp(0.0, 3.0)
    target_chroma = target_chroma.clamp(0.0, 3.0)
    return F.l1_loss(pred_chroma, target_chroma)


def loss_gray_preservation(pred: torch.Tensor, target: torch.Tensor,
                           threshold: float = GRAY_THRESHOLD) -> torch.Tensor:
    target_centered = target - target.mean(dim=1, keepdim=True)
    max_dev = target_centered.abs().max(dim=1, keepdim=True).values
    gray_mask = (max_dev < threshold).float()

    pred_centered = pred - pred.mean(dim=1, keepdim=True)
    weighted_dev = (pred_centered.abs() * gray_mask).sum()
    mask_sum = gray_mask.sum() * pred.size(1) + 1e-6
    return weighted_dev / mask_sum


def loss_green_balance(pred: torch.Tensor, margin: float = GREEN_MARGIN) -> torch.Tensor:
    r, g, b = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
    rb_mean = (r + b) * 0.5
    excess = torch.clamp(g - rb_mean - margin, min=0.0)
    return excess.mean()


def loss_luminance_match(pred_lin: torch.Tensor, target_lin: torch.Tensor) -> torch.Tensor:
    pred_lum = luminance(pred_lin)
    target_lum = luminance(target_lin)
    return F.l1_loss(pred_lum, target_lum)


# ===================== 模型结构定义 =====================

class ToneCurveHead(nn.Module):
    def __init__(self, in_channels: int = 3, hidden: int = 64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.gamma_out = nn.Linear(hidden, 1)
        self.k_out = nn.Linear(hidden, 1)

        nn.init.zeros_(self.gamma_out.weight)
        nn.init.constant_(self.gamma_out.bias, 0.0)
        nn.init.zeros_(self.k_out.weight)
        nn.init.constant_(self.k_out.bias, 0.0)

    def forward(self, x: torch.Tensor):
        pooled = torch.flatten(self.pool(x), 1)
        feat = self.mlp(pooled)
        # 使用了更宽泛的gamma和k
        gamma = GAMMA_MIN + torch.sigmoid(self.gamma_out(feat)) * (GAMMA_MAX - GAMMA_MIN)
        k = K_MIN + torch.sigmoid(self.k_out(feat)) * (K_MAX - K_MIN)
        # gamma = GAMMA_MIN + 0.5 * torch.sigmoid(self.gamma_out(feat)) * (GAMMA_MAX - GAMMA_MIN)
        # k = K_MIN + 0.5 * torch.sigmoid(self.k_out(feat)) * (K_MAX - K_MIN)
        return gamma, k


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bn_momentum: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch, momentum=bn_momentum),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch, momentum=bn_momentum),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch * 2, out_ch)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        if diff_y != 0 or diff_x != 0:
            x1 = F.pad(
                x1,
                [diff_x // 2, diff_x - diff_x // 2,
                 diff_y // 2, diff_y - diff_y // 2]
            )
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 3,
                 base_ch: int = 32, final_activation: nn.Module | None = None):
        super().__init__()
        self.inc = DoubleConv(in_channels, base_ch)
        self.down1 = Down(base_ch, base_ch * 2)
        self.down2 = Down(base_ch * 2, base_ch * 4)
        self.down3 = Down(base_ch * 4, base_ch * 8)
        self.down4 = Down(base_ch * 8, base_ch * 16)

        self.up1 = Up(base_ch * 16, base_ch * 8)
        self.up2 = Up(base_ch * 8, base_ch * 4)
        self.up3 = Up(base_ch * 4, base_ch * 2)
        self.up4 = Up(base_ch * 2, base_ch)

        self.outc = nn.Conv2d(base_ch, out_channels, kernel_size=1)
        self.final_activation = final_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        x = self.outc(x)
        if self.final_activation is not None:
            x = self.final_activation(x)
        return x


class ConfigurableEnhancer(nn.Module):
    """
    可配置的图像增强模型：
    1. 纯残差网络（use_physical_backbone=False）
    2. 物理主干 + 残差网络（use_physical_backbone=True）
    """
    def __init__(self, base_ch: int = 32, tone_hidden: int = 64,
                 res_scale: float = 0.1, use_physical_backbone: bool = True):
        super().__init__()
        self.use_physical_backbone = use_physical_backbone

        if self.use_physical_backbone:
            self.tone_head = ToneCurveHead(in_channels=3, hidden=tone_hidden)
            self.residual_net = UNet(in_channels=6, out_channels=3,
                                     base_ch=base_ch, final_activation=None)
        else:
            self.residual_net = UNet(in_channels=3, out_channels=3,
                                     base_ch=base_ch, final_activation=None)

        self.res_scale = res_scale

    def forward(self, x: torch.Tensor):
        x = x.clamp(0.0, 1.0)

        if self.use_physical_backbone:
            lin = srgb_to_linear(x)
            y_in = luminance(lin)
            gamma, k = self.tone_head(lin)
            y_phy = tone_curve(y_in, gamma, k)

            chroma = lin / (y_in.unsqueeze(1) + EPS_CHROMA)
            chroma = chroma.clamp(0.0, 2.0)

            rgb_phy_lin = (chroma * y_phy.unsqueeze(1)).clamp(0.0, 1.0)
            base_rgb = linear_to_srgb(rgb_phy_lin)

            residual_in = torch.cat([x, base_rgb], dim=1)
            residual = torch.tanh(self.residual_net(residual_in)) * self.res_scale
            y_pred = (base_rgb + residual).clamp(0.0, 1.0)
            y_pred_lin = srgb_to_linear(y_pred)

            return y_pred, base_rgb, y_pred_lin, y_phy, gamma, k
        else:
            residual = torch.tanh(self.residual_net(x)) * self.res_scale
            y_pred = (x + residual).clamp(0.0, 1.0)

            dummy_base = x.clone()
            dummy_lin = srgb_to_linear(y_pred)
            dummy_lum = luminance(dummy_lin)
            dummy_gamma = torch.ones(x.size(0), 1, device=x.device) * 0.9
            dummy_k = torch.ones(x.size(0), 1, device=x.device) * 1.0

            return y_pred, dummy_base, dummy_lin, dummy_lum, dummy_gamma, dummy_k


# ===================== 训练主流程 =====================

def main():
    # 构建数据集与 DataLoader
    dataset = PairedImageDataset(low_dir, gt_dir, size=IMAGE_SIZE)

    if TRAIN_SAMPLE_LIMIT is not None and TRAIN_SAMPLE_LIMIT > 0:
        n_train = min(TRAIN_SAMPLE_LIMIT, len(dataset))
    else:
        n_train = len(dataset)

    if n_train == 0:
        raise RuntimeError("训练数据为空，请检查配对结果或 TRAIN_SAMPLE_LIMIT 设置。")

    indices = random.sample(range(len(dataset)), n_train)
    train_ds = Subset(dataset, indices)

    loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    # 构建模型
    model = ConfigurableEnhancer(
        base_ch=BASE_CHANNELS,
        tone_hidden=TONE_HIDDEN,
        res_scale=RES_SCALE,
        use_physical_backbone=USE_PHYSICAL_BACKBONE,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

    # -------- 主训练循环 --------
    print(f"\n开始训练 [{EXPERIMENT_NAME}] ...")
    train_start = time.perf_counter()
    epoch_durations = []

    best_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()

        total_loss_sum = mse_sum = pinn_sum = prior_sum = color_sum = 0.0
        chroma_sum = gray_sum = green_sum = lum_sum = 0.0
        gamma_track = k_track = 0.0
        batch_count = 0

        for xb, yb, _ in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            target_lin = srgb_to_linear(yb)

            optimizer.zero_grad()
            y_pred, base_rgb, y_pred_lin, y_phy, gamma, k = model(xb)

            l_mse = loss_mse(y_pred, yb)
            l_pinn = (F.l1_loss(luminance(y_pred_lin), y_phy)
                      if USE_PINN_LOSS else torch.tensor(0.0, device=device))
            l_prior = (loss_param_prior(gamma, k)
                       if (USE_PHYSICAL_BACKBONE and USE_PARAM_PRIOR)
                       else torch.tensor(0.0, device=device))
            l_color = (loss_color_balance(y_pred, yb)
                       if W_COLOR > 0.0 else torch.tensor(0.0, device=device))
            l_chroma = (loss_chroma_consistency(y_pred_lin, target_lin)
                        if W_CHROMA > 0.0 else torch.tensor(0.0, device=device))
            l_gray = (loss_gray_preservation(y_pred, yb)
                      if W_GRAY > 0.0 else torch.tensor(0.0, device=device))
            l_green = (loss_green_balance(y_pred)
                       if W_GREEN > 0.0 else torch.tensor(0.0, device=device))
            l_lum = (loss_luminance_match(y_pred_lin, target_lin)
                     if W_LUMINANCE > 0.0 else torch.tensor(0.0, device=device))

            loss = (
                W_MSE * l_mse
                + W_PINN * l_pinn
                + W_PARAM_PRIOR * l_prior
                + W_COLOR * l_color
                + W_CHROMA * l_chroma
                + W_GRAY * l_gray
                + W_GREEN * l_green
                + W_LUMINANCE * l_lum
            )

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"检测到 NaN/Inf 在 epoch {epoch}，跳过该 batch")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            bs = xb.size(0)
            total_loss_sum += loss.item() * bs
            mse_sum += l_mse.item() * bs
            pinn_sum += l_pinn.item() * bs
            prior_sum += l_prior.item() * bs
            color_sum += l_color.item() * bs
            chroma_sum += l_chroma.item() * bs
            gray_sum += l_gray.item() * bs
            green_sum += l_green.item() * bs
            lum_sum += l_lum.item() * bs

            if USE_PHYSICAL_BACKBONE:
                gamma_track += gamma.detach().mean().item() * bs
                k_track += k.detach().mean().item() * bs

            batch_count += bs

        epoch_time = time.perf_counter() - epoch_start
        epoch_durations.append(epoch_time)
        elapsed_total = time.perf_counter() - train_start
        avg_epoch_time = sum(epoch_durations) / len(epoch_durations) if epoch_durations else 0.0
        predicted_total = avg_epoch_time * EPOCHS
        remaining_time = max(predicted_total - elapsed_total, 0.0)

        time_msg = (
            f"Epoch耗时: {format_seconds(epoch_time)} | "
            f"预计总耗时: {format_seconds(predicted_total)} | "
            f"剩余估计: {format_seconds(remaining_time)}"
        )

        if batch_count > 0:
            avg_total = total_loss_sum / batch_count
            msg = (
                f"Epoch {epoch}/{EPOCHS} - "
                f"Total: {avg_total:.6f} | "
                f"MSE: {mse_sum / batch_count:.6f}"
            )
            if USE_PINN_LOSS:
                msg += f" | PINN: {pinn_sum / batch_count:.6f}"
            if USE_PHYSICAL_BACKBONE and USE_PARAM_PRIOR:
                msg += f" | Prior: {prior_sum / batch_count:.6f}"
            if W_COLOR > 0.0:
                msg += f" | Color: {color_sum / batch_count:.6f}"
            if W_CHROMA > 0.0:
                msg += f" | Chroma: {chroma_sum / batch_count:.6f}"
            if W_GRAY > 0.0:
                msg += f" | Gray: {gray_sum / batch_count:.6f}"
            if W_GREEN > 0.0:
                msg += f" | Green: {green_sum / batch_count:.6f}"
            if W_LUMINANCE > 0.0:
                msg += f" | Lum: {lum_sum / batch_count:.6f}"
            if USE_PHYSICAL_BACKBONE:
                msg += f" | gamma: {gamma_track / batch_count:.3f} | k: {k_track / batch_count:.3f}"
            msg += f" | {time_msg}"
            print(msg)
        else:
            print(f"Epoch {epoch}/{EPOCHS} - 所有 batch 都失败 | {time_msg}")
            avg_total = float("inf")

        # Early Stopping 逻辑（基于 total loss）
        if avg_total + EARLY_STOP_DELTA < best_loss:
            best_loss = avg_total
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"Early stopping: total loss 在连续 {EARLY_STOP_PATIENCE} 个 epoch 没有明显下降。")
                break

    # -------- 微调阶段（可选） --------
    if FINETUNE_EPOCHS > 0:
        print(f"\n开始微调 [{EXPERIMENT_NAME}] ...")
        for g in optimizer.param_groups:
            g["lr"] = FINETUNE_LR

        finetune_start = time.perf_counter()
        finetune_epoch_times = []

        best_ft_loss = float("inf")
        ft_no_improve = 0

        for epoch in range(1, FINETUNE_EPOCHS + 1):
            ft_epoch_start = time.perf_counter()
            model.train()

            total_loss_sum = mse_sum = pinn_sum = prior_sum = color_sum = 0.0
            chroma_sum = gray_sum = green_sum = lum_sum = 0.0
            gamma_track = k_track = 0.0
            batch_count = 0

            for xb, yb, _ in loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                target_lin = srgb_to_linear(yb)

                optimizer.zero_grad()
                y_pred, base_rgb, y_pred_lin, y_phy, gamma, k = model(xb)

                l_mse = loss_mse(y_pred, yb)
                l_pinn = (F.l1_loss(luminance(y_pred_lin), y_phy)
                          if USE_PINN_LOSS else torch.tensor(0.0, device=device))
                l_prior = (loss_param_prior(gamma, k)
                           if (USE_PHYSICAL_BACKBONE and USE_PARAM_PRIOR)
                           else torch.tensor(0.0, device=device))
                l_color = (loss_color_balance(y_pred, yb)
                           if W_COLOR > 0.0 else torch.tensor(0.0, device=device))
                l_chroma = (loss_chroma_consistency(y_pred_lin, target_lin)
                            if W_CHROMA > 0.0 else torch.tensor(0.0, device=device))
                l_gray = (loss_gray_preservation(y_pred, yb)
                          if W_GRAY > 0.0 else torch.tensor(0.0, device=device))
                l_green = (loss_green_balance(y_pred)
                           if W_GREEN > 0.0 else torch.tensor(0.0, device=device))
                l_lum = (loss_luminance_match(y_pred_lin, target_lin)
                         if W_LUMINANCE > 0.0 else torch.tensor(0.0, device=device))

                loss = (
                    W_MSE * l_mse
                    + W_PINN * l_pinn
                    + W_PARAM_PRIOR * l_prior
                    + W_COLOR * l_color
                    + W_CHROMA * l_chroma
                    + W_GRAY * l_gray
                    + W_GREEN * l_green
                    + W_LUMINANCE * l_lum
                )

                if torch.isnan(loss) or torch.isinf(loss):
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

                bs = xb.size(0)
                total_loss_sum += loss.item() * bs
                mse_sum += l_mse.item() * bs
                pinn_sum += l_pinn.item() * bs
                prior_sum += l_prior.item() * bs
                color_sum += l_color.item() * bs
                chroma_sum += l_chroma.item() * bs
                gray_sum += l_gray.item() * bs
                green_sum += l_green.item() * bs
                lum_sum += l_lum.item() * bs

                if USE_PHYSICAL_BACKBONE:
                    gamma_track += gamma.detach().mean().item() * bs
                    k_track += k.detach().mean().item() * bs

                batch_count += bs

            ft_epoch_time = time.perf_counter() - ft_epoch_start
            finetune_epoch_times.append(ft_epoch_time)
            ft_elapsed = time.perf_counter() - finetune_start
            ft_avg = sum(finetune_epoch_times) / len(finetune_epoch_times) if finetune_epoch_times else 0.0
            ft_pred_total = ft_avg * FINETUNE_EPOCHS
            ft_remaining = max(ft_pred_total - ft_elapsed, 0.0)

            ft_time_msg = (
                f"Epoch耗时: {format_seconds(ft_epoch_time)} | "
                f"预计总耗时: {format_seconds(ft_pred_total)} | "
                f"剩余估计: {format_seconds(ft_remaining)}"
            )

            if batch_count > 0:
                avg_total = total_loss_sum / batch_count
                msg = (
                    f"[Finetune] Epoch {epoch}/{FINETUNE_EPOCHS} - "
                    f"Total: {avg_total:.6f} | "
                    f"MSE: {mse_sum / batch_count:.6f}"
                )
                if USE_PINN_LOSS:
                    msg += f" | PINN: {pinn_sum / batch_count:.6f}"
                if USE_PHYSICAL_BACKBONE and USE_PARAM_PRIOR:
                    msg += f" | Prior: {prior_sum / batch_count:.6f}"
                if W_COLOR > 0.0:
                    msg += f" | Color: {color_sum / batch_count:.6f}"
                if W_CHROMA > 0.0:
                    msg += f" | Chroma: {chroma_sum / batch_count:.6f}"
                if W_GRAY > 0.0:
                    msg += f" | Gray: {gray_sum / batch_count:.6f}"
                if W_GREEN > 0.0:
                    msg += f" | Green: {green_sum / batch_count:.6f}"
                if W_LUMINANCE > 0.0:
                    msg += f" | Lum: {lum_sum / batch_count:.6f}"
                if USE_PHYSICAL_BACKBONE:
                    msg += f" | gamma: {gamma_track / batch_count:.3f} | k: {k_track / batch_count:.3f}"
                msg += f" | {ft_time_msg}"
                print(msg)
            else:
                print(f"[Finetune] Epoch {epoch}/{FINETUNE_EPOCHS} - 所有 batch 都失败 | {ft_time_msg}")
                avg_total = float("inf")

            # 微调阶段的 early stopping
            if avg_total + EARLY_STOP_DELTA < best_ft_loss:
                best_ft_loss = avg_total
                ft_no_improve = 0
            else:
                ft_no_improve += 1
                if ft_no_improve >= EARLY_STOP_PATIENCE:
                    print(f"[Finetune] Early stopping: total loss 在连续 {EARLY_STOP_PATIENCE} 个 epoch 没有明显下降。")
                    break

    # -------- 保存模型 --------
    model.eval()
    save_path = Path(SAVE_PATH)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print("\n已保存权重到:", save_path)
    print("实验配置:", EXPERIMENT_NAME)


if __name__ == "__main__":
    main()