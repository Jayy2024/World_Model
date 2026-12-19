"""
Level 2 World Model with Video Export (Conv-VAE + GRU Dynamics)
===============================================================
A visual Ha & Schmidhuber-style World Model in PyTorch that learns physics
purely from 64x64 RGB image frames and exports side-by-side Real vs. Imagined
rollout videos.

Pipeline:
    1. 2D RGB Arena Environment : 64x64 RGB frames of a bright ball with a short
                                  motion trail bouncing inside a framed arena
                                  with a colored target block and obstacle.
    2. Dataset Collection       : 400 episodes x 32 frames (360 train / 40 val).
    3. Vision Model (Conv-VAE)  : Compresses 64x64x3 frames -> 16D latent z -> 64x64x3.
                                  Saves `level2_vae_recon.png` to verify quality.
    4. Memory Model (GRU)       : Predicts z_{t+1} from (z_t, one_hot(action_t)).
    5. Imagination & Video      : Feeds ONLY frame 0 to the encoder, rolls out 30
                                  steps purely in latent imagination, and exports:
                                  - `level2_rollout.gif` (PillowWriter)
                                  - `level2_rollout.mp4` (FFMpegWriter if available)
                                  - `level2_filmstrip.png` (keyframe strip)
"""

import os
import glob
import shutil
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter


# ---------------------------------------------------------------------------
# 1. 2D RGB Arena Environment
# ---------------------------------------------------------------------------
# Discrete actions: 0=stay, 1=left, 2=right, 3=up, 4=down
ACTION_MAP = {
    0: (0.0, 0.0),    # Stay
    1: (-1.0, 0.0),   # Left
    2: (1.0, 0.0),    # Right
    3: (0.0, -1.0),   # Up (smaller row index = higher on screen)
    4: (0.0, 1.0),    # Down
}

# Fixed colored target block (green) & obstacle block (coral-red) in [-1, 1] coords
TARGET_CENTER = (0.50, -0.45)
TARGET_HALF_SIZE = 0.14

OBSTACLE_CENTER = (-0.15, 0.15)
OBSTACLE_HALF_SIZE = 0.18


def step_arena(x, y, vx, vy, action, dt=0.1):
    """
    Simulate one step of 2D ball physics inside [-1.0, 1.0]^2.
    Includes damping (0.94), outer wall bounces (-0.8), and bouncing off the obstacle block.
    """
    ax, ay = ACTION_MAP[int(action)]
    vx_next = 0.94 * vx + ax * 1.9 * dt
    vy_next = 0.94 * vy + ay * 1.9 * dt

    x_next = x + vx_next * dt
    y_next = y + vy_next * dt

    # Outer arena wall bounces
    if x_next > 1.0:
        x_next = 1.0
        vx_next *= -0.8
    elif x_next < -1.0:
        x_next = -1.0
        vx_next *= -0.8

    if y_next > 1.0:
        y_next = 1.0
        vy_next *= -0.8
    elif y_next < -1.0:
        y_next = -1.0
        vy_next *= -0.8

    # Simple axis-aligned bounce against the colored obstacle block
    ox, oy = OBSTACLE_CENTER
    pad = OBSTACLE_HALF_SIZE + 0.08
    if abs(x_next - ox) < pad and abs(y_next - oy) < pad:
        dx = x_next - ox
        dy = y_next - oy
        if abs(dx) > abs(dy):
            x_next = ox + np.sign(dx) * pad
            vx_next *= -0.8
        else:
            y_next = oy + np.sign(dy) * pad
            vy_next *= -0.8

    return x_next, y_next, vx_next, vy_next


def _coord_to_pixel(val, img_size=64, margin=6.0):
    usable = (img_size - 1) - 2.0 * margin
    return margin + ((val + 1.0) * 0.5) * usable


def render_rgb_frame(trail, img_size=64):
    """
    Render a 64x64x3 uint8 RGB frame showing:
      - Dark navy arena with a bright cyan-blue outer frame
      - Glowing emerald target block
      - Coral-orange obstacle block
      - Bright yellow-white ball with a short fading motion trail
    """
    img = np.zeros((img_size, img_size, 3), dtype=np.float32)
    img[:, :] = np.array([0.05, 0.06, 0.11], dtype=np.float32)  # Dark navy background

    # Framed arena border (2 pixels thick)
    border_color = np.array([0.20, 0.55, 0.75], dtype=np.float32)
    img[:2, :] = border_color
    img[-2:, :] = border_color
    img[:, :2] = border_color
    img[:, -2:] = border_color

    yy, xx = np.mgrid[0:img_size, 0:img_size]

    # Draw green target block
    tx = _coord_to_pixel(TARGET_CENTER[0], img_size)
    ty = _coord_to_pixel(TARGET_CENTER[1], img_size)
    t_half_px = TARGET_HALF_SIZE * ((img_size - 1 - 12.0) * 0.5)
    target_mask = (np.abs(xx - tx) <= t_half_px) & (np.abs(yy - ty) <= t_half_px)
    img[target_mask] = np.array([0.15, 0.85, 0.45], dtype=np.float32)

    # Draw coral-red obstacle block
    ox = _coord_to_pixel(OBSTACLE_CENTER[0], img_size)
    oy = _coord_to_pixel(OBSTACLE_CENTER[1], img_size)
    o_half_px = OBSTACLE_HALF_SIZE * ((img_size - 1 - 12.0) * 0.5)
    obs_mask = (np.abs(xx - ox) <= o_half_px) & (np.abs(yy - oy) <= o_half_px)
    img[obs_mask] = np.array([0.90, 0.30, 0.25], dtype=np.float32)

    # Draw short fading motion trail (oldest -> newest)
    n_trail = len(trail)
    for idx, (px, py) in enumerate(trail):
        cx = _coord_to_pixel(px, img_size)
        cy = _coord_to_pixel(py, img_size)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

        if idx == n_trail - 1:
            # Current ball: bright warm yellow-white
            alpha = np.clip((4.5 - dist) / 1.4, 0.0, 1.0)
            color = np.array([1.0, 0.95, 0.40], dtype=np.float32)
        else:
            # Crisp cyan motion trail so CoordConv VAE preserves velocity from Frame 0
            fade = 0.55 + 0.40 * (idx / max(1, n_trail - 1))
            radius = 2.6 + 1.0 * (idx / max(1, n_trail - 1))
            alpha = fade * np.clip((radius - dist) / 1.2, 0.0, 1.0)
            color = np.array([0.20, 0.90, 1.0], dtype=np.float32)

        img = img * (1.0 - alpha[..., None]) + color * alpha[..., None]

    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Dataset Collection (900 Episodes x 32 Frames, stored cleanly as uint8)
# ---------------------------------------------------------------------------
def collect_dataset(n_episodes=400, episode_len=32, trail_len=5):
    """
    Collect episodes of (frames, actions) with random initial states and actions.
    Frames are stored as uint8 (N, T, 3, 64, 64) to keep RAM usage lightweight.
    """
    frames = np.zeros((n_episodes, episode_len, 3, 64, 64), dtype=np.uint8)
    actions = np.zeros((n_episodes, episode_len), dtype=np.int64)

    ox, oy = OBSTACLE_CENTER
    pad = OBSTACLE_HALF_SIZE + 0.15

    for ep in range(n_episodes):
        # Sample initial position outside the obstacle
        while True:
            x = float(np.random.uniform(-0.85, 0.85))
            y = float(np.random.uniform(-0.85, 0.85))
            if not (abs(x - ox) < pad and abs(y - oy) < pad):
                break

        vx = float(np.random.uniform(-1.6, 1.6))
        vy = float(np.random.uniform(-1.6, 1.6))
        trail = [(x, y)]

        # Warm up 3 steps so frame t=0 already displays a clear motion trail
        warmup_action = int(np.random.randint(0, 5))
        for _ in range(trail_len - 1):
            x, y, vx, vy = step_arena(x, y, vx, vy, warmup_action)
            trail.append((x, y))

        action = warmup_action
        for t in range(episode_len):
            rgb = render_rgb_frame(trail[-trail_len:])  # (64, 64, 3)
            frames[ep, t] = np.transpose(rgb, (2, 0, 1))  # -> (3, 64, 64)

            # Hold random actions briefly or switch randomly so motion is rich
            if t % 3 == 0:
                action = int(np.random.randint(0, 5))
            actions[ep, t] = action

            x, y, vx, vy = step_arena(x, y, vx, vy, action)
            trail.append((x, y))

    return torch.from_numpy(frames), torch.from_numpy(actions)


# ---------------------------------------------------------------------------
# 3. Vision Model: Conv-VAE (64x64x3 <-> Latent z of dim 16)
# ---------------------------------------------------------------------------
def _add_coords(x):
    """Append normalized [-1, 1] (x, y) coordinate channels (CoordConv) to feature maps."""
    b, _, h, w = x.shape
    xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
    ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, 2, h, w)
    return torch.cat([x, coords], dim=1)


class ConvVAE(nn.Module):
    """CoordConv-VAE: compresses a 64x64x3 RGB image into 16D latent z and back smoothly."""

    def __init__(self, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: (3+2=5, 64, 64) -> (16, 32, 32) -> (32, 16, 16) -> (48, 8, 8) -> (64, 4, 4)
        self.enc_conv = nn.Sequential(
            nn.Conv2d(5, 16, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 48, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )
        self.enc_fc = nn.Linear(64 * 4 * 4, 128)
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

        # Decoder with CoordConv at 4x4 bottleneck and 32x32 output stage
        self.dec_fc1 = nn.Linear(latent_dim, 128)
        self.dec_fc2 = nn.Linear(128, 64 * 4 * 4)
        self.dec_up1 = nn.Sequential(
            nn.ConvTranspose2d(66, 48, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(48, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )
        self.dec_out = nn.Sequential(
            nn.ConvTranspose2d(18, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc_conv(_add_coords(x))
        h = F.leaky_relu(self.enc_fc(h.reshape(x.size(0), -1)), 0.2)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        h = F.leaky_relu(self.dec_fc1(z), 0.2)
        h = F.leaky_relu(self.dec_fc2(h), 0.2).reshape(z.size(0), 64, 4, 4)
        h = self.dec_up1(_add_coords(h))
        return self.dec_out(_add_coords(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def _eval_vae_epoch(vae, loader, device, kl_weight):
    vae.eval()
    total_loss, total_recon, n_items = 0.0, 0.0, 0
    with torch.no_grad():
        for (bx_u8,) in loader:
            bx = bx_u8.to(device=device, dtype=torch.float32) / 255.0
            recon, mu, logvar = vae(bx)
            bs = bx.size(0)
            recon_l = F.mse_loss(recon, bx, reduction="sum") / bs
            kl_l = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / bs
            total_loss += (recon_l + kl_weight * kl_l).item() * bs
            total_recon += recon_l.item() * bs
            n_items += bs
    return total_loss / n_items, total_recon / n_items


def _save_rolling_checkpoint(ckpt_dir, prefix, epoch, model, optimizer, scheduler, last_loss, keep_last=5):
    """Save checkpoint for `epoch` and keep only the most recent `keep_last` checkpoints."""
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"{prefix}_epoch_{epoch:04d}.pt")
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "last_loss": float(last_loss),
        },
        path,
    )
    existing = sorted(glob.glob(os.path.join(ckpt_dir, f"{prefix}_epoch_*.pt")))
    for old_path in existing[:-keep_last]:
        os.remove(old_path)


def _load_latest_checkpoint(ckpt_dir, prefix, model, optimizer, scheduler, device, target_epochs):
    """Load the latest checkpoint for `prefix` if one exists, returning (start_epoch, last_loss)."""
    existing = sorted(glob.glob(os.path.join(ckpt_dir, f"{prefix}_epoch_*.pt")))
    if not existing:
        return 1, None
    latest_path = existing[-1]
    ckpt = torch.load(latest_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scheduler.T_max = max(target_epochs, ckpt["epoch"])
    return int(ckpt["epoch"]) + 1, ckpt.get("last_loss", None)


def train_vae(vae, train_frames, val_frames, device, epochs=45, batch_size=256, lr=2.5e-3, kl_weight=0.005, ckpt_dir="checkpoints", resume=True):
    """Train Conv-VAE on RGB frames, saving the last 5 epoch checkpoints for resuming."""
    train_flat = train_frames.reshape(-1, 3, 64, 64)
    val_flat = val_frames.reshape(-1, 3, 64, 64)

    train_loader = DataLoader(TensorDataset(train_flat), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_flat), batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.Adam(vae.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-4)

    start_epoch, last_tr_loss = (
        _load_latest_checkpoint(ckpt_dir, "vae", vae, optimizer, scheduler, device, epochs)
        if resume
        else (1, None)
    )
    if start_epoch > epochs:
        val_loss, val_recon = _eval_vae_epoch(vae, val_loader, device, kl_weight)
        print(f"Stage 1: Loaded Conv-VAE checkpoint at epoch {start_epoch - 1}/{epochs} (already complete). Val Recon: {val_recon:.4f}")
        return (last_tr_loss if last_tr_loss is not None else val_loss, val_loss, val_recon)

    print(f"Stage 1: Training Vision Model (CoordConv-VAE) from epoch {start_epoch} to {epochs}...")
    tr_avg = last_tr_loss if last_tr_loss is not None else 0.0
    best_val_recon = float("inf")
    best_vae_path = os.path.join(ckpt_dir, "vae_best.pt")

    for epoch in range(start_epoch, epochs + 1):
        vae.train()
        tr_loss, tr_recon, tr_kl, n_items = 0.0, 0.0, 0.0, 0
        # Gradual KL warmup over first 5 epochs so the encoder first locks onto ball + trail
        eff_kl = kl_weight * min(1.0, epoch / 5.0)

        for (bx_u8,) in train_loader:
            bx = bx_u8.to(device=device, dtype=torch.float32) / 255.0
            optimizer.zero_grad()
            recon, mu, logvar = vae(bx)

            bs = bx.size(0)
            # Weight foreground (ball, cyan trail, blocks) 4x higher than dark navy background
            fg_weight = 1.0 + 4.0 * (bx.max(dim=1, keepdim=True).values > 0.25).float()
            recon_l = torch.sum(fg_weight * (recon - bx) ** 2) / bs
            kl_l = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / bs
            loss = recon_l + eff_kl * kl_l
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * bs
            tr_recon += recon_l.item() * bs
            tr_kl += kl_l.item() * bs
            n_items += bs

        scheduler.step()
        tr_avg = tr_loss / n_items
        _save_rolling_checkpoint(ckpt_dir, "vae", epoch, vae, optimizer, scheduler, tr_avg, keep_last=5)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            val_loss, val_recon = _eval_vae_epoch(vae, val_loader, device, kl_weight)
            if val_recon < best_val_recon:
                best_val_recon = val_recon
                os.makedirs(ckpt_dir, exist_ok=True)
                torch.save(vae.state_dict(), best_vae_path)
            print(
                f"  VAE Epoch {epoch:2d}/{epochs} | "
                f"Train: {tr_avg:.4f} (Recon: {tr_recon / n_items:.4f}, KL: {tr_kl / n_items:.2f}) | "
                f"Val: {val_loss:.4f} (Recon: {val_recon:.4f})"
            )

    if os.path.exists(best_vae_path):
        vae.load_state_dict(torch.load(best_vae_path, map_location=device))
    final_val_loss, final_val_recon = _eval_vae_epoch(vae, val_loader, device, kl_weight)
    return (tr_avg, final_val_loss, final_val_recon)


@torch.no_grad()
def save_vae_recon_check(vae, val_frames, device, save_path="level2_vae_recon.png", n_samples=8):
    """Save a quick original vs. reconstructed comparison grid from validation frames."""
    vae.eval()
    sample_u8 = val_frames[:n_samples, 10]  # Pick frame t=10 from first 8 val episodes
    sample = sample_u8.to(device=device, dtype=torch.float32) / 255.0
    mu, _ = vae.encode(sample)
    recon = vae.decode(mu).cpu().numpy()
    orig = sample.cpu().numpy()

    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 1.4, 3.1))
    for i in range(n_samples):
        axes[0, i].imshow(np.transpose(orig[i], (1, 2, 0)))
        axes[0, i].axis("off")
        axes[1, i].imshow(np.transpose(recon[i], (1, 2, 0)))
        axes[1, i].axis("off")

    axes[0, 0].text(-0.15, 0.5, "Original", transform=axes[0, 0].transAxes, va="center", ha="right", fontweight="bold")
    axes[1, 0].text(-0.15, 0.5, "VAE Recon", transform=axes[1, 0].transAxes, va="center", ha="right", fontweight="bold")
    fig.suptitle("Conv-VAE Reconstruction Check (Validation Frames)", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved VAE check image to: {save_path}")


# ---------------------------------------------------------------------------
# 4. Dynamics / Memory Model (GRU)
# ---------------------------------------------------------------------------
class LatentGRU(nn.Module):
    """Predicts next latent state z_{t+1} from (z_t, one_hot(action_t))."""

    def __init__(self, latent_dim=16, num_actions=5, hidden_dim=64):
        super().__init__()
        self.num_actions = num_actions
        self.gru = nn.GRU(latent_dim + num_actions, hidden_dim, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, latent_dim)

    def forward(self, z_seq, action_seq, hidden=None):
        a_oh = F.one_hot(action_seq, num_classes=self.num_actions).float()
        out, hidden = self.gru(torch.cat([z_seq, a_oh], dim=-1), hidden)
        out = self.norm(out)
        return z_seq + self.fc_out(out), hidden


@torch.no_grad()
def encode_episodes(vae, frames_u8, device, batch_size=256):
    vae.eval()
    n_ep, ep_len = frames_u8.shape[:2]
    flat = frames_u8.reshape(-1, 3, 64, 64)
    mus = []
    for i in range(0, len(flat), batch_size):
        bx = flat[i : i + batch_size].to(device=device, dtype=torch.float32) / 255.0
        mu, _ = vae.encode(bx)
        mus.append(mu.cpu())
    return torch.cat(mus, dim=0).reshape(n_ep, ep_len, -1)


def _rollout_latent_batch(gru, z_seq, a_seq, burn_in=3, tf_prob=0.0, noise_std=0.0):
    """
    Step-by-step rollout across an episode batch:
      - First `burn_in` steps (t=0..burn_in-1) feed real encoded z_t so the GRU
        can infer velocity/momentum into its hidden state.
      - Remaining steps run open-loop (with optional scheduled sampling `tf_prob`).
    """
    steps = z_seq.size(1) - 1
    hidden = None
    preds = []
    z_next = z_seq[:, 0]

    for t in range(steps):
        if t < burn_in or (tf_prob > 0.0 and torch.rand(1).item() < tf_prob):
            z_cur = z_seq[:, t]
            if noise_std > 0.0:
                z_cur = z_cur + noise_std * torch.randn_like(z_cur)
        else:
            z_cur = z_next

        z_next, hidden = gru(z_cur.unsqueeze(1), a_seq[:, t : t + 1], hidden)
        z_next = z_next.squeeze(1)
        preds.append(z_next)
    return torch.stack(preds, dim=1)


def train_dynamics_gru(
    gru, train_latents, train_actions, val_latents, val_actions, device,
    burn_in=3, epochs=250, batch_size=32, lr=3e-3, ckpt_dir="checkpoints", resume=True
):
    """
    Train GRU with 3-frame burn-in + open-loop multi-step rollout windows,
    saving rolling last-5 checkpoints AND restoring `gru_best.pt`.
    """
    tr_loader = DataLoader(
        TensorDataset(train_latents, train_actions),
        batch_size=batch_size,
        shuffle=True,
    )
    val_z = val_latents.to(device)
    val_a = val_actions.to(device)

    optimizer = torch.optim.AdamW(gru.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-4)
    criterion = nn.MSELoss()

    start_epoch, last_tr_loss = (
        _load_latest_checkpoint(ckpt_dir, "gru", gru, optimizer, scheduler, device, epochs)
        if resume
        else (1, None)
    )
    best_gru_path = os.path.join(ckpt_dir, "gru_best.pt")
    if start_epoch > epochs:
        if os.path.exists(best_gru_path):
            gru.load_state_dict(torch.load(best_gru_path, map_location=device))
        gru.eval()
        with torch.no_grad():
            val_preds = _rollout_latent_batch(gru, val_z, val_a, burn_in=burn_in, tf_prob=0.0, noise_std=0.0)
            val_mse = criterion(val_preds[:, burn_in:], val_z[:, burn_in + 1 :]).item()
        print(f"\nStage 2: Loaded GRU checkpoint at epoch {start_epoch - 1}/{epochs} (already complete). Val Open-Loop MSE: {val_mse:.6f}")
        return (last_tr_loss if last_tr_loss is not None else val_mse), val_mse

    print(f"\nStage 2: Training Dynamics Model (GRU) from epoch {start_epoch} to {epochs} (burn_in={burn_in} + Best-Val restore)...")
    seq_len = train_latents.size(1)
    window_len = 24  # 3 burn-in steps + 20 open-loop rollout steps
    train_mse = last_tr_loss if last_tr_loss is not None else 0.0
    best_val_mse = float("inf")
    best_epoch = start_epoch

    for epoch in range(start_epoch, epochs + 1):
        gru.train()
        tf_prob = max(0.0, 0.7 * (1.0 - (epoch - 1) / 80.0))
        tr_loss, n_ep = 0.0, 0

        for bz, ba in tr_loader:
            bz, ba = bz.to(device), ba.to(device)
            start = int(np.random.randint(0, seq_len - window_len + 1))
            bz_w = bz[:, start : start + window_len]
            ba_w = ba[:, start : start + window_len]

            optimizer.zero_grad()
            pred_1step, _ = gru(bz[:, :-1], ba[:, :-1])
            loss_1step = criterion(pred_1step, bz[:, 1:])

            pred_roll = _rollout_latent_batch(gru, bz_w, ba_w, burn_in=burn_in, tf_prob=tf_prob, noise_std=0.015)
            # Weight the open-loop steps heavily
            loss_roll = criterion(pred_roll[:, burn_in:], bz_w[:, burn_in + 1 :])

            loss = 0.2 * loss_1step + 0.8 * loss_roll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss += loss.item() * bz.size(0)
            n_ep += bz.size(0)

        scheduler.step()
        train_mse = tr_loss / max(1, n_ep)
        _save_rolling_checkpoint(ckpt_dir, "gru", epoch, gru, optimizer, scheduler, train_mse, keep_last=5)

        if epoch == 1 or epoch % 25 == 0 or epoch == epochs or (epoch >= 60 and epoch % 10 == 0):
            gru.eval()
            with torch.no_grad():
                val_preds = _rollout_latent_batch(gru, val_z, val_a, burn_in=burn_in, tf_prob=0.0, noise_std=0.0)
                val_mse = criterion(val_preds[:, burn_in:], val_z[:, burn_in + 1 :]).item()
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch
                os.makedirs(ckpt_dir, exist_ok=True)
                torch.save(gru.state_dict(), best_gru_path)
            if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
                print(
                    f"  GRU Epoch {epoch:3d}/{epochs} (TF={tf_prob:.2f}) | "
                    f"Train Loss: {train_mse:.6f} | Val Open-Loop MSE: {val_mse:.6f} (Best: {best_val_mse:.6f} @ ep {best_epoch})"
                )

    if os.path.exists(best_gru_path):
        gru.load_state_dict(torch.load(best_gru_path, map_location=device))
        print(f"Restored best GRU checkpoint from epoch {best_epoch} (Val Open-Loop MSE: {best_val_mse:.6f})")

    gru.eval()
    with torch.no_grad():
        val_preds = _rollout_latent_batch(gru, val_z, val_a, burn_in=burn_in, tf_prob=0.0, noise_std=0.0)
        val_mse = criterion(val_preds[:, burn_in:], val_z[:, burn_in + 1 :]).item()
    return train_mse, val_mse


# ---------------------------------------------------------------------------
# 5. Open-Loop Imagination Rollout & Video / Filmstrip Export
# ---------------------------------------------------------------------------
@torch.no_grad()
def open_loop_imagination(vae, gru, test_frames_u8, test_actions, device, rollout_steps=30, burn_in=3):
    """
    Feed `burn_in` real frames (t=0..burn_in-1) into the VAE+GRU so the GRU
    observes velocity, then roll forward purely in open-loop latent imagination
    up to `rollout_steps`, decoding every z_t back into a 64x64 RGB image.
    """
    vae.eval()
    gru.eval()

    imagined = []
    hidden = None
    z_next = None

    for t in range(rollout_steps + 1):
        if t < burn_in:
            real_f = test_frames_u8[t : t + 1].to(device=device, dtype=torch.float32) / 255.0
            z_t, _ = vae.encode(real_f)
        else:
            z_t = z_next

        imagined.append(np.transpose(vae.decode(z_t)[0].cpu().numpy(), (1, 2, 0)))

        if t < rollout_steps:
            a_t = test_actions[t].view(1, 1).to(device)
            z_next, hidden = gru(z_t.unsqueeze(1), a_t, hidden)
            z_next = z_next.squeeze(1)

    real = np.transpose(test_frames_u8[: rollout_steps + 1].numpy(), (0, 2, 3, 1)).astype(np.float32) / 255.0
    return real, np.array(imagined, dtype=np.float32)


def export_rollout_visuals(real_imgs, imag_imgs, burn_in=3):
    """
    Export:
      - `level2_rollout.gif` (PillowWriter)
      - `level2_rollout.mp4` (FFMpegWriter)
      - `level2_filmstrip.png` (keyframe strip across steps)
    """
    n_frames = len(real_imgs)
    frame_mses = np.mean((real_imgs - imag_imgs) ** 2, axis=(1, 2, 3))
    max_mse = max(float(np.max(frame_mses)) * 1.15, 0.02)

    # 1. Build side-by-side animated figure with per-frame MSE error bar
    fig = plt.figure(figsize=(8.2, 4.8), facecolor="#11131c")
    gs = fig.add_gridspec(2, 2, height_ratios=[4.0, 1.1], hspace=0.25, wspace=0.12)

    ax_real = fig.add_subplot(gs[0, 0])
    ax_imag = fig.add_subplot(gs[0, 1])
    ax_err = fig.add_subplot(gs[1, :])

    im_real = ax_real.imshow(real_imgs[0], interpolation="nearest")
    ax_real.set_title("REAL", color="white", fontsize=12, fontweight="bold")
    ax_real.axis("off")

    im_imag = ax_imag.imshow(imag_imgs[0], interpolation="nearest")
    imag_title = ax_imag.set_title(f"BURN-IN (t < {burn_in})", color="#56d4ff", fontsize=12, fontweight="bold")
    ax_imag.axis("off")

    ax_err.set_facecolor("#1b1f2e")
    ax_err.set_xlim(0, max_mse)
    ax_err.set_ylim(-0.5, 0.5)
    ax_err.set_yticks([])
    ax_err.tick_params(colors="white", labelsize=8)
    ax_err.set_xlabel("Per-Frame Pixel MSE Error", color="white", fontsize=9)
    bar = ax_err.barh([0], [frame_mses[0]], height=0.55, color="#ff6b6b")[0]
    mse_text = ax_err.text(
        0.98, 0.5, f"Step 0/{n_frames - 1} | MSE: {frame_mses[0]:.5f}",
        transform=ax_err.transAxes, va="center", ha="right", color="white", fontsize=9, fontweight="bold"
    )
    title_text = fig.suptitle(f"Level 2 World Model: Real vs. Imagination ({burn_in}-Frame Burn-In)", color="white", fontsize=12)

    def update(t):
        im_real.set_data(real_imgs[t])
        im_imag.set_data(imag_imgs[t])
        if t < burn_in:
            imag_title.set_text(f"BURN-IN (t=0..{burn_in - 1})")
            imag_title.set_color("#56d4ff")
        else:
            imag_title.set_text("IMAGINED (OPEN-LOOP)")
            imag_title.set_color("#ffd866")
        bar.set_width(frame_mses[t])
        mse_text.set_text(f"Step {t}/{n_frames - 1} | MSE: {frame_mses[t]:.5f}")
        return [im_real, im_imag, imag_title, bar, mse_text, title_text]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=140, blit=False)

    # Save GIF via PillowWriter
    gif_path = "level2_rollout.gif"
    anim.save(gif_path, writer=PillowWriter(fps=7), dpi=120)
    print(f"Saved rollout GIF to: {gif_path}")

    # Save MP4 via FFMpegWriter (use system ffmpeg or imageio_ffmpeg fallback)
    mp4_path = "level2_rollout.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None

    if ffmpeg_bin is not None:
        matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg_bin
        anim.save(mp4_path, writer=FFMpegWriter(fps=7, bitrate=1500), dpi=120)
        print(f"Saved rollout MP4 to: {mp4_path}")
    else:
        print("Note: `ffmpeg` executable not found; skipped MP4 export (GIF and filmstrip saved).")

    plt.close(fig)

    # 2. Save keyframe filmstrip (8 evenly spaced steps from 0..30)
    key_indices = np.linspace(0, n_frames - 1, 8, dtype=int)
    fig_strip, axes = plt.subplots(2, len(key_indices), figsize=(len(key_indices) * 1.45, 3.2))
    for col, t in enumerate(key_indices):
        axes[0, col].imshow(real_imgs[t], interpolation="nearest")
        axes[0, col].set_title(f"t={t}", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(imag_imgs[t], interpolation="nearest")
        axes[1, col].set_xlabel(f"MSE {frame_mses[t]:.4f}", fontsize=7)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    axes[0, 0].text(-0.15, 0.5, "REAL", transform=axes[0, 0].transAxes, va="center", ha="right", fontweight="bold")
    axes[1, 0].text(-0.15, 0.5, "IMAGINED", transform=axes[1, 0].transAxes, va="center", ha="right", fontweight="bold")
    fig_strip.suptitle("Level 2 World Model Keyframe Filmstrip (Real vs. Open-Loop Imagined)", fontsize=11)
    plt.tight_layout()
    strip_path = "level2_filmstrip.png"
    plt.savefig(strip_path, dpi=150, bbox_inches="tight")
    plt.close(fig_strip)
    print(f"Saved keyframe filmstrip to: {strip_path}")


def main():
    parser = argparse.ArgumentParser(description="Level 2 World Model (Conv-VAE + GRU) with Checkpoint Resume")
    parser.add_argument("--vae-epochs", type=int, default=40, help="Target total CoordConv-VAE epochs (resumes from checkpoint)")
    parser.add_argument("--gru-epochs", type=int, default=250, help="Target total GRU epochs (resumes from checkpoint)")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and train from epoch 1")
    args = parser.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ckpt_dir = "checkpoints"
    resume = not args.fresh
    latent_dim = 8
    burn_in = 3

    # 1. Collect 900 episodes x 32 frames:
    #    - 360 train + 40 val episodes for Conv-VAE (fast vision training)
    #    - 860 train + 40 val episodes for GRU dynamics (extra trajectories prevent overfitting!)
    print("Collecting 900 episodes (32 frames each = 28,800 64x64 RGB frames)...")
    frames, actions = collect_dataset(n_episodes=900, episode_len=32)
    vae_train_frames, val_frames = frames[:360], frames[-40:]
    gru_train_frames, gru_train_actions = frames[:-40], actions[:-40]
    val_actions = actions[-40:]
    print(f"Split -> VAE Train: {len(vae_train_frames)} | GRU Train: {len(gru_train_frames)} | Held-Out Val: {len(val_frames)} episodes\n")

    # 2. Train tight CoordConv-VAE (latent_dim=8, kl_weight=0.015 for clean smooth manifold)
    vae = ConvVAE(latent_dim=latent_dim).to(device)
    vae_tr_loss, vae_val_loss, vae_val_recon = train_vae(
        vae, vae_train_frames, val_frames, device,
        epochs=args.vae_epochs, batch_size=256, lr=2.5e-3, kl_weight=0.015,
        ckpt_dir=ckpt_dir, resume=resume,
    )
    save_vae_recon_check(vae, val_frames, device, save_path="level2_vae_recon.png")

    # 3. Encode all 900 episodes and train GRU dynamics model with 3-frame burn-in
    train_latents = encode_episodes(vae, gru_train_frames, device)
    val_latents = encode_episodes(vae, val_frames, device)

    gru = LatentGRU(latent_dim=latent_dim, num_actions=5, hidden_dim=96).to(device)
    gru_tr_mse, gru_val_mse = train_dynamics_gru(
        gru, train_latents, gru_train_actions, val_latents, val_actions, device,
        burn_in=burn_in, epochs=args.gru_epochs, batch_size=32, lr=3e-3,
        ckpt_dir=ckpt_dir, resume=resume,
    )

    # 4. Run 30-step imagination (3-frame burn-in + 28 pure open-loop steps)
    test_ep_idx = 0
    real_imgs, imag_imgs = open_loop_imagination(
        vae, gru, val_frames[test_ep_idx], val_actions[test_ep_idx], device, rollout_steps=30, burn_in=burn_in
    )
    rollout_mse = float(np.mean((real_imgs[burn_in:] - imag_imgs[burn_in:]) ** 2))

    # 5. Export GIF / MP4 / Filmstrip
    export_rollout_visuals(real_imgs, imag_imgs, burn_in=burn_in)

    # Final summary & file verification
    print("\n" + "=" * 60)
    print("FINAL LOSSES & OUTPUT VERIFICATION")
    print("=" * 60)
    print(f"Conv-VAE Final Train Loss : {vae_tr_loss:.4f} | Val Loss: {vae_val_loss:.4f} (Val Recon: {vae_val_recon:.4f})")
    print(f"GRU Final Train MSE       : {gru_tr_mse:.6f} | Val MSE : {gru_val_mse:.6f}")
    print(f"30-Step Open-Loop Pixel MSE: {rollout_mse:.6f}")
    for fname in ["level2_vae_recon.png", "level2_rollout.gif", "level2_rollout.mp4", "level2_filmstrip.png"]:
        if os.path.exists(fname):
            print(f"  [OK] {fname} ({os.path.getsize(fname):,} bytes)")
        else:
            print(f"  [--] {fname} (not created)")


if __name__ == "__main__":
    main()
