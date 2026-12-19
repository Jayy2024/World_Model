"""
Level 2 World Model: Vision (Conv-VAE) + Memory (GRU) from 2D Pixels
==================================================================
A beginner-friendly Ha & Schmidhuber-style World Model using PyTorch, NumPy, and Matplotlib.

Unlike Level 1 (which received exact numbers x and v), this World Model ONLY sees
32x32 grayscale images of a ball moving and bouncing inside a 2D box.

Pipeline:
    1. 2D Image Environment : Simulates a ball in a box and renders 32x32 pixel frames.
    2. Data Collection      : Records 300 episodes x 30 frames with random actions.
    3. Vision Model (VAE)   : Compresses each 32x32 image into 8 latent numbers z,
                              and reconstructs images back from z.
    4. Memory Model (GRU)   : Predicts the next latent state z_{t+1} from (z_t, action_t).
    5. Imagination Rollout  : Sees ONLY frame 0, then imagines frames 1..14 using the GRU
                              and decodes those imagined latents back into pixels.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving images reliably
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. 2D Image Environment (Physics + 32x32 Grayscale Renderer)
# ---------------------------------------------------------------------------
# Discrete actions: 0=none, 1=left, 2=right, 3=up, 4=down
ACTION_VECTORS = {
    0: (0.0, 0.0),    # None
    1: (-1.0, 0.0),   # Push Left
    2: (1.0, 0.0),    # Push Right
    3: (0.0, -1.0),   # Push Up (smaller row index = higher in image)
    4: (0.0, 1.0),    # Push Down (larger row index = lower in image)
}


def step_2d_env(x, y, vx, vy, action, dt=0.1):
    """
    Advance the 2D ball by one step inside [-1.0, 1.0] x [-1.0, 1.0].

    Includes velocity damping (0.94) and soft wall bounces (restitution -0.8).
    """
    ax, ay = ACTION_VECTORS[int(action)]

    # Apply damping and external push
    vx_next = 0.94 * vx + ax * 1.8 * dt
    vy_next = 0.94 * vy + ay * 1.8 * dt

    # Update position
    x_next = x + vx_next * dt
    y_next = y + vy_next * dt

    # Bounce off left/right walls
    if x_next > 1.0:
        x_next = 1.0
        vx_next *= -0.8
    elif x_next < -1.0:
        x_next = -1.0
        vx_next *= -0.8

    # Bounce off top/bottom walls
    if y_next > 1.0:
        y_next = 1.0
        vy_next *= -0.8
    elif y_next < -1.0:
        y_next = -1.0
        vy_next *= -0.8

    return x_next, y_next, vx_next, vy_next


def render_frame(x, y, img_size=32):
    """
    Render a 32x32 grayscale frame of a white ball inside a dark bordered box.

    Returns:
        np.ndarray of shape (1, 32, 32) with pixel values in [0.0, 1.0].
    """
    frame = np.zeros((img_size, img_size), dtype=np.float32)

    # Draw soft border walls around the 32x32 box
    wall_brightness = 0.25
    frame[0, :] = wall_brightness
    frame[-1, :] = wall_brightness
    frame[:, 0] = wall_brightness
    frame[:, -1] = wall_brightness

    # Map physics coordinates [-1, 1] -> pixel center [4.5, 26.5] so the ball stays inside walls
    margin = 4.5
    usable = (img_size - 1) - 2.0 * margin
    cx = margin + ((x + 1.0) * 0.5) * usable
    cy = margin + ((y + 1.0) * 0.5) * usable

    # Create a smooth anti-aliased white ball (gives clean gradients for the Conv-VAE)
    yy, xx = np.mgrid[0:img_size, 0:img_size]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ball = np.clip((3.2 - dist) / 1.2, 0.0, 1.0).astype(np.float32)

    frame = np.maximum(frame, ball)
    return frame[None, :, :]  # Add channel dimension -> (1, 32, 32)


# ---------------------------------------------------------------------------
# 2. Data Collection (300 Episodes x 30 Frames)
# ---------------------------------------------------------------------------
def collect_episodes(n_episodes=300, episode_len=30):
    """
    Generate episodes of (frame, action) sequences with random starting states
    and random actions.

    Returns:
        frames : torch.FloatTensor of shape (n_episodes, episode_len, 1, 32, 32)
        actions: torch.LongTensor  of shape (n_episodes, episode_len)
    """
    all_frames = np.zeros((n_episodes, episode_len, 1, 32, 32), dtype=np.float32)
    all_actions = np.zeros((n_episodes, episode_len), dtype=np.int64)

    for ep in range(n_episodes):
        x = float(np.random.uniform(-0.85, 0.85))
        y = float(np.random.uniform(-0.85, 0.85))
        vx = float(np.random.uniform(-1.6, 1.6))
        vy = float(np.random.uniform(-1.6, 1.6))

        for t in range(episode_len):
            all_frames[ep, t] = render_frame(x, y)
            action = int(np.random.randint(0, 5))
            all_actions[ep, t] = action
            x, y, vx, vy = step_2d_env(x, y, vx, vy, action)

    return torch.from_numpy(all_frames), torch.from_numpy(all_actions)


# ---------------------------------------------------------------------------
# 3. Vision Model: Tiny Conv-VAE (32x32x1 <-> Latent z of size 8)
# ---------------------------------------------------------------------------
class ConvVAE(nn.Module):
    """Compresses a 32x32 grayscale frame into an 8-number latent code z and back."""

    def __init__(self, latent_dim=8):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: (1, 32, 32) -> (16, 16, 16) -> (32, 8, 8) -> (64, 4, 4)
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
        )
        self.enc_fc = nn.Linear(64 * 4 * 4, 64)
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)

        # Decoder: latent_dim -> 64 -> 1024 -> (64, 4, 4) -> (32, 8, 8) -> (16, 16, 16) -> (1, 32, 32)
        self.dec_fc1 = nn.Linear(latent_dim, 64)
        self.dec_fc2 = nn.Linear(64, 64 * 4 * 4)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # Output pixel probabilities in [0, 1]
        )

    def encode(self, x):
        h = self.enc_conv(x)
        h = h.view(x.size(0), -1)
        h = F.relu(self.enc_fc(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Sample z = mu + std * noise so gradients can flow through sampling."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.dec_fc1(z))
        h = F.relu(self.dec_fc2(h))
        h = h.view(z.size(0), 64, 4, 4)
        return self.dec_conv(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


def train_vae(vae, frames, device, epochs=25, batch_size=128, lr=1e-3, kl_weight=0.05):
    """
    Stage 1: Train the Conv-VAE on individual frames (ignoring time order).
    Loss = Reconstruction MSE + small KL divergence regularization.
    """
    # Flatten (300, 30, 1, 32, 32) -> (9000, 1, 32, 32)
    flat_frames = frames.view(-1, 1, 32, 32)
    loader = DataLoader(TensorDataset(flat_frames), batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(vae.parameters(), lr=lr)
    vae.train()

    print("Stage 1: Training Vision Model (Conv-VAE)...")
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0

        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()

            recon, mu, logvar = vae(batch_x)

            # Sum squared error per image (averaged over the batch)
            recon_loss = F.mse_loss(recon, batch_x, reduction="sum") / batch_x.size(0)
            # KL divergence keeps latent vectors nicely centered near N(0, I)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_x.size(0)

            loss = recon_loss + kl_weight * kl_loss
            loss.backward()
            optimizer.step()

            bs = batch_x.size(0)
            total_loss += loss.item() * bs
            total_recon += recon_loss.item() * bs
            total_kl += kl_loss.item() * bs

        n = len(flat_frames)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  VAE Epoch {epoch:2d}/{epochs} | "
                f"Total: {total_loss / n:.4f} | "
                f"Recon MSE: {total_recon / n:.4f} | "
                f"KL: {total_kl / n:.4f}"
            )


# ---------------------------------------------------------------------------
# 4. Memory / Dynamics Model (GRU predicting z_{t+1} from z_t and action_t)
# ---------------------------------------------------------------------------
class LatentDynamicsGRU(nn.Module):
    """
    Learns temporal physics in latent space:
    Takes (z_t, one_hot(action_t)) and predicts z_{t+1}.
    """

    def __init__(self, latent_dim=8, num_actions=5, hidden_dim=64):
        super().__init__()
        self.num_actions = num_actions
        self.gru = nn.GRU(
            input_size=latent_dim + num_actions,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        # Predict residual delta_z so z_{t+1} = z_t + delta_z (stabilizes multi-step rollouts)
        self.fc_out = nn.Linear(hidden_dim, latent_dim)

    def forward(self, z_seq, action_seq, hidden=None):
        action_oh = F.one_hot(action_seq, num_classes=self.num_actions).float()
        gru_in = torch.cat([z_seq, action_oh], dim=-1)
        out, hidden = self.gru(gru_in, hidden)
        z_next = z_seq + self.fc_out(out)
        return z_next, hidden


@torch.no_grad()
def encode_episodes(vae, frames, device, batch_size=256):
    """Encode all frames into deterministic latent vectors (using VAE mu)."""
    vae.eval()
    n_ep, ep_len = frames.shape[:2]
    flat = frames.view(-1, 1, 32, 32)
    mus = []
    for i in range(0, len(flat), batch_size):
        batch = flat[i : i + batch_size].to(device)
        mu, _ = vae.encode(batch)
        mus.append(mu.cpu())
    latents = torch.cat(mus, dim=0).view(n_ep, ep_len, -1)
    return latents


def train_dynamics_gru(gru, latents, actions, device, epochs=30, batch_size=16, lr=3e-3):
    """
    Stage 2: Train the GRU to predict z_{t+1} given z_t and action_t across episodes.
    """
    # Inputs are steps 0..T-2; targets are steps 1..T-1
    z_in = latents[:, :-1, :]
    a_in = actions[:, :-1]
    z_target = latents[:, 1:, :]

    loader = DataLoader(TensorDataset(z_in, a_in, z_target), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(gru.parameters(), lr=lr)
    criterion = nn.MSELoss()

    gru.train()
    print("\nStage 2: Training Memory / Dynamics Model (GRU)...")
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for bz_in, ba_in, bz_target in loader:
            bz_in = bz_in.to(device)
            ba_in = ba_in.to(device)
            bz_target = bz_target.to(device)

            optimizer.zero_grad()
            pred_next, _ = gru(bz_in, ba_in)
            loss = criterion(pred_next, bz_target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * bz_in.size(0)

        avg_loss = epoch_loss / len(z_in)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"  GRU Epoch {epoch:2d}/{epochs} | Latent MSE Loss: {avg_loss:.6f}")


# ---------------------------------------------------------------------------
# 5. Imagination Rollout Test (Only Sees Frame 0!)
# ---------------------------------------------------------------------------
def create_test_episode(n_steps=15):
    """
    Create a clean unseen test episode with a clear trajectory and wall bounce
    so it is easy to inspect visually.
    """
    x, y = -0.5, -0.2
    vx, vy = 1.4, 0.8
    # Push right & down so the ball visibly crosses and bounces off the right wall
    planned_actions = [2, 2, 2, 4, 4, 2, 2, 0, 0, 1, 1, 3, 3, 0, 0][:n_steps]

    real_frames = []
    for a in planned_actions:
        real_frames.append(render_frame(x, y))
        x, y, vx, vy = step_2d_env(x, y, vx, vy, a)

    frames_t = torch.from_numpy(np.array(real_frames))               # (15, 1, 32, 32)
    actions_t = torch.tensor(planned_actions, dtype=torch.long)    # (15,)
    return frames_t, actions_t


@torch.no_grad()
def imagine_rollout(vae, gru, first_frame, actions, device):
    """
    Feed ONLY the first real frame into the VAE encoder to obtain z_0.
    Then roll forward inside latent space using ONLY the GRU and actions,
    decoding every imagined z_t back into a 32x32 image.
    """
    vae.eval()
    gru.eval()

    # Encode only step 0 from the real world
    z_t, _ = vae.encode(first_frame.unsqueeze(0).to(device))  # (1, latent_dim)
    imagined_frames = [vae.decode(z_t)[0, 0].cpu().numpy()]

    hidden = None
    for t in range(len(actions) - 1):
        a_t = actions[t].view(1, 1).to(device)      # (1, 1)
        z_next, hidden = gru(z_t.unsqueeze(1), a_t, hidden)
        z_t = z_next.squeeze(1)                     # (1, latent_dim)
        decoded = vae.decode(z_t)[0, 0].cpu().numpy()
        imagined_frames.append(decoded)

    return np.array(imagined_frames)  # (15, 32, 32)


# ---------------------------------------------------------------------------
# 6. Visualization: Real vs. Imagined 15-Step Grid
# ---------------------------------------------------------------------------
def save_imagination_grid(real_frames, imagined_frames, save_path="level2_imagination.png"):
    """
    Save a 2-row comparison grid:
      Top row   : Real frames (steps 0..14)
      Bottom row: Imagined frames decoded from GRU latent predictions
    """
    n_steps = len(real_frames)
    fig, axes = plt.subplots(2, n_steps, figsize=(n_steps * 1.15, 2.8))

    for t in range(n_steps):
        # Top row: Real frame
        axes[0, t].imshow(real_frames[t, 0], cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, t].set_title(f"t={t}", fontsize=8)
        axes[0, t].axis("off")

        # Bottom row: Imagined frame
        axes[1, t].imshow(imagined_frames[t], cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, t].axis("off")

    # Add clear row labels on the left side
    axes[0, 0].text(
        -0.25, 0.5, "Real", transform=axes[0, 0].transAxes,
        va="center", ha="right", fontsize=10, fontweight="bold"
    )
    axes[1, 0].text(
        -0.25, 0.5, "Imagined", transform=axes[1, 0].transAxes,
        va="center", ha="right", fontsize=10, fontweight="bold"
    )

    fig.suptitle(
        "Level 2 World Model (Conv-VAE + GRU): Real vs. Imagined Rollout (Only Frame 0 Observed)",
        fontsize=11,
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved imagination grid to: {save_path}")


def main():
    # Reproducibility & device selection
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1 & 2. Collect 300 episodes of 30 frames each
    print("Collecting 300 episodes (30 frames each = 9,000 frames)...")
    frames, actions = collect_episodes(n_episodes=300, episode_len=30)
    print(f"Dataset shape -> frames: {tuple(frames.shape)}, actions: {tuple(actions.shape)}\n")

    # 3. Build and train the Vision Model (Conv-VAE)
    vae = ConvVAE(latent_dim=8).to(device)
    train_vae(vae, frames, device, epochs=25, batch_size=128, lr=1e-3, kl_weight=0.05)

    # 4. Encode all episodes into latent space, then train the GRU Dynamics Model
    latents = encode_episodes(vae, frames, device)
    gru = LatentDynamicsGRU(latent_dim=8, num_actions=5, hidden_dim=64).to(device)
    train_dynamics_gru(gru, latents, actions, device, epochs=30, batch_size=16, lr=3e-3)

    # 5. Imagination Rollout Test on an unseen 15-step episode
    test_frames, test_actions = create_test_episode(n_steps=15)
    imagined_frames = imagine_rollout(vae, gru, test_frames[0], test_actions, device)

    # Report pixel MSE between real and imagined frames
    pixel_mse = float(np.mean((test_frames[:, 0].numpy() - imagined_frames) ** 2))
    print(f"\nImagination Rollout (15 steps) Pixel MSE: {pixel_mse:.5f}")

    # 6. Save side-by-side comparison grid
    save_imagination_grid(test_frames.numpy(), imagined_frames, save_path="level2_imagination.png")


if __name__ == "__main__":
    main()
