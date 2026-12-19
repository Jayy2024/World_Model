# Visual World Model from Scratch (PyTorch)

A beginner-friendly, progressive implementation of **World Models** in PyTorch—starting from 1D state-based physics (**Level 1**) and advancing to a Ha & Schmidhuber-style pixel-based **CoordConv-VAE + GRU** imagination model (**Level 2**).

![Level 2 World Model Rollout](level2_rollout.gif)

---

## Project Overview

| Stage | Script | Observation | Architecture | Key Result |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1** | [`world_model.py`](world_model.py) | Raw state `(x, v, action)` | 3-layer MLP (`3 → 64 → 64 → 2`) | `0.0066` 1-step pos MAE; `0.1630` avg 25-step rollout MAE |
| **Level 2** | [`world_model_level2_video.py`](world_model_level2_video.py) | `64×64` RGB pixels | `CoordConv-VAE` (`z=8`) + `GRU` (`hidden=96`) | `1.9580` Val open-loop latent MSE; `0.0085` pixel MSE (`t=3..30`) |

---

## Level 1: 1D State-Space World Model

Trains a PyTorch MLP on `10,000` transitions `(x, v, action) -> (x_next, v_next)` of a 1D ball bouncing between walls at `x = -1.0` and `x = +1.0` (`dt=0.1`, damping `0.95`, restitution `-0.8`), then runs a 25-step closed-loop imagination rollout and automated physics verification checks.

![Level 1 Rollout Comparison](rollout_comparison.png)

### Run Level 1
```bash
python world_model.py
```

---

## Level 2: Pixel-Based World Model (`CoordConv-VAE` + `GRU`)

Learns 2D arena physics (a yellow ball with a cyan motion trail, coral obstacle, and emerald target block) purely from `64×64` RGB frames across `900` simulated episodes:

1. **Vision (`CoordConv-VAE`):** Appends `(x, y)` coordinate channels (`CoordConv`) to both encoder and decoder to compress `64×64×3` frames into an `8D` latent vector `z` and reconstruct them cleanly.
2. **Memory / Dynamics (`LatentGRU`):** Predicts `z_{t+1}` from `(z_t, one_hot(action_t))` using `3-frame burn-in` (`t=0..2` to infer velocity) followed by multi-step open-loop rollout training.
3. **Imagination & Video Export:** Observes frames `0..2`, then rolls out `t=3..30` purely in latent space (never peeking at real frames) and exports `level2_rollout.gif`, `level2_rollout.mp4`, and `level2_filmstrip.png`.

### Keyframe Filmstrip (`t=0` to `t=30`)
![Level 2 Keyframe Filmstrip](level2_filmstrip.png)

### Conv-VAE Reconstruction Check
![Level 2 VAE Reconstruction](level2_vae_recon.png)

### Key Engineering Lessons
- **Velocity blindness from 1 static frame:** Early single-frame imagination faded out around `t=12–17`. Adding a **3-frame burn-in** (`t=0..2`) lets the GRU infer velocity before switching to open-loop prediction.
- **Spatial smoothness via `CoordConv` + tight bottleneck (`16D → 8D`):** Appending `(x, y)` coordinate channels and tightening the latent bottleneck reduced validation open-loop MSE from `8.35` down to `1.9580` (`0.0085` pixel MSE across steps `3..30`).

### Run Level 2 (with Automatic Checkpoint Save & Resume)
```bash
# Train from scratch (saves rolling last-5-epoch checkpoints + best weights in checkpoints/)
python world_model_level2_video.py --fresh

# Resume / train additional epochs from saved checkpoints
python world_model_level2_video.py --vae-epochs 50 --gru-epochs 300
```

---

## Setup & Installation

```bash
git clone https://github.com/Jayy2024/World_Model.git
cd World_Model
pip install -r requirements.txt
```

---

## Repository Structure

```text
├── world_model.py               # Level 1: 1D state-space MLP World Model + verification
├── world_model_level2_video.py  # Level 2: 64x64 RGB CoordConv-VAE + GRU + video export
├── rollout_comparison.png       # Level 1 real vs. imagined trajectory plot
├── level2_vae_recon.png         # Level 2 Conv-VAE validation reconstructions
├── level2_filmstrip.png         # Level 2 keyframe strip (t=0 to t=30)
├── level2_rollout.gif           # Level 2 animated side-by-side rollout
├── level2_rollout.mp4           # Level 2 MP4 video export
├── requirements.txt             # Python dependencies
└── .gitignore                   # Excludes checkpoints/, *.pt, and __pycache__/
```
