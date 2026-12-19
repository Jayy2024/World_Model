"""
Level 1 World Model: Learning 1D Bouncing Ball Physics
====================================================
A beginner-friendly introduction to World Models using PyTorch, NumPy, and Matplotlib.

Goal:
    Train a small neural network (the "World Model") to learn how a 1D ball moves
    and bounces between walls at x = -1.0 and x = +1.0, then test its ability to
    "imagine" a 25-step future trajectory without seeing the real environment.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so saving plots works anywhere
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. Environment: Ground-Truth 1D Physics
# ---------------------------------------------------------------------------
def step_env(x, v, action, dt=0.1):
    """
    Simulate one time step of a 1D ball with velocity damping and wall bounces.

    Args:
        x (float): Current position in [-1.0, 1.0].
        v (float): Current velocity.
        action (float): External push applied to the ball (-1.0, 0.0, or +1.0).
        dt (float): Time step size (default: 0.1).

    Returns:
        tuple[float, float]: Next state (x_next, v_next).
    """
    # Apply damping (0.95) to slow the ball down over time, plus the push action
    v_next = 0.95 * v + action * dt
    x_next = x + v_next * dt

    # Check for collisions with the left (-1.0) and right (+1.0) walls
    # On bounce, clamp position to the wall and reverse velocity with restitution (0.8)
    if x_next > 1.0:
        x_next = 1.0
        v_next *= -0.8
    elif x_next < -1.0:
        x_next = -1.0
        v_next *= -0.8

    return x_next, v_next


# ---------------------------------------------------------------------------
# 2. Data Collection: Gathering Transitions (State, Action) -> Next State
# ---------------------------------------------------------------------------
def collect_data(n_samples=10_000, episode_length=50):
    """
    Collect transition tuples (x, v, action) -> (x_next, v_next) from the real env.
    Periodically resets to random states so the dataset covers both smooth
    movement and frequent wall bounces.
    """
    inputs, targets = [], []
    actions_pool = [-1.0, 0.0, 1.0]

    for step in range(n_samples):
        # Reset the ball to a random position and velocity at the start of each episode
        if step % episode_length == 0:
            x = np.random.uniform(-1.0, 1.0)
            v = np.random.uniform(-2.5, 2.5)

        action = float(np.random.choice(actions_pool))
        x_next, v_next = step_env(x, v, action)

        inputs.append([x, v, action])
        targets.append([x_next, v_next])

        # Advance to the next state
        x, v = x_next, v_next

    X = torch.tensor(inputs, dtype=torch.float32)
    Y = torch.tensor(targets, dtype=torch.float32)
    return X, Y


# ---------------------------------------------------------------------------
# 3. World Model: PyTorch MLP Dynamics Network
# ---------------------------------------------------------------------------
class WorldModel(nn.Module):
    """Predicts next state (x_next, v_next) given current (x, v, action)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, state_action):
        return self.net(state_action)


def train_world_model(model, X, Y, epochs=300, batch_size=256, lr=1e-3):
    """Train the World Model using Adam optimizer and Mean Squared Error loss."""
    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    print("Training World Model...")
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_x)

        avg_loss = epoch_loss / len(dataset)
        if epoch == 1 or epoch % 50 == 0:
            print(f"  Epoch {epoch:3d}/{epochs} | MSE Loss: {avg_loss:.6f}")


# ---------------------------------------------------------------------------
# 4. Multi-step Rollout ("Imagination")
# ---------------------------------------------------------------------------
def rollout_comparison(model, start_x, start_v, actions):
    """
    Compare a ground-truth rollout against an imagined rollout.
    During imagination, the model feeds its own predictions back as the next input
    without ever peeking at the real environment.
    """
    real_positions = [start_x]
    imagined_positions = [start_x]

    # Real environment state
    rx, rv = start_x, start_v

    # Imagined state (starts at the exact same initial condition)
    ix, iv = start_x, start_v

    model.eval()
    with torch.no_grad():
        for action in actions:
            # Step 1: Real physics
            rx, rv = step_env(rx, rv, action)
            real_positions.append(rx)

            # Step 2: World Model imagination (autoregressive prediction)
            inp = torch.tensor([[ix, iv, action]], dtype=torch.float32)
            pred = model(inp)[0]
            ix, iv = pred[0].item(), pred[1].item()
            imagined_positions.append(ix)

    return np.array(real_positions), np.array(imagined_positions)


# ---------------------------------------------------------------------------
# 5. Verification & Evaluation Tests
# ---------------------------------------------------------------------------
def evaluate_model(model):
    """
    Run automated sanity checks to verify the World Model learned real physics:
      1. Unseen 1,000-sample test set vs. a naive 'do nothing' baseline
      2. Specific physics cases (stillness, smooth rolling, left/right wall bounces)
      3. Average error across 20 random 25-step imagined rollouts
    """
    model.eval()
    print("\n" + "=" * 60)
    print("Running World Model Verification Checks")
    print("=" * 60)

    all_passed = True

    with torch.no_grad():
        # Check 1: Unseen Test Set vs. Naive Baseline
        X_test, Y_test = collect_data(n_samples=1_000, episode_length=50)
        Y_pred = model(X_test)

        test_mse = nn.MSELoss()(Y_pred, Y_test).item()
        pos_mae = torch.mean(torch.abs(Y_pred[:, 0] - Y_test[:, 0])).item()
        vel_mae = torch.mean(torch.abs(Y_pred[:, 1] - Y_test[:, 1])).item()

        # Naive baseline: assume nothing moves (x_next = x, v_next = v)
        baseline_mse = nn.MSELoss()(X_test[:, :2], Y_test).item()

        check1 = (pos_mae < 0.02) and (test_mse < baseline_mse * 0.1)
        all_passed &= check1
        print(f"[{'PASS' if check1 else 'FAIL'}] Check 1 - Unseen Data (1,000 samples):")
        print(f"    Model MSE: {test_mse:.6f} vs. Naive Baseline MSE: {baseline_mse:.6f}")
        print(f"    Mean Abs Position Error: {pos_mae:.4f} | Velocity Error: {vel_mae:.4f}")

        # Check 2: Hand-Check Physics Cases
        cases = [
            ("Standing still", 0.0, 0.0, 0.0),
            ("Smooth rolling", 0.0, 1.0, 0.0),
            ("Right wall bounce", 0.98, 1.5, 1.0),
            ("Left wall bounce", -0.98, -1.5, -1.0),
        ]
        print("Check 2 - Physics Sanity Cases:")
        for name, x, v, a in cases:
            real_x, real_v = step_env(x, v, a)
            pred = model(torch.tensor([[x, v, a]], dtype=torch.float32))[0]
            px, pv = pred[0].item(), pred[1].item()

            pos_ok = abs(px - real_x) < 0.05
            # For bounces, verify velocity flipped to the right sign; otherwise check closeness
            if "bounce" in name:
                vel_ok = (pv * real_v) > 0 and abs(pv - real_v) < 0.5
            else:
                vel_ok = abs(pv - real_v) < 0.05

            case_ok = pos_ok and vel_ok
            all_passed &= case_ok
            print(
                f"  [{'PASS' if case_ok else 'FAIL'}] {name:18s} | "
                f"Real: ({real_x:+.3f}, {real_v:+.3f}) | "
                f"Pred: ({px:+.3f}, {pv:+.3f})"
            )

    # Check 3: 20 Random 25-Step Rollouts
    n_rollouts = 20
    maes, drifts = [], []
    bounded = True
    for _ in range(n_rollouts):
        sx = float(np.random.uniform(-0.8, 0.8))
        sv = float(np.random.uniform(-1.5, 1.5))
        seq = np.random.choice([-1.0, 0.0, 1.0], size=25).tolist()
        r_pos, i_pos = rollout_comparison(model, sx, sv, seq)
        if np.isnan(i_pos).any() or np.max(np.abs(i_pos)) > 1.25:
            bounded = False
        maes.append(float(np.mean(np.abs(r_pos - i_pos))))
        drifts.append(float(abs(r_pos[-1] - i_pos[-1])))

    avg_mae = float(np.mean(maes))
    avg_drift = float(np.mean(drifts))
    check3 = bounded and (avg_mae < 0.5)
    all_passed &= check3
    print(f"[{'PASS' if check3 else 'FAIL'}] Check 3 - {n_rollouts} Random 25-Step Rollouts:")
    print(f"    Avg Mean Position Error: {avg_mae:.4f} | Avg Final Drift: {avg_drift:.4f}")
    print(f"    All imagined trajectories stayed bounded: {bounded}")
    print("=" * 60)
    print(f"OVERALL VERIFICATION: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# 6. Visualization & Reporting
# ---------------------------------------------------------------------------
def plot_rollout(real_pos, imagined_pos, save_path="rollout_comparison.png"):
    """Plot Real vs. Imagined ball positions over time and save the figure."""
    steps = np.arange(len(real_pos))

    plt.figure(figsize=(9, 5))
    plt.plot(steps, real_pos, "o-", label="Real Environment", linewidth=2, markersize=5)
    plt.plot(steps, imagined_pos, "s--", label="World Model (Imagined)", linewidth=2, markersize=5)

    # Draw the two walls for reference
    plt.axhline(1.0, color="gray", linestyle=":", linewidth=1.2, label="Walls (x = ±1.0)")
    plt.axhline(-1.0, color="gray", linestyle=":", linewidth=1.2)

    plt.title("Level 1 World Model: 25-Step Imagined Rollout vs. Real Physics")
    plt.xlabel("Time Step")
    plt.ylabel("Ball Position (x)")
    plt.ylim(-1.25, 1.25)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved rollout plot to: {save_path}")


def main():
    # Set random seeds for reproducible results
    np.random.seed(42)
    torch.manual_seed(42)

    # 1 & 2. Collect 10,000 transition samples
    X, Y = collect_data(n_samples=10_000, episode_length=50)
    print(f"Collected {len(X)} transition samples.")

    # 3. Initialize and train the World Model
    model = WorldModel()
    train_world_model(model, X, Y, epochs=300, batch_size=256, lr=1e-3)

    # 4. Run automated verification checks on unseen data and physics cases
    evaluate_model(model)

    # 5. Run a 25-step rollout test with a starting state and action sequence
    #    that pushes the ball into the right wall and bounces back
    start_x, start_v = 0.2, 1.2
    actions = [1.0] * 10 + [-1.0] * 10 + [0.0] * 5  # 25 actions total

    real_pos, imagined_pos = rollout_comparison(model, start_x, start_v, actions)

    # 6. Compute final drift and save comparison plot
    final_drift = abs(real_pos[-1] - imagined_pos[-1])
    mean_error = np.mean(np.abs(real_pos - imagined_pos))
    print(f"Rollout Summary (25 steps):")
    print(f"  Final Real Position     : {real_pos[-1]:+.4f}")
    print(f"  Final Imagined Position : {imagined_pos[-1]:+.4f}")
    print(f"  Final Position Error (Drift): {final_drift:.4f}")
    print(f"  Mean Absolute Position Error: {mean_error:.4f}")

    plot_rollout(real_pos, imagined_pos, save_path="rollout_comparison.png")


if __name__ == "__main__":
    main()
