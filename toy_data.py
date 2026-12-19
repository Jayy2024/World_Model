import numpy as np
import torch
import torch.nn as nn

def step_env(x, v, action, dt=0.1):
    # Simple 1D physics with damping and wall bounce
    v_next = 0.95 * v + action * dt
    x_next = x + v_next * dt
    if x_next > 1.0:
        x_next = 1.0
        v_next *= -0.8
    elif x_next < -1.0:
        x_next = -1.0
        v_next *= -0.8
    return x_next, v_next

def collect_data(n_samples=5000):
    X, Y = [], []
    x, v = np.random.uniform(-0.8, 0.8), np.random.uniform(-1.0, 1.0)
    for _ in range(n_samples):
        action = np.random.choice([-1.0, 0.0, 1.0])
        x_next, v_next = step_env(x, v, action)
        X.append([x, v, action])
        Y.append([x_next, v_next])
        x, v = x_next, v_next
    return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)