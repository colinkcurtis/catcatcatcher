"""
The dreaming ball — Python / PyTorch edition.

Same toy that lives on the site at /#lab, reimplemented in the language we actually want to
think in. A ball bounces in a box under gravity (the *true* world). A tiny neural net watches
it and learns to predict the next state. Then we let the net "dream": feed it its own
predictions over and over and watch the imagined trajectory drift away from reality.

Run:  python dreaming_ball.py
Output: a plot (research/out/dreaming_ball.png) showing the real path vs the dreamed path,
and the prediction error growing over the length of the dream.

See ../docs/study.md for the plain-language walkthrough of what every part means.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# --- the world's constants (identical to the JS version) --------------------
W, H = 360.0, 360.0     # box size
R = 10.0                # ball radius
G = 0.45                # gravity per step
MAXV = 22.0             # velocity scale used to normalize for the net
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --- Part 1: the true rules of the world ------------------------------------
# The net never sees this. A "state" is just 4 numbers: [x, y, vx, vy].
def step(s):
    x, y, vx, vy = s
    vy += G
    x += vx
    y += vy
    # bounces REFLECT the overshoot (clamping would silently bleed off energy)
    if x < R:      x = 2 * R - x;          vx = -vx
    if x > W - R:  x = 2 * (W - R) - x;    vx = -vx
    if y < R:      y = 2 * R - y;          vy = -vy
    if y > H - R:  y = 2 * (H - R) - y;    vy = -vy
    return np.array([x, y, vx, vy], dtype=np.float32)


def random_state():
    return np.array([
        R + np.random.rand() * (W - 2 * R),
        R + np.random.rand() * (H - 2 * R),
        (np.random.rand() - 0.5) * 16,
        (np.random.rand() - 0.5) * 16,
    ], dtype=np.float32)


# squeeze into ~[-1, 1] for the net, and back again for drawing
def norm(s):
    return np.array([s[0] / W * 2 - 1, s[1] / H * 2 - 1, s[2] / MAXV, s[3] / MAXV], dtype=np.float32)


def denorm(s):
    return np.array([(s[0] + 1) / 2 * W, (s[1] + 1) / 2 * H, s[2] * MAXV, s[3] * MAXV], dtype=np.float32)


# --- Part 2: the world model -----------------------------------------------
# 4 numbers in -> a little thinking -> 4 numbers out (its guess for the next state).
class WorldModel(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x):
        return self.net(x)


# --- Part 3: learning -------------------------------------------------------
def make_dataset(n=4000):
    """Watch the real world and record (state_now -> state_next) pairs, normalized."""
    xs, ys = [], []
    s = random_state()
    for i in range(n):
        if i % 400 == 0:
            s = random_state()
        nxt = step(s)
        xs.append(norm(s))
        ys.append(norm(nxt))
        s = nxt
    return torch.tensor(np.array(xs)), torch.tensor(np.array(ys))


def train(model, xs, ys, epochs=60, batch=64, lr=5e-3):
    xs, ys = xs.to(DEVICE), ys.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = xs.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(xs[idx]), ys[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if ep == 0 or (ep + 1) % 10 == 0:
            print(f"  epoch {ep + 1:3d}  error {total / n:.5f}")


# --- Part 4: dreaming -------------------------------------------------------
def rollout(model, start, n_steps):
    """Two futures from the same start: reality (true rule) vs the dream (model on its
    own output, autoregressively)."""
    real, dream = [start.copy()], [start.copy()]
    s_real = start.copy()
    s_dream_n = torch.tensor(norm(start)).to(DEVICE)
    model.eval()
    with torch.no_grad():
        for _ in range(n_steps):
            s_real = step(s_real)
            real.append(s_real.copy())
            s_dream_n = model(s_dream_n.unsqueeze(0)).squeeze(0)   # guess feeds the next guess
            dream.append(denorm(s_dream_n.cpu().numpy()))
    return np.array(real), np.array(dream)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"device: {DEVICE}")

    model = WorldModel().to(DEVICE)
    xs, ys = make_dataset()

    print("training (watching the ball)...")
    train(model, xs, ys)

    n_steps = 240
    real, dream = rollout(model, random_state(), n_steps)
    err = np.linalg.norm(real[:, :2] - dream[:, :2], axis=1)  # position drift per step

    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    ax1.set_title("real path (white) vs dream (purple)")
    ax1.add_patch(plt.Rectangle((0, 0), W, H, fill=False, ec="#5e6ad2", alpha=0.4))
    ax1.plot(real[:, 0], real[:, 1], color="#222", lw=1.5, label="real")
    ax1.plot(dream[:, 0], dream[:, 1], color="#5e6ad2", lw=1.5, label="dream")
    ax1.set_xlim(-20, W + 20); ax1.set_ylim(H + 20, -20); ax1.set_aspect("equal")
    ax1.legend(loc="upper right")

    ax2.set_title("dream drift (position error vs step)")
    ax2.plot(err, color="#5e6ad2")
    ax2.set_xlabel("steps into the dream"); ax2.set_ylabel("error (px)")

    fig.tight_layout()
    path = out / "dreaming_ball.png"
    fig.savefig(path, dpi=110)
    print(f"saved {path}")
    plt.show()


if __name__ == "__main__":
    main()
