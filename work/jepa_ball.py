"""A tiny JEPA on the bouncing ball.

A plain generative world model predicts the next *observation* (in input space); a JEPA instead
predicts the future in a learned *embedding* space and never reconstructs the observation at all.
The bet (LeCun / I-JEPA): predicting in latent space lets the model keep what matters and discard
unpredictable detail.

Setup here:
  - Observation = a small rendered IMAGE of the ball, two stacked frames so velocity is visible.
    (Deliberately higher-dim + redundant, so "learning a representation" means something — unlike
    the clean 4-number state.)
  - encoder:   image -> embedding
  - predictor: embedding_now -> guess of embedding_future
  - target:    an EMA (slow copy) of the encoder, stop-gradient. This asymmetry is what stops the
               encoder from cheating by collapsing every input to one vector.
  - loss is entirely in embedding space.

Proof it learned something real: freeze the encoder, then fit a *linear* probe from the embedding
to the true ball state. If a linear map can read out position/velocity, the encoder discovered the
real state from pixels — with NO labels, purely from predicting its own future.

Run:  python jepa_ball.py
Output: out/jepa_ball.png  (loss, collapse monitor, and the linear-probe readout)
See ../docs/study.md for the plain-language version.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# the shared bouncing-ball world
from world import step, random_state, norm, W, H

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- observation: render the ball into a small image ------------------------
GRID = 16  # GRID x GRID image
SIGMA = 1.1  # softness of the ball blob (in cells)
K_AHEAD = 8  # how many physics steps into the future the JEPA predicts
EMB_DIM = 32  # size of the learned embedding

_gy, _gx = np.mgrid[0:GRID, 0:GRID]


def render(state):
    """Render a ball state to a soft grayscale image.

    Args:
        state: A state ``[x, y, vx, vy]``; only position is used.

    Returns:
        A ``GRID x GRID`` float32 image with a soft Gaussian blob, values in [0, 1].
    """
    cx = state[0] / W * (GRID - 1)
    cy = state[1] / H * (GRID - 1)
    img = np.exp(-((_gx - cx) ** 2 + (_gy - cy) ** 2) / (2 * SIGMA**2))
    return img.astype(np.float32)


def make_dataset(n_traj=120, traj_len=120):
    """Build (context, target, true_state) triples by rolling out the world.

    context = two stacked frames at [t-1, t] (so velocity is visible); target = two stacked frames
    at [t+K-1, t+K]; true = the real normalized state at time t (used only later, for the probe).

    Args:
        n_traj: Number of independent trajectories to simulate.
        traj_len: Steps per trajectory.

    Returns:
        A tuple ``(ctx, tgt, true)`` of tensors. ``ctx`` and ``tgt`` are shape (N, 2*GRID*GRID);
        ``true`` is shape (N, 4).
    """
    ctx, tgt, true = [], [], []
    for _ in range(n_traj):
        s = random_state()
        states = [s]
        frames = [render(s)]
        for _ in range(traj_len):
            s = step(s)
            states.append(s)
            frames.append(render(s))
        for t in range(1, traj_len - K_AHEAD):
            ctx.append(np.concatenate([frames[t - 1].ravel(), frames[t].ravel()]))
            tgt.append(np.concatenate([frames[t + K_AHEAD - 1].ravel(), frames[t + K_AHEAD].ravel()]))
            true.append(norm(states[t]))
    obs_dim = 2 * GRID * GRID
    return (
        torch.tensor(np.array(ctx)).view(-1, obs_dim),
        torch.tensor(np.array(tgt)).view(-1, obs_dim),
        torch.tensor(np.array(true)),
    )


# --- the JEPA ----------------------------------------------------------------
class Encoder(nn.Module):
    """MLP mapping a flattened two-frame observation to an embedding."""

    def __init__(self, obs_dim, emb=EMB_DIM):
        """Build the encoder.

        Args:
            obs_dim: Size of the flattened observation (``2 * GRID * GRID``).
            emb: Embedding dimensionality.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, emb),
        )

    def forward(self, x):
        """Encode a batch of observations.

        Args:
            x: Observations, shape (B, obs_dim).

        Returns:
            Embeddings, shape (B, emb).
        """
        return self.net(x)


class Predictor(nn.Module):
    """MLP mapping the present embedding to a guess of the future embedding."""

    def __init__(self, emb=EMB_DIM):
        """Build the predictor.

        Args:
            emb: Embedding dimensionality (input and output).
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb, 64),
            nn.ReLU(),
            nn.Linear(64, emb),
        )

    def forward(self, z):
        """Predict the future embedding.

        Args:
            z: Present embeddings, shape (B, emb).

        Returns:
            Predicted future embeddings, shape (B, emb).
        """
        return self.net(z)


@torch.no_grad()
def ema_update(target, online, m=0.99):
    """Nudge the target network toward the online network in place (a slow copy).

    Args:
        target: The EMA target network, updated in place.
        online: The trained online network.
        m: Momentum; each step does ``target = m * target + (1 - m) * online``.
    """
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.data.mul_(m).add_(po.data, alpha=1 - m)


def train(encoder, predictor, target_enc, ctx, tgt, epochs=40, batch=256, lr=1e-3):
    """Train the JEPA to predict future embeddings, guarding against collapse.

    Args:
        encoder: Online encoder (trained).
        predictor: Predictor (trained).
        target_enc: EMA target encoder (updated via ``ema_update``, never backpropped).
        ctx: Context observations, shape (N, obs_dim).
        tgt: Target (future) observations, shape (N, obs_dim).
        epochs: Number of passes over the data.
        batch: Mini-batch size.
        lr: Adam learning rate.

    Returns:
        A tuple ``(losses, stds)`` of per-epoch prediction loss and embedding-spread (collapse
        monitor) values.
    """
    ctx, tgt = ctx.to(DEVICE), tgt.to(DEVICE)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=lr)
    n = ctx.shape[0]
    losses, stds = [], []
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            z = encoder(ctx[idx])  # online embedding of "now"
            pred = predictor(z)  # guess the future embedding
            with torch.no_grad():
                target = target_enc(tgt[idx])  # EMA target, stop-gradient

            # prediction loss lives entirely in embedding space (cosine / normalized MSE)
            loss_pred = F.mse_loss(F.normalize(pred, dim=-1), F.normalize(target, dim=-1))
            # belt-and-suspenders anti-collapse: keep each embedding dim's spread alive
            std = z.std(dim=0)
            loss_var = F.relu(1.0 - std).mean()
            loss = loss_pred + loss_var

            opt.zero_grad()
            loss.backward()
            opt.step()
            ema_update(target_enc, encoder)  # slow copy follows the online net
            total += loss_pred.item() * len(idx)

        with torch.no_grad():
            embed_std = encoder(ctx[:2000]).std(dim=0).mean().item()  # collapse monitor
        losses.append(total / n)
        stds.append(embed_std)
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"  epoch {ep + 1:3d}  pred-loss {losses[-1]:.5f}  embed-std {embed_std:.3f}")
    return losses, stds


def linear_probe(encoder, ctx, true):
    """Test whether a linear map can read the true state out of the frozen embedding.

    Args:
        encoder: Trained encoder (frozen for this readout).
        ctx: Context observations, shape (N, obs_dim).
        true: True normalized states, shape (N, 4).

    Returns:
        A tuple ``(r2, true, pred)``: R^2 per target quantity, the truth, and the linear readout.
    """
    encoder.eval()
    with torch.no_grad():
        Z = encoder(ctx.to(DEVICE)).cpu()
    Z_aug = torch.cat([Z, torch.ones(Z.shape[0], 1)], dim=1)  # add bias term
    sol = torch.linalg.lstsq(Z_aug, true).solution  # closed-form linear fit
    pred = Z_aug @ sol
    ss_res = ((true - pred) ** 2).sum(dim=0)
    ss_tot = ((true - true.mean(dim=0)) ** 2).sum(dim=0)
    r2 = 1 - ss_res / ss_tot
    return r2, true, pred


def main():
    """Build the dataset, train the JEPA, run the linear probe, and save the figure."""
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"device: {DEVICE}")

    ctx, tgt, true = make_dataset()
    obs_dim = ctx.shape[1]
    print(
        f"dataset: {ctx.shape[0]} samples, observation = {obs_dim} dims "
        f"(2x {GRID}x{GRID} frames), predicting {K_AHEAD} steps ahead in a {EMB_DIM}-d embedding"
    )

    encoder = Encoder(obs_dim).to(DEVICE)
    predictor = Predictor().to(DEVICE)
    target_enc = Encoder(obs_dim).to(DEVICE)
    target_enc.load_state_dict(encoder.state_dict())
    for p in target_enc.parameters():
        p.requires_grad_(False)

    print("training the JEPA (predicting the future in embedding space)...")
    losses, stds = train(encoder, predictor, target_enc, ctx, tgt)

    r2, t_true, t_pred = linear_probe(encoder, ctx, true)
    names = ["x", "y", "vx", "vy"]
    print("\nlinear probe — how well the embedding linearly encodes the TRUE state (R^2):")
    for nm, v in zip(names, r2.tolist()):
        print(f"  {nm:>2}: {v:.3f}")

    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

    ax1.set_title("prediction loss (embedding space)")
    ax1.plot(losses, color="#5e6ad2")
    ax1.set_xlabel("epoch")

    ax2.set_title("collapse monitor (embedding std)")
    ax2.plot(stds, color="#5e6ad2")
    ax2.axhline(0, color="#aaa", lw=0.6)
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("epoch")
    ax2.text(0.5, 0.1, "stays > 0 = not collapsed", transform=ax2.transAxes, ha="center", color="#888", fontsize=9)

    ax3.set_title(f"linear probe: true vs decoded  (x R²={r2[0]:.2f}, y R²={r2[1]:.2f})")
    ax3.scatter(t_true[:, 0], t_pred[:, 0], s=4, alpha=0.3, color="#5e6ad2", label="x")
    ax3.scatter(t_true[:, 1], t_pred[:, 1], s=4, alpha=0.3, color="#d2885e", label="y")
    lims = [-1.1, 1.1]
    ax3.plot(lims, lims, color="#222", lw=0.8)
    ax3.set_xlim(lims)
    ax3.set_ylim(lims)
    ax3.set_xlabel("true (normalized)")
    ax3.set_ylabel("decoded from embedding")
    ax3.legend()

    fig.tight_layout()
    path = out / "jepa_ball.png"
    fig.savefig(path, dpi=110)
    print(f"\nsaved {path}")
    plt.show()


if __name__ == "__main__":
    main()
