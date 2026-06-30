"""The world: a ball bouncing in a box under gravity.

The shared environment for the experiments here. Pure NumPy, no torch — the physics lives in this
one place and every model imports it. A state is four numbers: [x, y, vx, vy] (position and
velocity). No model ever sees ``step``; it only watches its output.

See ../docs/study.md for the plain-language walkthrough and ../docs/glossary.md for terms.
"""

import numpy as np

# --- the world's constants --------------------------------------------------
W, H = 360.0, 360.0  # box size
R = 10.0  # ball radius
G = 0.45  # gravity per step
MAXV = 22.0  # velocity scale used to normalize for a net


def step(s):
    """Advance the world one tick under gravity, reflecting off the walls.

    Args:
        s: Current state ``[x, y, vx, vy]``.

    Returns:
        The next state ``[x, y, vx, vy]`` as float32. Bounces reflect the overshoot; clamping
        instead would silently bleed off energy.
    """
    x, y, vx, vy = s
    vy += G
    x += vx
    y += vy
    if x < R:
        x = 2 * R - x
        vx = -vx
    if x > W - R:
        x = 2 * (W - R) - x
        vx = -vx
    if y < R:
        y = 2 * R - y
        vy = -vy
    if y > H - R:
        y = 2 * (H - R) - y
        vy = -vy
    return np.array([x, y, vx, vy], dtype=np.float32)


def random_state():
    """Sample a random in-bounds state.

    Returns:
        A state ``[x, y, vx, vy]`` as float32: position inside the box, velocity in [-8, 8].
    """
    return np.array(
        [
            R + np.random.rand() * (W - 2 * R),
            R + np.random.rand() * (H - 2 * R),
            (np.random.rand() - 0.5) * 16,
            (np.random.rand() - 0.5) * 16,
        ],
        dtype=np.float32,
    )


def norm(s):
    """Squeeze a state into ~[-1, 1], the range a net trains best on.

    Args:
        s: A state ``[x, y, vx, vy]`` in world units.

    Returns:
        The normalized state as float32.
    """
    return np.array([s[0] / W * 2 - 1, s[1] / H * 2 - 1, s[2] / MAXV, s[3] / MAXV], dtype=np.float32)


def denorm(s):
    """Invert ``norm``, mapping a normalized state back to world units.

    Args:
        s: A normalized state ``[x, y, vx, vy]`` in ~[-1, 1].

    Returns:
        The state in world units as float32.
    """
    return np.array([(s[0] + 1) / 2 * W, (s[1] + 1) / 2 * H, s[2] * MAXV, s[3] * MAXV], dtype=np.float32)
