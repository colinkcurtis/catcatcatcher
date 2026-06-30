# work/ — JEPA experiments (Python)

The Python side of the project: a tiny **JEPA** trained on a bouncing ball, plus the shared world
it learns from. Managed with [uv](https://docs.astral.sh/uv/).

Plain-language background lives in `../docs/study.md` (the learning log) and `../docs/glossary.md`
(every term defined against this code).

## What's here

- `world.py` — the shared world: a ball bouncing in a box under gravity (`step`), plus
  `random_state` and `norm`/`denorm`. Pure NumPy. No model ever sees `step()`; it only watches its
  output. A state is four numbers: `[x, y, vx, vy]`.
- `jepa_ball.py` — a small **JEPA** (LeCun-style). The observation is a rendered 16×16 image of the
  ball (two stacked frames, so velocity is visible) and prediction happens in a learned 32-d
  **embedding** space, not pixel space. An EMA target encoder + stop-gradient + a variance term
  keep it from collapsing; a linear probe then shows the embedding recovered the true ball state
  from pixels, with no labels.

## Setup (one time)

```bash
uv sync
```

Resolves dependencies, writes `uv.lock`, creates `.venv`, and installs the right Python if needed.
CPU-only is fine — no GPU required.

## Run

```bash
uv run python jepa_ball.py
```

Trains the JEPA, then saves `out/jepa_ball.png` — the prediction loss, the collapse monitor
(embedding spread staying alive), and the linear-probe readout (true vs. decoded state, with R²).

## Where this is headed

1. **Distractors** — render a second, random ball and watch the JEPA ignore it while a
   pixel-predictor would waste itself reproducing it (the real reason to predict in latent space).
2. **Actions** — give the ball a control input so the model becomes `state + action → next state`.
   That's the version you can actually *plan* with.
3. **Planning** — use the model to choose actions toward a goal (the Dreamer / MuZero idea).
