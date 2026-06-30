# research/ — world-model experiments (Python)

The Python side of CTG. This is where the real world-model work happens — PyTorch, NumPy,
matplotlib, in the language we think in. It's fully separate from the website (the Vite build
never touches this folder), so nothing here can break the site.

The companion study notes (plain-language, intuition-first) live in **`../docs/study.md`**.

## Setup (one time)

```bash
cd research
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> Note: PyTorch is a large download. The first install takes a few minutes. CPU-only is fine
> for everything here — no GPU needed.

## Run

```bash
python dreaming_ball.py
```

Trains the tiny world model by watching a bouncing ball, then "dreams" a future and saves a
plot to `out/dreaming_ball.png` — the real path vs. the dreamed path, plus how fast the dream
drifts away from reality.

## What's here

- `dreaming_ball.py` — the first toy: `state → next state` world model, trained on a ball
  bouncing under gravity, then rolled out autoregressively (the "dream"). Same world as the
  site's `/#lab` demo, but in PyTorch.
- `jepa_ball.py` — a tiny **JEPA** (LeCun-style) on the *same* ball, but the observation is a
  rendered image and prediction happens in a learned **embedding space**, not input space.
  Uses an EMA target encoder + stop-gradient to avoid collapse, then a linear probe shows the
  embedding recovered the true ball state from pixels with no labels. (`python jepa_ball.py`)

Plain-language background: `../docs/study.md` (§7 covers JEPA) and `../docs/glossary.md`.

## Where this is headed

1. **Sliders / experiments** — sweep training amount, model size, dream length; see how each
   changes the drift.
2. **Actions** — give the ball a control input so the model becomes `state + action → next
   state`. That's the version you can actually *plan* with.
3. **Planning** — use the model to choose actions toward a goal (the Dreamer / MuZero idea).
4. **(Optional) bridge to the site** — export a trained model's weights to JSON so the
   `/#lab` page can run the exact Python-trained model with no backend.
