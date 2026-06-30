# Study Notes — World Models, toward JEPA

A learning log for the world-model direction in this repo. Intuition over rigor; written to be
re-read cold. The running example is a ball bouncing in a box (`work/world.py`); the model we
actually build is a small JEPA on it (`work/jepa_ball.py`).

> Unsure what a word means? `docs/glossary.md` defines every term (latent space, embedding,
> stop-gradient, drift, …) against this exact code.

---

## 0. The one-sentence idea

> A world model is a learned function that takes the current state of the world and predicts the
> next one.

If you can predict what happens next, you can *imagine* the future instead of living it — and an
agent that can imagine can plan. That's the bet behind world models as a path to machine
intelligence.

---

## 1. The world: a bouncing ball (`work/world.py`)

A ball bounces in a box under gravity — *real physics*, the true rules of this little universe
(`step()`). No model ever sees `step()`; it only gets to watch its output.

A **state** is just four numbers: `[x, y, vx, vy]` — position and velocity. The entire world is
4 numbers. (Real world models use far bigger states — pixels, or a compressed latent — but the
principle is identical, and §3 deliberately makes the observation messy.)

`norm`/`denorm` squeeze those numbers into ~[-1, 1], because nets train best on small, centered
values — which is why two coordinate systems float around: raw pixels vs. the net's normalized
space.

---

## 2. The first idea: predict the next state (and why it DRIFTS)

The simplest world model maps `state → next state` directly — a *generative* model that
reproduces the actual observation. You train it on (state now, state next) pairs from `step()`,
then let it **dream**: feed each prediction back in as the next input (an **autoregressive
rollout**).

The dream tracks reality for a while, then peels away — fastest at the bounces. Two reasons, and
both generalize to *every* world model:

1. **Errors compound.** Each guess becomes the input to the next guess, so a tiny error at step N
   makes step N+1 worse, and so on. Imagination is only as long as your accuracy is high.
2. **Sharp moments are hardest.** A bounce is a near-instant reversal — a discontinuity. A smooth
   network blurs it, so the dream mistimes bounces first.

This is the core tension of the field: world models are **powerful** (you can plan inside them)
but **hard** (they hallucinate the longer they run). We keep this generative model only as a
*concept to contrast against* — the thing we actually build is the JEPA below.

---

## 3. JEPA — predicting in *latent space* (`work/jepa_ball.py`)

The generative model above predicts the next **observation**. A **JEPA** predicts the future in a
learned **embedding** space instead, and never reconstructs the observation. LeCun's argument:
predicting in latent space lets the model *throw away unpredictable detail* and keep only what
matters.

**The setup.** The observation is deliberately messy — a 16×16 *image* of the ball (two stacked
frames, so velocity is visible), not the clean 4 numbers — so "learning a representation" actually
means something.

**The three pieces** (all in `jepa_ball.py`):
- **encoder** — image → a 32-number embedding.
- **predictor** — guesses the *future embedding* from the current one.
- **target encoder** — a slow **EMA** copy of the encoder, with **stop-gradient**, that embeds the
  future. Its output is the prediction target. The loss lives entirely in embedding space.

**The trap — collapse.** If the encoder maps everything to one constant vector, prediction is
trivially perfect and useless. The EMA target + stop-gradient (the BYOL / I-JEPA recipe), plus a
small variance term, prevent it. The script's collapse monitor plots embedding spread so you can
*see* it stay alive.

**The payoff — the linear probe.** Freeze the encoder, then fit a *linear* map from embedding →
the true `[x, y, vx, vy]`. If a linear map can read position back out (high R²), the encoder
discovered the ball's real state **from raw pixels, with no labels**, purely by predicting its own
future. That's the whole promise of JEPA in one number.

---

## 4. Experiments to try (to feel it, not just read it)

- **Predict further:** raise `K_AHEAD` and watch the probe R² fall — longer horizons are harder.
- **Smaller embedding:** drop `EMB_DIM` from 32 toward 4 and find where the representation can no
  longer hold the state.
- **Break the recipe:** remove the variance term, or the EMA/stop-gradient asymmetry, and watch the
  collapse monitor crash to ~0.
- **Add distractors:** render a second, *random* ball into the image. A pixel-predictor would waste
  itself reproducing it; the JEPA should learn to ignore it — the real reason to predict in latent
  space.

---

## 5. Where this sits

- **Ha & Schmidhuber, "World Models" (2018)** — a VAE compresses frames to a latent, an RNN
  predicts the next latent, and an agent is trained *inside the dream*. The §2 idea, scaled up.
- **LeCun / JEPA (2022)** — argues prediction should happen in an abstract *representation* space,
  not over raw pixels; claims this predictive world model is the piece today's LLMs are missing.
  That's §3.
- **Dreamer (v1–v3) / MuZero** — RL agents that learn a latent dynamics model and *plan* inside it.
  Natural next step: give the ball a goal and an action, so the model becomes
  `state + action → next state` — the version you can actually plan with.
- **Othello-GPT** — evidence that even a pure next-token predictor builds an internal model of the
  board it was never told about (world models can emerge implicitly).
