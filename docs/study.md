# Study Notes — World Models (starting from "the dreaming ball")

A running learning log for the world-model direction. First entry is built around the toy
that lives on the site at `/#lab` (`src/lab/WorldModelLab.jsx`). The goal of these notes is
intuition, not rigor — written to be re-read cold.

---

## 0. The one-sentence idea

> **A world model is a learned function that takes the current state of the world and
> predicts the next state.** That's the whole thing. Everything else is detail.

If you can predict what happens next, you can *imagine* the future without living it — and an
agent that can imagine the future can plan, instead of stumbling forward by trial and error.
That's the bet behind world models as a path to machine intelligence.

---

## 1. The toy: "the dreaming ball"

On the site at `ctgpro.com/#lab` (locally `http://localhost:5174/#lab`).

- A **white ball** bounces in a box under gravity — *real physics*.
- A **purple ring** is a tiny neural network's *dream* of what happens next. It knows no
  physics; it only learns by watching the white ball.
- Press **Train**. Before training, the ring flies off into nonsense. After training, it
  moves like real gravity. Every few seconds the ring snaps back onto the white ball so you
  can watch it slowly **drift** away again.

That drift is the most important thing in the whole demo. More on it in §4.

---

## 2. The four parts (mapped to the code)

The entire file is ~175 lines and contains only four ideas. Read them in this order.

### Part 1 — What is "the world"? → `step()`, lines 18–28
This is the *true* rules of the universe: gravity (line 20), the wall bounces (23–26).
**The neural net never sees this function.** This is reality; the net only gets to watch its
output.

A "state" is just the four numbers on line 19: `[x, y, vx, vy]` — position and velocity. The
entire world is **4 numbers**. (Real world models use far bigger states — pixels, or a
compressed latent vector — but the principle is identical.)

### Part 2 — What is the "world model"? → `makeModel()`, lines 41–48
The network itself, and it's almost insultingly simple:
- **4 numbers in** (line 43, `inputShape: [4]`)
- a little "thinking" in the middle (the two hidden layers, 43–44)
- **4 numbers out** (line 45)

It takes the current state and outputs its guess for the **next** state. A world model is
nothing more than a learned function `state → next state`. Untrained, the weights are random,
so the guess is garbage.

### Part 3 — How does it learn? → dataset (lines 64–72) + `train()` (134–139)
Lines 64–72 run the *real* `step()` thousands of times and save pairs:
"here is a state (`xs`), here is what actually came next (`ys`)."
Line 139 (`model.fit`) is the learning: it nudges the network's internal weights until its
guesses match what really happened. The **loss / error** number you watch drop is literally
"how wrong its guesses are, averaged over all the examples."

This is *supervised learning*: learn a function from input→output examples. The clever bit is
only in *what* the input and output are (state now → state next).

### Part 4 — The heart: dreaming → the loop, lines 86–96
Stare at the contrast between two lines:
- **Line 88** — the white ball: `realRef.current = step(...)`. Reality advances by the *true*
  rule.
- **Lines 91–95** — the purple ring: it calls `model.predict(...)` and then **feeds that
  guess back in as the next input.**

Reality consults physics. The dream consults *its own previous guess*. Running a model on its
own output, step after step, is called an **autoregressive rollout** — and it's exactly how
an agent "imagines" a future. (Line 99 is just the periodic snap-back so you can re-watch the
divergence.)

---

## 3. Normalization (a small but real detail)

Lines 38–39 (`norm` / `denorm`). Neural nets train best when their numbers sit in a small
range around zero, so we squeeze pixel positions (0–360) and velocities into roughly [-1, 1]
before the net sees them, and expand them back for drawing. Not conceptually deep, but it's
why there are two coordinate systems floating around (pixels vs. the net's normalized space).

---

## 4. Why the dream DRIFTS (the actual lesson)

The dream tracks reality for a while, then peels away — fastest right at the bounces. Two
reasons, and both generalize to *every* world model ever built:

1. **Errors compound.** Each guess becomes the input to the next guess. A tiny error at step
   N starts step N+1 slightly wrong, which makes step N+2 more wrong, and so on. Imagination
   is only as long as your accuracy is high.
2. **Sharp moments are hardest.** A bounce is a near-instant reversal — a discontinuity. A
   smooth network blurs it, so the dream mistimes bounces first. Reality is full of these
   sharp, hard-to-predict moments.

This is the core tension of the whole field:
- World models are **powerful** because you can *plan inside them* — imagine many futures
  cheaply, pick a good action.
- World models are **hard** because they *hallucinate* the longer they run. Keeping the dream
  accurate over long horizons is the central research problem.

---

## 5. Experiments to try (to feel it, not just read it)

- **Training amount:** change `epochs: 20` (line 139) to `1` → a half-baked model that falls
  but bounces wrong. Crank to `60` → the dream holds onto reality much longer before drifting.
- **Model size:** the `units: 64` on lines 43–44 is the net's "brainpower." Drop to `8` and it
  can't capture the bounce; raise it and it sharpens.
- **Harder world:** add a second ball, or drag (energy loss) in `step()`, and watch how much
  harder prediction gets.

(Idea for the toy itself: on-screen sliders for training amount and dream length so these are
playable without editing code.)

---

## 6. Where this sits in the bigger picture

The toy is the 2018 **Ha & Schmidhuber "World Models"** idea in miniature — they used a VAE to
compress video frames into a small latent state, then an RNN to predict the next latent, and
trained an agent *inside the dream*. Related threads to study next:

- **LeCun / JEPA** ("A Path Towards Autonomous Machine Intelligence", 2022) — argues the
  prediction should happen in an abstract *representation* space, not over raw pixels; claims
  this predictive world model is the piece today's LLMs are missing.
- **Dreamer (v1–v3) / MuZero** — reinforcement-learning agents that learn a latent dynamics
  model and *plan* inside it. The natural next toy: give our ball a goal and let it use the
  model to choose actions.
- **Othello-GPT** — evidence that even a pure next-token predictor builds an internal model of
  the board it was never told about (i.e., world models can emerge implicitly).

**Next step for me:** add the playable sliders, then introduce *actions* (a push the ball
responds to) so the model becomes `state + action → next state` — the version you can actually
plan with.

> Unsure what a word means? See **`docs/glossary.md`** — every term (latent space, embedding,
> stop-gradient, …) defined against these exact toys.

---

## 7. JEPA — predicting in *latent space* (`research/jepa_ball.py`)

The dreaming ball predicts the next **observation** (generative — it reproduces the actual
state). A **JEPA** predicts the future in a learned **embedding** space instead, and never
reconstructs the observation. LeCun's argument: predicting in latent space lets the model
*throw away unpredictable detail* and keep only what matters.

**The three pieces** (all in `jepa_ball.py`):
- **encoder** — turns an observation into an embedding (a 32-number summary). Here the
  observation is deliberately messy: a 16×16 *image* of the ball (2 stacked frames so velocity
  shows), not the clean 4 numbers — so "learning a representation" actually means something.
- **predictor** — guesses the *future embedding* from the current one.
- **target encoder** — a slow **EMA** copy of the encoder, with **stop-gradient**, that embeds
  the future. Its output is the prediction target. The loss lives entirely in embedding space.

**The trap — collapse.** If the encoder maps everything to one constant vector, prediction is
trivially perfect and useless. The EMA target + stop-gradient (the BYOL/I-JEPA recipe), plus a
small variance term, prevent it. The script's "collapse monitor" plots embedding spread so you
can *see* it stay alive.

**The payoff — the linear probe.** Freeze the encoder, then fit a *linear* map from embedding →
the true `[x,y,vx,vy]`. If a linear map can read the position back out (high R²), the encoder
discovered the ball's real state **from raw pixels, with no labels**, purely by predicting its
own future. That's the whole promise of JEPA in one number.

**Why this matters vs. the dreaming ball:** same world, but the JEPA learns *what the world is
about* (an abstract state) rather than *exactly what it looks like*. Next experiment: add
unpredictable distractors (noise, a second random ball) and watch the JEPA ignore them while a
pixel-predictor wastes itself trying to reproduce them — the real reason to predict in latent
space.
