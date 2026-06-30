# Glossary — terms, defined in the context of our toys

Plain-language definitions tied to the actual code (`research/dreaming_ball.py`,
`research/jepa_ball.py`) and the site demo (`/#lab`). When a word shows up in `study.md`
or in conversation and the meaning is fuzzy, it should be here. Companion to `study.md`.

---

## Part A — the big picture

**State** — the smallest set of numbers that fully describes the world at one instant. For
the bouncing ball it's just four numbers: `[x, y, vx, vy]` — position and velocity. "The
entire world is 4 numbers."

**Observation** — what a model is actually *shown*, which may be messier than the true state.
In `dreaming_ball.py` the observation *is* the clean state (4 numbers). In `jepa_ball.py` the
observation is a 16×16 **image** of the ball (two stacked frames) — higher-dimensional and
redundant, closer to how the real world hands you pixels rather than tidy numbers.

**World model** — a learned function that takes the current state/observation and predicts
the **next** one. That's the whole definition. If you can predict what happens next, you can
*imagine* the future instead of having to live it. Everything we're building is a world model.

**Representation** / **Embedding** — a compressed vector of numbers that a network produces to
*stand in for* an input. In the JEPA, the encoder turns a 512-number ball image into a
32-number embedding. Same idea, two words: "representation" is the concept, "embedding" is the
concrete vector. A good embedding keeps what matters (where the ball is) and drops what doesn't.

**Latent space** — the space of all possible embeddings. "Latent" = hidden/internal; it's the
model's private internal world of 32-number vectors, as opposed to **input space** (the raw
pixels) or **state space** (the true `[x,y,vx,vy]`). When we say a JEPA "predicts in latent
space," we mean it predicts the *future embedding* (a point in this internal space) rather than
the future pixels. The big claim of the field: predicting in latent space lets you ignore
unpredictable junk, because you only commit to predicting the abstract summary, not every detail.

**Encoder** — the network that maps an observation → embedding (input space → latent space).
`Encoder` in `jepa_ball.py`.

**Predictor** — a network that maps one embedding to another: "given the embedding of now,
guess the embedding of the future." `Predictor` in `jepa_ball.py`.

**Decoder** — a network that maps an embedding *back* to input space (latent → pixels). Note:
a JEPA has **no decoder** — that's the point. It never reconstructs the observation. (An
autoencoder does have one.)

**Generative vs. predictive (non-generative)** — *generative* models reproduce the actual
observation (the dreaming ball predicts the next `[x,y,vx,vy]`; an image generator paints
pixels). A JEPA is *non-generative*: it predicts an abstract embedding and never draws the
future, which frees it from wasting effort on unpredictable detail.

**JEPA** (Joint-Embedding Predictive Architecture) — LeCun's design: encode the present, encode
the future, and train a predictor so that *predicted-future-embedding ≈ actual-future-embedding*
— all in latent space, no decoder. "Joint-embedding" = both present and future get embedded by
(closely related) encoders.

**Rollout** / **autoregressive** — running a model on its **own** output, step after step, to
imagine a whole trajectory. In the dreaming ball, feeding each prediction back in as the next
input is an autoregressive rollout. "Autoregressive" just means "its own previous output
becomes the next input."

**Dreaming** — our nickname for an autoregressive rollout: the model generating a future with
no ground truth to lean on.

**Drift** — the way a rollout slowly diverges from reality because each small error becomes the
starting point for the next prediction, so mistakes compound. The single most important
behavior to understand about world models.

---

## Part B — how a network learns (applies to both toys)

**Neural network / MLP** — a stack of simple math layers (multiply by a matrix of **weights**,
then a squiggle) that together approximate some function. **MLP** = "multi-layer perceptron,"
the plainest kind: a few fully-connected layers in a row. Our `nn.Sequential(...)` blocks are
MLPs.

**Weights / parameters** — the adjustable numbers inside the network. "Learning" = nudging
these until the network's output is good. An untrained net has random weights (hence the
dreaming ball flies off into nonsense before training).

**Layer / hidden layer** — one step of the stack. "Hidden" layers are the in-between ones
(`units: 64`); they're where the network does its intermediate "thinking."

**Activation function / ReLU** — the "squiggle" between layers that lets a network represent
curves and corners instead of only straight lines. **ReLU** ("rectified linear unit") is the
most common one: it just passes positive numbers through and zeroes out negatives. Without an
activation, stacking layers would collapse to a single straight-line function.

**Forward pass** — running data *through* the network to get an output (`model(x)` /
`forward`).

**Loss / loss function** — a single number measuring how wrong the network's output is.
Training = making this number small. The "error" you watch drop in both scripts is the loss.

**MSE** (mean squared error) — a common loss: average of (prediction − truth)², so big misses
are punished extra. Used by the dreaming ball directly, and by the JEPA in embedding space.

**Gradient / backpropagation** — the math that answers "which way should I nudge each weight to
reduce the loss?" **Backprop** computes the gradient; `loss.backward()` is this step.

**Optimizer / Adam / learning rate** — the rule that actually applies the nudges.
`torch.optim.Adam` is a popular optimizer; the **learning rate** (`lr`) is how big each nudge
is — too big and training is unstable, too small and it's slow. `opt.step()` applies one update.

**Epoch / batch / shuffle** — one **epoch** = one full pass over all the training examples. A
**batch** = a small handful of examples processed at once (we use 64–256). **Shuffle** =
randomize order each epoch so the model doesn't memorize sequence.

**Supervised vs. self-supervised learning** — *supervised* learning needs labeled answers. Our
toys are **self-supervised**: the "answer" (the next state, or the future frame) comes free from
the data itself — the future *is* the label. No human labeling. This is why JEPA is exciting:
representations learned with zero labels.

**Normalize (data scaling)** — squeezing numbers into a small range (~[-1, 1]) before feeding
the network, because nets train best on small, centered values. `norm`/`denorm` in the code do
this between pixel coordinates and the net's preferred range. (Different from "normalize an
embedding" — see Part C.)

---

## Part C — JEPA's special machinery (in `jepa_ball.py`)

**Collapse / representation collapse** — the failure mode JEPA must avoid: the encoder learns
to map *every* input to the *same* embedding. Then "predict the future embedding" is trivially
perfect (it's always the same vector) but the representation is useless. The collapse monitor
in the script watches the embedding's spread (std); if it crashes to ~0, the model collapsed.

**Target encoder** — a second, slow-moving copy of the encoder used only to embed the *future*
observation. Its embeddings are the prediction's target. Keeping it separate from the online
encoder is half of the anti-collapse trick.

**EMA (exponential moving average)** — how the target encoder updates: instead of training, it
slowly drifts toward the online encoder (`target = 0.99·target + 0.01·online` each step). A
"slow copy." This lag creates a moving but stable target, which (with stop-gradient) prevents
collapse. This is the BYOL / I-JEPA recipe.

**Stop-gradient** — telling backprop "don't learn through this path." The target embeddings are
wrapped in `torch.no_grad()`, so the encoder can't cheat by changing the *target* to make its
job easier — it can only improve its *prediction*. Without stop-gradient, the easiest solution
is collapse.

**Variance regularization / VICReg** — a "belt-and-suspenders" extra loss term that explicitly
pushes each embedding dimension to keep some spread (std ≥ 1), as a second guard against
collapse. `loss_var` in the script. (VICReg = the paper this term comes from.)

**Cosine similarity / normalize (an embedding)** — comparing two embeddings by *direction*
rather than length. `F.normalize` rescales each embedding to length 1, then MSE between them
measures angle. Common in self-supervised learning because it focuses on *what* the embedding
encodes, not its magnitude.

**Linear probe** — the honesty test. Freeze the trained encoder, then fit a *simple linear map*
from embedding → the true state `[x,y,vx,vy]`. If a mere linear map can read the true position
out of the embedding, the encoder genuinely discovered the ball's state from pixels — with no
labels. We keep the probe linear on purpose: a powerful probe could "find" structure that isn't
really there, so the linear restriction makes it a fair test.

**R² (coefficient of determination)** — a 0-to-1 score for how well the probe's readout matches
the truth. **1.0** = the embedding linearly encodes that quantity perfectly; **0** = no better
than guessing the average. We print one R² per quantity (x, y, vx, vy).

---

*Add terms here as they come up. If a definition still feels abstract, that's a bug — ask and
we'll ground it in the actual ball.*
