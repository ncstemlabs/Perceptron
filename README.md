# Perceptron

**Interactive Machine Learning Laboratory** — a browser-based environment for building, training, and studying neural networks. Everything runs locally in the browser: no backend, accounts, or external services.

Current release: **Phase 2 — Training engine**.

Live: <https://perceptron-sim.vercel.app>

## Status

| Area | Status |
| --- | --- |
| Four 2D datasets — Gaussian clusters, XOR, concentric circles, spiral — with seeded generation, sample-count, noise, and regenerate controls | **Available** |
| Architecture builder — 1–4 hidden layers, 1–16 neurons each — with a live network diagram, per-layer breakdown, and exact trainable-parameter count | **Available** |
| Training engine — seeded He/Xavier initialisation, forward pass, stable binary cross-entropy, backpropagation, mini-batch gradient descent, ReLU/Tanh/Sigmoid hidden activations, sigmoid output | **Available** |
| Training controls — Start, Pause, Resume, one epoch, Reset, Restart with new random weights; learning rate, epochs per run, batch size, hidden activation | **Available** |
| Real metrics and analytics — training and test loss and accuracy on a stratified 80/20 split, epoch counter, loss chart, step-sliced decision boundary shading in the data plot | **Available** |
| Experiments — four guided studies that load a tested preset into the Laboratory | **Available** |
| Laboratory, Experiments, and Learn sections, in-page section navigation, dark/light theme, About dialog, responsive layout | **Available** |

## Scripts

```bash
npm install       # install dependencies
npm run dev       # start the Vite dev server on http://localhost:3000
npm test          # run the engine, dataset, controller, and reducer tests (Vitest)
npm run typecheck # strict TypeScript check
npm run build     # type-check and build to dist/
npm run preview   # serve the production build
```

## Project structure

```
src/
  engine/       Pure TypeScript, no React or DOM:
                  architecture.ts  layer sizes and parameter counts
                  activations.ts   ReLU, Tanh, Sigmoid and derivatives, stable sigmoid
                  loss.ts          numerically stable binary cross-entropy
                  linalg.ts        vector and matrix helpers
                  network.ts       initialisation, forward pass, backprop, gradient descent
                  trainer.ts       stratified train/test split, mini-batch epochs, evaluation
                  gradientCheck.ts finite-difference gradient verification
  datasets/     Seeded PRNG (mulberry32 + Box–Muller) and the four generators.
  state/        labReducer (configuration), trainingController (training session state
                machine), trainingSetup/trainingStatus/seeds (shared helpers),
                labState (React providers and hooks).
  experiments/  Guided study presets.
  hooks/        Theme persistence and hash routing.
  components/   Layout, brand, icons, UI primitives, and lab panels/diagrams.
  pages/        Laboratory, Experiments, Learn.
  styles/       Tokens (dark + light) and per-area stylesheets: base, layout,
                primitives, lab, dataset, network, training, analytics, dialog,
                experiments, learn.
  assets/fonts/ Self-hosted Inter variable font (SIL OFL, see Inter-LICENSE.txt).
```

## How the maths works

**Datasets.** Every dataset generates real 2D points with balanced binary labels from a seeded PRNG, so `(dataset, samples, noise, seed)` always reproduces the same samples. Sample counts run from 60 to 400 in steps of 20; noise runs from 0 to 0.5.

- **Gaussian clusters** — two anisotropic clouds on opposite sides of the origin. Linearly separable.
- **XOR** — classes occupy diagonally opposite quadrants, labelled by the sign of `x₁ · x₂`. Not linearly separable.
- **Concentric circles** — an inner ring (class 0) inside an outer ring (class 1). Needs a closed boundary.
- **Spiral** — two interleaved arms winding out from the centre.

Each dataset is split 80/20 into train and test sets. The split is stratified (both classes contribute the same fraction), deterministic for the dataset seed, and disjoint. Test samples never take part in weight updates.

**Trainable parameters.** For each pair of consecutive layers with `n_in` inputs and `n_out` outputs, a fully connected transition has `n_in × n_out` weights plus `n_out` biases. The default architecture `2 → 8 → 8 → 1` has `(2×8+8) + (8×8+8) + (8×1+1) = 24 + 72 + 9 = 105` trainable parameters.

**Initialisation.** Weights are drawn from a seeded normal distribution: He normal, σ = √(2 / fanIn), for ReLU layers; Xavier (Glorot) normal, σ = √(2 / (fanIn + fanOut)), for Tanh and Sigmoid layers. The output layer is always sigmoid, so it always uses Xavier. Biases start at zero. The same seed always gives the same starting network.

**Forward pass.** Each hidden neuron computes `z = W·a_prev + b` and applies ReLU, Tanh, or Sigmoid. The output neuron applies the numerically stable sigmoid `σ(z) = 1 / (1 + e^−z)` (two branches, so large |z| never overflows).

**Loss.** Binary cross-entropy, evaluated from the output logit in its stable form: `L(z, y) = max(z, 0) − z·y + log(1 + e^−|z|)`. The exponential always has a non-positive argument, so the loss stays finite for any finite logit.

**Backpropagation.** With sigmoid output and cross-entropy the output error is `δ = a − y`. Earlier layers receive `δ_prev = (Wᵀ δ) ⊙ f′(z)`; parameter gradients are `∂L/∂W = δ · a_prevᵀ` and `∂L/∂b = δ`. All derivatives are computed by hand in `network.ts`.

**Optimiser.** Mini-batch gradient descent: each epoch shuffles the training set with a seeded generator, then for each batch sums per-sample gradients, scales by `1 / batchSize`, and updates every weight and bias with `w ← w − η · ∂L/∂w`. Updates that would store NaN or ±Infinity are skipped, and the controller pauses with a warning if a non-finite metric ever appears.

**Epochs per run.** The epochs slider sets the length of one run. Start from idle or from a completed run trains that many epochs; while paused, a new value retargets the current run to `epoch + epochs`; during a run the active target stays fixed, and after completion the next Start adds the new budget to the current epoch.

**Metrics.** After every epoch, train and test loss are the mean cross-entropy on each split, and accuracy is the fraction of samples whose thresholded prediction (class 1 when `p ≥ 0.5`) matches the label. The chart, metric tiles, epoch counter, and decision-boundary shading in the data plot all read from these measured values.

## Testing

`npm test` runs 134 tests across 8 files, with no UI dependency:

- **`src/engine/activations.test.ts`** (18) — stable sigmoid at extreme inputs, activation values and derivatives against finite differences, binary cross-entropy identities and finite behaviour at ±10⁶ logits, probability clamping, classification threshold, zero-matrix allocation, dot products.
- **`src/engine/network.test.ts`** (26) — seed determinism, He/Xavier standard deviations, hand-computed forward pass, hand-computed gradients, finite-difference gradient checks for ReLU/Tanh/Sigmoid across several architectures, gradient accumulation, exact gradient-descent update, NaN/Infinity guards, parameter round-trip, clone independence, reset to initial weights.
- **`src/engine/trainer.test.ts`** (23) — stratified split determinism/disjointness/balance, evaluation loss and accuracy against hand calculations, real learning on Gaussians, XOR (one and two hidden layers), circles, Tanh and Sigmoid; train/test metrics checked against an independent evaluation; seed determinism; batch-size handling; finite metrics at the highest learning rate.
- **`src/state/trainingController.test.ts`** (20) — idle defaults, Start to completion, Pause/Resume, time budget, one-epoch stepping, resume from completed, Reset restoring exact starting weights, Restart drawing a new seed, deterministic runs, per-run epoch-budget rules (idle, paused, training, completed), Reset/Restart on config changes, overflow warning, seed advance.
- **`src/state/labReducer.test.ts`** (13) — dataset/noise/seed, architecture edits, learning rate, batch size, epochs, activation, and experiment preset actions.
- **`src/experiments/presets.test.ts`** (5) — every study preset trains through the real controller and reaches a strong test score.
- **`src/datasets/datasets.test.ts`** (23) and **`src/engine/architecture.test.ts`** (6) — dataset geometry and parameter counting.

Gradient checks use central finite differences with ε = 1e-5 and pass when the largest absolute error is below 1e-6. ReLU is piecewise linear, so a finite difference is not a valid derivative at a kink (`z = 0`); the ReLU gradient checks use seeds where no pre-activation is within ε of zero. The deterministic kink-free seeds are listed in the test cases.

## Notes and limitations

- The engine uses plain mini-batch gradient descent. There is no momentum, Adam, weight decay, dropout, or learning-rate schedule.
- Hidden Sigmoid layers learn slowly because their gradients vanish when inputs are far from zero. They converge on simple datasets with a higher learning rate or more epochs, but ReLU and Tanh are faster choices.
- The test split is fixed at 20% (stratified) in the UI; the engine accepts 5–50%.
- Changing the dataset, sample count, noise, seed, hidden layers, or activation resets the model and clears its history without warning; the About dialog states this rule.
- Training runs in the main thread. Epochs are executed in small animation-frame chunks (about 12 ms of work per frame, paced across roughly 120 frames per run) so the page stays responsive and Pause takes effect between frames. A very large network or epoch budget still takes proportionally more frames.
- Analytics history is kept for the current session only. There is no save/load for trained models, and navigating away from the app tab releases everything.
- The decision-boundary shading is a 24 × 24 grid sampled from the current model after each published epoch; it is a visual aid, not a separate evaluation.
- Loading an Experiment preset replaces the Laboratory configuration and resets the current model. The weight initialisation seed stays until Restart is pressed.
- Fonts are self-hosted, and the app makes no network requests at runtime.
