# Perceptron

**Interactive Machine Learning Laboratory** — a browser-based environment for building, training, and studying neural networks. Everything runs locally in the browser: no backend, accounts, or external services.

Current release: **Phase 3 — Scientific visualisations**.

Live: <https://perceptron-sim.vercel.app>

## Status

| Area | Status |
| --- | --- |
| **Decision map** — 64 × 64 heatmap of the network's real P(class 1) output, P = 0.5 decision boundary, all training points (filled) and test points (hollow rings), predicted-region readout, point inspector, hover and click-to-pin probe | **Available** |
| **Interactive network diagram** — every connection drawn with its real weight (thickness = size, blue/rose = sign, opacity = magnitude), neuron size and glow driven by real activations, probe summary, hover/tap tooltips for neurons and connections, click-to-pin, incident-weight highlighting | **Available** |
| **Analytics** — Loss and Accuracy charts with axis labels, legends, numerical hover/touch tooltips, crosshair and active dots; train solid blue, test dashed violet; metric tiles, model status, optimiser, and seed footer | **Available** |
| **Training animation** — epoch counter and progress bar, live loss/accuracy tiles, heatmap, boundary, weights, and activations refreshed at a throttled cadence (~90 ms) while training; Pause/Resume keeps the weights; one-epoch stepping, Reset, Restart | **Available** |
| **Dataset exploration** — switch between Gaussian clusters, XOR, concentric circles, and spiral; adjust samples, noise, and regenerate with a new seed; inspect any point (true class, split, predicted class, P(class 1), correct/incorrect) | **Available** |
| Training engine — seeded He/Xavier initialisation, forward pass, stable binary cross-entropy, backpropagation, mini-batch gradient descent, ReLU/Tanh/Sigmoid hidden activations, sigmoid output | **Available** |
| Architecture builder — 1–4 hidden layers, 1–16 neurons each — with per-layer parameter breakdown and exact trainable-parameter count | **Available** |
| Experiments — four guided studies that load a tested preset into the Laboratory | **Available** |
| Laboratory, Experiments, and Learn sections, in-page section navigation, dark/light theme, About dialog, responsive layout | **Available** |

## Scripts

```bash
npm install       # install dependencies
npm run dev       # start the Vite dev server on http://localhost:3000
npm test          # run engine, dataset, controller, reducer, and visualisation tests (Vitest)
npm run typecheck # strict TypeScript check
npm run build     # type-check and build to dist/
npm run preview   # serve the production build
```

## Project structure

```
src/
  engine/        Pure TypeScript, no React or DOM:
                   architecture.ts  layer sizes and parameter counts
                   activations.ts   ReLU, Tanh, Sigmoid and derivatives, stable sigmoid
                   loss.ts          numerically stable binary cross-entropy
                   linalg.ts        vector and matrix helpers
                   network.ts       initialisation, forward pass, backprop, gradient descent
                   trainer.ts       stratified train/test split, mini-batch epochs, evaluation
                   gradientCheck.ts finite-difference gradient verification
  datasets/      Seeded PRNG (mulberry32 + Box–Muller) and the four generators.
  visualization/ Pure visualisation maths, no React or DOM:
                   chartData.ts      chart axis scaling, history downsampling, hover snapping
                   colors.ts         CSS colour parsing for the canvas palette
                   decisionField.ts  P(class 1) on the 64 × 64 grid, marching-squares contour
                   heatmap.ts        probability → RGBA pixels for the decision map
                   networkView.ts    probe activations, point inspection, weight/activation encodings
  state/         labReducer (configuration), trainingController (training session state
                 machine), trainingSetup/trainingStatus/seeds, useVisualEpoch (visual
                 throttle), labState (Lab, Training, Plot, and Probe providers and hooks).
  experiments/   Guided study presets.
  hooks/         Theme persistence, hash routing, theme version for canvas redraws.
  components/    Layout, brand, icons, UI primitives, and lab panels:
                 DecisionMap, NetworkDiagram, MetricChart, DatasetPanel, PlotSummary,
                 NetworkPanel, TrainingPanel, AnalyticsPanel.
  pages/         Laboratory, Experiments, Learn.
  styles/        Tokens (dark + light) and per-area stylesheets: base, layout,
                 primitives, lab, dataset, network, training, analytics, dialog,
                 experiments, learn.
  assets/fonts/  Self-hosted Inter variable font (SIL OFL, see Inter-LICENSE.txt).
```

## How the maths works

**Datasets.** Every dataset generates real 2D points with balanced binary labels from a seeded PRNG, so `(dataset, samples, noise, seed)` always reproduces the same samples. Sample counts run from 60 to 400 in steps of 20; noise runs from 0 to 0.5.

- **Gaussian clusters** — two anisotropic clouds on opposite sides of the origin. Linearly separable.
- **XOR** — classes occupy diagonally opposite quadrants, labelled by the sign of `x₁ · x₂`. Not linearly separable.
- **Concentric circles** — an inner ring (class 0) inside an outer ring (class 1). Needs a closed boundary.
- **Spiral** — two interleaved arms winding out from the centre.

Each dataset is split 80/20 into train and test sets. The split is stratified (both classes contribute the same fraction), deterministic for the dataset seed, and disjoint. Test samples never take part in weight updates.

**Trainable parameters.** For each pair of consecutive layers with `n_in` inputs and `n_out` outputs, a fully connected transition has `n_in × n_out` weights plus `n_out` biases. The default architecture `2 → 8 → 8 → 1` has `(2×8+8) + (8×8+8) + (8×1+1) = 24 + 72 + 9 = 105` trainable parameters; the largest supported network `2 → 16 → 16 → 16 → 16 → 1` has 881.

**Initialisation.** Weights are drawn from a seeded normal distribution: He normal, σ = √(2 / fanIn), for ReLU layers; Xavier (Glorot) normal, σ = √(2 / (fanIn + fanOut)), for Tanh and Sigmoid layers. The output layer is always sigmoid, so it always uses Xavier. Biases start at zero. The same seed always gives the same starting network.

**Forward pass.** Each hidden neuron computes `z = W·a_prev + b` and applies ReLU, Tanh, or Sigmoid. The output neuron applies the numerically stable sigmoid `σ(z) = 1 / (1 + e^−z)` (two branches, so large |z| never overflows).

**Loss.** Binary cross-entropy, evaluated from the output logit in its stable form: `L(z, y) = max(z, 0) − z·y + log(1 + e^−|z|)`. The exponential always has a non-positive argument, so the loss stays finite for any finite logit.

**Backpropagation.** With sigmoid output and cross-entropy the output error is `δ = a − y`. Earlier layers receive `δ_prev = (Wᵀ δ) ⊙ f′(z)`; parameter gradients are `∂L/∂W = δ · a_prevᵀ` and `∂L/∂b = δ`. All derivatives are computed by hand in `network.ts`.

**Optimiser.** Mini-batch gradient descent: each epoch shuffles the training set with a seeded generator, then for each batch sums per-sample gradients, scales by `1 / batchSize`, and updates every weight and bias with `w ← w − η · ∂L/∂w`. Updates that would store NaN or ±Infinity are skipped, and the controller pauses with a warning if a non-finite metric ever appears.

**Epochs per run.** The epochs slider sets the length of one run. Start from idle or from a completed run trains that many epochs; while paused, a new value retargets the current run to `epoch + epochs`; during a run the active target stays fixed, and after completion the next Start adds the new budget to the current epoch.

**Metrics.** After every epoch, train and test loss are the mean cross-entropy on each split, and accuracy is the fraction of samples whose thresholded prediction (class 1 when `p ≥ 0.5`) matches the label. The charts, metric tiles, epoch counter, and every visualisation read from these measured values.

## How the visualisations are computed

No visual element is decorative: the heatmap, contour, weights, activations, and chart lines all come from the live model and dataset on every update.

**Decision heatmap.** The current network evaluates P(class 1) at every vertex of a 65 × 65 grid over the feature square [−1, 1]² (64 × 64 cells, 4,225 forward passes). Each vertex is a background-to-class blend: the class colour (`--violet` for `p ≥ 0.5`, `--cyan` for `p < 0.5`) is mixed over `--plot-bg` with weight `0.04 + 0.44 · |2p − 1|`, so regions near `p = 0.5` fade into the plot background and confident regions are strongly coloured. The result is written as a 65 × 65 pixel image to an opaque canvas stretched over the plot and is only repainted when the field or the theme changes. The untrained model is shown at epoch 0.

**Decision boundary.** Marching squares runs on the same 64 × 64 grid at level 0.5 with linear interpolation on cell edges. Ambiguous saddle cells are resolved with the cell-centre average. The segments are drawn as one SVG path over the heatmap and under the points. It is the model's exact `P = 0.5` contour up to grid resolution.

**Points and probe.** Training points are filled circles; test points are hollow rings in the class colour. One point is the *probe*: the hovered point, else the pinned point, else the first test point. Each point's prediction is one forward pass (`inspectSample`). Hovering empty space reads the predicted class and probability for the cursor coordinate with one forward pass on every render, so the region readout keeps tracking the weights while training runs under a stationary pointer.

**Network diagram.** The diagram draws the network of the model currently displayed — layers, nodes, and all connections. For every connection with weight `w` and the network's largest absolute weight `w_max`:

- thickness = `0.6 + 3.0 · |w| / w_max` CSS pixels (non-scaling strokes),
- opacity = `0.1 + 0.5 · √(|w| / w_max)`,
- colour = blue (`--blue`) for `w ≥ 0`, rose (`--danger`) for `w < 0`.

A single forward pass on the probe input gives the activations. Each neuron's dot radius, fill opacity, and halo scale with an activation strength in [0, 1]: `|x|` for inputs, `P(class 1)` for the output, `a / max(a in layer)` for ReLU hidden layers, `|a|` for Tanh, and `|2a − 1|` for Sigmoid. Tooltips show the exact stored values: activation `a`, pre-activation `z`, bias `b`, and function for neurons; weight `w`, source activation `a`, and contribution `w · a` for connections.

**Charts.** Both charts read `snapshot.history`, which records one real measurement per epoch.

- **Loss** — train loss (solid blue) and test loss (dashed violet) on a linear axis from 0 to a "nice" upper bound at or above the largest plotted loss in the current history.
- **Accuracy** — train accuracy (solid blue) and test accuracy (dashed violet) on a fixed 0–100% axis with ticks at 0%, 25%, 50%, 75%, and 100% (alternate labels are hidden on narrow screens).

The x-axis is labelled with the first, middle, and last epoch of the run; the y-axis carries the metric name and units. Pointer movement snaps to the nearest plotted epoch and shows a crosshair, a dot on each series, and a tooltip with both values. The hover is stored by epoch, not by array position, and is released when the history is cleared, so downsampling or a Reset can never move or keep a stale tooltip. On touch, a tap shows the same tooltip.

**Scheduling.** Numerical training stays in the engine and controller. Presentation listens to published snapshots. While training, a 90 ms visual throttle (`useVisualEpoch`) samples epochs for the heatmap, contour, edge weights, and activations, so the most expensive redraws happen about eleven times per second instead of once per frame. When training is idle, paused, or complete, the visual epoch equals the real epoch, so Pause and the final frame show exact weights. The edge layer is memoised and only rebuilds when weights, the network, the visual epoch, or a hovered item changes.

## Interactions

- **Decision map** — hover a point for its tooltip, inspector entry, and network probe; click it to pin or unpin; click empty plot space to clear the pin. Hovering empty plot space shows the predicted region under the pointer. The inspector bar below the plot always shows the active probe's split, true class, coordinates, predicted class, P(class 1), correctness, and pinned state.
- **Network diagram** — hover or tap a neuron or connection for a tooltip; click/tap to pin it, and click/tap empty space to clear it. Hovering a neuron keeps its incoming and outgoing weights bright and dims the rest; hovering a connection isolates that connection. The probe summary under the diagram shows the probe point and the model's current P(class 1) for it.
- **Charts** — hover or tap either chart for a per-epoch tooltip with both training and test values.
- **Datasets** — changing the dataset, sample count, noise, or seed regenerates the points and resets the model and probe. Pinned points are released when the points change.
- **Architecture** — adding/removing hidden layers or changing neuron counts updates the diagram, parameter breakdown, and probe values immediately; the model resets, as stated in the About dialog and in Learn.

## Testing

`npm test` runs 176 tests across 11 files, with no UI dependency:

- **`src/visualization/chartData.test.ts`** (13) — loss axis rounding to 1, 2, 2.5, or 5 steps, the 0.05 baseline for tiny or non-finite values, large-value precision, monotonic evenly spaced ticks, the fixed accuracy scale; history downsampling keeps the first and last real epoch, returns short histories untouched, applies even strides, honours custom limits; nearest-epoch snapping including empty history, ties, and out-of-range positions.
- **`src/visualization/decisionField.test.ts`** (14) — 64 × 64 grid size and feature extent, every sampled probability matches an independent forward pass, flat 0.5 field for a zero network, field changes with weights, resolution/extent guards; marching-squares tests for a known vertical contour, threshold changes, empty contours, ambiguous saddle cells, and degenerate fields; CSS colour parsing, heatmap blending by confidence, and RGBA buffer painting.
- **`src/visualization/networkView.test.ts`** (15) — activation snapshot matches the engine's forward-pass cache and returns copies, deep-architecture support, real point inspection and correctness, activation-strength encodings for inputs, output, ReLU, Tanh, and Sigmoid, weight-magnitude normalisation, thickness/opacity monotonicity, sign tones, and zero/invalid guards.
- **`src/engine/activations.test.ts`** (18) — stable sigmoid at extreme inputs, activation values and derivatives against finite differences, binary cross-entropy identities and finite behaviour at ±10⁶ logits, probability clamping, classification threshold, zero-matrix allocation, dot products.
- **`src/engine/network.test.ts`** (26) — seed determinism, He/Xavier standard deviations, hand-computed forward pass, hand-computed gradients, finite-difference gradient checks for ReLU/Tanh/Sigmoid across several architectures, gradient accumulation, exact gradient-descent update, NaN/Infinity guards, parameter round-trip, clone independence, reset to initial weights.
- **`src/engine/trainer.test.ts`** (23) — stratified split determinism/disjointness/balance, evaluation loss and accuracy against hand calculations, real learning on Gaussians, XOR (one and two hidden layers), circles, Tanh and Sigmoid; train/test metrics checked against an independent evaluation; seed determinism; batch-size handling; finite metrics at the highest learning rate.
- **`src/state/trainingController.test.ts`** (20) — idle defaults, Start to completion, Pause/Resume, time budget, one-epoch stepping, resume from completed, Reset restoring exact starting weights, Restart drawing a new seed, deterministic runs, per-run epoch-budget rules, Reset/Restart on config changes, overflow warning, seed advance.
- **`src/state/labReducer.test.ts`** (13) — dataset/noise/seed, architecture edits, learning rate, batch size, epochs, activation, and experiment preset actions.
- **`src/experiments/presets.test.ts`** (5) — every study preset trains through the real controller and reaches a strong test score.
- **`src/datasets/datasets.test.ts`** (23) and **`src/engine/architecture.test.ts`** (6) — dataset geometry and parameter counting.

Gradient checks use central finite differences with ε = 1e-5 and pass when the largest absolute error is below 1e-6. ReLU is piecewise linear, so a finite difference is not a valid derivative at a kink (`z = 0`); the ReLU gradient checks use seeds where no pre-activation is within ε of zero.

The visual layer was also checked in a browser against every dataset (Gaussians, XOR, circles, spiral), architectures from `2 → 1 → 1` to `2 → 16 → 16 → 16 → 16 → 1`, all three hidden activations, dark and light themes, desktop, tablet, and 390 px mobile widths, plus 320 px with the largest network.

## Notes and limitations

- The engine uses plain mini-batch gradient descent. There is no momentum, Adam, weight decay, dropout, or learning-rate schedule.
- Hidden Sigmoid layers learn slowly because their gradients vanish when inputs are far from zero. They converge on simple datasets with a higher learning rate or more epochs, but ReLU and Tanh are faster choices.
- The test split is fixed at 20% (stratified) in the UI; the engine accepts 5–50%.
- Changing the dataset, sample count, noise, seed, hidden layers, or activation resets the model and clears its history without warning; the About dialog states this rule. An untrained model keeps the same initial weights for a given weight seed, so regenerating points before training does not change the boundary — the boundary depends on the weights, not the data directly.
- Training runs in the main thread. Epochs are executed in small animation-frame chunks (about 12 ms of work per frame, paced across roughly 120 frames per run) so the page stays responsive and Pause takes effect between frames. A very large network or epoch budget still takes proportionally more frames. Measured on the largest network (`2 → 16 → 16 → 16 → 16 → 1`, 816 connections) during a 60 fps-class headless run: about 49 animation frames per second, median frame gap 16.7 ms, with the boundary redrawn about 12 times per second.
- **Visual refresh cadence:** during training, the heatmap, contour, edge weights, and activations refresh at most every ~90 ms (sampled epochs). The epoch counter and metric tiles update every frame. Pausing, stepping, or completing training refreshes the visuals to the exact current weights immediately. A diagram tooltip opened mid-run reads the current weights together with activations from the most recent visual sample (at most ~90 ms old), so the two can differ slightly while training is active.
- **Heatmap resolution:** the shading is a 64 × 64 cell grid and the contour is marching squares on that grid, so very thin regions narrower than one cell (1/64 of the plot) may be smoothed over.
- **Decision map vs accuracy:** the boundary is `P(class 1) = 0.5` for the current model. A point coloured by the class region can still be misclassified if its true label is the other class; the inspector reports the real prediction and correctness for each point.
- **Activation glow is relative per layer for ReLU:** brightness is the neuron's activation divided by the largest activation in that layer for the current probe, so a dark ReLU neuron may simply be inactive for this probe rather than dead for all inputs.
- **Output glow is P(class 1):** a confident class 0 prediction shows a dim output neuron, because its output activation is near 0.
- **One probe at a time:** the diagram shows the activations of the hovered point, else the pinned point, else the first test point. Hovering the plot overrides the pinned point while the pointer is on a point.
- **Input affordances:** neurons and connections are operated by pointer (hover, click, tap); they are not keyboard-focusable. Their values are also available in the always-visible probe summary and inspector. On touch screens there is no hover, so tap pins a neuron, connection, or point and a second tap (or a tap on empty space) clears it; chart tooltips appear on tap.
- **Chart sampling:** the loss axis is auto-scaled to the current history with a nice upper bound, so it can rescale when a run extends; accuracy stays on a fixed 0–100% axis. Runs longer than 400 epochs are downsampled for drawing and hover snapping (the first and last epochs are kept); every plotted value is an actual recorded epoch, hover stays on the recorded epoch under the cursor, and the metric tiles and accessible labels always report the final epoch.
- Analytics history is kept for the current session only. There is no save/load for trained models, and navigating away from the app tab releases everything.
- Loading an Experiment preset replaces the Laboratory configuration and resets the current model. The weight initialisation seed stays until Restart is pressed.
- Fonts are self-hosted, and the app makes no network requests at runtime.
