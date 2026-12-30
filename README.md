# Perceptron

**An interactive machine learning laboratory** that runs entirely in your browser. Build a small neural network, train it with real backpropagation, inspect the maths behind every visual, run guided experiments, and compare two models on the same data.

Everything runs locally: no backend, no accounts, no external services, and no network requests at runtime. Current release: **Phase 4 — Experiments, education, and polish** (v0.4.0).

Live: <https://perceptron-sim.vercel.app>

## Start here: a five-minute tutorial for beginners

**What is this?** Perceptron is a hands-on lab where you watch a neural network learn. A neural network is a computer program that learns from examples instead of following fixed rules. You do not need maths or programming to use this app. Everything runs in your browser, and nothing is pre-recorded.

**The job it shows.** The main screen holds a square filled with dots of two colours. The app builds a small neural network — a web of numbers — and asks it to guess the colour that belongs at every spot in the square. At first the guesses are random. Then the app shows the network labelled examples, measures how wrong its guesses are, and changes its numbers a little. After many rounds, the network draws a line between the colours: the **decision boundary**. That loop — guess, measure the error, adjust — is what "training a neural network" means everywhere, from this lab to large AI systems.

**Your first five minutes** (the same tour is the first card on the [Learn](https://perceptron-sim.vercel.app/#/learn) page in the app):

1. **Look at the square.** Open the [Laboratory](https://perceptron-sim.vercel.app/#/laboratory) (or the Laboratory tab in a local copy). Filled dots are **training points**: examples the model learns from. Hollow rings are **test points**: unseen exam questions, kept aside. The shading shows what the model currently guesses at each spot, and the line where it is exactly 50% sure is the decision boundary. Before training, the guesses are random.
2. **Press Start training** in the Training panel (step 03 on the page). One full pass through the training points is an **epoch**; the default run is 200 epochs and takes a few seconds. Watch the shading and the boundary move. In **Analytics**, the loss curves show how wrong the model is (lower is better) and the accuracy curves show the share of correct answers. When the run stops, read the two accuracy tiles: training and test. With the default dataset, both should reach 100%.
3. **Poke at it.** Hover or tap a dot to inspect it: its coordinates, its true colour, and the model's prediction. In the network diagram, hover a neuron or a connection to read the real numbers behind a guess. Press **Reset** to return to the exact starting numbers (**Start training** then trains it again), or **Restart** to begin from new random numbers.
4. **Watch one model fail and another succeed.** Open **Experiments → Experiment 02 — The XOR Problem → Open in Model comparison**, then press **Compare models** on the Model comparison page. Model A has no hidden layer, so it can only draw a straight line. Model B has two hidden layers. Both train on the same dots and are tested on the same unseen dots. The straight-line model fails; the deeper model scores far higher. This is why neural networks have hidden layers.
5. **Change one thing.** Back in the Laboratory, pick a different dataset (XOR, Circles, or Spiral), add a hidden layer, or drag the learning rate. Press **Reset**, then **Start training**, so the comparison is fair. Change one control at a time and watch the boundary, the loss, and the gap between training and test accuracy.

**Words you will hear**

| Word | What it means |
| --- | --- |
| Model (or network) | The thing that makes the guesses. Here: a small web of numbers. |
| Neuron | One small unit inside the network. It multiplies each input by a weight, adds them up with a bias, and passes the result through an activation function. |
| Class | One of the two kinds of dot. Class 1 is violet, class 0 is cyan. |
| Weight | How strongly one neuron listens to another. A big weight means a big influence. |
| Bias | A starting level added inside a neuron, so it can react even when its inputs are zero. |
| Hidden layer | Neurons between the input and the output. Hidden layers let the decision boundary bend instead of staying a straight line. |
| Activation function | The rule a neuron uses to decide what to pass on. ReLU blocks negative values and passes positive ones; Tanh and Sigmoid squash values into a small range. |
| Batch size | How many training dots the model looks at before each correction. Small batches correct often but noisily; large batches correct less often and more smoothly. |
| Samples | The number of dots in the square. More dots give the model more examples to learn from. |
| Noise | How far the dots stray from the clean pattern. More noise makes the true boundary harder to find. |
| Forward pass | Dots go in, a probability comes out. |
| Loss | One number that says how wrong the current guesses are. Lower is better. |
| Epoch | One complete pass through the training points. "Train for 200 epochs" means 200 such passes. |
| Learning rate | The size of each correction. Too small and learning is slow; too big and the model overshoots. |
| Training set / test set | Practice questions and unseen exam questions. Only the training set changes the weights; the test set shows whether the model generalises. |
| Overfitting | Memorising the training dots, noise and all, instead of the pattern. Training scores look great while test scores lag behind. |
| Decision boundary | The line where the model is equally unsure between the two classes. |

**Where to go next.** Open **Learn** in the app for the same tutorial, then eleven short lessons that explain each idea with equations and link back to the Laboratory. The rest of this README is the technical reference: features, architecture, maths, how training works, how to run the project, experiments, tests, and known limitations.

> Naming note: the repository, live app, and previous phases use the name **Perceptron**. The Phase 4 brief calls the same application *Nodal*; both names refer to this codebase.

## What Perceptron is

Perceptron is an educational instrument for **binary classification on two-dimensional data**. You choose a dataset, shape a small fully connected network, and train it while the app shows what the model is really doing: the decision boundary it has learned, the weights of every connection, the activations of a probe point, and the measured loss and accuracy on training and test sets after every epoch.

It is deliberately a small, transparent laboratory rather than a general machine-learning framework:

- Every dataset is generated on your device from a seeded random number generator.
- Every prediction, loss value, accuracy, gradient, boundary, weight, and activation is computed live from the current model and data.
- No experiment outcome is prewritten. The Experiments page supplies a dataset and a starting configuration; you run the real model and read its own measurements.
- Model comparison trains two configurations on the same points and the same train/test split, then reports their measured metrics, a plain-language verdict derived from those numbers, and both decision boundaries.

**Educational toy vs production machine learning.** Perceptron trains small networks (at most 4 hidden layers of 16 neurons, 881 trainable parameters in the Laboratory) on four synthetic 2D datasets with a few hundred points. It uses plain mini-batch gradient descent with binary cross-entropy. It is designed to make neural-network fundamentals visible and testable. It is **not** a production machine-learning system: it does not handle high-dimensional or real-world data, multiclass or regression tasks, large datasets, GPUs, regularisation, model serving, monitoring, or deployment pipelines.

## Features

| Area | What is available |
| --- | --- |
| **Laboratory** | Decision map (64 × 64 heatmap of the model's real P(class 1), P = 0.5 boundary, filled training points, hollow test points, hover/click probe, live region readout, point inspector), interactive network diagram (real weights and probe activations; hover/tap tooltips), loss and accuracy charts (train vs test, numeric tooltips), training controls (Start, Pause, Resume, 1 epoch, Reset, Restart), dataset controls (4 datasets, samples, noise, regenerate), architecture builder, learning rate, batch size, epochs, hidden activation |
| **Experiments** | Six guided studies — Linear Classification, The XOR Problem, Learning Curves, Activation Functions, Network Complexity, Overfitting. Each has a scientific objective, a fixed dataset with an editable starting configuration, observation notes, and reflection questions. Run in Laboratory (loads the preset and starts training), Load without starting, or Open in Model comparison |
| **Model comparison** | Two fully editable model configurations trained on one shared dataset and one shared stratified split. Shows architecture, parameters, loss, accuracy, train–test gap, a verdict based only on measured numbers, and both decision boundaries side by side. A model with no hidden layers is allowed here as a linear baseline. Progress bars, Cancel, warnings, empty state |
| **Learn** | A five-minute beginner tutorial (five guided steps plus a plain-words glossary), then eleven short lessons: what a neural network is, what a neuron is, weights and biases, forward propagation, activation functions, loss functions, gradient descent, backpropagation, learning rate, training versus testing, and overfitting. Each lesson has equations, every symbol defined, and a link to the matching place in the app |
| **Tested engine** | Seeded He/Xavier initialisation, forward pass, stable binary cross-entropy, hand-written backpropagation verified against finite differences, mini-batch gradient descent, stratified train/test split, evaluation, and deterministic seeds. 198 automated tests across 12 files |
| **Experience** | Dark theme by default with a light theme, hash routes for every page, deep links from Learn to Laboratory sections, responsive desktop/tablet/mobile layouts, keyboard-reachable controls, labelled sliders and radio groups, inline hints and tooltips for technical settings, empty, loading, and error states, About dialog, reduced-motion support |

## Technologies

- **React 19** and **TypeScript 7** (strict) — UI and pure-TypeScript engine, with no runtime dependencies beyond React.
- **Vite 8** — development server and production build.
- **Vitest 5** — unit and engine tests in a Node environment (no DOM needed).
- **SVG** for the decision map, network diagram, charts, and boundary plots; **Canvas 2D** for the probability heatmaps.
- **CSS custom properties** for the design tokens (dark and light themes); self-hosted **Inter** variable font (SIL OFL, see `src/assets/fonts/Inter-LICENSE.txt`).
- **Hash routing** (`#/laboratory`, `#/experiments`, `#/compare`, `#/learn`) so deep links work on any static host without rewrites.

## Neural network architecture

Every model is a fully connected feed-forward network for binary classification.

- **Input layer:** 2 features, the coordinates (x₁, x₂) of a point in [−1, 1]².
- **Hidden layers:** 1–4 layers of 1–16 neurons in the Laboratory and Experiments; 0–4 layers of 1–16 neurons in Model comparison, where 0 hidden layers is a linear classifier (logistic regression). All hidden layers share one activation: **ReLU**, **Tanh**, or **Sigmoid**.
- **Output layer:** 1 neuron with the **sigmoid** activation; its value is read as P(class 1). Classification threshold: class 1 when p ≥ 0.5, otherwise class 0.
- **Connections:** every neuron connects to every neuron in the next layer.

**Trainable parameters.** A transition from n<sub>in</sub> inputs to n<sub>out</sub> outputs has n<sub>in</sub> × n<sub>out</sub> weights plus n<sub>out</sub> biases. The default architecture 2 → 8 → 8 → 1 has (2×8 + 8) + (8×8 + 8) + (8×1 + 1) = 24 + 72 + 9 = 105 parameters. The largest Laboratory network, 2 → 16 → 16 → 16 → 16 → 1, has 881. The linear 2 → 1 baseline in Model comparison has 3.

**Initialisation.** Weights are drawn from a seeded normal distribution: He normal, σ = √(2 / fanIn), when the hidden activation is ReLU; Xavier (Glorot) normal, σ = √(2 / (fanIn + fanOut)), for Tanh and Sigmoid. The sigmoid output layer always uses Xavier. All biases start at zero. The same weight seed gives the same initial network.

**Datasets and split.** Four seeded 2D generators: Gaussian clusters (linearly separable), XOR (diagonally opposite quadrants), concentric circles (an inner ring inside an outer ring), and spiral (two interleaved arms). Each point has a binary label; both classes are balanced. Sample counts run from 60 to 400 in steps of 20 and noise from 0 to 0.5. Points are split 80/20 into train and test sets. The split is stratified (both classes contribute the same fraction), deterministic for the dataset seed, and disjoint. Test points never take part in weight updates.

## Mathematical methods implemented

All formulas below are implemented directly in `src/engine` (and the visualisation maths in `src/visualization`); the code is plain TypeScript with no React or DOM dependency.

**Forward propagation.** For layer ℓ with weight matrix W⁽ˡ⁾, bias vector b⁽ˡ⁾, and input activations a⁽ˡ⁻¹⁾:

- z⁽ˡ⁾ = W⁽ˡ⁾ a⁽ˡ⁻¹⁾ + b⁽ˡ⁾ (pre-activation)
- a⁽ˡ⁾ = f(z⁽ˡ⁾) for hidden layers (ReLU, Tanh, or Sigmoid)
- output p = σ(z⁽ᴸ⁾) = 1 / (1 + e^(−z⁽ᴸ⁾)), computed with a two-branch stable sigmoid so large |z| never overflows.

**Activation functions and derivatives.**

- ReLU: f(z) = max(0, z); f′(z) = 1 for z > 0, otherwise 0.
- Tanh: f(z) = tanh(z); f′(z) = 1 − tanh²(z).
- Sigmoid: f(z) = 1 / (1 + e^(−z)); f′(z) = f(z)(1 − f(z)).

**Loss.** Binary cross-entropy. For one point with label y ∈ {0, 1} and predicted probability p: L = −[y log p + (1 − y) log(1 − p)]. The engine evaluates the equivalent numerically stable form from the output logit z: L(z, y) = max(z, 0) − z·y + log(1 + e^(−|z|)). Reported loss is the mean over the points of the evaluated set.

**Backpropagation.** With sigmoid output and cross-entropy, the output error is δ⁽ᴸ⁾ = a⁽ᴸ⁾ − y. Each earlier layer receives δ⁽ˡ⁻¹⁾ = (W⁽ˡ⁾ᵀ δ⁽ˡ⁾) ⊙ f′(z⁽ˡ⁻¹⁾). Parameter gradients are ∂L/∂W⁽ˡ⁾ = δ⁽ˡ⁾ (a⁽ˡ⁻¹⁾)ᵀ and ∂L/∂b⁽ˡ⁾ = δ⁽ˡ⁾. All derivatives are written by hand; the tests compare them against central finite differences with ε = 1e-5 and require a largest absolute error below 1e-6.

**Optimiser.** Mini-batch gradient descent. Each epoch shuffles the training set with a seeded generator, splits it into batches, sums per-sample gradients with backpropagation, and applies w ← w − η · (1 / batchSize) · ∂L/∂w to every weight and bias once per batch. Updates that would store NaN or ±Infinity are skipped; if any metric or parameter is non-finite after an epoch, the controller restores the previous weights and pauses with a warning.

**Metrics.** After every epoch the model is evaluated on the full train and test sets. Loss is the mean binary cross-entropy; accuracy is the fraction of points whose predicted class (p ≥ 0.5 → class 1, else 0) equals the label. Charts, metric tiles, the comparison table, and the comparison verdict all read these measured values.

**Decision field, heatmap, and boundary.** The current network evaluates P(class 1) at every vertex of a 65 × 65 grid over [−1, 1]² (64 × 64 cells, 4,225 forward passes). Each vertex is blended from the plot background towards the class colour (violet for p ≥ 0.5, cyan for p < 0.5) with weight 0.04 + 0.44 · |2p − 1|, written to a 65 × 65 canvas stretched over the plot. The P = 0.5 boundary is extracted by marching squares on the same grid with linear edge interpolation; ambiguous saddle cells are resolved with the cell-centre average. The same functions draw the static boundary plots in Model comparison from the trained comparison models.

**Network diagram encodings.** For weight magnitude relative to the network's largest absolute weight: thickness = 0.6 + 3.0 · |w| / max|w| CSS pixels, opacity = 0.1 + 0.5 · √(|w| / max|w|), colour blue for positive and rose for negative weights. Neuron glow and size use the real activation of the probe point: |x| for inputs, P(class 1) for the output, a / max(layer a) for ReLU hidden layers, |a| for Tanh, |2a − 1| for Sigmoid. Tooltips show exact values: a, z, b, f(z) for neurons; w, source activation a, and w·a for connections.

**Charts.** Both charts plot the recorded history (one measurement per epoch). Loss uses a linear axis with a "nice" automatic upper bound (step sizes 1, 2, 2.5, or 5 × 10ⁿ, minimum 0.05); accuracy uses a fixed 0–100% axis. Pointer movement snaps to the nearest plotted epoch; the hover is stored by epoch, not array index, so downsampling and Reset cannot move or keep a stale tooltip. Runs longer than 400 epochs are downsampled for drawing, always keeping the first and last epochs.

**Model comparison.** `createCompareSession` generates one dataset and one stratified split and passes that same split object to two independent `TrainingController`s, which start from the same weight seed. Results are the controllers' final measured metrics. The verdict compares training and test accuracy: it names the model with the higher test accuracy (the held-out score) and reports both train–test gaps from the measured numbers; ties are handled explicitly. The UI states that higher training accuracy does not automatically mean a better model.

## How training works

- **States:** `idle → training → paused → completed`. Pause takes effect between animation frames and keeps all weights. Resume continues to the current target epoch. Reset restores the exact initial weights for the current weight seed and clears history. Restart draws a new weight seed, resets, and starts a fresh run.
- **Epoch budget:** the epochs slider sets the length of one run. From idle it trains that many epochs; from completed, Start trains that many more from the current weights; while paused, a new value sets the target to the current epoch plus the new budget; during a run the active target stays fixed.
- **Scheduling:** the engine and controller are pure TypeScript. The React provider calls `controller.advance(12 ms, …)` inside `requestAnimationFrame`, with the run paced over roughly 120 frames so fast networks stay visible and Pause is responsive. Epoch counters, metric tiles, and progress update every frame.
- **Visual throttle:** during training, the decision heatmap, boundary, edge weights, and activations refresh at most every 90 ms (`useVisualEpoch`). When idle, paused, or complete, visuals use the exact current epoch so Pause, stepping, and the final frame show exact weights. Canvas heatmaps repaint when the field or theme changes.
- **Config changes:** changing the dataset, sample count, noise, dataset seed, hidden layers, or hidden activation resets the model and clears history. Learning rate and batch size apply from the next epoch. This rule is stated in the About dialog and in Learn.
- **Model comparison:** each frame calls `advance(6 ms)` on each controller inside `requestAnimationFrame`, so the page stays responsive while both models train. Progress bars show each model's epoch. Cancel stops the run and clears it; configuration controls are disabled while a run is active. Results are shown only when both models have stopped, including partial results with a warning if the numerical guard stopped one early.

## How to run

Requirements: Node.js 20 or newer (tested with Node 24) and npm.

```bash
npm install        # install dependencies from the lockfile
npm run dev        # start the Vite dev server on http://localhost:3000
npm test           # run the 198 Vitest tests
npm run typecheck  # strict TypeScript check
npm run build      # type-check and build to dist/
npm run preview    # serve the production build on http://localhost:4173
```

Open the printed local URL. Nothing else is needed: there is no database, API, or environment variable.

## Experiments

The Experiments library contains six studies. Each uses the real engine; presets are starting configurations, not results. The preset dataset is fixed for the study (the rationale is part of the question), while samples, noise, architecture, activation, learning rate, batch size, and epochs can all be edited before running. "Restore recommended" returns to the starting values.

| # | Study | Dataset | Variable | Starting configuration | Comparison prefill |
| --- | --- | --- | --- | --- | --- |
| 01 | Linear Classification | Gaussian clusters | Hidden layer width | 2 → 4 → 1, ReLU, lr 0.05, batch 16, 200 epochs, 160 samples | — |
| 02 | The XOR Problem | XOR | Depth and hidden layers | 2 → 8 → 8 → 1, ReLU, lr 0.05, batch 16, 300 epochs, 160 samples | A: 2 → 1 (no hidden layer, linear) vs B: 2 → 8 → 8 → 1, both ReLU, lr 0.05, 300 epochs |
| 03 | Learning Curves | Concentric circles | Learning rate | 2 → 8 → 8 → 1, ReLU, lr 0.03, batch 16, 400 epochs, 200 samples | — |
| 04 | Activation Functions | XOR | Hidden activation | 2 → 8 → 8 → 1, ReLU, lr 0.1, batch 16, 500 epochs, 160 samples | A: ReLU vs B: Sigmoid, same 2 → 8 → 8 → 1 architecture, lr 0.1, 500 epochs (set B to Tanh to compare it too) |
| 05 | Network Complexity | Spiral | Layers and neurons | 2 → 6 → 6 → 1, ReLU, lr 0.1, batch 16, 300 epochs, 200 samples | A: 2 → 4 → 1 vs B: 2 → 8 → 8 → 8 → 1, both ReLU, lr 0.1, 300 epochs |
| 06 | Overfitting | Spiral (noise 0.30) | Noise, epochs, and capacity | 2 → 16 → 16 → 1, ReLU, lr 0.1, batch 16, 500 epochs, 200 samples | A: 2 → 4 → 1 vs B: 2 → 16 → 16 → 16 → 1, both ReLU, lr 0.1, 500 epochs, noise 0.30 |

Each study lists four observation notes and four reflection questions. The observation notes say where to look (boundary, charts, network diagram, comparison table); they do not state results. `src/experiments/presets.test.ts` trains every preset and every comparison prefill with the real controller to confirm that they run and learn.

## Testing

`npm test` runs **198 tests across 12 files**, with no UI dependency:

- `src/engine/activations.test.ts` (18) — stable sigmoid, activation values and derivatives against finite differences, cross-entropy identities and extreme-logit behaviour, clamping, thresholding, matrix helpers.
- `src/engine/network.test.ts` (27) — seed determinism, He/Xavier standard deviations, hand-computed forward and backward passes, finite-difference gradient checks for ReLU/Tanh/Sigmoid, gradient accumulation, exact gradient-descent updates, NaN/Infinity guards, parameter round-trip, clone independence, reset, and a zero-hidden-layer linear classifier (p = σ(w₁x₁ + w₂x₂ + b), 3 parameters).
- `src/engine/trainer.test.ts` (23) — stratified split determinism/disjointness/balance, evaluation loss and accuracy against hand calculations, real learning on Gaussians, XOR (one and two hidden layers), circles, Tanh and Sigmoid; independent metric checks; batch-size handling; finite metrics at the highest learning rate.
- `src/engine/architecture.test.ts` (6) — layer sizes and parameter counting.
- `src/state/trainingController.test.ts` (20) — idle defaults, Start to completion, Pause/Resume, time budget, one-epoch stepping, resume from completed, Reset restoring exact initial weights, Restart drawing a new seed, determinism, epoch-budget rules, reset on config changes, overflow warning, seed advance.
- `src/state/labReducer.test.ts` (13) — dataset/noise/seed, architecture edits, learning rate, batch size, epochs, activation, experiment preset application and validation.
- `src/state/comparison.test.ts` (11) — configuration normalisation, 2 → 1 linear model (3 parameters), shared dataset and split for both controllers, determinism, final metrics equal to independent evaluation, the real linear-vs-hidden-layer gap on XOR, identical configurations giving identical results, a very large learning rate staying finite or warning, verdict wording for test leaders, ties, and negative gaps, and better-side ranking.
- `src/experiments/presets.test.ts` (15) — the six studies exist in order with objectives, observation notes, questions, and valid presets; every preset trains to completion and reaches a strong test score; comparison prefills exist for 02, 04, 05, and 06, keep the intended controlled variables, and train both models to completion with finite metrics; the XOR comparison shows the linear baseline failing while the hidden-layer model learns.
- `src/datasets/datasets.test.ts` (23) — generator geometry, determinism, ranges, labels, sample and noise guards.
- `src/visualization/decisionField.test.ts` (14) — 64 × 64 grid and extent, probabilities matching independent forward passes, flat and changed fields, marching squares including edge cases and saddle cells, CSS colour parsing, heatmap blending, RGBA buffer painting.
- `src/visualization/networkView.test.ts` (15) — activation snapshots matching the engine cache, deep architectures, point inspection, activation-strength encodings, weight-magnitude normalisation, thickness/opacity monotonicity, sign tones, zero/invalid guards.
- `src/visualization/chartData.test.ts` (13) — nice loss-axis bounds, tiny/non-finite/large values, monotonic ticks, fixed accuracy scale, history downsampling, nearest-epoch snapping.

**Browser verification (Phase 4).** The app was exercised in a real browser against the dev server: all four routes and titles; unknown-hash fallback; the About dialog (open, six items, Escape close, focus restoration); all six experiment cards and configurators (modify, restore recommended, Run in Laboratory auto-start, Load without starting, Open in Model comparison); comparison defaults, prefills for Experiments 02, 04, 05, and 06, shared counts, progress state, control locking, Cancel, completion, results table, verdicts, boundary plots and canvas repainting on a theme change, editing invalidation, reset/restore setup, dataset switch and regeneration; Learn contents (beginner tutorial with five steps and seventeen glossary terms, 11 lessons, 11 formula boxes, 68 defined symbols, 11 lab links), table-of-contents jumps, and deep links to Laboratory sections; Laboratory regression (dataset switch, architecture edit, one-epoch step, start, pause, resume, reset, chart tooltip including pointer-leave, diagram tooltip, slider hints and ARIA); dark and light themes; widths 1440, 390, and 320 px; and zero application console errors. Automated checks cover every page for duplicate ids, unlabelled controls, unnamed buttons and links, and unnamed role-img SVGs. At a 320 px desktop-mode viewport with a non-overlay scrollbar, the pre-existing `body { min-width: 320px }` rule produces a 15 px horizontal scrollbar; phone overlay scrollbars do not reduce the layout width.

## Project structure

```
src/
  engine/         Pure TypeScript, no React or DOM:
                    architecture.ts   layer sizes and trainable-parameter counts
                    activations.ts    ReLU, Tanh, Sigmoid, derivatives, stable sigmoid
                    loss.ts           numerically stable binary cross-entropy
                    linalg.ts         vector and matrix helpers
                    network.ts        initialisation, forward pass, backprop, updates
                    trainer.ts        stratified train/test split, epochs, evaluation
                    gradientCheck.ts  finite-difference gradient verification
  datasets/       Seeded PRNG (mulberry32 + Box–Muller) and the four generators.
  visualization/  Pure visualisation maths (no React):
                    chartData.ts      chart scaling, history downsampling, hover snapping
                    colors.ts         CSS colour parsing for canvas drawing
                    decisionField.ts  P(class 1) on the 64 × 64 grid, marching-squares contour
                    heatmap.ts        probability → RGBA heatmap pixels
                    networkView.ts    probe activations, point inspection, weight/activation encodings
                    palette.ts        reads the live theme palette for canvas heatmaps
  state/          labReducer (configuration), trainingController (training state machine),
                  comparison.ts (two-model comparison setup/results/verdict),
                  compareHandoff.ts (configuration handoff from Experiments to Compare),
                  trainingSetup / trainingStatus / seeds, useVisualEpoch (visual throttle),
                  labState (Lab, Training, Plot, and Probe providers and hooks).
  experiments/    presets.ts — the six guided studies and their comparison prefills.
  hooks/          Theme persistence, hash routing, theme version for canvas redraws.
  components/     layout/ (Header, Footer, AboutDialog), brand, icons, ui/ (StatusBadge,
                  ErrorBoundary), controls/ (ArchitectureEditor, ActivationPicker,
                  SliderField), compare/ (BoundaryPlot), and lab/ panels (DecisionMap,
                  NetworkDiagram, MetricChart, DatasetPanel, PlotSummary, NetworkPanel,
                  TrainingPanel, AnalyticsPanel, DatasetGlyph, format).
  pages/          LaboratoryPage, ExperimentsPage, ComparePage, LearnPage.
  styles/         Tokens (dark + light) and per-area stylesheets: base, layout, primitives,
                  controls, lab, dataset, network, training, analytics, dialog, experiments,
                  learn, compare.
  assets/fonts/   Self-hosted Inter variable font (SIL OFL, see Inter-LICENSE.txt).
```

## Known limitations

- **Educational scope.** Only binary classification on four synthetic 2D datasets, with networks up to 4 hidden layers of 16 neurons. No multiclass output, regression, image or text data, convolutional or recurrent layers. This is a teaching instrument, not a production ML system.
- **Optimiser.** Plain mini-batch gradient descent only: no momentum, Adam, weight decay, dropout, learning-rate schedule, or early stopping.
- **Hidden Sigmoid layers learn slowly.** Their gradients vanish when pre-activations are far from zero. They can solve simple datasets at a higher learning rate or with more epochs; ReLU and Tanh are faster choices.
- **Test split.** Fixed at 20% (stratified) in the UI; the engine accepts 5–50%. A small test set means a few points can move test accuracy by several percentage points. The comparison verdict reports the measured numbers and does not claim statistical significance.
- **Configuration resets.** Changing the dataset, sample count, noise, dataset seed, hidden layers, or activation resets the model and clears its history without a confirmation prompt; the About dialog states this rule. An untrained model keeps the same initial weights for a given weight seed, so regenerating points before training does not change the boundary — the boundary depends on the weights, not directly on the data.
- **Main-thread training.** Epochs run in animation-frame slices (about 12 ms of work per frame in the Laboratory, 6 ms per model per frame in Model comparison) so the page stays responsive and Pause/Cancel work between frames. Large networks and long budgets take proportionally more time. In Phase 3, the largest Laboratory network (`2 → 16 → 16 → 16 → 16 → 1`, 816 connections) was measured at about 49 animation frames per second (median frame gap 16.7 ms) with the boundary redrawn about 12 times per second during a 60 fps-class headless run; the engine and visuals were unchanged in Phase 4.
- **Visual refresh cadence.** During training, the heatmap, contour, edge weights, and activations refresh at most about every 90 ms. The epoch counter and metric tiles update every frame. Pausing, stepping, or completing training refreshes visuals to the exact current weights immediately. A diagram tooltip opened mid-run reads current weights with activations from the most recent visual sample (up to ~90 ms old).
- **Heatmap resolution.** Shading is a 64 × 64 cell grid and the contour is marching squares on that grid, so regions narrower than one cell (1/64 of the plot) can be smoothed over. The comparison boundary plots use the same resolution.
- **Decision map vs accuracy.** The boundary is P(class 1) = 0.5 for the current model. A point coloured by the class region can still be misclassified if its true label is the other class; the inspector reports the real prediction and correctness for each point.
- **Activation glow.** ReLU brightness is relative per layer (activation divided by the largest activation in that layer for the current probe), so a dark ReLU neuron may simply be inactive for this probe. Output glow is P(class 1), so a confident class 0 prediction shows a dim output neuron.
- **One probe at a time.** The diagram shows activations for the hovered point, else the pinned point, else the first test point.
- **Input affordances.** Neurons, connections, points, and chart epochs are operated by pointer (hover, click, tap); they are not keyboard-focusable. Their values are also available in the always-visible probe summary, point inspector, metric tiles, chart aria labels, and comparison table. On touch screens, tap pins a neuron, connection, or point and a second tap (or a tap on empty space) clears it; chart tooltips appear on tap.
- **Chart sampling.** The loss axis auto-scales to the current history, so it can rescale when a run extends; accuracy stays on a fixed 0–100% axis. Runs longer than 400 epochs are downsampled for drawing and hover snapping (first and last epochs kept); every plotted value is an actual recorded epoch, and the tiles and accessible labels always report the final epoch.
- **Session-only state.** Analytics history and trained models are kept for the current browser session only. There is no save, export, or load for models. Leaving the Model comparison page discards its configurations and results; returning starts from the defaults unless you arrive through an experiment's "Open in Model comparison". Navigating between pages inside the app keeps the Laboratory state.
- **Comparison tool.** Two models share the dataset, split, and weight seed; each model may have 0–4 hidden layers of 1–16 neurons. Model comparison shows final metrics and boundaries, not per-epoch curves (use the Laboratory charts for learning curves). Results are computed in the browser; a configuration with 400 samples, 1,000 epochs, and two large networks takes several seconds and can be cancelled.
- **Experiments.** "Run in Laboratory" replaces the Laboratory configuration and starts training from the initial weights for the current weight seed (it does not draw a new one; press Restart in the Laboratory for new initial weights). Each experiment's dataset is fixed; samples, noise, architecture, activation, learning rate, batch size, and epochs are editable.
- **No persistence of experiments.** Edits in the Experiments configurator are kept while the page stays open; reloading restores the recommended starting values.
- **Learn.** A beginner tutorial plus eleven concise lessons with equations and links into the laboratory; there are no quizzes or progress tracking.
- **Fonts and privacy.** Fonts are self-hosted and the app makes no network requests at runtime. All computation happens in your browser.

## Licence and credits

- Application code in this repository: educational project by the repository owner.
- Inter variable font: SIL Open Font License 1.1 (`src/assets/fonts/Inter-LICENSE.txt`).
