# Perceptron

**Interactive Machine Learning Laboratory** — a browser-based environment for building, training, and studying neural networks. Everything runs locally in the browser: no backend, accounts, or external services.

Current release: **Phase 1 — Foundation**.

Live: <https://perceptron-vercel.vercel.app>

## Status

| Area | Status |
| --- | --- |
| Four 2D datasets — Gaussian clusters, XOR, concentric circles, spiral — with seeded generation, sample-count, noise, and regenerate controls | **Available** |
| Architecture builder — 1–4 hidden layers, 1–16 neurons each — with a live network diagram, per-layer breakdown, and exact trainable-parameter count | **Available** |
| Laboratory, Experiments, and Learn sections, hash navigation, dark/light theme, About dialog, responsive layout | **Available** |
| Training engine — forward pass, loss, backpropagation, optimiser, epoch counter, live loss and accuracy metrics | **Phase 2** — controls are visibly disabled and no results are simulated |

## Scripts

```bash
npm install       # install dependencies
npm run dev       # start the Vite dev server on http://localhost:3000
npm test          # run the engine and dataset unit tests (Vitest)
npm run typecheck # strict TypeScript check
npm run build     # type-check and build to dist/
npm run preview   # serve the production build
```

## Project structure

```
src/
  engine/       Pure TypeScript architecture maths (layer sizes, parameter counts).
                The Phase 2 training engine belongs here, independent of React.
  datasets/     Seeded PRNG (mulberry32 + Box–Muller) and the four generators.
  state/        Lab reducer and context: dataset, noise, seed, architecture, learning rate.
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

**Trainable parameters.** For each pair of consecutive layers with `n_in` inputs and `n_out` outputs, a fully connected transition has `n_in × n_out` weights plus `n_out` biases. The default architecture `2 → 8 → 8 → 1` therefore has `(2×8+8) + (8×8+8) + (8×1+1) = 24 + 72 + 9 = 105` trainable parameters. The Laboratory recomputes this live as the architecture changes.

## Testing

`npm test` covers the engine, datasets, and lab state independently of the UI (37 tests):

- parameter counting and validation (`src/engine/architecture.test.ts`)
- determinism, sample counts, balanced labels, feature-space bounds, noise response, and dataset-specific geometry (`src/datasets/datasets.test.ts`)
- lab state transitions for dataset, noise, seed, architecture edits, learning rate, and control availability (`src/state/labReducer.test.ts`)

## Notes and limitations

- The training engine is not part of Phase 1. Start, pause, single-step, reset, and the learning-rate control are rendered but disabled; the loss chart, metric tiles, epoch counter, and progress bar show empty states only.
- The Experiments studies are descriptions of planned Phase 2 studies; they cannot be run yet.
- Fonts are self-hosted, and the app makes no network requests at runtime.
