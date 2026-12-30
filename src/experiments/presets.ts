import type { ComparePrefill } from '../state/comparison';
import type { LabPreset } from '../state/labReducer';

export interface Experiment {
  /** Two-digit index shown on the card: "01" … "06". */
  index: string;
  title: string;
  /** The one-sentence aim of the study. */
  tagline: string;
  /** Short line for the library list. */
  summary: string;
  /** The setting the study asks you to change. */
  variable: string;
  /** The concept the study is about. */
  focus: string;
  /** Scientific objective, in full sentences. */
  objective: string;
  /** What to watch while the real model runs. No outcomes are promised. */
  observe: readonly string[];
  /** Reflection questions to answer from your own runs. */
  questions: readonly string[];
  /** Initial Laboratory configuration. */
  preset: LabPreset;
  /** Optional starting point for the two-model comparison. */
  compare?: ComparePrefill;
}

const XOR_DATA = { datasetId: 'xor', samples: 160, noise: 0.16, seed: 4821 } as const;
const SPIRAL_DATA = { datasetId: 'spiral', samples: 200, noise: 0.12, seed: 4821 } as const;

/**
 * Guided studies for the Experiments library.
 *
 * Each preset is only a starting configuration: the learner runs the real
 * engine, and the model's own measurements are the only results shown.
 * presets.test.ts trains every preset and every comparison prefill with the
 * real controller to confirm that they run and learn.
 */
export const EXPERIMENTS: readonly Experiment[] = [
  {
    index: '01',
    title: 'Linear Classification',
    tagline: 'Understand how a simple network separates two clusters.',
    summary: 'Two clouds of points, one small network, and the boundary between them.',
    variable: 'Hidden layer width',
    focus: 'Separating two clusters',
    objective:
      'Two Gaussian clusters sit on opposite sides of the origin, so a straight line can separate most of the points. Train a small network on this data and examine the boundary it learns, how confident its predictions are far from that boundary, and how noise changes both.',
    observe: [
      'Watch the decision boundary and the shaded regions in the decision map as training runs.',
      'Compare the loss chart with the accuracy chart. Loss measures how wrong the probabilities are; accuracy counts correct predictions.',
      'Hover points near the gap between the clusters. Compare each point’s true class with P(class 1) and with the region shading.',
      'Raise the noise and run again with Reset. Watch where the extra points appear and how the boundary responds.',
    ],
    questions: [
      'Where does the decision boundary lie relative to the two clusters?',
      'Which points are hardest to classify, and what is their P(class 1) close to?',
      'When noise increases, does the network still separate most points? Which split shows the effect first?',
      'This network has 17 trainable parameters. Would more hidden neurons or more layers help on this dataset? How could you test that with Model comparison?',
    ],
    preset: {
      datasetId: 'gaussians',
      samples: 160,
      noise: 0.16,
      architecture: { inputSize: 2, hiddenLayers: [4], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 7,
      batchSizeIndex: 3,
      epochs: 200,
    },
  },
  {
    index: '02',
    title: 'The XOR Problem',
    tagline:
      'Explore why a linear decision boundary cannot correctly classify XOR data and how hidden layers enable nonlinear classification.',
    summary: 'Why a straight line fails on XOR, and what hidden layers add.',
    variable: 'Depth and hidden layers',
    focus: 'Nonlinear decision boundaries',
    objective:
      'XOR places class 0 in two diagonally opposite quadrants and class 1 in the other two. No straight line can separate the classes. Train the hidden-layer network on XOR, then use Model comparison to train a network with no hidden layers, which can only draw a straight line, on the same points and split. Compare what each model can represent.',
    observe: [
      'Run the preset in the Laboratory. Watch the P = 0.5 boundary bend around the quadrants as training proceeds.',
      'Open Model comparison and train Model A (2 → 1, no hidden layer) and Model B (2 → 8 → 8 → 1) on the same XOR points.',
      'Compare the two decision boundaries, then compare the training and test accuracies in the results table.',
      'Return to the Laboratory and change the number of hidden layers or neurons. Does the boundary change shape?',
    ],
    questions: [
      'Why can no straight line separate the two XOR classes?',
      'What does the hidden-layer model’s boundary look like compared with the linear model’s?',
      'The linear model still reports a training accuracy. Is it high or low? What does that tell you about what it learned?',
      'Does one hidden layer solve XOR here? What changes when you add a second layer or more neurons?',
    ],
    preset: {
      datasetId: 'xor',
      samples: 160,
      noise: 0.16,
      architecture: { inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 7,
      batchSizeIndex: 3,
      epochs: 300,
    },
    compare: {
      source: '02',
      data: XOR_DATA,
      modelA: {
        hiddenLayers: [],
        activation: 'relu',
        learningRateIndex: 7,
        batchSizeIndex: 3,
        epochs: 300,
      },
      modelB: {
        hiddenLayers: [8, 8],
        activation: 'relu',
        learningRateIndex: 7,
        batchSizeIndex: 3,
        epochs: 300,
      },
    },
  },
  {
    index: '03',
    title: 'Learning Curves',
    tagline: 'Experiment with different learning rates and observe how they affect convergence.',
    summary: 'How the step size changes the path of training.',
    variable: 'Learning rate',
    focus: 'Convergence speed and stability',
    objective:
      'The learning rate sets the size of every gradient-descent step. Start from a moderate value on the concentric-circles dataset, which needs a closed boundary. Then lower and raise the learning rate, reset to the same initial weights each time, and compare how quickly the loss falls and whether training stays stable.',
    observe: [
      'Run the preset and watch the loss chart. Note the epoch where the loss stops falling quickly.',
      'Press Reset, lower the learning rate, and run again. Reset restores the same starting weights, so only the step size changes.',
      'Try a very small rate, then a very large one. Watch the loss curve for slow progress, sudden jumps, or a warning if training becomes numerically unstable.',
      'Compare the training and test loss curves. Do they move together?',
    ],
    questions: [
      'At the lowest learning rate, how far did the loss fall by the end of the run? What would you change to help it?',
      'At the highest learning rate, what does the loss curve look like? Does it settle, oscillate, or stop with a warning?',
      'Which learning rate gave the fastest fall in test loss on this dataset? Did training loss prefer the same rate?',
      'Why is it important to keep the initial weights the same when comparing learning rates?',
    ],
    preset: {
      datasetId: 'circles',
      samples: 200,
      noise: 0.14,
      architecture: { inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 6,
      batchSizeIndex: 3,
      epochs: 400,
    },
  },
  {
    index: '04',
    title: 'Activation Functions',
    tagline: 'Compare ReLU, Tanh, and Sigmoid using the same dataset and architecture.',
    summary: 'Three activation functions, one dataset, one architecture.',
    variable: 'Hidden activation',
    focus: 'How activation shape affects learning',
    objective:
      'Each hidden neuron passes its weighted sum z through an activation function. ReLU returns max(0, z), Tanh returns a value between −1 and 1, and Sigmoid returns a value between 0 and 1. Compare all three on the same XOR points with the same architecture, learning rate, and epoch budget, changing only the activation.',
    observe: [
      'Run the preset (ReLU). Then open Hidden activation in Training, choose Tanh, press Reset, and run again.',
      'Choose Sigmoid, reset, and run once more at the same learning rate. Watch how slowly or quickly its loss falls.',
      'Open Model comparison to train two activations side by side on the same points and split. Set Model B’s activation to Tanh, then to Sigmoid, and compare again.',
      'If an activation learns slowly, raise the learning rate and retrain. Does the decision boundary change at the end?',
    ],
    questions: [
      'Which activation reduced the loss fastest at the preset learning rate? Which was slowest?',
      'Sigmoid and Tanh flatten out for large positive or negative z, where their slope is close to zero. How could that affect learning?',
      'Does a higher learning rate help Sigmoid catch up? What happens to ReLU and Tanh at that same rate?',
      'Why does the output layer always use sigmoid in this laboratory, whatever hidden activation you choose?',
    ],
    preset: {
      datasetId: 'xor',
      samples: 160,
      noise: 0.16,
      architecture: { inputSize: 2, hiddenLayers: [8, 8], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 8,
      batchSizeIndex: 3,
      epochs: 500,
    },
    compare: {
      source: '04',
      data: XOR_DATA,
      modelA: {
        hiddenLayers: [8, 8],
        activation: 'relu',
        learningRateIndex: 8,
        batchSizeIndex: 3,
        epochs: 500,
      },
      modelB: {
        hiddenLayers: [8, 8],
        activation: 'sigmoid',
        learningRateIndex: 8,
        batchSizeIndex: 3,
        epochs: 500,
      },
    },
  },
  {
    index: '05',
    title: 'Network Complexity',
    tagline: 'Compare models with different numbers of layers and neurons.',
    summary: 'What more layers and neurons buy, and what they cost.',
    variable: 'Layers and neurons',
    focus: 'Capacity and trainable parameters',
    objective:
      'A network’s capacity is the amount of structure it can represent. Change only the hidden layers and the neurons in each layer, and observe how the architecture, the number of trainable parameters, the decision boundary, and the test score change on the same spiral dataset.',
    observe: [
      'Run the preset. Then add a hidden layer or raise the neuron counts. The network diagram and parameter count update immediately; press Reset before training again.',
      'Open Model comparison to train a small model and a larger model on the same spiral points and split. Compare parameters, losses, accuracies, and boundaries.',
      'A larger model can draw a more flexible boundary. Check whether that flexibility improves the test score or only the training score.',
      'Shrink the network until it fails to separate the arms. How small can it get while test accuracy stays high?',
    ],
    questions: [
      'How many trainable parameters does each model have? Which change adds more parameters: one extra layer, or doubling the neurons in one layer?',
      'Does the larger model improve test accuracy, training accuracy, or both?',
      'What is the smallest architecture you found that classifies this dataset well?',
      'Why is a more flexible decision boundary not always better on unseen points?',
    ],
    preset: {
      datasetId: 'spiral',
      samples: 200,
      noise: 0.12,
      architecture: { inputSize: 2, hiddenLayers: [6, 6], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 8,
      batchSizeIndex: 3,
      epochs: 300,
    },
    compare: {
      source: '05',
      data: SPIRAL_DATA,
      modelA: {
        hiddenLayers: [4],
        activation: 'relu',
        learningRateIndex: 8,
        batchSizeIndex: 3,
        epochs: 300,
      },
      modelB: {
        hiddenLayers: [8, 8, 8],
        activation: 'relu',
        learningRateIndex: 8,
        batchSizeIndex: 3,
        epochs: 300,
      },
    },
  },
  {
    index: '06',
    title: 'Overfitting',
    tagline: 'Explore the difference between training and test performance.',
    summary: 'When a network learns its training points too well.',
    variable: 'Noise, epochs, and capacity',
    focus: 'Generalisation and the train–test gap',
    objective:
      'Training accuracy is measured on the points used to update the weights. Test accuracy is measured on held-out points the network never saw. On noisy spiral data, a large network can drive training loss close to zero while its test loss stops improving. Explore that gap by changing training length, noise, and network size.',
    observe: [
      'Run the preset and watch both curves in the loss and accuracy charts. Training is solid blue; test is dashed violet.',
      'Keep training for more epochs with Start training. Watch training loss and test loss separately.',
      'Raise the noise and rerun, or make the network smaller in Model comparison, and compare how wide the train–test gap becomes.',
      'In Model comparison, train the small model (2 → 4 → 1) and the large model (2 → 16 → 16 → 16 → 1) on noisy spiral points. Read the verdict under the metrics.',
    ],
    questions: [
      'At which epoch is test loss lowest? What is training loss doing at that same epoch?',
      'How wide is the gap between training accuracy and test accuracy at the end of the run?',
      'Does the smaller or the larger network generalise better on this noisy dataset? Why might that happen?',
      'Is the model with the higher training accuracy always the better model? What evidence from your runs supports your answer?',
    ],
    preset: {
      datasetId: 'spiral',
      samples: 200,
      noise: 0.3,
      architecture: { inputSize: 2, hiddenLayers: [16, 16], outputSize: 1 },
      activation: 'relu',
      learningRateIndex: 8,
      batchSizeIndex: 3,
      epochs: 500,
    },
    compare: {
      source: '06',
      data: { datasetId: 'spiral', samples: 200, noise: 0.3, seed: 4821 },
      modelA: {
        hiddenLayers: [4],
        activation: 'relu',
        learningRateIndex: 8,
        batchSizeIndex: 3,
        epochs: 500,
      },
      modelB: {
        hiddenLayers: [16, 16, 16],
        activation: 'relu',
        learningRateIndex: 8,
        batchSizeIndex: 3,
        epochs: 500,
      },
    },
  },
];

export function getExperiment(index: string): Experiment | null {
  return EXPERIMENTS.find((experiment) => experiment.index === index) ?? null;
}
