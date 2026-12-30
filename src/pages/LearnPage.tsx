import type { ReactNode } from 'react';
import { Icon } from '../components/icons/Icon';

const SECTIONS = [
  { id: 'neural-network', label: 'What is a neural network?' },
  { id: 'neuron', label: 'What is a neuron?' },
  { id: 'weights-biases', label: 'Weights and biases' },
  { id: 'forward-propagation', label: 'Forward propagation' },
  { id: 'activation-functions', label: 'Activation functions' },
  { id: 'loss-functions', label: 'Loss functions' },
  { id: 'gradient-descent', label: 'Gradient descent' },
  { id: 'backpropagation', label: 'Backpropagation' },
  { id: 'learning-rate', label: 'Learning rate' },
  { id: 'training-testing', label: 'Training versus testing' },
  { id: 'overfitting', label: 'Overfitting' },
] as const;

type SectionId = (typeof SECTIONS)[number]['id'];
type JumpTarget = SectionId | 'start';

const SECTION_TITLES: Record<SectionId, string> = {
  'neural-network': 'What is a neural network?',
  neuron: 'What is a neuron?',
  'weights-biases': 'Weights and biases',
  'forward-propagation': 'Forward propagation',
  'activation-functions': 'Activation functions',
  'loss-functions': 'Loss functions',
  'gradient-descent': 'Gradient descent',
  backpropagation: 'Backpropagation',
  'learning-rate': 'Learning rate',
  'training-testing': 'Training versus testing',
  overfitting: 'Overfitting',
};

const GLOSSARY: ReadonlyArray<{ term: string; meaning: string }> = [
  {
    term: 'Model (or network)',
    meaning: 'the thing that makes the guesses. Here it is a small web of numbers.',
  },
  {
    term: 'Neuron',
    meaning:
      'one small unit inside the network. It multiplies each input by a weight, adds them up with a bias, and passes the result through an activation function.',
  },
  {
    term: 'Class',
    meaning: 'one of the two kinds of dot. Class 1 is violet and class 0 is cyan.',
  },
  {
    term: 'Weight',
    meaning: 'how strongly one neuron listens to another. A big weight means a big influence.',
  },
  {
    term: 'Bias',
    meaning: 'a starting level added inside a neuron, so it can react even when its inputs are zero.',
  },
  {
    term: 'Hidden layer',
    meaning:
      'neurons between the input and the output. Hidden layers let the decision boundary bend instead of staying a straight line.',
  },
  {
    term: 'Activation function',
    meaning:
      'the rule a neuron uses to decide what to pass on. ReLU blocks negative values and passes positive ones; Tanh and Sigmoid squash values into a small range.',
  },
  {
    term: 'Batch size',
    meaning:
      'how many training dots the model looks at before each correction. Small batches correct often but noisily; large batches correct less often and more smoothly.',
  },
  {
    term: 'Samples',
    meaning: 'the number of dots in the square. More dots give the model more examples to learn from.',
  },
  {
    term: 'Noise',
    meaning:
      'how far the dots stray from the clean pattern. More noise makes the true boundary harder to find.',
  },
  {
    term: 'Forward pass',
    meaning: 'dots go in, a probability comes out.',
  },
  {
    term: 'Loss',
    meaning: 'one number that says how wrong the current guesses are. Lower is better.',
  },
  {
    term: 'Epoch',
    meaning:
      'one complete pass through the training points. “Train for 200 epochs” means 200 such passes.',
  },
  {
    term: 'Learning rate',
    meaning:
      'the size of each correction. Too small and learning is slow; too big and the model overshoots.',
  },
  {
    term: 'Training / test set',
    meaning:
      'practice questions and unseen exam questions. Only the training set changes the weights; the test set shows whether the model generalises.',
  },
  {
    term: 'Overfitting',
    meaning:
      'memorising the training dots, noise and all, instead of the pattern. Training scores look great while test scores lag behind.',
  },
  {
    term: 'Decision boundary',
    meaning: 'the line where the model is equally unsure between the two classes.',
  },
];

function jumpToSection(id: JumpTarget) {
  const target = document.getElementById(`learn-${id}`);
  const heading = document.getElementById(`learn-${id}-heading`);
  if (!target) return;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  target.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
  heading?.focus({ preventScroll: true });
}

function LearnSection({
  id,
  num,
  children,
}: {
  id: SectionId;
  num: string;
  children: ReactNode;
}) {
  return (
    <section
      id={`learn-${id}`}
      className="panel learn-section"
      aria-labelledby={`learn-${id}-heading`}
    >
      <p className="eyebrow">{num}</p>
      <h2 id={`learn-${id}-heading`} tabIndex={-1} className="learn-title">
        {SECTION_TITLES[id]}
      </h2>
      {children}
    </section>
  );
}

interface FormulaRow {
  note?: string;
  math: ReactNode;
  total?: boolean;
}

function Formula({ rows }: { rows: FormulaRow[] }) {
  return (
    <div className="formula">
      {rows.map((row, index) => (
        <div
          key={index}
          className={`formula-row${row.total ? ' formula-row--total' : ''}`}
        >
          {row.note && <span className="formula-note">{row.note}</span>}
          <span className="formula-math">{row.math}</span>
        </div>
      ))}
    </div>
  );
}

function Variables({ items }: { items: Array<{ symbol: ReactNode; meaning: ReactNode }> }) {
  return (
    <div className="learn-vars-block">
      <p className="learn-vars-label">Every symbol</p>
      <dl className="learn-vars">
        {items.map((item, index) => (
          <div key={index} className="learn-var">
            <dt>
              <span className="formula-math">{item.symbol}</span>
            </dt>
            <dd>{item.meaning}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function LabLink({ children }: { children: ReactNode }) {
  return (
    <p className="learn-lab-link">
      <span className="learn-lab-icon" aria-hidden="true">
        <Icon name="arrowRight" size={14} />
      </span>
      <span>
        <strong>See it in the app:</strong> {children}
      </span>
    </p>
  );
}

export function LearnPage() {
  return (
    <div className="container page">
      <header className="page-head">
        <p className="eyebrow">Learn</p>
        <h1 className="page-title">The ideas behind the Laboratory.</h1>
        <p className="page-lead">
          New to neural networks? Start with the five-minute tour below: no maths or code
          needed. After that, eleven short lessons explain how a network in this laboratory is
          built, trained, and evaluated. Every formula matches the engine that runs your
          models, every symbol is explained, and each lesson points to where the idea appears
          in the app.
        </p>
      </header>

      <div className="learn-layout">
        <aside className="learn-toc" aria-label="On this page">
          <p className="toc-title">On this page</p>
          <ol className="toc-list">
            <li>
              <button type="button" className="toc-link" onClick={() => jumpToSection('start')}>
                <span className="toc-num">00</span>
                Start here
              </button>
            </li>
            {SECTIONS.map((section, index) => (
              <li key={section.id}>
                <button type="button" className="toc-link" onClick={() => jumpToSection(section.id)}>
                  <span className="toc-num">{String(index + 1).padStart(2, '0')}</span>
                  {section.label}
                </button>
              </li>
            ))}
          </ol>
        </aside>

        <article className="learn-article">
          <section
            id="learn-start"
            className="panel learn-section learn-start"
            aria-labelledby="learn-start-heading"
          >
            <p className="eyebrow">Start here · 5-minute tour</p>
            <h2 id="learn-start-heading" tabIndex={-1} className="learn-title">
              New here? Learn what this is by doing it.
            </h2>
            <p>
              Perceptron is a hands-on playground for one idea: a computer can learn from
              examples. You need no maths and no code to begin. In five minutes you will train
              a tiny model and watch it change its mind.
            </p>
            <p>
              <strong>The job.</strong> The square in the Laboratory holds dots of two colours:
              violet and cyan. The model is a small web of numbers called a{' '}
              <strong>neural network</strong>. Its job is to guess the colour that belongs at
              every spot on the square. At first it guesses at random, because its numbers
              start random. <strong>Training</strong> shows it labelled dots, measures how wrong
              its guesses are, and nudges the numbers until the guesses improve. The line it
              learns to draw between the colours is the <strong>decision boundary</strong>.
            </p>
            <ol className="learn-steps">
              <li>
                <span className="step-num" aria-hidden="true">1</span>
                <div>
                  <strong>Look at the square.</strong>
                  <p>
                    <a href="#/laboratory">Open the Laboratory.</a> Filled dots are{' '}
                    <strong>training points</strong>: examples the model learns from. Hollow
                    rings are <strong>test points</strong>, kept aside like exam questions the
                    model has never seen. The shading shows what the model currently guesses at
                    each spot, and the line where it is exactly 50% sure is the decision
                    boundary. Before training, the guesses are random.
                  </p>
                </div>
              </li>
              <li>
                <span className="step-num" aria-hidden="true">2</span>
                <div>
                  <strong>Press Start.</strong>
                  <p>
                    The Training panel is step 03 on the page. Press{' '}
                    <strong>Start training</strong> and let the default run finish: 200{' '}
                    <strong>epochs</strong>, which means 200 full passes through the training
                    points. Watch the shading and the boundary move. In{' '}
                    <strong>Analytics</strong>, the loss curves show how wrong the model is
                    (lower is better) and the accuracy curves show the share of correct answers.
                    When the run stops, read the two accuracy tiles: training and test. With the
                    default dataset, both should reach 100%. Good scores on both mean the model
                    learned the pattern, not only the examples.
                  </p>
                </div>
              </li>
              <li>
                <span className="step-num" aria-hidden="true">3</span>
                <div>
                  <strong>Poke at it.</strong>
                  <p>
                    Hover or tap any dot to inspect it: its coordinates, its true colour, and
                    what the model predicted. In the network diagram, hover a neuron or a
                    connection to see the real numbers behind a guess. Then press{' '}
                    <strong>Reset</strong>: the model returns to its exact starting numbers,
                    and <strong>Start training</strong> trains it again. Press{' '}
                    <strong>Restart</strong> instead to begin from new random numbers.
                  </p>
                </div>
              </li>
              <li>
                <span className="step-num" aria-hidden="true">4</span>
                <div>
                  <strong>Watch one model fail where another succeeds.</strong>
                  <p>
                    Open <a href="#/experiments">Experiments</a>, choose{' '}
                    <strong>Experiment 02 — The XOR Problem</strong>, and press{' '}
                    <strong>Open in Model comparison</strong>. On the Model comparison page,
                    press <strong>Compare models</strong>. Model A has no hidden layer, so it
                    can only draw a straight line through the square. Model B has two hidden
                    layers. Both train on the same dots and are tested on the same unseen dots.
                    Read the verdict: the straight line fails, and the deeper model scores far
                    higher. This is why neural networks have hidden layers.
                  </p>
                </div>
              </li>
              <li>
                <span className="step-num" aria-hidden="true">5</span>
                <div>
                  <strong>Change one thing.</strong>
                  <p>
                    Return to the <a href="#/laboratory">Laboratory</a>, pick a different
                    dataset (XOR, Circles, or Spiral), add a hidden layer, or drag the learning
                    rate. Press <strong>Reset</strong>, then <strong>Start training</strong>, so
                    the comparison is fair. Change one control at a time and watch what happens to
                    the boundary, the loss, and the gap between training and test accuracy. That
                    habit is the whole method of this lab.
                  </p>
                </div>
              </li>
            </ol>
            <div className="learn-vars-block">
              <p className="learn-vars-label">Words you will hear</p>
              <dl className="learn-vars learn-glossary">
                {GLOSSARY.map((item) => (
                  <div key={item.term} className="learn-var">
                    <dt>
                      <span className="formula-math">{item.term}</span>
                    </dt>
                    <dd>{item.meaning}</dd>
                  </div>
                ))}
              </dl>
            </div>
            <p>
              Everything here is calculated live in your browser from real data: there are no
              recorded demos and no prewritten results. When a word stops making sense, the
              eleven short lessons below explain it with equations, define every symbol, and
              link back to where it happens in the app.
            </p>
            <div className="learn-start-actions">
              <a className="btn btn--primary" href="#/laboratory">
                Open the Laboratory
              </a>
              <a className="btn btn--secondary" href="#/experiments">
                Browse the experiments
              </a>
            </div>
          </section>

          <LearnSection id="neural-network" num="01">
            <p>
              A neural network is a function with adjustable numbers. In this laboratory it
              receives one point with two coordinates, (x₁, x₂), and returns a probability: how
              likely the point is to belong to class 1. It learns by changing its numbers until
              its predictions fit the training data.
            </p>
            <p>
              It is built from layers. The input layer holds the two coordinates. One or more
              hidden layers transform them. The output layer reduces the result to a single
              probability between 0 and 1. The inputs have no hidden meaning: the network only
              sees the numbers x₁ and x₂, and what it learns is the shape of the boundary between
              the two classes. Four datasets ship with the app — Gaussian clusters, XOR,
              concentric circles, and spiral — and their names describe how the classes are
              arranged in the square.
            </p>
            <Formula
              rows={[
                {
                  note: 'Network as a function',
                  math: <>f(x₁, x₂) → p ∈ [0, 1]</>,
                },
              ]}
            />
            <Variables
              items={[
                { symbol: 'x₁, x₂', meaning: 'the two input coordinates of a point.' },
                {
                  symbol: 'f',
                  meaning: 'the whole network: every layer and every weight acting together.',
                },
                {
                  symbol: 'p',
                  meaning: 'the output probability that the point belongs to class 1.',
                },
              ]}
            />
            <LabLink>
              open the <a href="#/laboratory/dataset">decision map</a>. The shaded region is the
              network’s output across the whole square, and the line is where its output equals
              0.5.
            </LabLink>
          </LearnSection>

          <LearnSection id="neuron" num="02">
            <p>
              A neuron is one unit inside a layer. It receives every value from the previous
              layer, multiplies each value by its own weight, adds a bias, and passes the sum
              through an activation function. The weighted sum before the activation is called
              the pre-activation; the value the neuron sends on is its activation.
            </p>
            <Formula
              rows={[
                {
                  note: 'Weighted sum',
                  math: (
                    <>
                      z = w₁a₁ + w₂a₂ + … + w<sub>n</sub>a<sub>n</sub> + b
                    </>
                  ),
                },
                { note: 'Activation', math: <>a = f(z)</> },
              ]}
            />
            <Variables
              items={[
                { symbol: 'z', meaning: 'pre-activation: the weighted sum before the activation function.' },
                {
                  symbol: 'aᵢ',
                  meaning: 'the activation received from input i of the previous layer (for example a₁ = x₁ in the first layer).',
                },
                { symbol: 'wᵢ', meaning: 'the weight this neuron gives to input i.' },
                { symbol: 'b', meaning: 'the bias of this neuron.' },
                { symbol: 'n', meaning: 'the number of inputs this neuron receives.' },
                { symbol: 'f', meaning: 'the activation function, for example ReLU.' },
                { symbol: 'a', meaning: 'the activation this neuron sends to the next layer.' },
              ]}
            />
            <LabLink>
              hover or tap a neuron in the{' '}
              <a href="#/laboratory/network">network diagram</a>. Its tooltip shows the
              activation a, the pre-activation z, and the bias b for the current probe point.
            </LabLink>
          </LearnSection>

          <LearnSection id="weights-biases" num="03">
            <p>
              Weights and biases are the trainable parameters: the numbers that training changes.
              A weight says how strongly one neuron’s value affects the next. Its sign gives the
              direction, positive pushing the sum up and negative pushing it down, and its size
              gives the strength. A bias is added after the weighted sum. It shifts the sum and
              lets a neuron respond even when every input is zero.
            </p>
            <Formula
              rows={[
                { note: 'One connection', math: <>contribution = w · a</> },
                {
                  note: 'Whole neuron',
                  math: (
                    <>
                      z = Σ<sub>i</sub> w<sub>i</sub>a<sub>i</sub> + b
                    </>
                  ),
                },
              ]}
            />
            <Variables
              items={[
                { symbol: 'w', meaning: 'a weight: how strongly one neuron influences another.' },
                { symbol: 'a', meaning: 'the activation of the sending neuron.' },
                { symbol: 'w · a', meaning: 'that connection’s contribution to the receiving neuron’s sum.' },
                { symbol: 'Σᵢ', meaning: 'the sum over every input i of the neuron.' },
                { symbol: 'b', meaning: 'the bias: a constant added to the sum.' },
                { symbol: 'z', meaning: 'the resulting pre-activation.' },
              ]}
            />
            <p>
              A transition from n<sub>in</sub> inputs to n<sub>out</sub> neurons has n
              <sub>in</sub> × n<sub>out</sub> weights plus n<sub>out</sub> biases. For example,
              the default architecture 2 → 8 → 8 → 1 has (2×8 + 8) + (8×8 + 8) + (8×1 + 1) = 24 +
              72 + 9 = 105 trainable parameters. The Laboratory’s Architecture panel recalculates
              this count whenever you change a layer.
            </p>
            <LabLink>
              in the <a href="#/laboratory/network">network diagram</a>, line thickness grows with
              the weight’s absolute value |w|; blue lines are positive weights and rose lines are
              negative. Hover a connection to read its exact w, the source activation a, and the
              contribution w · a.
            </LabLink>
          </LearnSection>

          <LearnSection id="forward-propagation" num="04">
            <p>
              Forward propagation is the pass that turns an input into a prediction. It starts
              with the coordinates, applies every hidden layer in order, and ends at the output
              neuron, whose sigmoid value is read as P(class 1).
            </p>
            <Formula
              rows={[
                { note: 'Input layer', math: <>a⁽⁰⁾ = x = (x₁, x₂)</> },
                {
                  note: 'Layer ℓ = 1 … L',
                  math: <>z⁽ˡ⁾ = W⁽ˡ⁾ a⁽ˡ⁻¹⁾ + b⁽ˡ⁾</>,
                },
                { note: 'Hidden activation', math: <>a⁽ˡ⁾ = f(z⁽ˡ⁾)</>, },
                {
                  note: 'Output (sigmoid)',
                  math: (
                    <>
                      p = σ(z⁽ᴸ⁾) = 1 / (1 + e<sup>−z⁽ᴸ⁾</sup>)
                    </>
                  ),
                },
              ]}
            />
            <Variables
              items={[
                { symbol: 'x', meaning: 'the input point, with coordinates x₁ and x₂.' },
                { symbol: 'ℓ', meaning: 'layer index: 1 is the first hidden layer, L is the output layer.' },
                { symbol: 'L', meaning: 'the number of trained layers after the input (hidden layers plus the output).' },
                {
                  symbol: 'a⁽ˡ⁾',
                  meaning: 'vector of activations (outputs) of layer ℓ; a⁽⁰⁾ is the input.',
                },
                {
                  symbol: 'W⁽ˡ⁾',
                  meaning: 'weight matrix of layer ℓ; its entry W⁽ˡ⁾ⱼᵢ is the weight from neuron i of layer ℓ−1 to neuron j of layer ℓ.',
                },
                { symbol: 'b⁽ˡ⁾', meaning: 'vector of biases of layer ℓ.' },
                { symbol: 'z⁽ˡ⁾', meaning: 'vector of pre-activations of layer ℓ.' },
                { symbol: 'f', meaning: 'the hidden activation function (ReLU, Tanh, or Sigmoid).' },
                { symbol: 'σ', meaning: 'the sigmoid function, always used at the output.' },
                { symbol: 'p', meaning: 'the output probability P(class 1).' },
                { symbol: 'e', meaning: 'Euler’s number, about 2.71828.' },
              ]}
            />
            <p>
              The output layer has one neuron, so p is a single number in (0, 1). One forward pass
              evaluates one point. The decision map evaluates the same pass at every vertex of a
              65 × 65 grid — 4,225 forward passes — and shades each cell by its p.
            </p>
            <LabLink>
              hover or click a point in the{' '}
              <a href="#/laboratory/dataset">decision map</a> to make it the probe. The{' '}
              <a href="#/laboratory/network">network diagram</a> then shows the activations for
              that point, and moving the pointer over empty space reads P(class 1) for the
              coordinates under the cursor.
            </LabLink>
          </LearnSection>

          <LearnSection id="activation-functions" num="05">
            <p>
              An activation function decides what a neuron sends on. It is applied to the
              pre-activation z. Without a nonlinear activation, stacked layers would collapse into
              one linear function, and every decision boundary would be a straight line.
            </p>
            <Formula
              rows={[
                { note: 'ReLU', math: <>f(z) = max(0, z)</> },
                {
                  note: 'Tanh',
                  math: (
                    <>
                      f(z) = tanh(z) = (e<sup>z</sup> − e<sup>−z</sup>) / (e<sup>z</sup> + e
                      <sup>−z</sup>)
                    </>
                  ),
                },
                {
                  note: 'Sigmoid',
                  math: (
                    <>
                      f(z) = σ(z) = 1 / (1 + e<sup>−z</sup>)
                    </>
                  ),
                },
              ]}
            />
            <Variables
              items={[
                { symbol: 'z', meaning: 'the pre-activation (weighted sum plus bias) entering the activation.' },
                { symbol: 'f(z)', meaning: 'the activation value the neuron sends on.' },
                { symbol: 'max(0, z)', meaning: 'z itself when z is positive, and 0 otherwise.' },
                { symbol: 'tanh(z)', meaning: 'a smooth S-shaped curve with values between −1 and 1.' },
                { symbol: 'σ(z)', meaning: 'the sigmoid curve, with values between 0 and 1.' },
                { symbol: 'e', meaning: 'Euler’s number, about 2.71828.' },
              ]}
            />
            <p>
              ReLU keeps positive values unchanged and returns 0 for negative ones; its slope is 1
              for positive z and 0 for negative z. Tanh and Sigmoid are smooth S-shapes. For large
              positive or negative z they flatten out, and their slope approaches zero. A flat
              region passes very small gradients backwards, which is why hidden Sigmoid layers
              often learn slowly. Weight initialisation is paired with the choice: He normal for
              ReLU, Xavier normal for Tanh and Sigmoid. The output layer always uses sigmoid, so
              its value can be read as a probability.
            </p>
            <LabLink>
              change <a href="#/laboratory/training">Hidden activation</a> in Training and run
              again. <a href="#/experiments">Experiment 04 — Activation Functions</a> compares
              the three on the same data and architecture, and{' '}
              <a href="#/experiments">Experiment 02</a> shows why a nonlinearity is needed at all.
            </LabLink>
          </LearnSection>

          <LearnSection id="loss-functions" num="06">
            <p>
              A loss function turns predictions into one number that says how wrong the model is.
              Lower is better. For binary classification this laboratory uses binary
              cross-entropy, averaged over the points in a set.
            </p>
            <Formula
              rows={[
                {
                  note: 'One point',
                  math: <>L = −[ y · log p + (1 − y) · log(1 − p) ]</>,
                },
                {
                  note: 'Mean over N points',
                  math: (
                    <>
                      Loss = (1 / N) Σ<sub>i</sub> L<sub>i</sub>
                    </>
                  ),
                },
              ]}
            />
            <Variables
              items={[
                { symbol: 'L', meaning: 'the loss for one point.' },
                { symbol: 'y', meaning: 'the true label of the point: 0 or 1.' },
                { symbol: 'p', meaning: 'the model’s predicted probability that the point is class 1.' },
                { symbol: 'log', meaning: 'the natural logarithm.' },
                { symbol: 'N', meaning: 'the number of points in the set being measured (train or test).' },
                { symbol: 'Lᵢ', meaning: 'the loss of point i; the mean of all Lᵢ is the reported loss.' },
              ]}
            />
            <p>
              When y = 1, the loss is −log p: close to 0 when p is near 1, and large when the
              model is confident and wrong. When y = 0, the loss is −log(1 − p), which behaves the
              same way around p = 0. The engine computes this quantity directly from the output
              logit z in a numerically stable form, L = max(z, 0) − z · y + log(1 + e
              <sup>−|z|</sup>), so extreme logits cannot overflow. Accuracy is not used to train
              the network because it is a step function with no useful slope; cross-entropy is
              smooth and its gradient is well defined.
            </p>
            <LabLink>
              the <a href="#/laboratory/analytics">Analytics</a> panel plots the measured loss at
              every epoch for training and test sets. The metric tiles show the latest value.
            </LabLink>
          </LearnSection>

          <LearnSection id="gradient-descent" num="07">
            <p>
              Gradient descent reduces the loss step by step. The gradient ∂L/∂w is the slope of
              the loss with respect to a weight w: it points in the direction that increases the
              loss. To reduce the loss, the weight moves in the opposite direction.
            </p>
            <Formula
              rows={[
                { note: 'Weight update', math: <>w ← w − η · ∂L/∂w</> },
                { note: 'Bias update', math: <>b ← b − η · ∂L/∂b</> },
                { note: 'Vector form', math: <>w ← w − η ∇L(w)</>, total: true },
              ]}
            />
            <Variables
              items={[
                { symbol: 'w', meaning: 'a weight of the network (in vector form, all weights and biases at once).' },
                { symbol: 'b', meaning: 'a bias of the network.' },
                { symbol: 'η', meaning: 'eta, the learning rate: the size of the step.' },
                { symbol: '∂L/∂w', meaning: 'partial derivative of the loss with respect to w: how much L changes when w changes slightly.' },
                { symbol: '∇L(w)', meaning: 'gradient: the vector of all partial derivatives of the loss with respect to the parameters.' },
                { symbol: '←', meaning: '“is updated to”: the new value replaces the old one.' },
              ]}
            />
            <p>
              Perceptron uses mini-batch gradient descent. Each epoch shuffles the training points
              and splits them into batches. For each batch, backpropagation sums the gradients of
              its samples, the batch mean gives the step direction, and every weight and bias
              moves once. Then the next batch. One complete pass over the training set is one
              epoch. Because the step is averaged over several samples, a batch works like a
              smoothed estimate of the gradient.
            </p>
            <LabLink>
              set <a href="#/laboratory/training">Batch size and learning rate</a> in Training.
              The <a href="#/laboratory/analytics">loss chart</a> shows the effect of each update
              as the loss falls, or fails to fall.
            </LabLink>
          </LearnSection>

          <LearnSection id="backpropagation" num="08">
            <p>
              Backpropagation is the algorithm that computes ∂L/∂w and ∂L/∂b for every parameter
              efficiently. It records every z and a during a forward pass, starts from the error
              at the output, and uses the chain rule to carry that error backwards through the
              layers.
            </p>
            <Formula
              rows={[
                { note: 'Output error', math: <>δ⁽ᴸ⁾ = a⁽ᴸ⁾ − y</> },
                {
                  note: 'Error passed back',
                  math: <>δ⁽ˡ⁻¹⁾ = (W⁽ˡ⁾ᵀ δ⁽ˡ⁾) ⊙ f′(z⁽ˡ⁻¹⁾)</>,
                },
                { note: 'Weight gradient', math: <>∂L/∂W⁽ˡ⁾ = δ⁽ˡ⁾ (a⁽ˡ⁻¹⁾)ᵀ</> },
                { note: 'Bias gradient', math: <>∂L/∂b⁽ˡ⁾ = δ⁽ˡ⁾</> },
              ]}
            />
            <Variables
              items={[
                { symbol: 'δ⁽ˡ⁾', meaning: 'delta: the error vector of layer ℓ, showing how much each pre-activation contributes to the loss.' },
                { symbol: 'a⁽ᴸ⁾', meaning: 'the output activation: the predicted probability p.' },
                { symbol: 'y', meaning: 'the true label (0 or 1).' },
                { symbol: 'W⁽ˡ⁾', meaning: 'the weight matrix of layer ℓ.' },
                { symbol: 'Wᵀ', meaning: 'the transpose of W: rows and columns swapped, so error flows back to the previous layer.' },
                { symbol: '⊙', meaning: 'element-wise multiplication of two vectors.' },
                { symbol: "f′", meaning: 'the derivative (slope) of the hidden activation function.' },
                { symbol: 'z⁽ˡ⁻¹⁾', meaning: 'the pre-activation of the earlier layer.' },
                { symbol: '∂L/∂W⁽ˡ⁾, ∂L/∂b⁽ˡ⁾', meaning: 'the gradients of the loss for the weights and biases of layer ℓ.' },
                { symbol: 'ℓ', meaning: 'layer index; L is the output layer.' },
              ]}
            />
            <p>
              The output error simplifies to a − y because the output is sigmoid and the loss is
              binary cross-entropy. Each earlier layer builds its error from the layer after it,
              weighted by the connections between them and scaled by the local slope f′. The
              derivatives in the engine are written by hand, and the test suite compares them with
              numerical finite differences on several architectures and activations.
            </p>
            <LabLink>
              backpropagation has no separate panel because it leaves no values of its own — it
              only changes weights. You see its result in the{' '}
              <a href="#/laboratory/analytics">loss chart</a> and in the{' '}
              <a href="#/laboratory/network">network diagram</a>, where connections grow or shrink
              as gradients update w.
            </LabLink>
          </LearnSection>

          <LearnSection id="learning-rate" num="09">
            <p>
              The learning rate η multiplies every gradient step. It is the most direct control
              over how training behaves. If η is too small, weights change slowly and the loss
              falls slowly; the run may end before the model has converged. If η is too large,
              steps overshoot: the loss can jump, oscillate, or grow beyond the largest number the
              computer can store. When an update would produce a non-finite weight, the engine
              skips that update and the controller pauses with a warning.
            </p>
            <Formula
              rows={[
                { note: 'Step', math: <>Δw = −η · ∂L/∂w</> },
                { note: 'New weight', math: <>w<sub>new</sub> = w + Δw</> },
              ]}
            />
            <Variables
              items={[
                { symbol: 'η', meaning: 'eta, the learning rate.' },
                { symbol: '∂L/∂w', meaning: 'the gradient: how the loss changes with the weight.' },
                { symbol: 'Δw', meaning: 'delta w: the change applied to the weight in one update.' },
                { symbol: 'w, w_new', meaning: 'the weight before and after the update.' },
              ]}
            />
            <p>
              Batch size interacts with the learning rate. Small batches make many updates per
              epoch, each based on few samples and therefore noisier. Large batches make fewer,
              smoother updates. Learning rate and batch size together decide how far the weights
              travel during one epoch.
            </p>
            <LabLink>
              try several values with the{' '}
              <a href="#/laboratory/training">learning-rate slider</a>, pressing Reset between
              runs so the starting weights stay the same.{' '}
              <a href="#/experiments">Experiment 03 — Learning Curves</a> is built around exactly
              this comparison, and <a href="#/compare">Model comparison</a> can train two
              learning rates side by side.
            </LabLink>
          </LearnSection>

          <LearnSection id="training-testing" num="10">
            <p>
              A model is scored on two separate sets of points. The <strong>training set</strong>{' '}
              holds four fifths of the generated points and drives learning: gradients are
              computed from it, and only from it. The <strong>test set</strong> holds the other
              fifth and is never used to update a weight. Test metrics estimate how well the
              model generalises to points it has not seen.
            </p>
            <p>
              The split is stratified: each class contributes the same fraction of its points to
              each side, so both sets represent both classes. It is deterministic for the dataset
              seed and disjoint: no point appears in both sets. After every epoch, loss and
              accuracy are measured on both sets from real predictions.
            </p>
            <Formula
              rows={[
                { note: 'Predicted class', math: <>ŷ = 1 if p ≥ 0.5, otherwise 0</> },
                {
                  note: 'Accuracy',
                  math: (
                    <>
                      accuracy = (1 / N) Σ<sub>i</sub> 1[ ŷ<sub>i</sub> = y<sub>i</sub> ]
                    </>
                  ),
                },
              ]}
            />
            <Variables
              items={[
                { symbol: 'p', meaning: 'the predicted probability of class 1 for a point.' },
                { symbol: 'ŷ', meaning: 'y-hat: the predicted class (0 or 1), chosen by the 0.5 threshold.' },
                { symbol: 'N', meaning: 'the number of points in the set being measured.' },
                { symbol: 'yᵢ', meaning: 'the true label of point i.' },
                { symbol: '1[condition]', meaning: 'an indicator: 1 when the condition is true, and 0 otherwise.' },
                { symbol: 'Σᵢ', meaning: 'the sum over all points in the set.' },
              ]}
            />
            <p>
              In the decision map, filled circles are training points and hollow rings are test
              points. In the charts, training is solid blue and test is dashed violet. In Model
              comparison, both models receive the very same points and the very same split, so
              their test scores can be compared fairly.
            </p>
            <LabLink>
              read the legend above the <a href="#/laboratory/dataset">decision map</a> and hover
              any point to see its split. The{' '}
              <a href="#/laboratory/analytics">loss and accuracy charts</a> keep the two sets on
              separate lines.
            </LabLink>
          </LearnSection>

          <LearnSection id="overfitting" num="11">
            <p>
              Overfitting happens when a model learns the particular training points — including
              their noise — instead of the pattern that separates the classes. Training scores
              keep improving while test scores stall or get worse. The difference between the two
              is the generalisation gap.
            </p>
            <Formula
              rows={[
                {
                  note: 'Gap',
                  math: <>gap = accuracy<sub>train</sub> − accuracy<sub>test</sub></>,
                },
              ]}
            />
            <Variables
              items={[
                { symbol: 'accuracy_train', meaning: 'the share of training points classified correctly.' },
                { symbol: 'accuracy_test', meaning: 'the share of held-out test points classified correctly.' },
                { symbol: 'gap', meaning: 'their difference in percentage points; positive when training accuracy is higher.' },
              ]}
            />
            <p>
              Typical signs are a training loss that keeps falling while test loss stops falling
              or rises, and a training accuracy that is much higher than test accuracy. The
              opposite is <strong>underfitting</strong>: both scores are low because the model is
              too simple or has not trained long enough. The gap is a clue, not a complete
              verdict. A model can overfit and still score well when the test set is small.
            </p>
            <p>
              This laboratory has no weight decay, dropout, or early stopping. You control
              capacity, data noise, and training length directly: raise or lower noise, add or
              remove neurons and layers, and change the epochs per run. A more flexible model has
              more parameters and can bend its boundary further to fit individual points; whether
              that helps depends on the held-out score.
            </p>
            <LabLink>
              raise <a href="#/laboratory/dataset">Noise</a>, watch the split curves in{' '}
              <a href="#/laboratory/analytics">Analytics</a>, and read the verdict in{' '}
              <a href="#/compare">Model comparison</a>.{' '}
              <a href="#/experiments">Experiment 06 — Overfitting</a> brings these controls
              together, and <a href="#/experiments">Experiment 05 — Network Complexity</a> varies
              capacity on the same data.
            </LabLink>
          </LearnSection>
        </article>
      </div>
    </div>
  );
}
