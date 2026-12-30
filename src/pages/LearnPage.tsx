import { Icon } from '../components/icons/Icon';
import { DatasetGlyph } from '../components/lab/DatasetGlyph';
import { DATASETS, type DatasetId } from '../datasets';

const DATASET_NOTES: Record<DatasetId, string> = {
  gaussians:
    'Two clouds centred on opposite sides of the origin. A straight line can separate them almost perfectly.',
  xor: 'Classes sit in diagonally opposite quadrants. No straight line can separate them, so the network needs a hidden layer to bend the boundary.',
  circles:
    'One class forms a small ring inside the other. A classifier has to close a boundary around the inner class.',
  spiral:
    'Two arms wind around each other from the centre. Separating them takes several neurons working together.',
};

const SECTIONS = [
  { id: 'classification', label: 'Binary classification' },
  { id: 'datasets', label: 'Datasets' },
  { id: 'neurons', label: 'Neurons and layers' },
  { id: 'parameters', label: 'Trainable parameters' },
  { id: 'training', label: 'Training' },
  { id: 'generalisation', label: 'Train, test, and generalisation' },
] as const;

type SectionId = (typeof SECTIONS)[number]['id'];

const SECTION_TITLES: Record<SectionId, string> = {
  classification: 'Binary classification',
  datasets: 'Datasets',
  neurons: 'Neurons and layers',
  parameters: 'Trainable parameters',
  training: 'How training works',
  generalisation: 'Train, test, and generalisation',
};

function jumpToSection(id: SectionId) {
  const target = document.getElementById(`learn-${id}`);
  const heading = document.getElementById(`learn-${id}-heading`);
  if (!target) return;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  target.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
  heading?.focus({ preventScroll: true });
}

export function LearnPage() {
  return (
    <div className="container page">
      <header className="page-head">
        <p className="eyebrow">Learn</p>
        <h1 className="page-title">The ideas behind the Laboratory.</h1>
        <p className="page-lead">
          Short notes on the concepts you meet in the workspace. The formulas match the
          architecture you build today; training and metrics are marked as Phase 2.
        </p>
      </header>

      <div className="learn-layout">
        <aside className="learn-toc" aria-label="On this page">
          <p className="toc-title">On this page</p>
          <ol className="toc-list">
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
            id="learn-classification"
            className="panel learn-section"
            aria-labelledby="learn-classification-heading"
          >
            <p className="eyebrow">01</p>
            <h2 id="learn-classification-heading" tabIndex={-1} className="learn-title">
              {SECTION_TITLES.classification}
            </h2>
            <p>
              Every network in Perceptron answers one kind of question. It receives a point with
              two numbers, (x₁, x₂), and predicts which of two classes the point belongs to.
            </p>
            <p>
              The numbers have no hidden meaning: x₁ and x₂ are plain coordinates in a flat square.
              What makes a problem easy or hard is how the two classes are arranged inside that
              square.
            </p>
          </section>

          <section
            id="learn-datasets"
            className="panel learn-section"
            aria-labelledby="learn-datasets-heading"
          >
            <p className="eyebrow">02</p>
            <h2 id="learn-datasets-heading" tabIndex={-1} className="learn-title">
              {SECTION_TITLES.datasets}
            </h2>
            <p>
              Four patterns ship with the Laboratory. Each one generates real points with binary
              labels 0 and 1 from a seeded random number generator, so the same seed always
              produces the same data.
            </p>
            <ul className="learn-dataset-list">
              {DATASETS.map((dataset) => (
                <li key={dataset.id} className="learn-dataset">
                  <DatasetGlyph id={dataset.id} />
                  <div className="learn-dataset-copy">
                    <div className="learn-dataset-head">
                      <strong>{dataset.name}</strong>
                      <span className="chip">{dataset.property}</span>
                    </div>
                    <p>{DATASET_NOTES[dataset.id]}</p>
                  </div>
                </li>
              ))}
            </ul>
          </section>

          <section
            id="learn-neurons"
            className="panel learn-section"
            aria-labelledby="learn-neurons-heading"
          >
            <p className="eyebrow">03</p>
            <h2 id="learn-neurons-heading" tabIndex={-1} className="learn-title">
              {SECTION_TITLES.neurons}
            </h2>
            <p>
              A network is built from layers of simple units. Each neuron takes every value from
              the previous layer, multiplies each one by a weight, adds a bias, and passes the sum
              through an activation function. Stacking these units lets the network represent
              patterns that a straight line cannot.
            </p>
            <div className="formula">
              <div className="formula-row">
                <span className="formula-math">
                  z = w<sub>1</sub>x<sub>1</sub> + w<sub>2</sub>x<sub>2</sub> + … + w
                  <sub>n</sub>x<sub>n</sub> + b
                </span>
              </div>
              <div className="formula-row">
                <span className="formula-math">
                  a = σ(z) = 1 / (1 + e<sup>−z</sup>)
                </span>
              </div>
            </div>
            <p>
              The input layer holds the two coordinates (x₁, x₂). Hidden layers transform them.
              The single output neuron returns a value between 0 and 1: the estimated probability
              that the point belongs to class 1. A common choice for that last step is the sigmoid
              function σ shown above. Every layer is fully connected, so each neuron receives a
              connection from every neuron in the layer before it.
            </p>
          </section>

          <section
            id="learn-parameters"
            className="panel learn-section"
            aria-labelledby="learn-parameters-heading"
          >
            <p className="eyebrow">04</p>
            <h2 id="learn-parameters-heading" tabIndex={-1} className="learn-title">
              {SECTION_TITLES.parameters}
            </h2>
            <p>
              Trainable parameters are the numbers the network changes while it learns: one
              weight for every connection, plus one bias for every neuron that receives
              connections.
            </p>
            <div className="formula">
              <div className="formula-row">
                <span className="formula-math">
                  parameters between two layers = n<sub>in</sub> × n<sub>out</sub> + n<sub>out</sub>
                </span>
              </div>
            </div>
            <p>
              Here n<sub>in</sub> is the number of neurons in the previous layer and n
              <sub>out</sub> is the number in the next layer. The Laboratory opens with the
              architecture 2 → 8 → 8 → 1:
            </p>
            <div className="formula formula--steps">
              <div className="formula-row">
                <span className="formula-note">Input → hidden 1</span>
                <span className="formula-math">2 × 8 + 8 = 24</span>
              </div>
              <div className="formula-row">
                <span className="formula-note">Hidden 1 → hidden 2</span>
                <span className="formula-math">8 × 8 + 8 = 72</span>
              </div>
              <div className="formula-row">
                <span className="formula-note">Hidden 2 → output</span>
                <span className="formula-math">8 × 1 + 1 = 9</span>
              </div>
              <div className="formula-row formula-row--total">
                <span className="formula-note">Total</span>
                <span className="formula-math">24 + 72 + 9 = 105</span>
              </div>
            </div>
            <p>
              Add a layer or change the neuron count in the Laboratory and this number updates
              immediately.
            </p>
          </section>

          <section
            id="learn-training"
            className="panel learn-section"
            aria-labelledby="learn-training-heading"
          >
            <p className="eyebrow">05 · Phase 2</p>
            <h2 id="learn-training-heading" tabIndex={-1} className="learn-title">
              {SECTION_TITLES.training}
            </h2>
            <p>
              Training is how the parameters learn. The network makes a prediction, measures how
              wrong it was, and nudges every weight and bias in the direction that reduces the
              error.
            </p>
            <ol className="learn-steps">
              <li>
                <span className="step-num" aria-hidden="true">
                  1
                </span>
                <div>
                  <strong>Forward pass</strong>
                  <p>Every point passes through the layers to produce a prediction.</p>
                </div>
              </li>
              <li>
                <span className="step-num" aria-hidden="true">
                  2
                </span>
                <div>
                  <strong>Loss</strong>
                  <p>
                    A loss function compares predictions with the true labels and returns one
                    number: lower is better.
                  </p>
                </div>
              </li>
              <li>
                <span className="step-num" aria-hidden="true">
                  3
                </span>
                <div>
                  <strong>Backpropagation</strong>
                  <p>
                    The chain rule works backwards through the network to find how much each
                    parameter contributed to the loss.
                  </p>
                </div>
              </li>
              <li>
                <span className="step-num" aria-hidden="true">
                  4
                </span>
                <div>
                  <strong>Update</strong>
                  <p>
                    Each parameter moves a small step against its gradient. The learning rate
                    controls the size of that step.
                  </p>
                </div>
              </li>
            </ol>
            <p>
              One pass over the whole dataset is an epoch. A learning rate that is too small makes
              training slow; one that is too large can make the loss jump around or diverge.
            </p>
            <div className="inline-note" role="note">
              <span className="inline-note-icon" aria-hidden="true">
                <Icon name="clock" size={15} />
              </span>
              <p>
                <strong>The training engine is not connected yet.</strong> The Laboratory currently
                generates datasets and builds architectures. These steps, the epoch counter, and
                live metrics arrive in Phase 2.
              </p>
            </div>
          </section>

          <section
            id="learn-generalisation"
            className="panel learn-section"
            aria-labelledby="learn-generalisation-heading"
          >
            <p className="eyebrow">06</p>
            <h2 id="learn-generalisation-heading" tabIndex={-1} className="learn-title">
              {SECTION_TITLES.generalisation}
            </h2>
            <p>
              Accuracy on the data a network trained on is not the whole story. Perceptron
              therefore tracks two sets of metrics: training metrics on the examples used for
              learning, and test metrics on examples the network has never seen.
            </p>
            <p>
              When training accuracy is high but test accuracy is much lower, the network has
              memorised its training points instead of learning the pattern. That gap is called
              overfitting. When both scores are low, the network is underfitting: it lacks
              capacity, or it has not trained long enough.
            </p>
            <p>
              The noise control in the Laboratory is a direct way to explore this. More noise makes
              the true boundary harder to see, which tends to widen the gap between training and
              test performance.
            </p>
          </section>
        </article>
      </div>
    </div>
  );
}
