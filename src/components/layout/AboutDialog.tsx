import { useEffect, useRef } from 'react';
import { Icon } from '../icons/Icon';

interface AboutDialogProps {
  open: boolean;
  onClose: () => void;
}

export function AboutDialog({ open, onClose }: AboutDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const triggerRef = useRef<Element | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      triggerRef.current = document.activeElement;
      if (!dialog.open) {
        if (typeof dialog.showModal === 'function') {
          dialog.showModal();
        } else {
          dialog.setAttribute('open', '');
        }
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const handleNativeClose = () => {
    // Restore focus to the element that opened the dialog (the About button).
    const trigger = triggerRef.current;
    if (trigger instanceof HTMLElement) {
      trigger.focus();
    }
    triggerRef.current = null;
    onClose();
  };

  return (
    <dialog
      ref={dialogRef}
      className="dialog"
      aria-labelledby="about-title"
      onClose={handleNativeClose}
      onClick={(event) => {
        if (event.target === dialogRef.current) {
          onClose();
        }
      }}
    >
      <div className="dialog-body">
        <button type="button" className="icon-btn dialog-close" onClick={onClose} aria-label="Close dialog">
          <Icon name="close" size={18} />
        </button>

        <p className="eyebrow">About · Phase 4</p>
        <h2 id="about-title" className="dialog-title">
          Perceptron
        </h2>
        <p className="dialog-lead">
          An interactive machine learning laboratory that runs entirely in your browser. Choose a
          dataset, build a neural network, train it with real backpropagation, and watch the
          boundary, activations, and metrics change as it learns.
        </p>

        <section className="dialog-section" aria-label="Build status">
          <h3 className="dialog-subtitle">Build status</h3>
          <ul className="dialog-list">
            <li>
              <span className="dialog-mark dialog-mark--ready" aria-hidden="true">
                <Icon name="check" size={13} strokeWidth={2.2} />
              </span>
              <div>
                <strong>Datasets — available</strong>
                <span>
                  Four real 2D datasets, generated locally from a seeded random number generator.
                  Change the sample count, noise, or seed and the decision map updates at once.
                  Training points are filled circles and test points are hollow rings; hover or
                  click any point to inspect its label, split, and the model's prediction.
                </span>
              </div>
            </li>
            <li>
              <span className="dialog-mark dialog-mark--ready" aria-hidden="true">
                <Icon name="check" size={13} strokeWidth={2.2} />
              </span>
              <div>
                <strong>Architecture — available</strong>
                <span>
                  Add or remove hidden layers and tune neurons per layer. The diagram draws every
                  connection with its real weight — thickness for size, colour for sign — and
                  shows the activations of a probe point. Hover or tap a neuron or connection for
                  exact values.
                </span>
              </div>
            </li>
            <li>
              <span className="dialog-mark dialog-mark--ready" aria-hidden="true">
                <Icon name="check" size={13} strokeWidth={2.2} />
              </span>
              <div>
                <strong>Training engine — available</strong>
                <span>
                  Forward pass, numerically stable binary cross-entropy, backpropagation, and
                  mini-batch gradient descent run locally. Loss and accuracy are measured on a
                  held-out test split at every epoch.
                </span>
              </div>
            </li>
            <li>
              <span className="dialog-mark dialog-mark--ready" aria-hidden="true">
                <Icon name="check" size={13} strokeWidth={2.2} />
              </span>
              <div>
                <strong>Visualisations — available</strong>
                <span>
                  The decision map shades the network's real P(class 1) output on a 64 × 64 grid,
                  draws the P = 0.5 boundary, and shows the predicted region under the pointer.
                  Loss and accuracy charts plot the measured history with hover readouts.
                </span>
              </div>
            </li>
            <li>
              <span className="dialog-mark dialog-mark--ready" aria-hidden="true">
                <Icon name="check" size={13} strokeWidth={2.2} />
              </span>
              <div>
                <strong>Experiments and comparison — available</strong>
                <span>
                  Six guided studies set up the Laboratory or prefill Model comparison: Linear
                  Classification, The XOR Problem, Learning Curves, Activation Functions, Network
                  Complexity, and Overfitting. Comparison trains two configurations on the same
                  points and split, then shows their metrics, a plain-language verdict, and both
                  decision boundaries side by side.
                </span>
              </div>
            </li>
            <li>
              <span className="dialog-mark dialog-mark--ready" aria-hidden="true">
                <Icon name="check" size={13} strokeWidth={2.2} />
              </span>
              <div>
                <strong>Learn — available</strong>
                <span>
                  A five-minute beginner tutorial walks you through the Laboratory, Model
                  comparison, and the words you will hear. Then eleven short lessons explain
                  neurons, weights and biases, forward propagation,
                  activation and loss functions, gradient descent, backpropagation, the learning
                  rate, training versus testing, and overfitting. Every variable is defined, and
                  each lesson links to where the idea appears in the Laboratory.
                </span>
              </div>
            </li>
          </ul>
        </section>

        <p className="dialog-note">
          Datasets are deterministic for a given seed, sample count, and noise level. Weights are
          deterministic for a given initialisation seed, so Reset restores the exact starting
          model and Restart draws a new seed. Changing the dataset, sample count, noise, seed,
          hidden layers, or activation resets the model. Model comparison uses a model without
          hidden layers as a linear baseline; the Laboratory itself always has at least one hidden
          layer. The decision map, network diagram, charts, experiment runs, and comparison
          results all read live models and real data; nothing shown is decorative or prewritten.
          Every calculation happens on this device; the app sends no data anywhere.
        </p>
      </div>
    </dialog>
  );
}
