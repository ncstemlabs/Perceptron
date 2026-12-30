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

        <p className="eyebrow">About · Phase 1</p>
        <h2 id="about-title" className="dialog-title">
          Perceptron
        </h2>
        <p className="dialog-lead">
          An interactive machine learning laboratory that runs entirely in your browser. Build a
          neural network, choose a dataset, and — as the engine comes online — train it and watch
          it learn.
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
                  Change the sample count, noise, or seed and the preview updates at once.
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
                  Add or remove hidden layers, tune neurons per layer, and read the exact
                  trainable-parameter count for the network you build.
                </span>
              </div>
            </li>
            <li>
              <span className="dialog-mark dialog-mark--pending" aria-hidden="true">
                <Icon name="clock" size={13} />
              </span>
              <div>
                <strong>Training engine — Phase 2</strong>
                <span>
                  Forward pass, backpropagation, the optimiser, and live loss and accuracy
                  metrics arrive with the engine. Nothing is simulated until then.
                </span>
              </div>
            </li>
          </ul>
        </section>

        <p className="dialog-note">
          Datasets are deterministic for a given seed, sample count, and noise level. Every
          calculation happens on this device; the app sends no data anywhere.
        </p>
      </div>
    </dialog>
  );
}
