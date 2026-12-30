import { ACTIVATIONS, type ActivationName } from '../../engine';

interface ActivationPickerProps {
  /** Radio group name; must be unique on the page. */
  name: string;
  value: ActivationName;
  onChange: (value: ActivationName) => void;
  /** Id of the visible label that names the group. */
  labelledBy?: string;
  disabled?: boolean;
}

/** ReLU / Tanh / Sigmoid selector built on native radio inputs. */
export function ActivationPicker({
  name,
  value,
  onChange,
  labelledBy,
  disabled = false,
}: ActivationPickerProps) {
  return (
    <div
      className="segmented"
      role="radiogroup"
      aria-labelledby={labelledBy}
      aria-label={labelledBy ? undefined : 'Hidden activation'}
    >
      {ACTIVATIONS.map((item) => {
        const selected = value === item.id;
        return (
          <label
            key={item.id}
            className={`segmented-option${selected ? ' is-selected' : ''}`}
            title={`${item.formula} · ${item.initialisation} initialisation`}
          >
            <input
              type="radio"
              name={name}
              value={item.id}
              className="sr-only"
              checked={selected}
              disabled={disabled}
              onChange={() => onChange(item.id)}
            />
            {item.name}
          </label>
        );
      })}
    </div>
  );
}
