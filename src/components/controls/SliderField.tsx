import { fillStyle } from '../ui/fillStyle';

interface SliderFieldProps {
  id: string;
  label: string;
  /** Readout next to the label, e.g. "0.050" or "200". */
  valueText: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (value: number) => void;
  /** Small captions under the ends of the slider. */
  scaleMin?: string;
  scaleMax?: string;
  /** Short explanation of what the setting does. */
  hint?: string;
  /** Accessible value text when it differs from the visible readout. */
  ariaValueText?: string;
  /** Longer explanation shown on hover of the label. */
  tooltip?: string;
  disabled?: boolean;
}

/** Labelled range slider with a readout, end captions, and a hint line. */
export function SliderField({
  id,
  label,
  valueText,
  min,
  max,
  step,
  value,
  onChange,
  scaleMin,
  scaleMax,
  hint,
  ariaValueText,
  tooltip,
  disabled = false,
}: SliderFieldProps) {
  const percent = max === min ? 0 : ((value - min) / (max - min)) * 100;
  const hintId = hint ? `${id}-hint` : undefined;

  return (
    <div className="field">
      <div className="field-head">
        <label className="field-label" htmlFor={id} title={tooltip}>
          {label}
        </label>
        <output className="field-value" htmlFor={id}>
          {valueText}
        </output>
      </div>
      <input
        id={id}
        className="slider"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
        style={fillStyle(percent)}
        aria-valuetext={ariaValueText ?? valueText}
        aria-describedby={hintId}
      />
      {(scaleMin !== undefined || scaleMax !== undefined) && (
        <div className="field-scale" aria-hidden="true">
          <span>{scaleMin}</span>
          <span>{scaleMax}</span>
        </div>
      )}
      {hint && (
        <p id={hintId} className="field-hint field-hint--left">
          {hint}
        </p>
      )}
    </div>
  );
}
