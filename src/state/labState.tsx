import {
  createContext,
  useContext,
  useMemo,
  useReducer,
  type Dispatch,
  type ReactNode,
} from 'react';
import { createInitialLabState, labReducer, type LabAction, type LabState } from './labReducer';

export { LEARNING_RATE_OPTIONS, createInitialLabState, labReducer } from './labReducer';
export type { LabAction, LabState } from './labReducer';

interface LabContextValue {
  state: LabState;
  dispatch: Dispatch<LabAction>;
}

const LabContext = createContext<LabContextValue | null>(null);

/**
 * Holds the Laboratory configuration for the whole app session, so choices
 * survive moving between Laboratory, Experiments, and Learn.
 */
export function LabProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(labReducer, null, createInitialLabState);
  const value = useMemo(() => ({ state, dispatch }), [state]);
  return <LabContext.Provider value={value}>{children}</LabContext.Provider>;
}

export function useLab(): LabContextValue {
  const value = useContext(LabContext);
  if (!value) {
    throw new Error('useLab must be used inside <LabProvider>.');
  }
  return value;
}
