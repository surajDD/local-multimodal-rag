import { createSlice, createSelector, type PayloadAction } from '@reduxjs/toolkit';
import type { InferenceConfig } from '../../types';
import { DEFAULT_INFERENCE_CONFIG } from '../../data/initialChat';

export const INFERENCE_CONFIG_STORAGE_KEY = 'synthetix_inference_config';

function readInitialConfig(): InferenceConfig {
  try {
    const raw = window.localStorage.getItem(INFERENCE_CONFIG_STORAGE_KEY);
    if (!raw) return DEFAULT_INFERENCE_CONFIG;
    const parsed = JSON.parse(raw) as Partial<InferenceConfig>;
    return {
      ...DEFAULT_INFERENCE_CONFIG,
      ...parsed,
    };
  } catch {
    return DEFAULT_INFERENCE_CONFIG;
  }
}

export interface InferenceState {
  config: InferenceConfig;
}

const initialState: InferenceState = {
  config: readInitialConfig(),
};

type UpdateInferenceFieldPayload = {
  [K in keyof InferenceConfig]: {
    key: K;
    value: InferenceConfig[K];
  };
}[keyof InferenceConfig];

const inferenceSlice = createSlice({
  name: 'inference',
  initialState,
  reducers: {
    updateInferenceField(state, action: PayloadAction<UpdateInferenceFieldPayload>) {
      const { key, value } = action.payload;
      (state.config as Record<keyof InferenceConfig, InferenceConfig[keyof InferenceConfig]>)[key] =
        value;
    },
    setInferenceConfig(state, action: PayloadAction<InferenceConfig>) {
      state.config = action.payload;
    },
    resetInferenceConfig(state) {
      state.config = { ...DEFAULT_INFERENCE_CONFIG };
    },
  },
});

export const { updateInferenceField, setInferenceConfig, resetInferenceConfig } =
  inferenceSlice.actions;

export const selectInferenceConfig = (state: { inference: InferenceState }) =>
  state.inference.config;

export const selectInferenceConfigJson = createSelector(
  [selectInferenceConfig],
  (config) => JSON.stringify(config, null, 2)
);

export default inferenceSlice.reducer;
