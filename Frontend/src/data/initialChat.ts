import type { ChatMessage, InferenceConfig } from '../types';

export const DEFAULT_INFERENCE_CONFIG: InferenceConfig = {
  top_k: 3,
  retrieval_top_k: 12,
  temperature: 0.1,
  top_p: 0.9,
  top_k_sampling: 40,
  repeat_penalty: 1.05,
  max_tokens: 1024,
  min_relevance_score: 0.25,
  expand_parents: true,
  rerank: true,
  enable_thinking: false,
};

export const INITIAL_MESSAGES: ChatMessage[] = [];

export const PROMPT_LIBRARY = [
  {
    title: 'Summarize Key Findings',
    prompt:
      'Summarize the main findings, core structure, and key points across the active documents.',
  },
  {
    title: 'Extract Tables & Metrics',
    prompt:
      'Extract any tables, revenue metrics, financial figures, or exact numbers with page citations.',
  },
  {
    title: 'Check Caveats & Guardrails',
    prompt:
      'What limitations, risks, warnings, or important conditions are mentioned in the sources?',
  },
  {
    title: 'Compare Active Sources',
    prompt:
      'Compare key facts across the uploaded documents and list exact supporting page references.',
  },
];
