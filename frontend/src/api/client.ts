import type { Config, Distribution, Evaluation, ExperimentInfo, Health, MetricRow, Mode, Sample, Summary, Vec3, WorkspaceData } from '../types';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new Error('Local API is unavailable. Start the Python backend on 127.0.0.1:8000.');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: unknown } | null;
    const detail = body?.detail;
    if (response.status >= 500 && typeof detail !== 'string') {
      throw new Error(`Local API request failed (${response.status}). Check the Python backend on 127.0.0.1:8000 and its terminal output.`);
    }
    throw new Error(typeof detail === 'string' ? detail : `API request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>('/health'),
  config: () => request<Config>('/config'),
  experiments: () => request<ExperimentInfo[]>('/experiments'),
  evaluate: (input: { mode: Mode; experiment: string | null; model: string; tendon_shortening_mm: Vec3; observation_index?: number | null }, signal: AbortSignal) =>
    request<Evaluation>('/evaluate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(input), signal }),
  metrics: (experiment: string) => request<{ experiment: string; rows: MetricRow[] }>(`/experiments/${encodeURIComponent(experiment)}/metrics`),
  workspace: (experiment: string, model: string, limit: number, signal: AbortSignal) =>
    request<WorkspaceData>(`/experiments/${encodeURIComponent(experiment)}/workspace?model=${encodeURIComponent(model)}&limit=${limit}`, { signal }),
  sample: (experiment: string, index: number) => request<Sample>(`/experiments/${encodeURIComponent(experiment)}/samples/${index}`),
  distribution: (experiment: string) => request<Distribution>(`/experiments/${encodeURIComponent(experiment)}/distribution`),
  summary: () => request<Summary>('/results/summary'),
};
