export type Vec3 = [number, number, number];
export type Mode = 'synthetic' | 'physical';
export type Workspace = 'robot' | 'compensation' | 'measurements' | 'analysis';
export type CloudMode = 'off' | 'light' | 'full';
export type CloudColor = 'neutral' | 'error' | 'plane';
export type CameraPreset = 'isometric' | 'front' | 'side' | 'top' | 'focus' | 'workspace';
export type AnalysisTab = 'overview' | 'accuracy' | 'distribution' | 'generalization' | 'axes' | 'comparison';

export interface ExperimentInfo {
  id: string;
  name: string;
  protocol: string;
  test_count: number | null;
  available: boolean;
  models: string[];
}

export interface Config {
  tendon_count: number;
  shortening_min_mm: number;
  shortening_max_mm: number;
  max_active_tendons: number;
  nominal_length_mm: number;
  tendon_routing_parameter_mm: number;
  modes: Mode[];
  synthetic_models: string[];
  physical_models: string[];
  experiments: ExperimentInfo[];
}

export interface Health {
  status: string;
  version: string;
  synthetic_artifacts_available: boolean;
  physical_experiments_available: number;
}

export interface ObservationRef { index: number; row_id: number }

export interface Evaluation {
  mode: Mode;
  experiment: string | null;
  model: string;
  tendon_shortening_mm: Vec3;
  bend_angle_deg: number;
  pcc_curve_mm: Vec3[];
  synthetic_reference_curve_mm: Vec3[] | null;
  pcc_endpoint_mm: Vec3;
  selected_endpoint_mm: Vec3;
  reference_endpoint_mm: Vec3 | null;
  pcc_error_norm_mm: number | null;
  selected_error_norm_mm: number | null;
  improvement_percent: number | null;
  predicted_residual_mm: Vec3 | null;
  reference_available: boolean;
  coordinate_frame: string;
  reference_label: string;
  source: string;
  warnings: string[];
  observation: ObservationRef | null;
}

export interface MetricRow {
  experiment?: string;
  method: string;
  N: number;
  MAE_norm: number;
  RMSE_norm: number;
  Median_norm: number;
  P95_norm: number;
  MAX_norm: number;
  RMSE_X?: number;
  RMSE_Y?: number;
  RMSE_Z?: number;
  [key: string]: string | number | boolean | null | undefined;
}

export interface WorkspacePoint {
  index: number;
  row_id: number;
  position_mm: Vec3;
  error_norm_mm: number;
  actuation_plane: string;
}

export interface WorkspaceData {
  experiment: string;
  model: string;
  total_test_count: number;
  returned_count: number;
  sample_mode: 'light' | 'full';
  error_p95_mm: number;
  error_max_mm: number;
  points: WorkspacePoint[];
}

export interface Sample {
  experiment: string;
  index: number;
  row_id: number;
  tendon_shortening_mm: Vec3;
  measured_endpoint_mm: Vec3;
  is_outlier: boolean;
  predictions: Record<string, { endpoint_mm: Vec3; error_norm_mm: number }>;
}

export interface Distribution {
  experiment: string;
  sample_count: number;
  histogram_edges_mm: number[];
  series: { model: string; cdf_error_mm: number[]; cdf_probability: number[]; histogram_count: number[] }[];
}

export interface Summary {
  physical_v2: MetricRow[];
  paired_v1_v2: Record<string, string | number>[];
  phase3_synthetic: MetricRow[];
  phase4_deterministic: MetricRow[];
  phase4_noisy: MetricRow[];
  summer: Record<string, Record<string, string | number>[]>;
}
