import { create } from 'zustand';
import type { AnalysisTab, CameraPreset, CloudColor, CloudMode, Mode, Vec3, Workspace } from '../types';

interface LabState {
  workspace: Workspace;
  mode: Mode;
  experiment: string;
  model: string;
  tendons: Vec3;
  selectedIndex: number | null;
  cloudMode: CloudMode;
  cloudColor: CloudColor;
  showGrid: boolean;
  showReference: boolean;
  showPcc: boolean;
  showSelected: boolean;
  showVectors: boolean;
  showLabels: boolean;
  showProjections: boolean;
  inspectorOpen: boolean;
  viewportMaximized: boolean;
  projection: 'perspective' | 'orthographic';
  cameraRequest: { preset: CameraPreset; id: number };
  analysisTab: AnalysisTab;
  notice: string | null;
  setWorkspace: (value: Workspace) => void;
  setMode: (value: Mode) => void;
  setExperiment: (value: string) => void;
  setModel: (value: string) => void;
  setTendon: (index: number, value: number) => void;
  setTendons: (value: Vec3, selectedIndex?: number | null) => void;
  setSelectedIndex: (value: number | null) => void;
  setCloudMode: (value: CloudMode) => void;
  setCloudColor: (value: CloudColor) => void;
  setLayer: (name: 'showGrid' | 'showReference' | 'showPcc' | 'showSelected' | 'showVectors' | 'showLabels' | 'showProjections', value: boolean) => void;
  setInspectorOpen: (value: boolean) => void;
  setViewportMaximized: (value: boolean) => void;
  setProjection: (value: 'perspective' | 'orthographic') => void;
  requestCamera: (preset: CameraPreset) => void;
  setAnalysisTab: (value: AnalysisTab) => void;
  clearNotice: () => void;
}

export const useLabStore = create<LabState>((set) => ({
  workspace: 'robot', mode: 'synthetic', experiment: 'random', model: 'FFNN',
  tendons: [5, 5, 0], selectedIndex: null, cloudMode: 'light', cloudColor: 'neutral',
  showGrid: true, showReference: true, showPcc: true, showSelected: true,
  showVectors: true, showLabels: false, showProjections: false,
  inspectorOpen: true, viewportMaximized: false, projection: 'perspective',
  cameraRequest: { preset: 'isometric', id: 0 }, analysisTab: 'overview', notice: null,
  setWorkspace: (workspace) => set({ workspace }),
  setMode: (mode) => set((state) => state.mode === mode ? state : {
    mode, model: mode === 'synthetic' ? 'FFNN' : 'PCC', selectedIndex: null,
    workspace: mode === 'synthetic' && (state.workspace === 'analysis' || state.workspace === 'measurements') ? 'robot' : state.workspace,
  }),
  setExperiment: (experiment) => set({ experiment, selectedIndex: null }),
  setModel: (model) => set({ model }),
  setTendon: (index, value) => set((state) => {
    const next = [...state.tendons] as Vec3;
    next[index] = Math.max(0, Math.min(10, Math.round(value * 100) / 100));
    if (next.filter((v) => v > 1e-9).length > 2) {
      return { notice: 'At most two tendons can be active. Set one to zero first.' };
    }
    return { tendons: next, selectedIndex: null, notice: null };
  }),
  setTendons: (tendons, selectedIndex = null) => set({ tendons, selectedIndex, notice: null }),
  setSelectedIndex: (selectedIndex) => set({ selectedIndex }),
  setCloudMode: (cloudMode) => set({ cloudMode }),
  setCloudColor: (cloudColor) => set({ cloudColor }),
  setLayer: (name, value) => set({ [name]: value }),
  setInspectorOpen: (inspectorOpen) => set({ inspectorOpen }),
  setViewportMaximized: (viewportMaximized) => set({ viewportMaximized }),
  setProjection: (projection) => set({ projection }),
  requestCamera: (preset) => set((state) => ({ cameraRequest: { preset, id: state.cameraRequest.id + 1 } })),
  setAnalysisTab: (analysisTab) => set({ analysisTab }),
  clearNotice: () => set({ notice: null }),
}));
