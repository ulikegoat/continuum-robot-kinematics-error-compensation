import { useEffect, useMemo, useState } from 'react';
import { Activity, BarChart3, Boxes, Camera, ChevronLeft, ChevronRight, CircleHelp, PanelRightClose, PanelRightOpen, Ruler, SlidersHorizontal } from 'lucide-react';
import { api } from './api/client';
import { Analysis } from './components/Analysis';
import { Inspector } from './components/Inspector';
import { CompensationPanel, Projections, Telemetry } from './components/ScientificPanels';
import { useLabStore } from './store/labStore';
import type { Config, Distribution, Evaluation, MetricRow, Sample, Summary, WorkspaceData, Workspace as WorkspaceType } from './types';
import { MODEL_COLORS, MODEL_LABELS, REFERENCE_COLOR } from './utils/colors';
import { RobotViewport } from './visualization/RobotViewport';

const NAV: { id: WorkspaceType; label: string; icon: typeof Boxes }[] = [
  { id: 'robot', label: 'Robot', icon: Boxes },
  { id: 'compensation', label: 'Compensation', icon: Activity },
  { id: 'measurements', label: 'Measurements', icon: Ruler },
  { id: 'analysis', label: 'Analysis', icon: BarChart3 },
];

function useLocalData() {
  const state = useLabStore();
  const [config, setConfig] = useState<Config | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [cloud, setCloud] = useState<WorkspaceData | null>(null);
  const [sample, setSample] = useState<Sample | null>(null);
  const [metrics, setMetrics] = useState<MetricRow[]>([]);
  const [distribution, setDistribution] = useState<Distribution | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [analysisLoading, setAnalysisLoading] = useState(false);

  useEffect(() => {
    let active = true;
    api.config().then((value) => { if (active) setConfig(value); }).catch((reason: Error) => { if (active) setError(reason.message); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (state.mode !== 'physical' || state.selectedIndex == null) { setSample(null); return; }
    let active = true;
    api.sample(state.experiment, state.selectedIndex).then((value) => {
      if (!active) return;
      setSample(value);
      useLabStore.getState().setTendons(value.tendon_shortening_mm, value.index);
    }).catch((reason: Error) => { if (active) setError(reason.message); });
    return () => { active = false; };
  }, [state.mode, state.experiment, state.selectedIndex]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    const timer = window.setTimeout(() => {
      api.evaluate({ mode: state.mode, experiment: state.mode === 'physical' ? state.experiment : null,
        model: state.model, tendon_shortening_mm: state.tendons,
        observation_index: state.mode === 'physical' && sample?.index === state.selectedIndex ? sample.index : null }, controller.signal)
        .then((value) => { if (!controller.signal.aborted) { setEvaluation(value); setError(null); } })
        .catch((reason: Error) => { if (!controller.signal.aborted) { setEvaluation(null); setError(reason.message); } })
        .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    }, 140);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [state.mode, state.experiment, state.model, state.tendons, state.selectedIndex, sample]);

  useEffect(() => {
    if (state.mode !== 'physical' || state.cloudMode === 'off') { setCloud(null); return; }
    const controller = new AbortController();
    setCloud(null);
    api.workspace(state.experiment, state.model, state.cloudMode === 'full' ? 30000 : 900, controller.signal)
      .then((value) => { if (!controller.signal.aborted) setCloud(value); })
      .catch((reason: Error) => { if (!controller.signal.aborted) setError(reason.message); });
    return () => controller.abort();
  }, [state.mode, state.experiment, state.model, state.cloudMode]);

  useEffect(() => {
    if (state.mode !== 'physical') return;
    let active = true;
    setAnalysisLoading(true);
    Promise.all([api.metrics(state.experiment), api.distribution(state.experiment), api.summary()])
      .then(([metricData, distributionData, summaryData]) => { if (active) { setMetrics(metricData.rows); setDistribution(distributionData); setSummary(summaryData); setAnalysisError(null); } })
      .catch((reason: Error) => { if (active) setAnalysisError(reason.message); })
      .finally(() => { if (active) setAnalysisLoading(false); });
    return () => { active = false; };
  }, [state.mode, state.experiment]);

  return { config, evaluation, cloud, sample, metrics, distribution, summary, error, analysisError, loading, analysisLoading };
}

function ModelLegend({ evaluation }: { evaluation: Evaluation | null }) {
  if (!evaluation) return null;
  return <div className="scene-legend"><span><i className="legend-dot" style={{ background: MODEL_COLORS.PCC }} /> Analytical PCC</span>
    {evaluation.model !== 'PCC' && <span><i className="legend-diamond" style={{ background: MODEL_COLORS[evaluation.model] ?? MODEL_COLORS.FFNN }} /> {MODEL_LABELS[evaluation.model] ?? evaluation.model}</span>}
    <span><i className="legend-ring" style={{ borderColor: REFERENCE_COLOR }} /> {evaluation.mode === 'physical' ? 'Measured endpoint' : 'Synthetic reference'}</span>
  </div>;
}

function MeasurementPanel({ evaluation, sample, onStep }: { evaluation: Evaluation | null; sample: Sample | null; onStep: (offset: number) => void }) {
  const state = useLabStore();
  const prediction = sample?.predictions[state.model];
  return <section className="measurement-panel"><div className="section-heading"><div><h2>Test observation</h2><p>{sample ? `Saved row ${sample.row_id} · test index ${sample.index + 1}` : 'Select a saved test point or enter a free command'}</p></div>
    <div className="observation-nav"><button title="Previous row" aria-label="Previous row" onClick={() => onStep(-1)}><ChevronLeft size={16} /></button><button title="Next row" aria-label="Next row" onClick={() => onStep(1)}><ChevronRight size={16} /></button></div></div>
    {sample ? <><div className="measurement-grid"><div><span>Measured XYZ [mm]</span><strong>{sample.measured_endpoint_mm.map((v) => v.toFixed(3)).join(' / ')}</strong></div><div><span>{MODEL_LABELS[state.model] ?? state.model} XYZ [mm]</span><strong>{prediction?.endpoint_mm.map((v) => v.toFixed(3)).join(' / ') ?? 'Unavailable'}</strong></div><div><span>Endpoint error</span><strong>{prediction ? `${prediction.error_norm_mm.toFixed(3)} mm` : 'Unavailable'}</strong></div></div>
      <p className="context-note">The measured point is a saved observation, not a measured robot shape. The backbone in the 3D view is train-registered analytical PCC.</p></>
      : <p className="context-note">{evaluation?.reference_available ? 'This command has a matching saved test observation.' : 'No measured endpoint for this command in the selected test split. Predictions remain available; errors do not.'}</p>}
  </section>;
}

export default function App() {
  const state = useLabStore();
  const data = useLocalData();
  const [captureError, setCaptureError] = useState<string | null>(null);
  const experimentInfo = useMemo(() => data.config?.experiments.find((item) => item.id === state.experiment) ?? null, [data.config, state.experiment]);
  const chooseWorkspace = (workspace: WorkspaceType) => {
    state.setWorkspace(workspace);
    if ((workspace === 'measurements' || workspace === 'analysis') && state.mode !== 'physical') state.setMode('physical');
  };
  const step = (offset: number) => {
    const count = experimentInfo?.test_count ?? 0;
    if (!count) return;
    state.setSelectedIndex(Math.max(0, Math.min(count - 1, (state.selectedIndex ?? 0) + offset)));
  };
  const analytical = state.workspace !== 'analysis';
  const captureApplication = async () => {
    setCaptureError(null);
    if (!navigator.mediaDevices?.getDisplayMedia) { setCaptureError('Screen capture is unavailable in this browser. Use an OS-level screenshot.'); return; }
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
      const video = document.createElement('video');
      video.muted = true;
      video.playsInline = true;
      const loaded = new Promise<void>((resolve) => { video.onloadeddata = () => resolve(); });
      video.srcObject = stream;
      await video.play();
      await loaded;
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      if (!canvas.width || !canvas.height) throw new Error('Captured frame is empty.');
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Could not create a capture canvas.');
      context.drawImage(video, 0, 0);
      const link = document.createElement('a');
      link.href = canvas.toDataURL('image/png');
      link.download = `continuum-lab-${state.workspace}.png`;
      link.click();
      video.srcObject = null;
    } catch (reason) {
      setCaptureError(reason instanceof Error ? reason.message : 'Screen capture was cancelled.');
    } finally { stream?.getTracks().forEach((track) => track.stop()); }
  };
  return <div className="app-shell">
    <header className="topbar"><div className="brand"><div className="brand-mark"><span /><span /><span /></div><div><strong>CONTINUUM LAB</strong><small>SCIENTIFIC WORKSTATION</small></div></div>
      <div className="topbar-center">
        <select aria-label="Data mode" title="Data mode" value={state.mode} onChange={(event) => state.setMode(event.target.value as typeof state.mode)}><option value="synthetic">Synthetic reference</option><option value="physical">Physical measurements</option></select>
        {state.mode === 'physical' && <select aria-label="Physical protocol" title="Physical protocol" value={data.config ? state.experiment : ''} disabled={!data.config} onChange={(event) => state.setExperiment(event.target.value)}>{!data.config && <option value="">API unavailable</option>}{data.config?.experiments.map((item) => <option key={item.id} value={item.id} disabled={!item.available}>{item.name}</option>)}</select>}
        <select aria-label="Forward model" title="Forward model" value={state.model} onChange={(event) => state.setModel(event.target.value)}>{(state.mode === 'synthetic' ? data.config?.synthetic_models ?? ['PCC', 'FFNN'] : experimentInfo?.models ?? ['PCC']).map((model) => <option key={model} value={model}>{MODEL_LABELS[model] ?? model}</option>)}</select>
      </div>
      <div className="topbar-actions"><span className={`api-status ${data.error ? 'api-error' : ''}`} title={data.error ?? 'Local API connected'}><i />{data.error ? 'API issue' : 'Local data'}</span><button className="icon-button" title="Capture application tab or window" aria-label="Capture application tab or window" onClick={captureApplication}><Camera size={18} /></button><button className="icon-button" title="Toggle inspector" aria-label="Toggle inspector" onClick={() => state.setInspectorOpen(!state.inspectorOpen)}>{state.inspectorOpen ? <PanelRightClose size={18} /> : <PanelRightOpen size={18} />}</button></div>
    </header>
    <nav className="workspace-rail" aria-label="Workspaces">{NAV.map(({ id, label, icon: Icon }) => <button key={id} className={state.workspace === id ? 'active' : ''} title={label} aria-label={label} onClick={() => chooseWorkspace(id)}><Icon size={20} /><span>{label}</span></button>)}<a className="rail-help" href="https://github.com/ulikegoat/continuum-robot-kinematics-error-compensation/blob/main/docs/application.md" target="_blank" rel="noreferrer" title="Application guide" aria-label="Application guide"><CircleHelp size={18} /></a></nav>
    <div className={`workspace-body ${state.inspectorOpen ? 'with-inspector' : ''} ${state.workspace === 'analysis' ? 'analysis-body' : ''}`}>
      {analytical ? <main className="scene-workspace">
        <div className="scene-header"><div><span className="eyebrow">{state.mode === 'physical' ? 'PHASE 6 / MEASURED ENDPOINTS' : 'PHASES 1–4 / SYNTHETIC STUDY'}</span><h1>{state.workspace === 'compensation' ? 'Residual compensation' : state.workspace === 'measurements' ? 'Physical observations' : 'Robot workspace'}</h1></div><div className="scene-header-meta"><span>{state.mode === 'physical' ? 'registered PCC frame' : 'ideal PCC frame'}</span><strong>XYZ [mm]</strong></div></div>
        {data.error && <div className="error-banner" role="alert">{data.error}</div>}{captureError && <div className="error-banner" role="alert">{captureError}</div>}{state.notice && <div className="notice-banner" role="status">{state.notice}<button onClick={state.clearNotice} aria-label="Dismiss notice">×</button></div>}
        <div className={`scene-content ${state.workspace === 'compensation' ? 'compensation-content' : ''}`}>
          <div className="scene-visual"><RobotViewport evaluation={data.evaluation} cloud={data.cloud} onSelect={state.setSelectedIndex} loading={data.loading} /><ModelLegend evaluation={data.evaluation} />
            {state.showProjections && data.evaluation && <Projections evaluation={data.evaluation} />}</div>
          {state.workspace === 'compensation' && <CompensationPanel evaluation={data.evaluation} />}
          {state.workspace === 'measurements' && <MeasurementPanel evaluation={data.evaluation} sample={data.sample} onStep={step} />}
        </div>
        <Telemetry evaluation={data.evaluation} />
      </main> : <Analysis summary={data.summary} metrics={data.metrics} distribution={data.distribution} experimentInfo={experimentInfo} loading={data.analysisLoading} error={captureError ?? data.analysisError} />}
      {state.inspectorOpen && <Inspector config={data.config} evaluation={data.evaluation} experimentInfo={experimentInfo} sample={data.sample} />}
    </div>
    <footer className="statusbar"><span><i className="status-dot" /> {data.evaluation ? `${data.evaluation.mode} / ${data.evaluation.model}` : 'Awaiting evaluation'}</span><span>{data.evaluation ? `Δl ${data.evaluation.tendon_shortening_mm.map((v) => v.toFixed(2)).join(' · ')} mm` : 'No command'}</span><span>{data.evaluation?.observation ? `test row ${data.evaluation.observation.row_id}` : 'free command'}</span><span>{data.evaluation?.coordinate_frame ?? 'Coordinate frame unavailable'}</span><span>{data.evaluation?.reference_available ? 'reference available' : 'no matched reference'}</span><span className="status-spacer" /><SlidersHorizontal size={13} /></footer>
  </div>;
}
