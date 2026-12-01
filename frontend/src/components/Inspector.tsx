import { ChevronLeft, ChevronRight, RotateCcw } from 'lucide-react';
import type { Config, Evaluation, ExperimentInfo, Mode, Sample } from '../types';
import { useLabStore } from '../store/labStore';
import { MODEL_LABELS } from '../utils/colors';

const PRESETS: { label: string; values: [number, number, number] }[] = [
  { label: 'Straight', values: [0, 0, 0] },
  { label: 'Single bend', values: [8, 0, 0] },
  { label: 'Dual bend', values: [5, 5, 0] },
  { label: 'Large bend', values: [9.5, 9.5, 0] },
];

function TendonControl({ index }: { index: number }) {
  const value = useLabStore((state) => state.tendons[index]);
  const setTendon = useLabStore((state) => state.setTendon);
  const active = useLabStore((state) => state.tendons.filter((item) => item > 1e-9).length);
  return <div className="tendon-control">
    <div className="field-heading"><label htmlFor={`tendon-${index}`}>Tendon {index + 1}</label><span>mm</span></div>
    <div className="tendon-inputs">
      <input id={`tendon-${index}`} type="range" min="0" max="10" step="0.05" value={value}
        disabled={active >= 2 && value === 0} onChange={(event) => setTendon(index, Number(event.target.value))} />
      <input aria-label={`Tendon ${index + 1} shortening in millimetres`} type="number" min="0" max="10" step="0.05"
        value={value} onChange={(event) => setTendon(index, Number(event.target.value))} />
    </div>
  </div>;
}

export function Inspector({ config, evaluation, experimentInfo, sample }: {
  config: Config | null; evaluation: Evaluation | null; experimentInfo: ExperimentInfo | null; sample: Sample | null;
}) {
  const state = useLabStore();
  const models = state.mode === 'synthetic' ? config?.synthetic_models ?? ['PCC', 'FFNN'] : experimentInfo?.models ?? config?.physical_models ?? ['PCC'];
  const isPhysical = state.mode === 'physical';
  const count = experimentInfo?.test_count ?? 0;
  const selected = state.selectedIndex;
  const move = (offset: number) => {
    if (!count) return;
    const next = Math.max(0, Math.min(count - 1, (selected ?? 0) + offset));
    state.setSelectedIndex(next);
  };
  return <aside className={`inspector ${state.inspectorOpen ? '' : 'inspector-collapsed'}`} aria-label="Model inspector">
    <div className="inspector-heading"><h2>Inspector</h2><span>{state.mode === 'synthetic' ? 'Synthetic' : 'Physical'}</span></div>
    <div className="inspector-scroll">
      <section className="inspector-section">
        <h3>Experiment</h3>
        <div className="segmented mode-switch" role="group" aria-label="Validation mode">
          {(['synthetic', 'physical'] as Mode[]).map((mode) => <button key={mode} className={state.mode === mode ? 'active' : ''} onClick={() => state.setMode(mode)}>{mode === 'synthetic' ? 'Synthetic' : 'Physical'}</button>)}
        </div>
        {isPhysical && <><label className="input-label" htmlFor="experiment">Protocol</label>
          <select id="experiment" value={config ? state.experiment : ''} disabled={!config} onChange={(event) => state.setExperiment(event.target.value)}>
            {!config && <option value="">API unavailable</option>}
            {config?.experiments.map((item) => <option key={item.id} value={item.id} disabled={!item.available}>{item.name}{item.available ? '' : ' (unavailable)'}</option>)}
          </select><p className="inspector-help">{experimentInfo?.protocol}</p></>}
        <label className="input-label" htmlFor="model">Forward model</label>
        <select id="model" value={state.model} onChange={(event) => state.setModel(event.target.value)}>
          {models.map((model) => <option value={model} key={model}>{MODEL_LABELS[model] ?? model}</option>)}
        </select>
      </section>
      <section className="inspector-section">
        <div className="section-title-line"><h3>Actuation</h3><button className="icon-button" title="Reset tendon shortenings" aria-label="Reset tendon shortenings" onClick={() => state.setTendons([0, 0, 0])}><RotateCcw size={15} /></button></div>
        {[0, 1, 2].map((index) => <TendonControl index={index} key={index} />)}
        <p className="inspector-help">0–10 mm per tendon; at most two active.</p>
        <div className="preset-list">{PRESETS.map((preset) => <button key={preset.label} onClick={() => state.setTendons(preset.values)}>{preset.label}</button>)}</div>
      </section>
      {isPhysical && <section className="inspector-section">
        <div className="section-title-line"><h3>Saved test observation</h3><span className="minor">{count.toLocaleString()} rows</span></div>
        <div className="observation-controls">
          <button title="Previous observation" aria-label="Previous observation" disabled={!count || (selected ?? 0) === 0} onClick={() => move(-1)}><ChevronLeft size={16} /></button>
          <input type="number" min="1" max={count} aria-label="Test observation number" value={selected == null ? '' : selected + 1}
            placeholder="Row" onChange={(event) => { const value = Number(event.target.value); if (Number.isInteger(value) && value >= 1 && value <= count) state.setSelectedIndex(value - 1); }} />
          <button title="Next observation" aria-label="Next observation" disabled={!count || selected === count - 1} onClick={() => move(1)}><ChevronRight size={16} /></button>
          <button className="text-button" onClick={() => state.setSelectedIndex(null)} disabled={selected == null}>Free command</button>
        </div>
        {sample && <p className="inspector-help">Saved row ID {sample.row_id}{sample.is_outlier ? ' · flagged outlier' : ''}. Measured endpoint available.</p>}
        {selected == null && <p className="inspector-help">Measurements appear only at commands in this protocol's saved test split.</p>}
      </section>}
      <section className="inspector-section">
        <h3>Scene layers</h3>
        {([
          ['showGrid', 'Grid'], ['showPcc', 'PCC backbone'], ['showSelected', 'Corrected endpoint'],
          ['showReference', isPhysical ? 'Measured endpoint' : 'Synthetic reference'],
          ['showVectors', 'Error vectors'], ['showProjections', 'Orthographic projections'],
          ['showLabels', 'Endpoint labels'],
        ] as const).map(([name, label]) => <label className="toggle-row" key={name}><span>{label}</span><input type="checkbox" checked={state[name]} onChange={(event) => state.setLayer(name, event.target.checked)} /></label>)}
        {isPhysical && <><div className="input-label">Measured test cloud</div>
          <div className="segmented" role="group" aria-label="Point cloud detail">{(['off', 'light', 'full'] as const).map((mode) => <button key={mode} className={state.cloudMode === mode ? 'active' : ''} onClick={() => state.setCloudMode(mode)}>{mode}</button>)}</div>
          {state.cloudMode !== 'off' && <><label className="input-label" htmlFor="cloud-colour">Cloud colour</label><select id="cloud-colour" value={state.cloudColor} onChange={(event) => state.setCloudColor(event.target.value as typeof state.cloudColor)}>
            <option value="neutral">Neutral</option><option value="error">Error magnitude</option><option value="plane">Actuation plane</option>
          </select></>}
        </>}
      </section>
      <section className="inspector-section provenance"><h3>Provenance</h3>
        <p>{evaluation?.source ?? 'Awaiting local API'}</p><p>{evaluation?.coordinate_frame}</p>
        {evaluation?.warnings.map((warning) => <p key={warning}>{warning}</p>)}
      </section>
    </div>
  </aside>;
}
