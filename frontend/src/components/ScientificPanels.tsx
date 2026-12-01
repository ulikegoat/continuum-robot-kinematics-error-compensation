import { useMemo, useState } from 'react';
import type { Evaluation, Vec3 } from '../types';
import { MODEL_COLORS, MODEL_LABELS, REFERENCE_COLOR } from '../utils/colors';

export const formatMm = (value: number | null | undefined, digits = 2) => value == null ? 'Unavailable' : `${value.toFixed(digits)} mm`;
export const formatVec = (value: Vec3 | null | undefined) => value == null ? 'Unavailable' : value.map((v) => v.toFixed(2)).join('  /  ');

function projectionGeometry(points: Vec3[], a: number, b: number, width: number, height: number) {
  const xs = points.map((p) => p[a]);
  const ys = points.map((p) => p[b]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
  const cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 2);
  const scale = Math.min(width - 38, height - 38) / span;
  return (point: Vec3) => [width / 2 + (point[a] - cx) * scale, height / 2 - (point[b] - cy) * scale] as const;
}

export function Projections({ evaluation }: { evaluation: Evaluation }) {
  const views: [string, number, number][] = [['XY', 0, 1], ['XZ', 0, 2], ['YZ', 1, 2]];
  const points = [...evaluation.pcc_curve_mm, ...(evaluation.synthetic_reference_curve_mm ?? []), evaluation.selected_endpoint_mm];
  if (evaluation.reference_endpoint_mm) points.push(evaluation.reference_endpoint_mm);
  return <div className="projection-strip">
    {views.map(([name, a, b]) => {
      const xy = projectionGeometry(points, a, b, 240, 150);
      const polyline = (curve: Vec3[]) => curve.map((point) => xy(point).join(',')).join(' ');
      const pcc = xy(evaluation.pcc_endpoint_mm);
      const selected = xy(evaluation.selected_endpoint_mm);
      const reference = evaluation.reference_endpoint_mm ? xy(evaluation.reference_endpoint_mm) : null;
      return <div className="projection" key={name}>
        <div className="projection-heading">{name} <span>{name[0]} / {name[1]} [mm]</span></div>
        <svg viewBox="0 0 240 150" role="img" aria-label={`${name} projection of returned robot centreline`}>
          <line x1="120" y1="0" x2="120" y2="150" className="projection-axis" />
          <line x1="0" y1="75" x2="240" y2="75" className="projection-axis" />
          <polyline points={polyline(evaluation.pcc_curve_mm)} fill="none" stroke="#a8aeaa" strokeWidth="3" />
          {evaluation.synthetic_reference_curve_mm && <polyline points={polyline(evaluation.synthetic_reference_curve_mm)} fill="none" stroke={REFERENCE_COLOR} strokeWidth="1.5" opacity=".8" />}
          <circle cx={pcc[0]} cy={pcc[1]} r="4" fill={MODEL_COLORS.PCC} />
          {reference && <circle cx={reference[0]} cy={reference[1]} r="5" fill="none" stroke={REFERENCE_COLOR} strokeWidth="2" />}
          {evaluation.model !== 'PCC' && <rect x={selected[0] - 3} y={selected[1] - 3} width="6" height="6" transform={`rotate(45 ${selected[0]} ${selected[1]})`} fill={MODEL_COLORS[evaluation.model]} />}
        </svg>
      </div>;
    })}
  </div>;
}

function DetailPlot({ evaluation, plane }: { evaluation: Evaluation; plane: 'XY' | 'XZ' | 'YZ' }) {
  const [a, b] = plane === 'XY' ? [0, 1] : plane === 'XZ' ? [0, 2] : [1, 2];
  const endpoints = [evaluation.pcc_endpoint_mm, evaluation.selected_endpoint_mm];
  if (evaluation.reference_endpoint_mm) endpoints.push(evaluation.reference_endpoint_mm);
  const xs = endpoints.map((p) => p[a]);
  const ys = endpoints.map((p) => p[b]);
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 0.1) * 1.5;
  const center: [number, number] = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
  const xy = (point: Vec3) => [170 + (point[a] - center[0]) * 195 / span, 120 - (point[b] - center[1]) * 195 / span] as const;
  const pcc = xy(evaluation.pcc_endpoint_mm);
  const selected = xy(evaluation.selected_endpoint_mm);
  const reference = evaluation.reference_endpoint_mm ? xy(evaluation.reference_endpoint_mm) : null;
  return <div className="detail-plot">
    <div className="detail-scale">Local {plane} detail · span {span.toFixed(2)} mm</div>
    <svg viewBox="0 0 340 240" role="img" aria-label={`Actual endpoint coordinates in ${plane} plane`}>
      <line x1="170" y1="0" x2="170" y2="240" className="projection-axis" />
      <line x1="0" y1="120" x2="340" y2="120" className="projection-axis" />
      {reference && <>
        <line x1={pcc[0]} y1={pcc[1]} x2={reference[0]} y2={reference[1]} stroke={MODEL_COLORS.PCC} strokeWidth="1.5" />
        {evaluation.model !== 'PCC' && <line x1={selected[0]} y1={selected[1]} x2={reference[0]} y2={reference[1]} stroke={MODEL_COLORS[evaluation.model]} strokeWidth="1.5" />}
      </>}
      <circle cx={pcc[0]} cy={pcc[1]} r="5" fill={MODEL_COLORS.PCC} />
      {reference && <circle cx={reference[0]} cy={reference[1]} r="7" fill="#1d1d1d" stroke={REFERENCE_COLOR} strokeWidth="2" />}
      {evaluation.model !== 'PCC' && <rect x={selected[0] - 4} y={selected[1] - 4} width="8" height="8" transform={`rotate(45 ${selected[0]} ${selected[1]})`} fill={MODEL_COLORS[evaluation.model]} />}
    </svg>
    <div className="detail-axis">{plane[0]} [mm] / {plane[1]} [mm]</div>
  </div>;
}

export function CompensationPanel({ evaluation }: { evaluation: Evaluation | null }) {
  const [plane, setPlane] = useState<'XY' | 'XZ' | 'YZ'>('XY');
  if (!evaluation) return <div className="empty-panel">Awaiting evaluated geometry.</div>;
  const correctionActive = evaluation.model !== 'PCC';
  const delta = evaluation.predicted_residual_mm;
  return <section className="compensation-panel">
    <div className="section-heading"><div><h2>Endpoint comparison</h2><p>{evaluation.reference_label}</p></div>
      <div className="segmented" role="group" aria-label="Detail projection">{(['XY', 'XZ', 'YZ'] as const).map((value) => <button key={value} className={plane === value ? 'active' : ''} onClick={() => setPlane(value)}>{value}</button>)}</div>
    </div>
    <DetailPlot evaluation={evaluation} plane={plane} />
    <div className="point-legend">
      <span><i className="legend-dot" style={{ background: MODEL_COLORS.PCC }} /> PCC</span>
      {correctionActive && <span><i className="legend-diamond" style={{ background: MODEL_COLORS[evaluation.model] }} /> {MODEL_LABELS[evaluation.model]}</span>}
      <span><i className="legend-ring" /> {evaluation.mode === 'synthetic' ? 'Synthetic reference' : 'Measured'}</span>
    </div>
    <div className="position-table">
      <div><span>PCC endpoint</span><strong>{formatVec(evaluation.pcc_endpoint_mm)}</strong></div>
      {correctionActive && <div><span>Predicted residual</span><strong>{formatVec(delta)}</strong></div>}
      {correctionActive && <div><span>Corrected endpoint</span><strong>{formatVec(evaluation.selected_endpoint_mm)}</strong></div>}
      <div><span>Reference endpoint</span><strong>{formatVec(evaluation.reference_endpoint_mm)}</strong></div>
    </div>
    <div className="error-comparison">
      <div><span>PCC error</span><strong>{formatMm(evaluation.pcc_error_norm_mm, 3)}</strong></div>
      {correctionActive && <div><span>Corrected error</span><strong>{formatMm(evaluation.selected_error_norm_mm, 3)}</strong></div>}
      {correctionActive && <div><span>Change</span><strong className={evaluation.improvement_percent == null ? '' : evaluation.improvement_percent >= 0 ? 'positive' : 'negative'}>{evaluation.improvement_percent == null ? 'Unavailable' : `${evaluation.improvement_percent >= 0 ? '+' : ''}${evaluation.improvement_percent.toFixed(1)}%`}</strong></div>}
    </div>
    {!evaluation.reference_available && <p className="context-note">No reference endpoint is available for this command in the selected test split. Errors and improvement are unavailable.</p>}
  </section>;
}

export function Telemetry({ evaluation }: { evaluation: Evaluation | null }) {
  const fields = useMemo(() => evaluation ? [
    ['Bend angle', `${evaluation.bend_angle_deg.toFixed(1)}°`],
    ['PCC endpoint', formatVec(evaluation.pcc_endpoint_mm)],
    ['PCC error', formatMm(evaluation.pcc_error_norm_mm, 3)],
    [evaluation.model === 'PCC' ? 'Model' : 'Selected error', evaluation.model === 'PCC' ? 'Baseline' : formatMm(evaluation.selected_error_norm_mm, 3)],
  ] : [], [evaluation]);
  return <div className="telemetry">{fields.map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div>;
}
