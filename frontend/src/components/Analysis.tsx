import ReactECharts from 'echarts-for-react';
import type { EChartsOption } from 'echarts';
import type { AnalysisTab, Distribution, ExperimentInfo, MetricRow, Summary } from '../types';
import { useLabStore } from '../store/labStore';
import { MODEL_COLORS, MODEL_LABELS } from '../utils/colors';

const TABS: { id: AnalysisTab; name: string }[] = [
  { id: 'overview', name: 'Overview' }, { id: 'accuracy', name: 'Model accuracy' },
  { id: 'distribution', name: 'Error distribution' }, { id: 'generalization', name: 'Generalization' },
  { id: 'axes', name: 'Axis errors' }, { id: 'comparison', name: 'Versions' },
];
const CHART_BASE: EChartsOption = {
  backgroundColor: 'transparent', textStyle: { color: '#b8bbb7', fontFamily: 'Inter, Segoe UI, sans-serif', fontSize: 12 },
  grid: { left: 52, right: 24, top: 28, bottom: 56, containLabel: true },
  tooltip: { trigger: 'axis', backgroundColor: '#292b2c', borderColor: '#565b58', textStyle: { color: '#f0f0ec' } },
  toolbox: { right: 0, feature: { saveAsImage: { title: 'Export PNG', pixelRatio: 2, backgroundColor: '#1e2021' } }, iconStyle: { borderColor: '#b8bbb7' } },
};
const AXIS_STYLE = { axisLine: { lineStyle: { color: '#5e625f' } }, axisLabel: { color: '#b8bbb7' }, splitLine: { lineStyle: { color: '#393d3b' } } };

function Chart({ title, option, note }: { title: string; option: EChartsOption; note?: string }) {
  return <section className="analysis-chart"><div className="analysis-chart-heading"><h3>{title}</h3><span>Saved results</span></div>
    <ReactECharts option={{ ...CHART_BASE, ...option }} notMerge style={{ height: 330, width: '100%' }} />
    {note && <p className="chart-note">{note}</p>}
  </section>;
}

function MetricTable({ rows, title, caption }: { rows: MetricRow[]; title: string; caption: string }) {
  return <section className="metric-table-section"><div className="analysis-chart-heading"><h3>{title}</h3><span>{caption}</span></div>
    <div className="table-scroll"><table className="metric-table"><thead><tr><th>Model</th><th>N</th><th>MAE</th><th>RMSE</th><th>Median</th><th>P95</th><th>Max</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={`${row.experiment ?? ''}-${row.method}`}><th><i className="legend-dot" style={{ background: MODEL_COLORS[row.method] ?? '#b8bbb7' }} /> {MODEL_LABELS[row.method] ?? row.method}</th>
        <td>{Number(row.N).toLocaleString()}</td>{(['MAE_norm', 'RMSE_norm', 'Median_norm', 'P95_norm', 'MAX_norm'] as const).map((field) => <td key={field}>{Number(row[field]).toFixed(3)}</td>)}</tr>)}</tbody></table></div>
    <p className="chart-note">Euclidean endpoint error, mm. Values are read from saved metrics, not recalculated in the browser.</p>
  </section>;
}

function barOption(rows: MetricRow[], field: 'RMSE_norm' | 'MAE_norm' | 'P95_norm' | 'MAX_norm'): EChartsOption {
  return { xAxis: { type: 'category', data: rows.map((row) => row.method), ...AXIS_STYLE },
    yAxis: { type: 'value', name: `${field.replace('_norm', '')} [mm]`, ...AXIS_STYLE },
    series: [{ type: 'bar', data: rows.map((row) => ({ value: Number(Number(row[field]).toFixed(3)), itemStyle: { color: MODEL_COLORS[row.method] ?? '#9eaaa9' } })), barMaxWidth: 42, label: { show: true, position: 'top', color: '#d9dcd8', formatter: '{c}' } }],
    dataZoom: rows.length > 10 ? [{ type: 'inside' }] : [], };
}

function DistributionCharts({ data, model }: { data: Distribution | null; model: string }) {
  if (!data) return <p className="empty-panel">Per-observation error distribution is unavailable.</p>;
  const series = data.series.filter((item) => item.model === 'PCC' || item.model === model);
  const cdf: EChartsOption = { xAxis: { type: 'value', name: 'Endpoint error [mm]', ...AXIS_STYLE }, yAxis: { type: 'value', name: 'Cumulative fraction', min: 0, max: 1, ...AXIS_STYLE },
    legend: { data: series.map((item) => item.model), textStyle: { color: '#b8bbb7' }, top: 0 },
    series: series.map((item) => ({ name: item.model, type: 'line', showSymbol: false, lineStyle: { width: 2.5, color: MODEL_COLORS[item.model] }, data: item.cdf_error_mm.map((x, index) => [x, item.cdf_probability[index]]) })) };
  const edges = data.histogram_edges_mm;
  const hist: EChartsOption = { xAxis: { type: 'category', name: 'Endpoint error [mm]', data: edges.slice(0, -1).map((value) => value.toFixed(1)), ...AXIS_STYLE, axisLabel: { interval: 4, color: '#b8bbb7' } },
    yAxis: { type: 'value', name: 'Test observations', ...AXIS_STYLE },
    legend: { data: series.map((item) => item.model), textStyle: { color: '#b8bbb7' }, top: 0 },
    series: series.map((item) => ({ name: item.model, type: 'bar', data: item.histogram_count, itemStyle: { color: MODEL_COLORS[item.model] }, barGap: '10%' })) };
  return <div className="analysis-grid"><Chart title="Cumulative error" option={cdf} note="Empirical CDF from saved per-row test errors." /><Chart title="Error histogram" option={hist} note="Shared 40-bin scale across methods; saved test split only." /></div>;
}

function SparseAndRegion({ summary }: { summary: Summary }) {
  const rows = summary.physical_v2;
  const sparse = ['random', 'sparse_2', 'sparse_5', 'sparse_10'];
  const methods = ['PCC', 'Linear', 'Ridge2', 'Ridge3', 'KNN', 'FFNN'];
  const sparseOption: EChartsOption = { xAxis: { type: 'category', data: ['Random', '0.2 mm', '0.5 mm', '1.0 mm'], ...AXIS_STYLE },
    yAxis: { type: 'value', name: 'RMSE [mm]', ...AXIS_STYLE }, legend: { data: methods, textStyle: { color: '#b8bbb7' }, top: 0 },
    series: methods.map((method) => ({ name: method, type: 'line', showSymbol: true, symbolSize: 8, lineStyle: { width: 2, color: MODEL_COLORS[method] }, itemStyle: { color: MODEL_COLORS[method] }, data: sparse.map((experiment) => { const row = rows.find((item) => item.experiment === experiment && item.method === method); return row ? Number(row.RMSE_norm) : null; }) })) };
  const regions = ['region_1', 'region_2', 'region_3'];
  const regionOption: EChartsOption = { xAxis: { type: 'category', data: regions.map((item) => item.replace('_', ' ')), ...AXIS_STYLE }, yAxis: { type: 'value', name: 'RMSE [mm]', ...AXIS_STYLE },
    legend: { data: methods, textStyle: { color: '#b8bbb7' }, top: 0 },
    series: methods.map((method) => ({ name: method, type: 'bar', itemStyle: { color: MODEL_COLORS[method] }, data: regions.map((experiment) => { const row = rows.find((item) => item.experiment === experiment && item.method === method); return row ? Number(row.RMSE_norm) : null; }) })) };
  return <div className="analysis-grid"><Chart title="Sparse actuator-grid testing" option={sparseOption} note="Random split and off-grid tests are distinct protocols; x-axis order is categorical, not a continuous grid-size axis." />
    <Chart title="Held-out actuation regions" option={regionOption} note="Each region excludes a different actuation subset from training." /></div>;
}

export function Analysis({ summary, metrics, distribution, experimentInfo, loading, error }: {
  summary: Summary | null; metrics: MetricRow[]; distribution: Distribution | null;
  experimentInfo: ExperimentInfo | null; loading: boolean; error: string | null;
}) {
  const state = useLabStore();
  const rows = metrics;
  return <main className="analysis-workspace">
    <div className="workspace-heading"><div><span className="eyebrow">PHASE 6 / SAVED VALIDATION</span><h1>Model analysis</h1><p>{experimentInfo?.name ?? state.experiment} · {experimentInfo?.protocol ?? 'Physical validation'} · endpoint errors in mm</p></div></div>
    <div className="analysis-tabs" role="tablist" aria-label="Analysis views">{TABS.map((tab) => <button key={tab.id} role="tab" aria-selected={state.analysisTab === tab.id} className={state.analysisTab === tab.id ? 'active' : ''} onClick={() => state.setAnalysisTab(tab.id)}>{tab.name}</button>)}</div>
    {error && <div className="error-banner" role="alert">{error}</div>}{loading && <div className="loading-line">Loading saved results…</div>}
    {state.analysisTab === 'overview' && <><div className="analysis-kpis">{['PCC', 'KNN', 'FFNN'].map((name) => { const row = rows.find((item) => item.method === name); return <div key={name}><span>{MODEL_LABELS[name]}</span><strong>{row ? Number(row.RMSE_norm).toFixed(3) : '—'}</strong><small>RMSE [mm]</small></div>; })}<div><span>Saved test rows</span><strong>{experimentInfo?.test_count?.toLocaleString() ?? '—'}</strong><small>{state.experiment}</small></div></div><Chart title="Endpoint accuracy" option={barOption(rows, 'RMSE_norm')} note="Phase 6 review v2. Identical held-out test rows per model within this protocol." /><MetricTable rows={rows} title="Protocol metrics" caption={experimentInfo?.name ?? ''} /></>}
    {state.analysisTab === 'accuracy' && <><div className="analysis-grid"><Chart title="Mean absolute error" option={barOption(rows, 'MAE_norm')} /><Chart title="95th percentile error" option={barOption(rows, 'P95_norm')} /></div><MetricTable rows={rows} title="All model metrics" caption={state.experiment} /></>}
    {state.analysisTab === 'distribution' && <DistributionCharts data={distribution} model={state.model} />}
    {state.analysisTab === 'generalization' && (summary ? <SparseAndRegion summary={summary} /> : <p className="empty-panel">Saved cross-protocol metrics unavailable.</p>)}
    {state.analysisTab === 'axes' && <Chart title="Per-axis RMSE" option={{ xAxis: { type: 'category', data: rows.map((row) => row.method), ...AXIS_STYLE }, yAxis: { type: 'value', name: 'RMSE [mm]', ...AXIS_STYLE }, legend: { data: ['X', 'Y', 'Z'], textStyle: { color: '#b8bbb7' } }, series: (['X', 'Y', 'Z'] as const).map((axis, index) => ({ name: axis, type: 'bar', itemStyle: { color: ['#c88d68', '#86b89b', '#799bc4'][index] }, data: rows.map((row) => Number(row[`RMSE_${axis}`] ?? 0)) })) }} note="Signed coordinate frame is assumed from the saved physical dataset; these are absolute axis-wise RMSE values." />}
    {state.analysisTab === 'comparison' && (summary?.paired_v1_v2.length ? <section className="metric-table-section"><div className="analysis-chart-heading"><h3>Phase 6 review v1 / v2</h3><span>Paired saved test rows</span></div><div className="table-scroll"><table className="metric-table"><thead><tr><th>Protocol</th><th>Model</th><th>N</th><th>Prior RMSE</th><th>Review v2 RMSE</th><th>Mean paired change</th></tr></thead><tbody>{summary.paired_v1_v2.filter((row) => row.experiment === state.experiment).map((row) => <tr key={`${row.experiment}-${row.method}`}><td>{String(row.experiment)}</td><th>{String(row.method)}</th><td>{Number(row.N).toLocaleString()}</td><td>{Number(row.old_RMSE_mm).toFixed(3)}</td><td>{Number(row.new_RMSE_mm).toFixed(3)}</td><td>{Number(row.mean_paired_error_change_mm).toFixed(3)}</td></tr>)}</tbody></table></div><p className="chart-note">Saved paired comparison. A model revision is not an independent experiment.</p></section> : <p className="empty-panel">Paired version comparison unavailable.</p>)}
  </main>;
}
