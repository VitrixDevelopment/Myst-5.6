import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Box, Boxes, Braces, Download, Loader2, Network, Orbit, Play, Waves } from 'lucide-react';
import { api } from './api';
import SceneCanvas from './SceneCanvas';
import VerificationPanel from './VerificationPanel';

const presetIcons = { wave: Waves, saddle: Box, reasoning: Network, transformer: Boxes, orbit: Orbit };
const customTemplate = {
  schema: 'myst.scene.v1', title: 'My validated scene', description: 'Edit the data, then run Python validation.',
  camera: { position: [5, 4, 6], target: [0, 0, 0] },
  objects: [
    { id: 'core', type: 'sphere', label: 'Core', radius: 1, color: '#9db4ff' },
    { id: 'ring', type: 'torus', label: 'Orbit', radius: 1.7, tube: 0.035, rotation: [1.1, 0.2, 0], color: '#7fd6a4' },
    { id: 'vector', type: 'arrow', label: 'Direction', direction: [1.8, 1.2, 0], color: '#e7b872' },
  ],
};

function fromChatReport(report) {
  if (!report?.scene) return null;
  return {
    valid: true, scene: report.scene, stats: report.scene_stats || {},
    checks: (report.checks || []).filter(check => check.id.startsWith('scene_')),
    warnings: report.warnings || [], duration_ms: report.duration_ms,
  };
}

function asVerification(report) {
  if (!report) return null;
  const summary = { passed: 0, failed: 0, unverified: 0, skipped: 0 };
  for (const check of report.checks || []) summary[check.status] = (summary[check.status] || 0) + 1;
  return {
    id: 'scene-lab', status: report.valid ? 'passed' : 'failed', intents: ['scene'],
    scope: report.valid
      ? 'Python validated the scene data and geometry. Rendering correctness and scientific interpretation still need review.'
      : 'Python rejected this scene. Fix the failed checks before rendering; no model-provided JavaScript is executed.',
    checks: report.checks || [], summary, behavioral_checks_run: !!report.valid,
    scene: report.scene, scene_stats: report.stats, warnings: report.warnings || [],
    tests: [], plan: [], duration_ms: report.duration_ms,
  };
}

export default function SceneLab({ initialReport }) {
  const [presets, setPresets] = useState([]);
  const [selected, setSelected] = useState('wave');
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [customMode, setCustomMode] = useState(false);
  const [customText, setCustomText] = useState(JSON.stringify(customTemplate, null, 2));
  const requestRef = useRef(0);
  const verification = useMemo(() => asVerification(report), [report]);

  const loadPreset = async identifier => {
    const request = ++requestRef.current;
    setLoading(true); setError(''); setSelected(identifier); setCustomMode(false);
    try {
      const result = await api(`/scenes/presets/${identifier}`);
      if (request === requestRef.current) setReport(result);
    } catch (cause) {
      if (request === requestRef.current) { setReport(null); setError(cause.message); }
    } finally {
      if (request === requestRef.current) setLoading(false);
    }
  };

  useEffect(() => {
    const request = ++requestRef.current;
    let active = true;
    api('/scenes/presets').then(items => { if (active) setPresets(items); }).catch(cause => { if (active) setError(cause.message); });
    const initial = fromChatReport(initialReport);
    if (initial) {
      setReport(initial); setSelected('custom'); setLoading(false);
    } else {
      api('/scenes/presets/wave').then(result => {
        if (active && request === requestRef.current) setReport(result);
      }).catch(cause => {
        if (active && request === requestRef.current) { setReport(null); setError(cause.message); }
      }).finally(() => { if (active && request === requestRef.current) setLoading(false); });
    }
    return () => { active = false; requestRef.current += 1; };
  }, [initialReport]);

  const validateCustom = async () => {
    const request = ++requestRef.current;
    setLoading(true); setError('');
    let payload;
    try { payload = JSON.parse(customText); }
    catch (cause) {
      if (request === requestRef.current) { setReport(null); setError(`Invalid JSON: ${cause.message}`); setLoading(false); }
      return;
    }
    try {
      const result = await api('/scenes/validate', { method: 'POST', body: JSON.stringify({ scene: payload }) });
      if (request === requestRef.current) { setReport(result); setSelected('custom'); }
    } catch (cause) {
      if (request === requestRef.current) { setReport(null); setError(cause.message); }
    } finally {
      if (request === requestRef.current) setLoading(false);
    }
  };

  const exportScene = () => {
    if (!report?.scene) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(report.scene, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a'); link.href = url;
    link.download = `myst-${(report.scene.title || 'scene').toLowerCase().replace(/[^a-z0-9]+/g, '-')}.json`;
    link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const scene = report?.scene;
  const stats = report?.stats || {};
  return <section className="page scene-lab-page">
    <div className="page-head"><div><div className="eyebrow"><Boxes size={14}/> PYTHON-VALIDATED WORKSPACE</div><h1>3D Reasoning Lab</h1><p>Turn logic, mathematics, and model architecture into interactive scenes. Every preset and custom request is checked by Python before rendering.</p></div><div className="row"><button className="secondary" onClick={exportScene} disabled={!scene}><Download size={15}/> Export JSON</button><button className={customMode ? 'primary' : 'secondary'} onClick={() => setCustomMode(value => !value)}><Braces size={15}/> Custom scene</button></div></div>
    {error && <div className="error-banner scene-lab-error"><span>{error}</span><button className="icon-btn tiny" onClick={() => setError('')}><AlertTriangle size={14}/></button></div>}
    <div className="lab-layout">
      <div className="scene-main-panel">
        <div className="scene-titlebar"><div><span className={`badge ${report?.valid ? 'badge-good' : 'badge-warn'}`}>{report?.valid ? '✓ Python validated' : 'Validation required'}</span><h2>{scene?.title || 'Scene validation'}</h2><p>{scene?.description || 'The renderer only receives data that passed schema and geometry checks.'}</p></div>{loading && <Loader2 size={19} className="spin"/>}</div>
        <div className="scene-viewport">
          {scene ? <SceneCanvas report={report}/> : <div className="scene-fallback"><AlertTriangle size={32}/><strong>No valid geometry to render</strong><span>Choose a preset or fix the custom JSON checks.</span></div>}
        </div>
        <div className={`scene-stat-grid ${stats.graph_nodes ? 'has-graph' : ''}`}>
          <div><span>Objects</span><strong>{stats.objects ?? '—'}</strong></div>
          <div><span>Vertices</span><strong>{stats.vertices?.toLocaleString() ?? '—'}</strong></div>
          <div><span>Triangles</span><strong>{stats.triangles?.toLocaleString() ?? '—'}</strong></div>
          {!!stats.graph_nodes && <div><span>Graph nodes</span><strong>{stats.graph_nodes.toLocaleString()}</strong></div>}
          {!!stats.graph_nodes && <div><span>Graph edges</span><strong>{stats.graph_edges.toLocaleString()}</strong></div>}
          <div><span>Python time</span><strong>{report?.duration_ms == null ? '—' : `${report.duration_ms.toFixed(1)} ms`}</strong></div>
        </div>
      </div>
      <aside className="lab-sidebar">
        <div className="panel preset-panel"><div className="panel-head"><h2>Scene presets</h2><span className="small muted">No model needed</span></div><div className="preset-list">{presets.map(preset => {
          const Icon = presetIcons[preset.id] || Box;
          return <button type="button" key={preset.id} className={`preset-button ${selected === preset.id && !customMode ? 'active' : ''}`} onClick={() => loadPreset(preset.id)} disabled={loading} title={preset.description}><Icon size={17}/><span><strong>{preset.title}</strong><small>{preset.description}</small></span><Play size={13}/></button>;
        })}</div></div>
        {customMode && <div className="panel custom-scene-panel"><div className="panel-head"><h2>Custom scene JSON</h2><span className="badge badge-quiet">data only</span></div><p className="small muted">Use primitives, graphs, meshes, or safe surface expressions. Unknown fields and non-finite geometry are rejected.</p><textarea className="scene-json-editor" value={customText} onChange={event => setCustomText(event.target.value)} spellCheck={false} rows={16}/><button type="button" className="primary full-width" onClick={validateCustom} disabled={loading}>{loading ? <Loader2 size={15} className="spin"/> : <Play size={15}/>} Validate with Python</button></div>}
        <VerificationPanel report={verification} defaultOpen title="Scene checks"/>
        <div className="lab-security-note"><ShieldIcon/><span><strong>Data-only rendering</strong>Model output never becomes executable JavaScript. Scene expressions are evaluated by a restricted Python AST.</span></div>
      </aside>
    </div>
  </section>;
}

function ShieldIcon() {
  return <span className="lab-shield">✓</span>;
}
