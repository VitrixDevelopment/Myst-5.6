import React, { useCallback, useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Activity, ArrowUp, BookOpen, BrainCircuit, Check, ChevronDown, Code2, Copy,
  Cpu, Database, Gauge, HardDrive, Layers3, Loader2, MessageSquare, MoreHorizontal,
  Pause, Play, Plus, RefreshCw, Settings, ShieldCheck, Sparkles, Square, Trash2, X, Zap,
} from 'lucide-react';
import { api, streamChat } from './api';

const cx = (...parts) => parts.filter(Boolean).join(' ');
const fmt = (n) => n == null ? '—' : Number(n).toLocaleString();
const pct = (n) => n == null ? '—' : `${(n * 100).toFixed(1)}%`;

function Logo({ size = 28 }) {
  return <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M6 24V8l10 10L26 8v16" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round"/>
    <circle cx="16" cy="18" r="2.4" fill="currentColor"/>
  </svg>;
}

function Badge({ children, tone = 'neutral' }) {
  return <span className={cx('badge', `badge-${tone}`)}>{children}</span>;
}

function Modal({ title, children, onClose, wide = false }) {
  return <div className="modal-backdrop" onMouseDown={onClose}>
    <div className={cx('modal', wide && 'modal-wide')} onMouseDown={e => e.stopPropagation()} role="dialog" aria-modal="true" aria-label={title}>
      <div className="modal-head"><h2>{title}</h2><button className="icon-btn" onClick={onClose} aria-label="Close"><X size={18}/></button></div>
      {children}
    </div>
  </div>;
}

function CodeBlock({ children, className }) {
  const [copied, setCopied] = useState(false);
  const text = String(children).replace(/\n$/, '');
  const isBlock = /language-/.test(className || '') || text.includes('\n');
  if (!isBlock) return <code className={className}>{children}</code>;
  const language = /language-(\w+)/.exec(className || '')?.[1] || 'text';
  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true); setTimeout(() => setCopied(false), 1400);
  };
  return <div className="codeblock">
    <div className="codeblock-head"><span>{language}</span><button onClick={copy}>{copied ? <Check size={14}/> : <Copy size={14}/>} {copied ? 'Copied' : 'Copy'}</button></div>
    <pre><code>{text}</code></pre>
  </div>;
}

function Message({ message }) {
  const isUser = message.role === 'user';
  return <div className={cx('message', isUser && 'message-user')}>
    <div className={cx('avatar', isUser ? 'avatar-user' : 'avatar-myst')}>{isUser ? 'Y' : <Logo size={18}/>}</div>
    <div className="message-body">
      <div className="message-meta"><strong>{isUser ? 'You' : 'Myst'}</strong>{message.metrics?.tokens_per_second != null && <span>{message.metrics.tokens_per_second.toFixed(1)} tok/s</span>}</div>
      {isUser ? <p className="user-text">{message.content}</p> :
        <div className="markdown"><ReactMarkdown remarkPlugins={[remarkGfm]} components={{ code: CodeBlock }}>{message.content || '…'}</ReactMarkdown></div>}
    </div>
  </div>;
}

const STARTERS = [
  { icon: Code2, title: 'Write and explain code', text: 'Implement a debounce function in TypeScript and explain the trade-offs.' },
  { icon: BrainCircuit, title: 'Reason through a problem', text: 'A tank fills in 6 hours and drains in 9 hours. How long to fill if both are open?' },
  { icon: BookOpen, title: 'Understand a concept', text: 'Explain grouped-query attention and why it helps small local models.' },
];

export default function App() {
  const [page, setPage] = useState('chat');
  const [model, setModel] = useState({ loaded: false });
  const [system, setSystem] = useState({});
  const [conversations, setConversations] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [showModel, setShowModel] = useState(false);
  const [jobs, setJobs] = useState([]);
  const [evaluations, setEvaluations] = useState([]);
  const [settings, setSettings] = useState({});
  const [showJob, setShowJob] = useState(false);
  const abortRef = useRef(null);
  const bottomRef = useRef(null);

  const refresh = useCallback(async () => {
    const [m, s, c, j, e, st] = await Promise.all([
      api('/model'), api('/system'), api('/conversations'), api('/jobs'), api('/evaluations'), api('/settings'),
    ]);
    setModel(m); setSystem(s); setConversations(c); setJobs(j); setEvaluations(e); setSettings(st);
  }, []);

  useEffect(() => { refresh().catch(e => setError(e.message)); }, [refresh]);
  useEffect(() => {
    const timer = setInterval(() => { api('/system').then(setSystem).catch(() => {}); api('/jobs').then(setJobs).catch(() => {}); }, 4000);
    return () => clearInterval(timer);
  }, []);
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, busy]);

  const openConversation = async (id) => {
    const c = await api(`/conversations/${id}`);
    setActiveId(id); setMessages(c.messages); setPage('chat'); setError('');
  };
  const newChat = async () => {
    const c = await api('/conversations', { method: 'POST', body: JSON.stringify({ title: 'New chat' }) });
    await refresh(); setActiveId(c.id); setMessages([]); setPage('chat');
  };
  const deleteChat = async (id, e) => {
    e.stopPropagation();
    await api(`/conversations/${id}`, { method: 'DELETE' });
    if (activeId === id) { setActiveId(null); setMessages([]); }
    refresh();
  };

  const send = async (text = input) => {
    text = text.trim();
    if (!text || busy) return;
    if (!model.loaded) { setShowModel(true); return; }
    setError(''); setInput(''); setBusy(true);
    let id = activeId;
    try {
      if (!id) {
        const c = await api('/conversations', { method: 'POST', body: JSON.stringify({ title: 'New chat' }) });
        id = c.id; setActiveId(id);
      }
      setMessages(prev => [...prev, { role: 'user', content: text }, { role: 'assistant', content: '', streaming: true }]);
      abortRef.current = new AbortController();
      await streamChat({ conversation_id: id, content: text }, event => {
        if (event.event === 'token') {
          setMessages(prev => {
            const next = [...prev]; const last = { ...next[next.length - 1] };
            last.content = event.replace ? event.text : last.content + event.text;
            next[next.length - 1] = last; return next;
          });
        } else if (event.event === 'done') {
          setMessages(prev => {
            const next = [...prev]; const last = { ...next[next.length - 1] };
            last.content = event.text; last.streaming = false; last.metrics = event;
            next[next.length - 1] = last; return next;
          });
        } else if (event.event === 'error') setError(event.detail);
      }, abortRef.current.signal);
      refresh();
    } catch (e) {
      if (e.name !== 'AbortError') setError(e.message);
    } finally {
      setBusy(false); setMessages(prev => prev.map(m => ({ ...m, streaming: false })));
    }
  };
  const stop = async () => { abortRef.current?.abort(); await api('/chat/stop', { method: 'POST' }).catch(() => {}); setBusy(false); };

  const nav = [
    { id: 'chat', label: 'Chat', icon: MessageSquare },
    { id: 'training', label: 'Training', icon: Activity },
    { id: 'evaluations', label: 'Evaluations', icon: Gauge },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  return <div className="app">
    <aside className="sidebar">
      <div className="brand"><Logo/><span>Myst</span><Badge tone="quiet">local</Badge></div>
      <button className="new-chat" onClick={newChat}><Plus size={17}/> New chat</button>
      <nav className="nav">{nav.map(item => <button key={item.id} className={cx('nav-item', page === item.id && 'active')} onClick={() => setPage(item.id)}>
        <item.icon size={17}/><span>{item.label}</span>{item.id === 'training' && jobs.some(j => j.status === 'running') && <span className="dot"/>}
      </button>)}</nav>
      <div className="sidebar-label">Conversations</div>
      <div className="conversation-list">{conversations.length === 0 ? <p className="muted small">No conversations yet.</p> : conversations.map(c =>
        <div key={c.id} className={cx('conversation', activeId === c.id && 'active')} onClick={() => openConversation(c.id)}>
          <MessageSquare size={14}/><span>{c.title}</span><button className="icon-btn tiny" onClick={e => deleteChat(c.id, e)} aria-label="Delete conversation"><Trash2 size={13}/></button>
        </div>)}</div>
      <div className="sidebar-footer">
        <div className="device"><Cpu size={16}/><div><strong>{system.gpu_name || (system.torch_installed ? 'CPU device' : 'Runtime not installed')}</strong><span>{system.cuda ? `${fmt(system.vram_free_gb)} GB VRAM free` : system.torch_installed ? `${fmt(system.ram_available_gb)} GB RAM available` : 'Install PyTorch to begin'}</span></div></div>
        <div className="privacy"><ShieldCheck size={13}/> On-device · no telemetry</div>
      </div>
    </aside>

    <main className="main">
      <header className="topbar">
        <button className="model-selector" onClick={() => setShowModel(true)}>
          <span className={cx('status-dot', model.loaded && 'online')}/>
          <span>{model.loaded ? 'Myst' : 'No model loaded'}</span>
          {model.loaded && <Badge tone={model.status === 'untrained' ? 'warn' : 'quiet'}>{model.status}</Badge>}
          <ChevronDown size={15}/>
        </button>
        <div className="topbar-right"><Badge tone="quiet"><HardDrive size={12}/> {model.loaded ? `${model.quantization} · ${model.device}` : 'offline-first'}</Badge><button className="icon-btn" onClick={() => refresh()} aria-label="Refresh"><RefreshCw size={16}/></button></div>
      </header>

      {error && <div className="error-banner"><span>{error}</span><button className="icon-btn tiny" onClick={() => setError('')}><X size={14}/></button></div>}

      {page === 'chat' && <section className="chat-page">
        <div className="chat-scroll">
          {messages.length === 0 ? <div className="welcome">
            <div className="welcome-mark"><Logo size={44}/></div>
            <h1>A quiet mind for code<br/>and reasoning.</h1>
            <p>Myst runs on your device. Load a checkpoint to start a private, local conversation.</p>
            {!model.loaded && <button className="primary" onClick={() => setShowModel(true)}><Layers3 size={16}/> Set up model</button>}
            {model.warning && <div className="warning-note">{model.warning}</div>}
            <div className="starters">{STARTERS.map(s => <button key={s.title} className="starter" onClick={() => send(s.text)} disabled={!model.loaded || busy}>
              <s.icon size={18}/><strong>{s.title}</strong><span>{s.text}</span>
            </button>)}</div>
          </div> : <div className="messages">{messages.map((m, i) => <Message key={i} message={m}/>)}{busy && <div className="thinking"><Loader2 size={15} className="spin"/> Thinking locally…</div>}<div ref={bottomRef}/></div>}
        </div>
        <div className="composer-wrap">
          {model.warning && messages.length > 0 && <div className="warning-note compact">{model.warning}</div>}
          <form className="composer" onSubmit={e => { e.preventDefault(); send(); }}>
            <textarea value={input} onChange={e => setInput(e.target.value)} placeholder={model.loaded ? 'Ask Myst about code, logic, or an idea…' : 'Load a model to start chatting…'} rows={1}
              onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } }} disabled={!model.loaded || busy}/>
            <div className="composer-bottom"><span><ShieldCheck size={13}/> Stays on this device</span>
              {busy ? <button type="button" className="send stop" onClick={stop} aria-label="Stop"><Square size={15}/></button> :
                <button type="submit" className="send" disabled={!input.trim() || !model.loaded} aria-label="Send"><ArrowUp size={17}/></button>}
            </div>
          </form>
          <p className="footnote">Myst can make mistakes. Verify important code and reasoning. Model output never executes automatically.</p>
        </div>
      </section>}

      {page === 'training' && <TrainingPage jobs={jobs} system={system} settings={settings} onNew={() => setShowJob(true)} onRefresh={refresh}/>}
      {page === 'evaluations' && <EvaluationsPage evaluations={evaluations} onRefresh={refresh}/>}
      {page === 'settings' && <SettingsPage settings={settings} setSettings={setSettings} system={system}/>}
    </main>

    {showModel && <ModelModal model={model} onClose={() => setShowModel(false)} onLoaded={m => { setModel(m); setShowModel(false); refresh(); }}/>}
    {showJob && <JobModal onClose={() => setShowJob(false)} onCreated={() => { setShowJob(false); setPage('training'); refresh(); }}/>}
  </div>;
}

function ModelModal({ model, onClose, onLoaded }) {
  const [path, setPath] = useState(model.path || '');
  const [device, setDevice] = useState('auto');
  const [quantization, setQuantization] = useState('auto');
  const [attention, setAttention] = useState('sdpa');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const load = async () => {
    setLoading(true); setError('');
    try { onLoaded(await api('/model/load', { method: 'POST', body: JSON.stringify({ path, device, quantization, attention }) })); }
    catch (e) { setError(e.message); } finally { setLoading(false); }
  };
  return <Modal title="Model setup" onClose={onClose}>
    <p className="muted">Load a local Myst checkpoint directory containing <code>config.json</code>, <code>model.safetensors</code> and tokenizer files. No weights are downloaded automatically.</p>
    <label>Checkpoint directory<input value={path} onChange={e => setPath(e.target.value)} placeholder="C:\\Models\\myst-1b\\best"/></label>
    <div className="grid-3">
      <label>Device<select value={device} onChange={e => setDevice(e.target.value)}><option value="auto">Auto</option><option value="cuda">CUDA</option><option value="cpu">CPU</option></select></label>
      <label>Precision<select value={quantization} onChange={e => setQuantization(e.target.value)}><option value="auto">Auto</option><option value="4bit">4-bit CUDA</option><option value="int8">Int8 CPU</option><option value="none">Unquantized</option></select></label>
      <label>Attention<select value={attention} onChange={e => setAttention(e.target.value)}><option value="sdpa">PyTorch SDPA</option><option value="flash_attention_2">FlashAttention-2</option></select></label>
    </div>
    <div className="info-note"><ShieldCheck size={16}/><span>FlashAttention-2 and 4-bit loading require compatible NVIDIA hardware and optional packages. The app reports missing dependencies instead of pretending they are active.</span></div>
    {error && <div className="error-note">{error}</div>}
    <div className="modal-actions"><button className="secondary" onClick={onClose}>Cancel</button><button className="primary" onClick={load} disabled={!path || loading}>{loading ? <Loader2 size={16} className="spin"/> : <Layers3 size={16}/>} Load model</button></div>
  </Modal>;
}

function TrainingPage({ jobs, system, settings, onNew, onRefresh }) {
  const control = async (id, action) => { await api(`/jobs/${id}/control`, { method: 'POST', body: JSON.stringify({ action }) }); onRefresh(); };
  return <section className="page">
    <div className="page-head"><div><h1>Training</h1><p>From-scratch pretraining and adapter tuning, with checkpoints and heldout evaluation.</p></div><button className="primary" onClick={onNew}><Plus size={16}/> New job</button></div>
    <div className="stat-grid">
      <Stat icon={Cpu} label="Device" value={system.gpu_name || 'CPU'} detail={system.cuda ? `${fmt(system.vram_total_gb)} GB VRAM` : `${fmt(system.ram_total_gb)} GB RAM`}/>
      <Stat icon={Zap} label="FlashAttention-2" value={system.flash_attention_2 ? 'Available' : 'Not active'} detail="Explicit CUDA backend"/>
      <Stat icon={Database} label="Auto-training" value={settings.auto_train ? 'Enabled' : 'Off'} detail={settings.auto_train ? `Idle ≥ ${settings.idle_minutes} min` : 'Requires explicit consent'}/>
      <Stat icon={Activity} label="Queue" value={jobs.filter(j => ['queued', 'running', 'paused'].includes(j.status)).length} detail="One model operation at a time"/>
    </div>
    <div className="panel"><div className="panel-head"><h2>Jobs</h2><button className="icon-btn" onClick={onRefresh}><RefreshCw size={15}/></button></div>
      {jobs.length === 0 ? <Empty icon={Activity} title="No training jobs" text="Prepare a licensed curriculum, then start pretraining or QLoRA/Unsloth instruction tuning."/> :
        <div className="job-list">{jobs.map(job => <div className="job" key={job.id}>
          <div className="job-top"><div><strong>{job.name}</strong><span className="muted small">{job.config.backend} · {job.config.mode} · {job.source}</span></div><Badge tone={job.status === 'completed' ? 'good' : job.status === 'failed' ? 'warn' : 'quiet'}>{job.status}</Badge></div>
          {job.progress && <div className="progress"><div style={{ width: `${Math.min(100, 100 * job.progress.step / job.progress.max_steps)}%` }}/></div>}
          <div className="job-meta">{job.progress ? <span>Step {fmt(job.progress.step)} / {fmt(job.progress.max_steps)} · loss {job.progress.loss?.toFixed(4)}</span> : <span>{new Date(job.created * 1000).toLocaleString()}</span>}
            <div className="job-actions">{job.status === 'running' && <button className="icon-btn" onClick={() => control(job.id, 'pause')} title="Pause"><Pause size={15}/></button>}{job.status === 'paused' && <button className="icon-btn" onClick={() => control(job.id, 'resume')} title="Resume"><Play size={15}/></button>}{['queued', 'running', 'paused'].includes(job.status) && <button className="icon-btn" onClick={() => control(job.id, 'cancel')} title="Cancel"><Square size={15}/></button>}</div></div>
          {job.error && <div className="error-note">{job.error}</div>}
          {job.result?.best_checkpoint && <div className="small muted">Best checkpoint: <code>{job.result.best_checkpoint}</code></div>}
        </div>)}</div>}
    </div>
  </section>;
}

function Stat({ icon: Icon, label, value, detail }) {
  return <div className="stat"><Icon size={18}/><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>;
}
function Empty({ icon: Icon, title, text }) {
  return <div className="empty"><Icon size={28}/><h3>{title}</h3><p>{text}</p></div>;
}

function EvaluationsPage({ evaluations, onRefresh }) {
  const [show, setShow] = useState(false);
  return <section className="page">
    <div className="page-head"><div><h1>Evaluations</h1><p>Measured results only. No bundled or estimated benchmark claims.</p></div><div className="row"><button className="icon-btn" onClick={onRefresh}><RefreshCw size={15}/></button><button className="primary" onClick={() => setShow(true)}><Plus size={16}/> Run evaluation</button></div></div>
    <div className="panel">{evaluations.length === 0 ? <Empty icon={Gauge} title="No measurements yet" text="Run GSM8K, exact-match, or heldout loss evaluation against a local checkpoint."/> :
      <table className="table"><thead><tr><th>Task</th><th>Status</th><th>Accuracy</th><th>Loss</th><th>Scored</th><th>Date</th></tr></thead><tbody>{evaluations.map(e => <tr key={e.id}><td>{e.task || e.request?.task}</td><td><Badge tone={e.status === 'completed' ? 'good' : e.status === 'failed' ? 'warn' : 'quiet'}>{e.status}</Badge></td><td>{pct(e.accuracy)}</td><td>{e.loss?.toFixed(4) ?? '—'}</td><td>{fmt(e.scored ?? e.request?.limit)}</td><td>{e.created ? new Date(e.created * 1000).toLocaleDateString() : '—'}</td></tr>)}</tbody></table>}</div>
    {show && <EvaluationModal onClose={() => setShow(false)} onDone={() => { setShow(false); onRefresh(); }}/>}
  </section>;
}

function EvaluationModal({ onClose, onDone }) {
  const [form, setForm] = useState({ checkpoint: '', dataset: '', task: 'gsm8k', limit: 100, max_new_tokens: 512 });
  const [error, setError] = useState(''); const [busy, setBusy] = useState(false);
  const submit = async () => { setBusy(true); setError(''); try { await api('/evaluations', { method: 'POST', body: JSON.stringify({ ...form, limit: Number(form.limit), max_new_tokens: Number(form.max_new_tokens) }) }); onDone(); } catch (e) { setError(e.message); } finally { setBusy(false); } };
  return <Modal title="Run evaluation" onClose={onClose}>
    <label>Checkpoint directory<input value={form.checkpoint} onChange={e => setForm({ ...form, checkpoint: e.target.value })}/></label>
    <label>Dataset JSONL<input value={form.dataset} onChange={e => setForm({ ...form, dataset: e.target.value })}/></label>
    <div className="grid-3"><label>Task<select value={form.task} onChange={e => setForm({ ...form, task: e.target.value })}><option value="gsm8k">GSM8K</option><option value="exact">Exact match</option><option value="loss">Heldout loss</option></select></label><label>Examples<input type="number" value={form.limit} onChange={e => setForm({ ...form, limit: e.target.value })}/></label><label>Max tokens<input type="number" value={form.max_new_tokens} onChange={e => setForm({ ...form, max_new_tokens: e.target.value })}/></label></div>
    {error && <div className="error-note">{error}</div>}
    <div className="modal-actions"><button className="secondary" onClick={onClose}>Cancel</button><button className="primary" onClick={submit} disabled={busy || !form.checkpoint || !form.dataset}>{busy ? <Loader2 size={16} className="spin"/> : <Gauge size={16}/>} Start</button></div>
  </Modal>;
}

function SettingsPage({ settings, setSettings, system }) {
  const [saved, setSaved] = useState(false);
  const update = (key, value) => setSettings(prev => ({ ...prev, [key]: value }));
  const save = async () => { await api('/settings', { method: 'PUT', body: JSON.stringify(settings) }); setSaved(true); setTimeout(() => setSaved(false), 1500); };
  return <section className="page narrow">
    <div className="page-head"><div><h1>Settings</h1><p>Local behavior, generation defaults, and guarded automatic training.</p></div><button className="primary" onClick={save}>{saved ? <Check size={16}/> : <Settings size={16}/>} {saved ? 'Saved' : 'Save'}</button></div>
    <div className="panel"><h2>Generation</h2>
      <label>System prompt<textarea rows={3} value={settings.system_prompt || ''} onChange={e => update('system_prompt', e.target.value)}/></label>
      <div className="grid-3"><label>Temperature<input type="number" step="0.1" min="0" max="2" value={settings.temperature ?? 0.6} onChange={e => update('temperature', Number(e.target.value))}/></label><label>Top-p<input type="number" step="0.05" min="0.05" max="1" value={settings.top_p ?? 0.9} onChange={e => update('top_p', Number(e.target.value))}/></label><label>Max new tokens<input type="number" min="1" max="4096" value={settings.max_new_tokens ?? 512} onChange={e => update('max_new_tokens', Number(e.target.value))}/></label></div>
    </div>
    <div className="panel"><h2>Automatic training</h2><p className="muted">Off by default. When enabled, Myst only trains from the prepared local recipe you choose, while the device is idle and resources are available. It never silently downloads a curriculum.</p>
      <Toggle label="Enable auto-training" checked={!!settings.auto_train} onChange={v => update('auto_train', v)}/>
      <Toggle label="I consent to background training on this device" checked={!!settings.auto_train_consent} onChange={v => update('auto_train_consent', v)}/>
      <label>Training recipe JSON<input value={settings.auto_train_config || ''} onChange={e => update('auto_train_config', e.target.value)} placeholder="C:\\Myst\\recipes\\auto.json"/></label>
      <div className="grid-3"><label>Idle minutes<input type="number" min="1" value={settings.idle_minutes ?? 10} onChange={e => update('idle_minutes', Number(e.target.value))}/></label><label>Min free VRAM (GB)<input type="number" min="1" value={settings.min_free_vram_gb ?? 10} onChange={e => update('min_free_vram_gb', Number(e.target.value))}/></label><label>Check interval (hours)<input type="number" min="1" value={settings.auto_train_interval_hours ?? 24} onChange={e => update('auto_train_interval_hours', Number(e.target.value))}/></label></div>
      <Toggle label="Require AC power" checked={settings.require_ac !== false} onChange={v => update('require_ac', v)}/>
      <div className="info-note"><ShieldCheck size={16}/><span>Checkpoints are candidates. Review heldout evaluation before promoting a model. Windows idle detection is used; other platforms do not auto-start.</span></div>
    </div>
    <div className="panel"><h2>Runtime</h2><pre className="system-json">{JSON.stringify(system, null, 2)}</pre></div>
  </section>;
}

function Toggle({ label, checked, onChange }) {
  return <label className="toggle-row"><span>{label}</span><button type="button" role="switch" aria-checked={checked} className={cx('toggle', checked && 'on')} onClick={() => onChange(!checked)}><span/></button></label>;
}

const DEFAULT_JOB = {
  train_files: ['data/processed/train.bin'], eval_files: ['data/processed/eval.bin'],
  output_dir: 'runs/myst-1b', mode: 'pretrain', backend: 'native', tokenizer_dir: 'data/tokenizer',
  preset: '1b', sequence_length: 2048, max_steps: 1000, micro_batch_size: 1,
  gradient_accumulation_steps: 8, learning_rate: 0.0003, warmup_steps: 100,
  save_every: 100, eval_every: 100, device: 'auto', precision: 'auto', gradient_checkpointing: true,
};

function JobModal({ onClose, onCreated }) {
  const [text, setText] = useState(JSON.stringify(DEFAULT_JOB, null, 2));
  const [error, setError] = useState(''); const [busy, setBusy] = useState(false);
  const submit = async () => { setBusy(true); setError(''); try { const config = JSON.parse(text); await api('/jobs', { method: 'POST', body: JSON.stringify({ config }) }); onCreated(); } catch (e) { setError(e.message); } finally { setBusy(false); } };
  return <Modal title="New training job" onClose={onClose} wide>
    <p className="muted">Edit the recipe JSON. Use <code>backend: "qlora"</code> or <code>"unsloth"</code> with a <code>base_checkpoint</code> for adapter tuning. Paths must already exist.</p>
    <textarea className="json-editor" rows={18} value={text} onChange={e => setText(e.target.value)} spellCheck={false}/>
    {error && <div className="error-note">{error}</div>}
    <div className="modal-actions"><button className="secondary" onClick={onClose}>Cancel</button><button className="primary" onClick={submit} disabled={busy}>{busy ? <Loader2 size={16} className="spin"/> : <Play size={16}/>} Queue job</button></div>
  </Modal>;
}
