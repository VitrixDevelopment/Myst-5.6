import React, { useCallback, useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Activity, AlertTriangle, ArrowUp, BookOpen, BrainCircuit, Boxes, Check, CheckCircle2,
  ChevronDown, Cloud, Code2, Copy, Cpu, Database, Eye, EyeOff, FlaskConical, Gauge,
  Globe2, HardDrive, Info, KeyRound, Layers3, Loader2, Maximize2, MessageSquare, Minus,
  Pause, Play, PlugZap, Plus, RefreshCw, Settings, ShieldCheck, Sparkles, Square, Trash2,
  Wrench, X, Zap,
} from 'lucide-react';
import { accumulateToken, api, streamChat, stripWorkbenchBlocks } from './api';
import SceneCanvas from './SceneCanvas';
import SceneLab from './SceneLab';
import VerificationPanel from './VerificationPanel';

const cx = (...parts) => parts.filter(Boolean).join(' ');
const fmt = n => n == null ? '—' : Number(n).toLocaleString();
const pct = n => n == null ? '—' : `${(n * 100).toFixed(1)}%`;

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
  useEffect(() => {
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const keydown = event => { if (event.key === 'Escape') onClose(); };
    document.addEventListener('keydown', keydown);
    return () => { document.body.style.overflow = previous; document.removeEventListener('keydown', keydown); };
  }, [onClose]);
  return <div className="modal-backdrop" onMouseDown={onClose}>
    <div className={cx('modal', wide && 'modal-wide')} onMouseDown={event => event.stopPropagation()} role="dialog" aria-modal="true" aria-label={title}>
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
    try {
      await navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1400);
    } catch { setCopied(false); }
  };
  return <div className="codeblock">
    <div className="codeblock-head"><span>{language}</span><button onClick={copy}>{copied ? <Check size={14}/> : <Copy size={14}/>} {copied ? 'Copied' : 'Copy'}</button></div>
    <pre><code>{text}</code></pre>
  </div>;
}

function ToolTrace({ events = [], results = [], active = false }) {
  const items = events.length ? events : results.map((result, index) => ({
    type: 'result', id: result.tool_call_id || index, name: result.name,
    status: result.status, result,
  }));
  if (!items.length) return null;
  return <div className={cx('tool-trace', active && 'tool-trace-active')} aria-live="polite">
    <div className="tool-trace-head"><Wrench size={13}/><span>Automatic tool activity</span><span className="tool-live-dot"/></div>
    <div className="tool-trace-list">{items.slice(-8).map((item, index) => <div className="tool-trace-item" key={`${item.id || item.type}-${index}`}>
      <span className={cx('tool-status-icon', `tool-${item.status || 'running'}`)}>
        {item.status === 'passed' ? <CheckCircle2 size={13}/> : item.status === 'failed' ? <AlertTriangle size={13}/> : <Loader2 size={13} className={item.status ? '' : 'spin'}/>}
      </span>
      <div><strong>{item.name || (item.type === 'round' ? `Model step ${(item.round ?? 0) + 1}` : 'Tool step')}</strong>
        <span>{item.type === 'round' ? `${item.tools_offered ?? 0} tools offered` : item.status || 'Waiting for result'}</span>
        {item.result && <pre>{JSON.stringify(item.result, null, 2).slice(0, 1800)}</pre>}
      </div>
    </div>)}</div>
  </div>;
}

function Message({ message, phase, onOpenScene, toolActivity = [] }) {
  const isUser = message.role === 'user';
  const content = isUser ? message.content : stripWorkbenchBlocks(message.content);
  const report = message.metrics?.verification;
  return <div className={cx('message', isUser && 'message-user')}>
    <div className={cx('avatar', isUser ? 'avatar-user' : 'avatar-myst')}>{isUser ? 'Y' : <Logo size={18}/>}</div>
    <div className="message-body">
      <div className="message-meta"><strong>{isUser ? 'You' : 'Myst'}</strong>{message.metrics?.tokens_per_second != null && <span>{message.metrics.tokens_per_second.toFixed(1)} tok/s</span>}{message.streaming && <span className="message-phase">{phase === 'verifying' ? 'Running verification…' : phase === 'tools' ? 'Running approved tools…' : phase === 'stopping' ? 'Stopping safely…' : 'Working through each step…'}</span>}</div>
      {isUser ? <p className="user-text">{content}</p> : <div className="markdown"><ReactMarkdown remarkPlugins={[remarkGfm]} components={{ code: CodeBlock }}>{content || (message.streaming ? '…' : '')}</ReactMarkdown></div>}
      {message.streaming && <div className="thinking">{phase === 'verifying' ? <FlaskConical size={14}/> : phase === 'tools' ? <Wrench size={14}/> : <Loader2 size={14} className="spin"/>}{phase === 'verifying' ? 'Checking the final response before marking it complete.' : phase === 'tools' ? 'Validated tool results are returned to the model automatically.' : 'Each model step is streamed; tool schemas travel with every step.'}</div>}
      {!isUser && <ToolTrace events={message.streaming ? toolActivity : []} results={message.metrics?.tool_results || []} active={message.streaming}/>}
      {message.metrics?.warning && <div className="warning-note compact">{message.metrics.warning}</div>}
      {!message.streaming && report && <VerificationPanel report={report} onOpenScene={onOpenScene}/>}
      {message.metrics?.partial && <div className="error-note">This is a partial response: {message.metrics.error}</div>}
    </div>
  </div>;
}

const STARTERS = [
  { icon: Code2, title: 'Test a function', text: 'Write a Python function that debounces calls and include test_* functions for normal and edge cases.', mode: 'code' },
  { icon: BrainCircuit, title: 'Check the arithmetic', text: 'A tank fills in 6 hours and drains in 9 hours. Solve it with an independent arithmetic check.', mode: 'reasoning' },
  { icon: Boxes, title: 'Build a scene', text: 'Visualize a damped radial wave as a 3D surface with a concise explanation.', mode: 'scene' },
  { icon: BookOpen, title: 'Explain a concept', text: 'Explain grouped-query attention and why it helps small local models.', mode: 'auto' },
];
const MODES = [
  { id: 'auto', label: 'Auto', icon: Sparkles },
  { id: 'reasoning', label: 'Reasoning', icon: BrainCircuit },
  { id: 'code', label: 'Code + tests', icon: Code2 },
  { id: 'scene', label: '3D scene', icon: Boxes },
];

function WindowControls() {
  const [available, setAvailable] = useState(false);
  useEffect(() => {
    let mounted = true;
    const detect = () => {
      if (mounted) setAvailable(typeof window !== 'undefined' && !!window.pywebview?.api);
    };
    detect();
    const timer = setInterval(detect, 500);
    return () => { mounted = false; clearInterval(timer); };
  }, []);
  if (!available) return null;
  const call = method => {
    try { window.pywebview.api[method]()?.catch?.(() => {}); } catch { /* Native bridge is unavailable during shutdown. */ }
  };
  return <div className="window-controls" aria-label="Window controls">
    <button onClick={() => call('minimize')} aria-label="Minimize"><Minus size={14}/></button>
    <button onClick={() => call('toggle_maximize')} aria-label="Maximize or restore"><Maximize2 size={13}/></button>
    <button className="window-close" onClick={() => call('close')} aria-label="Close"><X size={14}/></button>
  </div>;
}

export default function App() {
  const [page, setPage] = useState('chat');
  const [model, setModel] = useState({ loaded: false });
  const [system, setSystem] = useState({});
  const [conversations, setConversations] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [mode, setMode] = useState('auto');
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState('idle');
  const [error, setError] = useState('');
  const [showModel, setShowModel] = useState(false);
  const [jobs, setJobs] = useState([]);
  const [evaluations, setEvaluations] = useState([]);
  const [settings, setSettings] = useState({});
  const [provider, setProvider] = useState({ kind: 'local', configured: true, active: false, auto_tools: true });
  const [tools, setTools] = useState({ definitions: [], auto_run: false, recent_calls: [] });
  const [toolActivity, setToolActivity] = useState([]);
  const [showJob, setShowJob] = useState(false);
  const [preview, setPreview] = useState(null);
  const [sceneInitial, setSceneInitial] = useState(null);
  const abortRef = useRef(null);
  const bottomRef = useRef(null);
  const busyRef = useRef(false);
  const activeIdRef = useRef(null);
  const generationRef = useRef(null);
  const apiActive = provider.kind === 'openai_compatible' && provider.configured;
  const modelReady = model.loaded || apiActive;
  const activeModelName = apiActive ? provider.model : model.loaded ? 'Myst' : 'No model loaded';

  const refresh = useCallback(async () => {
    const [m, s, c, j, e, st, p, t] = await Promise.all([
      api('/model'), api('/system'), api('/conversations'), api('/jobs'), api('/evaluations'), api('/settings'),
      api('/provider'), api('/tools'),
    ]);
    setModel(m); setSystem(s); setConversations(c); setJobs(j); setEvaluations(e); setSettings(st);
    setProvider(p); setTools(t);
  }, []);

  useEffect(() => { refresh().catch(cause => setError(cause.message)); }, [refresh]);
  useEffect(() => {
    let active = true;
    api('/scenes/presets/wave').then(report => { if (active) setPreview(report); }).catch(() => {});
    return () => { active = false; };
  }, []);
  useEffect(() => {
    const timer = setInterval(() => {
      api('/system').then(setSystem).catch(() => {}); api('/jobs').then(setJobs).catch(() => {});
      api('/model').then(setModel).catch(() => {}); api('/evaluations').then(setEvaluations).catch(() => {});
      api('/provider').then(setProvider).catch(() => {}); api('/tools').then(setTools).catch(() => {});
    }, 4000);
    return () => clearInterval(timer);
  }, []);
  useEffect(() => { activeIdRef.current = activeId; }, [activeId]);
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }); }, [messages, phase]);
  useEffect(() => () => abortRef.current?.abort(), []);

  const openConversation = async id => {
    try {
      const conversation = await api(`/conversations/${id}`);
      activeIdRef.current = id; setActiveId(id); setMessages(conversation.messages); setPage('chat'); setError('');
    } catch (cause) { setError(cause.message); }
  };
  const newChat = async () => {
    try {
      const conversation = await api('/conversations', { method: 'POST', body: JSON.stringify({ title: 'New chat' }) });
      await refresh(); activeIdRef.current = conversation.id; setActiveId(conversation.id); setMessages([]); setPage('chat'); setError('');
    } catch (cause) { setError(cause.message); }
  };
  const deleteChat = async (id, event) => {
    event.stopPropagation();
    if (generationRef.current === id) { setError('Stop the active response before deleting this conversation.'); return; }
    try {
      await api(`/conversations/${id}`, { method: 'DELETE' });
      if (activeIdRef.current === id) { activeIdRef.current = null; setActiveId(null); setMessages([]); }
      await refresh();
    } catch (cause) { setError(cause.message); }
  };
  const navigate = id => {
    if (id === 'scene' && page !== 'scene') setSceneInitial(null);
    setPage(id); setError('');
  };
  const openScene = report => { setSceneInitial(report); setPage('scene'); setError(''); };

  const send = async (text = input, modeOverride = null) => {
    text = text.trim();
    const requestMode = modeOverride || mode;
    if (!text || busyRef.current) return;
    if (!modelReady) { setShowModel(true); return; }
    busyRef.current = true; setBusy(true); setPhase('generating'); setError(''); setInput(''); setToolActivity([]);
    if (modeOverride) setMode(modeOverride);
    let id = activeIdRef.current;
    const updateLast = updater => setMessages(previous => {
      if (activeIdRef.current !== id || !previous.length || previous[previous.length - 1].role !== 'assistant') return previous;
      const next = [...previous]; next[next.length - 1] = updater({ ...next[next.length - 1] }); return next;
    });
    try {
      if (!id) {
        const conversation = await api('/conversations', { method: 'POST', body: JSON.stringify({ title: 'New chat' }) });
        id = conversation.id;
      }
      activeIdRef.current = id; setActiveId(id); generationRef.current = id;
      setMessages(previous => [...previous, { role: 'user', content: text }, { role: 'assistant', content: '', streaming: true }]);
      abortRef.current = new AbortController();
      await streamChat({ conversation_id: id, content: text, mode: requestMode }, event => {
        if (event.event === 'token') {
          setPhase('generating');
          updateLast(last => ({ ...last, content: accumulateToken(last.content, event) }));
        } else if (event.event === 'tool_round') {
          setPhase('tools');
          setToolActivity(previous => [...previous, { type: 'round', id: `round-${event.round}`, ...event }]);
        } else if (event.event === 'tool_calls') {
          setPhase('tools');
          setToolActivity(previous => [...previous, ...event.tool_calls.map((call, index) => ({
            type: 'call', id: call.id || index, name: call.function?.name, status: 'running', round: event.round,
          }))]);
        } else if (event.event === 'tool_result') {
          setPhase('tools');
          setToolActivity(previous => [...previous, { type: 'result', ...event }]);
        } else if (event.event === 'tool_limit') {
          setToolActivity(previous => [...previous, { type: 'limit', id: `limit-${event.round}`, name: 'Tool limit', status: 'failed', result: { error: event.detail } }]);
        } else if (event.event === 'verifying') {
          setPhase('verifying');
        } else if (event.event === 'done') {
          updateLast(last => ({ ...last, content: event.display_text ?? stripWorkbenchBlocks(event.text), streaming: false, metrics: event }));
        } else if (event.event === 'error') {
          setError(event.detail); updateLast(last => ({ ...last, streaming: false, error: event.detail }));
        }
      }, abortRef.current.signal);
    } catch (cause) {
      if (cause.name !== 'AbortError') setError(cause.message);
    } finally {
      try {
        if (id) {
          const stored = await api(`/conversations/${id}`);
          if (activeIdRef.current === id) setMessages(stored.messages);
        }
        await refresh();
      } catch { /* The original request error is more useful than a refresh failure. */ }
      if (generationRef.current === id) generationRef.current = null;
      busyRef.current = false; setBusy(false); setPhase('idle'); abortRef.current = null;
    }
  };
  const stop = async () => {
    setPhase('stopping');
    try { await api('/chat/stop', { method: 'POST' }); }
    catch (cause) { setError(cause.message); setPhase('generating'); }
  };

  const nav = [
    { id: 'chat', label: 'Chat', icon: MessageSquare },
    { id: 'scene', label: '3D Lab', icon: Boxes },
    { id: 'training', label: 'Training', icon: Activity },
    { id: 'evaluations', label: 'Evaluations', icon: Gauge },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  return <div className="app">
    <aside className="sidebar">
      <div className="brand"><Logo/><span>Myst</span><Badge tone="quiet">{apiActive ? 'api' : 'local'}</Badge></div>
      <button className="new-chat" onClick={newChat}><Plus size={17}/> New chat</button>
      <nav className="nav">{nav.map(item => <button key={item.id} className={cx('nav-item', page === item.id && 'active')} onClick={() => navigate(item.id)}>
        <item.icon size={17}/><span>{item.label}</span>{item.id === 'training' && jobs.some(job => job.status === 'running') && <span className="dot"/>}
      </button>)}</nav>
      <div className="sidebar-label">Conversations</div>
      <div className="conversation-list">{conversations.length === 0 ? <p className="muted small">No conversations yet.</p> : conversations.map(conversation =>
        <div key={conversation.id} className={cx('conversation', activeId === conversation.id && 'active')} onClick={() => openConversation(conversation.id)} role="button" tabIndex={0} onKeyDown={event => { if (event.key === 'Enter') openConversation(conversation.id); }}>
          <MessageSquare size={14}/><span>{conversation.title}</span><button className="icon-btn tiny" onClick={event => deleteChat(conversation.id, event)} aria-label="Delete conversation"><Trash2 size={13}/></button>
        </div>)}</div>
      <div className="sidebar-footer">
        <div className="device"><Cpu size={16}/><div><strong>{system.gpu_name || (system.torch_installed ? 'CPU device' : 'Runtime not installed')}</strong><span>{system.cuda ? `${fmt(system.vram_free_gb)} GB VRAM free` : system.torch_installed ? `${fmt(system.ram_available_gb)} GB RAM available` : 'Install PyTorch to begin'}</span></div></div>
        <div className="privacy">{apiActive ? <Cloud size={13}/> : <ShieldCheck size={13}/>} {apiActive ? 'API connected · messages leave device' : 'On-device · no telemetry'}</div>
      </div>
    </aside>

    <main className="main">
      <header className="topbar">
        <button className="model-selector" onClick={() => setShowModel(true)}>
          <span className={cx('status-dot', modelReady && 'online')}/><span>{activeModelName}</span>
          {modelReady && <Badge tone={!apiActive && model.status === 'untrained' ? 'warn' : 'quiet'}>{apiActive ? 'API' : model.status}</Badge>}<ChevronDown size={15}/>
        </button>
        <div className="topbar-right"><Badge tone="quiet">{apiActive ? <Globe2 size={12}/> : <HardDrive size={12}/>} {apiActive ? 'OpenAI-compatible' : model.loaded ? `${model.quantization} · ${model.device}` : 'offline-first'}</Badge><button className="icon-btn" onClick={() => refresh().catch(cause => setError(cause.message))} aria-label="Refresh"><RefreshCw size={16}/></button><WindowControls/></div>
      </header>
      {error && <div className="error-banner"><span>{error}</span><button className="icon-btn tiny" onClick={() => setError('')} aria-label="Dismiss error"><X size={14}/></button></div>}

      {page === 'chat' && <section className="chat-page">
        <div className="chat-scroll">
          {messages.length === 0 ? <div className="welcome">
            <div className="welcome-hero">
              <div className="welcome-copy"><div className="welcome-mark"><Logo size={40}/></div><div className="eyebrow"><FlaskConical size={14}/> {apiActive ? 'CONNECTED REASONING WORKSPACE' : 'LOCAL REASONING WORKSPACE'}</div><h1>Make the next step<br/><span>inspectable.</span></h1><p>{apiActive ? 'Myst connects your chosen model to bounded verification tools, returns each result automatically, and turns validated reasoning into interactive geometry.' : 'Myst runs on your computer, checks every response with appropriate Python tests, and turns validated reasoning into interactive geometry.'}</p>
                <div className="welcome-actions">{!modelReady && <button className="primary" onClick={() => setShowModel(true)}><Layers3 size={16}/> Set up model</button>}<button className="secondary" onClick={() => navigate('scene')}><Boxes size={16}/> Explore 3D Lab</button></div>
                {model.warning && <div className="warning-note">{model.warning}</div>}
              </div>
              <div className="welcome-visual">{preview ? <SceneCanvas report={preview} compact/> : <div className="scene-fallback"><Loader2 size={24} className="spin"/><span>Loading Python-validated geometry…</span></div>}<div className="preview-caption"><span><span className="status-dot online"/> Live 3D · Python validated</span><span>3,528 triangles</span></div></div>
            </div>
            <div className="starters">{STARTERS.map(starter => <button key={starter.title} className="starter" onClick={() => send(starter.text, starter.mode)} disabled={!modelReady || busy}>
              <starter.icon size={18}/><strong>{starter.title}</strong><span>{starter.text}</span><small>{MODES.find(item => item.id === starter.mode)?.label} →</small>
            </button>)}</div>
          </div> : <div className="messages">{messages.map((message, index) => <Message key={message.id || index} message={message} phase={phase} toolActivity={index === messages.length - 1 ? toolActivity : []} onOpenScene={openScene}/>)}<div ref={bottomRef}/></div>}
        </div>
        <div className="composer-wrap">
          {model.warning && messages.length > 0 && <div className="warning-note compact">{model.warning}</div>}
          <div className="composer-tools"><div className="mode-tabs" role="group" aria-label="Request verification mode">{MODES.map(item => <button type="button" key={item.id} className={mode === item.id ? 'active' : ''} onClick={() => setMode(item.id)} disabled={busy}><item.icon size={13}/>{item.label}</button>)}</div><button type="button" className={cx('tool-pill', tools.auto_run && 'enabled')} onClick={() => setShowModel(true)} title="Configure model and automatic tools"><Wrench size={12}/>{tools.auto_run ? 'Auto tools' : 'Tools off'}</button></div>
          <form className="composer" onSubmit={event => { event.preventDefault(); send(); }}>
            <textarea value={input} onChange={event => setInput(event.target.value)} placeholder={modelReady ? 'Ask for reasoning, tested Python, or a validated 3D scene…' : 'Connect a model API or load a checkpoint to start chatting…'} rows={1}
              onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); send(); } }} disabled={!modelReady || busy}/>
            <div className="composer-bottom"><span>{apiActive ? <Cloud size={13}/> : <ShieldCheck size={13}/>} {apiActive ? 'API connected · prompts and tool results leave this device' : 'Python-checked · stays on this device'}</span>
              {busy ? <button type="button" className="send stop" onClick={stop} aria-label="Stop"><Square size={15}/></button> : <button type="submit" className="send" disabled={!input.trim() || !modelReady} aria-label="Send"><ArrowUp size={17}/></button>}
            </div>
          </form>
          <p className="footnote">Myst can make mistakes. Reports distinguish executed tests from structural checks. {settings.generated_python_consent ? 'Generated Python execution is opt-in and restricted; it is not a hostile-code sandbox.' : 'Generated Python behavior stays unverified until you explicitly opt in within Settings.'}</p>
        </div>
      </section>}
      {page === 'scene' && <SceneLab initialReport={sceneInitial}/>}
      {page === 'training' && <TrainingPage jobs={jobs} system={system} settings={settings} onNew={() => setShowJob(true)} onRefresh={refresh}/>}
      {page === 'evaluations' && <EvaluationsPage evaluations={evaluations} onRefresh={refresh}/>}
      {page === 'settings' && <SettingsPage settings={settings} setSettings={setSettings} system={system} provider={provider} tools={tools}/>}
    </main>
    <nav className="mobile-nav">{nav.map(item => <button key={item.id} className={page === item.id ? 'active' : ''} onClick={() => navigate(item.id)} aria-label={item.label}><item.icon size={18}/><span>{item.label}</span></button>)}</nav>
    {showModel && <ModelModal model={model} provider={provider} tools={tools} onClose={() => setShowModel(false)} onProvider={saved => { setProvider(saved); refresh(); }} onLoaded={loaded => { setModel(loaded); setShowModel(false); refresh(); }}/>}
    {showJob && <JobModal onClose={() => setShowJob(false)} onCreated={() => { setShowJob(false); setPage('training'); refresh(); }}/>}
  </div>;
}

function ModelModal({ model, provider, tools, onClose, onLoaded, onProvider }) {
  const [tab, setTab] = useState(provider.kind === 'openai_compatible' ? 'api' : 'local');
  const [path, setPath] = useState(model.path || '');
  const [device, setDevice] = useState('auto');
  const [quantization, setQuantization] = useState('auto');
  const [attention, setAttention] = useState('sdpa');
  const [baseUrl, setBaseUrl] = useState(provider.base_url || '');
  const [modelId, setModelId] = useState(provider.model || '');
  const [apiKey, setApiKey] = useState('');
  const [showKey, setShowKey] = useState(false);
  const [clearKey, setClearKey] = useState(false);
  const [stream, setStream] = useState(provider.stream !== false);
  const [autoTools, setAutoTools] = useState(provider.auto_tools !== false);
  const [localProtocol, setLocalProtocol] = useState(!!provider.local_tool_protocol);
  const [maxRounds, setMaxRounds] = useState(provider.max_tool_rounds || 4);
  const [loading, setLoading] = useState(false);
  const [savingProvider, setSavingProvider] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState(null);
  const [error, setError] = useState('');

  const load = async () => {
    setLoading(true); setError('');
    try { onLoaded(await api('/model/load', { method: 'POST', body: JSON.stringify({ path, device, quantization, attention }) })); }
    catch (cause) { setError(cause.message); } finally { setLoading(false); }
  };
  const providerPayload = () => ({
    kind: 'openai_compatible', base_url: baseUrl, model: modelId, stream,
    auto_tools: autoTools, local_tool_protocol: localProtocol,
    max_tool_rounds: Number(maxRounds), timeout_seconds: provider.timeout_seconds || 45,
    ...(apiKey ? { api_key: apiKey } : clearKey ? { clear_api_key: true } : {}),
  });
  const saveProvider = async () => {
    setSavingProvider(true); setError(''); setTestResult(null);
    try {
      const saved = await api('/provider', { method: 'PUT', body: JSON.stringify(providerPayload()) });
      onProvider(saved); setApiKey(''); setClearKey(false);
      return saved;
    } catch (cause) { setError(cause.message); return null; }
    finally { setSavingProvider(false); }
  };
  const testProvider = async () => {
    const saved = await saveProvider();
    if (!saved) return;
    setTesting(true); setError('');
    try { setTestResult(await api('/provider/test', { method: 'POST' })); }
    catch (cause) { setError(cause.message); }
    finally { setTesting(false); }
  };
  const useLocal = async () => {
    setSavingProvider(true); setError('');
    try {
      const saved = await api('/provider', { method: 'PUT', body: JSON.stringify({
        kind: 'local', auto_tools: autoTools, local_tool_protocol: localProtocol, max_tool_rounds: Number(maxRounds),
      }) });
      onProvider(saved); setTab('local');
    } catch (cause) { setError(cause.message); }
    finally { setSavingProvider(false); }
  };

  return <Modal title="Model & tools" onClose={onClose} wide>
    <div className="provider-tabs" role="tablist" aria-label="Model connection">
      <button role="tab" aria-selected={tab === 'local'} className={tab === 'local' ? 'active' : ''} onClick={() => setTab('local')}><HardDrive size={15}/> Local checkpoint</button>
      <button role="tab" aria-selected={tab === 'api'} className={tab === 'api' ? 'active' : ''} onClick={() => setTab('api')}><Globe2 size={15}/> Model API</button>
    </div>
    {tab === 'local' ? <div className="provider-pane">
      <p className="muted">Load a Myst checkpoint directory containing <code>config.json</code>, <code>model.safetensors</code> and tokenizer files. No weights are downloaded automatically.</p>
      <label>Checkpoint directory<input value={path} onChange={event => setPath(event.target.value)} placeholder="C:\\Models\\myst-1b\\best"/></label>
      <div className="grid-3">
        <label>Device<select value={device} onChange={event => setDevice(event.target.value)}><option value="auto">Auto</option><option value="cuda">CUDA</option><option value="cpu">CPU</option></select></label>
        <label>Precision<select value={quantization} onChange={event => setQuantization(event.target.value)}><option value="auto">Auto</option><option value="4bit">4-bit CUDA</option><option value="int8">Int8 CPU</option><option value="none">Unquantized</option></select></label>
        <label>Attention<select value={attention} onChange={event => setAttention(event.target.value)}><option value="sdpa">PyTorch SDPA</option><option value="flash_attention_2">FlashAttention-2</option></select></label>
      </div>
      <Toggle label="Experimental local JSON tool-fence protocol" checked={localProtocol} onChange={setLocalProtocol}/>
      <p className="field-help">Optional and checkpoint-dependent. Native API tool calls are more reliable; arbitrary local checkpoints may never emit a valid tool fence.</p>
      <div className="info-note"><ShieldCheck size={16}/><span>FlashAttention-2 and 4-bit loading require compatible NVIDIA hardware and optional packages. Local tool fences never add shell, device, or MCP permissions.</span></div>
      <div className="modal-actions"><button className="secondary" onClick={useLocal} disabled={savingProvider}>Use local provider</button><button className="primary" onClick={load} disabled={!path || loading}>{loading ? <Loader2 size={16} className="spin"/> : <Layers3 size={16}/>} Load model</button></div>
    </div> : <div className="provider-pane">
      <div className="api-intro"><span className="api-intro-icon"><PlugZap size={19}/></span><div><strong>Connect an OpenAI-compatible model</strong><p>Use a hosted provider or your own loopback server. When automatic tools are enabled, Myst sends the same fixed tool schemas with every model step and returns validated results for the next step.</p></div></div>
      <label>Base URL or full chat-completions URL<input value={baseUrl} onChange={event => setBaseUrl(event.target.value)} placeholder="https://api.openai.com/v1" spellCheck={false}/></label>
      <label>Model ID<input value={modelId} onChange={event => setModelId(event.target.value)} placeholder="provider-model-name" spellCheck={false}/></label>
      <label>API key <span className="label-note">{provider.api_key_configured ? 'saved · leave blank to keep' : 'optional for loopback servers'}</span><div className="secret-input"><KeyRound size={15}/><input type={showKey ? 'text' : 'password'} value={apiKey} onChange={event => setApiKey(event.target.value)} placeholder={provider.api_key_configured ? '••••••••••••' : 'sk-...'} autoComplete="off"/><button type="button" className="icon-btn tiny" onClick={() => setShowKey(!showKey)} aria-label={showKey ? 'Hide API key' : 'Show API key'}>{showKey ? <EyeOff size={14}/> : <Eye size={14}/>}</button></div></label>
      {provider.api_key_configured && <button type="button" className="text-button" onClick={() => setClearKey(!clearKey)}>{clearKey ? 'Keep the saved key' : 'Clear the saved key on save'}</button>}
      <div className="grid-3 provider-options"><label>Tool rounds<input type="number" min="1" max="6" value={maxRounds} onChange={event => setMaxRounds(event.target.value)}/></label><label>Response transport<select value={stream ? 'stream' : 'json'} onChange={event => setStream(event.target.value === 'stream')}><option value="stream">Streaming SSE</option><option value="json">JSON response</option></select></label><label>Provider timeout<select value={provider.timeout_seconds || 45} disabled><option>{provider.timeout_seconds || 45} seconds</option></select></label></div>
      <Toggle label="Offer tools and automatically run returned safe calls after every model step" checked={autoTools} onChange={setAutoTools}/>
      <Toggle label="Streaming responses" checked={stream} onChange={setStream}/>
      <div className="tool-catalog"><div className="tool-catalog-head"><Wrench size={14}/><strong>Fixed tool registry</strong><span>{tools.definitions?.length || 4} tools</span></div><div className="tool-chips">{(tools.definitions || []).map(tool => <span key={tool.function.name}>{tool.function.name}</span>)}</div><p>Arithmetic, scene validation, response verification, and consent-gated Python tests. No shell, filesystem, credential, device, or MCP adapter is exposed.</p></div>
      <div className="info-note"><Cloud size={16}/><span>Prompts, conversation history, and tool results are sent to this provider. Use HTTPS for remote services. The connection test makes a real minimal request and may incur provider charges. API keys are write-only in the UI and are not returned by the server; they are stored in local SQLite without encryption.</span></div>
      {testResult && <div className="success-note"><CheckCircle2 size={16}/><span>Connected to <strong>{testResult.model}</strong> in {testResult.latency_ms} ms. Sample: “{testResult.sample}”</span></div>}
      {error && <div className="error-note">{error}</div>}
      <div className="modal-actions"><button className="secondary" onClick={testProvider} disabled={savingProvider || testing || !baseUrl || !modelId}>{testing ? <Loader2 size={15} className="spin"/> : <PlugZap size={15}/>} Test connection</button><button className="primary" onClick={saveProvider} disabled={savingProvider || testing || !baseUrl || !modelId}>{savingProvider ? <Loader2 size={15} className="spin"/> : <Check size={15}/>} Save API provider</button></div>
    </div>}
    {error && tab === 'local' && <div className="error-note">{error}</div>}
  </Modal>;
}

function TrainingPage({ jobs, system, settings, onNew, onRefresh }) {
  const [error, setError] = useState('');
  const control = async (id, action) => {
    try { await api(`/jobs/${id}/control`, { method: 'POST', body: JSON.stringify({ action }) }); await onRefresh(); }
    catch (cause) { setError(cause.message); }
  };
  return <section className="page">
    <div className="page-head"><div><h1>Training</h1><p>From-scratch pretraining and adapter tuning, with checkpoints and heldout evaluation.</p></div><button className="primary" onClick={onNew}><Plus size={16}/> New job</button></div>
    {error && <div className="error-note">{error}</div>}
    <div className="stat-grid">
      <Stat icon={Cpu} label="Device" value={system.gpu_name || 'CPU'} detail={system.cuda ? `${fmt(system.vram_total_gb)} GB VRAM` : `${fmt(system.ram_total_gb)} GB RAM`}/>
      <Stat icon={Zap} label="FlashAttention-2" value={system.flash_attention_2 ? 'Available' : 'Not active'} detail="Explicit CUDA backend"/>
      <Stat icon={Database} label="Auto-training" value={settings.auto_train ? 'Enabled' : 'Off'} detail={settings.auto_train ? `Idle ≥ ${settings.idle_minutes} min` : 'Requires explicit consent'}/>
      <Stat icon={Activity} label="Queue" value={jobs.filter(job => ['queued', 'running', 'paused'].includes(job.status)).length} detail="Jobs wait for the active model operation"/>
    </div>
    <div className="panel"><div className="panel-head"><h2>Jobs</h2><button className="icon-btn" onClick={onRefresh}><RefreshCw size={15}/></button></div>
      {jobs.length === 0 ? <Empty icon={Activity} title="No training jobs" text="Prepare a licensed curriculum, then start pretraining or QLoRA/Unsloth instruction tuning."/> : <div className="job-list">{jobs.map(job => <div className="job" key={job.id}>
        <div className="job-top"><div><strong>{job.name}</strong><span className="muted small">{job.config.backend} · {job.config.mode} · {job.source}</span></div><Badge tone={job.status === 'completed' ? 'good' : job.status === 'failed' ? 'warn' : 'quiet'}>{job.status}</Badge></div>
        {job.progress && <div className="progress"><div style={{ width: `${Math.min(100, 100 * job.progress.step / job.progress.max_steps)}%` }}/></div>}
        <div className="job-meta">{job.progress ? <span>Step {fmt(job.progress.step)} / {fmt(job.progress.max_steps)} · loss {job.progress.loss?.toFixed(4)}</span> : <span>{new Date(job.created * 1000).toLocaleString()}</span>}
          <div className="job-actions">{job.status === 'running' && <button className="icon-btn" onClick={() => control(job.id, 'pause')} title="Pause"><Pause size={15}/></button>}{job.status === 'paused' && <button className="icon-btn" onClick={() => control(job.id, 'resume')} title="Resume"><Play size={15}/></button>}{['queued', 'running', 'paused'].includes(job.status) && <button className="icon-btn" onClick={() => control(job.id, 'cancel')} title="Cancel"><Square size={15}/></button>}</div></div>
        {job.error && <div className="error-note">{job.error}</div>}{job.runtime_warning && <div className="warning-note">{job.runtime_warning}</div>}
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
  const [selected, setSelected] = useState(null);
  const [error, setError] = useState('');
  const open = async id => {
    try { setSelected(await api(`/evaluations/${id}`)); setError(''); }
    catch (cause) { setError(cause.message); }
  };
  return <section className="page">
    <div className="page-head"><div><h1>Evaluations</h1><p>Measured results only. Open a run to inspect every prediction and its audit trail.</p></div><div className="row"><button className="icon-btn" onClick={onRefresh}><RefreshCw size={15}/></button><button className="primary" onClick={() => setShow(true)}><Plus size={16}/> Run evaluation</button></div></div>
    {error && <div className="error-note">{error}</div>}
    <div className="panel">{evaluations.length === 0 ? <Empty icon={Gauge} title="No measurements yet" text="Run GSM8K, exact-match, or heldout loss evaluation against a local checkpoint."/> : <table className="table"><thead><tr><th>Task</th><th>Status</th><th>Accuracy</th><th>Loss</th><th>Scored</th><th>Date</th><th/></tr></thead><tbody>{evaluations.map(evaluation => <tr key={evaluation.id}><td>{evaluation.task || evaluation.request?.task}</td><td><Badge tone={evaluation.status === 'completed' ? 'good' : evaluation.status === 'failed' ? 'warn' : 'quiet'}>{evaluation.status}</Badge></td><td>{pct(evaluation.accuracy)}</td><td>{evaluation.loss?.toFixed(4) ?? '—'}</td><td>{fmt(evaluation.scored ?? evaluation.request?.limit)}</td><td>{evaluation.created ? new Date(evaluation.created * 1000).toLocaleDateString() : '—'}</td><td><button className="secondary table-action" onClick={() => open(evaluation.id)} disabled={evaluation.status === 'running'}>Inspect</button></td></tr>)}</tbody></table>}</div>
    {selected && <div className="panel evaluation-detail"><div className="panel-head"><h2>Predictions · {selected.task || selected.request?.task}</h2><button className="icon-btn" onClick={() => setSelected(null)}><X size={15}/></button></div>{selected.error && <div className="error-note">{selected.error}</div>}{selected.runtime_warning && <div className="warning-note">{selected.runtime_warning}</div>}{!selected.predictions?.length ? <p className="muted">No generation predictions were recorded for this run.</p> : <div className="prediction-list">{selected.predictions.map(prediction => <div className="prediction" key={prediction.index}><div><Badge tone={prediction.correct ? 'good' : 'warn'}>{prediction.correct ? 'correct' : 'incorrect'}</Badge><span>Example {prediction.index + 1}</span></div><pre>{prediction.prediction}</pre></div>)}</div>}</div>}
    {show && <EvaluationModal onClose={() => setShow(false)} onDone={() => { setShow(false); onRefresh(); }}/>}
  </section>;
}

function EvaluationModal({ onClose, onDone }) {
  const [form, setForm] = useState({ checkpoint: '', dataset: '', task: 'gsm8k', limit: 100, max_new_tokens: 512 });
  const [error, setError] = useState(''); const [busy, setBusy] = useState(false);
  const submit = async () => { setBusy(true); setError(''); try { await api('/evaluations', { method: 'POST', body: JSON.stringify({ ...form, limit: Number(form.limit), max_new_tokens: Number(form.max_new_tokens) }) }); onDone(); } catch (cause) { setError(cause.message); } finally { setBusy(false); } };
  return <Modal title="Run evaluation" onClose={onClose}>
    <label>Checkpoint directory<input value={form.checkpoint} onChange={event => setForm({ ...form, checkpoint: event.target.value })}/></label>
    <label>Dataset JSONL<input value={form.dataset} onChange={event => setForm({ ...form, dataset: event.target.value })}/></label>
    <div className="grid-3"><label>Task<select value={form.task} onChange={event => setForm({ ...form, task: event.target.value })}><option value="gsm8k">GSM8K</option><option value="exact">Exact match</option><option value="loss">Heldout loss</option></select></label><label>Examples<input type="number" value={form.limit} onChange={event => setForm({ ...form, limit: event.target.value })}/></label><label>Max tokens<input type="number" value={form.max_new_tokens} onChange={event => setForm({ ...form, max_new_tokens: event.target.value })}/></label></div>
    {error && <div className="error-note">{error}</div>}
    <div className="modal-actions"><button className="secondary" onClick={onClose}>Cancel</button><button className="primary" onClick={submit} disabled={busy || !form.checkpoint || !form.dataset}>{busy ? <Loader2 size={16} className="spin"/> : <Gauge size={16}/>} Start</button></div>
  </Modal>;
}

function SettingsPage({ settings, setSettings, system, provider, tools }) {
  const [saved, setSaved] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const update = (key, value) => setSettings(previous => ({ ...previous, [key]: value }));
  const save = async () => {
    setSaving(true); setError('');
    try { await api('/settings', { method: 'PUT', body: JSON.stringify(settings) }); setSaved(true); setTimeout(() => setSaved(false), 1500); }
    catch (cause) { setError(cause.message); } finally { setSaving(false); }
  };
  return <section className="page narrow">
    <div className="page-head"><div><h1>Settings</h1><p>Local behavior, generation defaults, verification limits, and guarded automatic training.</p></div><button className="primary" onClick={save} disabled={saving}>{saved ? <Check size={16}/> : saving ? <Loader2 size={16} className="spin"/> : <Settings size={16}/>} {saved ? 'Saved' : 'Save'}</button></div>
    {error && <div className="error-note">{error}</div>}
    <div className="panel"><h2>Generation & verification</h2>
      <label>System prompt<textarea rows={3} value={settings.system_prompt || ''} onChange={event => update('system_prompt', event.target.value)}/></label>
      <div className="grid-4"><label>Temperature<input type="number" step="0.1" min="0" max="2" value={settings.temperature ?? 0.6} onChange={event => update('temperature', Number(event.target.value))}/></label><label>Top-p<input type="number" step="0.05" min="0.05" max="1" value={settings.top_p ?? 0.9} onChange={event => update('top_p', Number(event.target.value))}/></label><label>Max new tokens<input type="number" min="1" max="4096" value={settings.max_new_tokens ?? 512} onChange={event => update('max_new_tokens', Number(event.target.value))}/></label><label>Python timeout (s)<input type="number" min="1" max="10" value={settings.verification_timeout_seconds ?? 3} onChange={event => update('verification_timeout_seconds', Number(event.target.value))}/></label></div>
      <div className="info-note"><FlaskConical size={16}/><span>Every chat request receives structural preflight and response checks. Code, arithmetic, and scenes receive additional capability-specific Python tests. Unrun behavior is always labeled unverified.</span></div>
      <Toggle label="I consent to execute model-generated Python on this computer" checked={!!settings.generated_python_consent} onChange={value => update('generated_python_consent', value)}/>
      <div className={settings.generated_python_consent ? 'warning-note compact' : 'info-note'}><AlertTriangle size={16}/><span>{settings.generated_python_consent ? 'Execution is enabled for new requests. The restricted subprocess reduces accidental impact but is not a security boundary for hostile code. Review generated code, keep the app updated, and disable this option when not needed.' : 'Off by default. Syntax, static safety, arithmetic, and scene checks still run; generated test functions remain unexecuted and are labeled unverified.'}</span></div>
    </div>
    <div className="panel"><h2>Automatic training</h2><p className="muted">Off by default. When enabled, Myst only trains from the prepared local recipe you choose, while the device is idle and resources are available. It does not choose a curriculum or enable streaming itself; a selected streaming recipe uses its pinned network source.</p>
      <Toggle label="Enable auto-training" checked={!!settings.auto_train} onChange={value => update('auto_train', value)}/>
      <Toggle label="I consent to background training on this device" checked={!!settings.auto_train_consent} onChange={value => update('auto_train_consent', value)}/>
      <label>Training recipe JSON<input value={settings.auto_train_config || ''} onChange={event => update('auto_train_config', event.target.value)} placeholder="C:\\Myst\\recipes\\auto.json"/></label>
      <div className="grid-3"><label>Idle minutes<input type="number" min="1" value={settings.idle_minutes ?? 10} onChange={event => update('idle_minutes', Number(event.target.value))}/></label><label>Min free VRAM (GB)<input type="number" min="1" value={settings.min_free_vram_gb ?? 10} onChange={event => update('min_free_vram_gb', Number(event.target.value))}/></label><label>Check interval (hours)<input type="number" min="1" value={settings.auto_train_interval_hours ?? 24} onChange={event => update('auto_train_interval_hours', Number(event.target.value))}/></label></div>
      <Toggle label="Require AC power" checked={settings.require_ac !== false} onChange={value => update('require_ac', value)}/>
      <div className="info-note"><ShieldCheck size={16}/><span>Checkpoints are candidates. Review heldout evaluation before promoting a model. Auto-training resumes only an existing checkpoint and refuses nonempty incomplete output. Windows idle detection is used; other platforms do not auto-start.</span></div>
    </div>
    <div className="panel"><h2>Model tools & access boundary</h2><p className="muted">Fixed verification tools can travel with every model step and run automatically when the model returns a valid call. The current provider is <strong>{provider.kind === 'openai_compatible' ? provider.model : 'local Myst checkpoint'}</strong>; automatic tool rounds are <strong>{tools.auto_run ? 'enabled' : 'disabled'}</strong>.</p>
      <div className="tool-chips settings-tool-chips">{(tools.definitions || []).map(tool => <span key={tool.function.name}>{tool.function.name}</span>)}</div>
      <div className="info-note"><ShieldCheck size={16}/><span>Only arithmetic, scene validation, response verification, and explicitly consented Python tests are registered. Tool arguments/results are bounded and recent calls are audited. MCP execution, shell access, filesystem changes, credentials, and model-controlled device access are not included. Future integrations require per-server consent and per-action approval; models cannot install tools or grant themselves permissions.</span></div>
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

const FINEWEB_EDU_JOB = {
  train_files: [], eval_files: [], output_dir: 'runs/fineweb-edu-small',
  mode: 'pretrain', backend: 'native', tokenizer_dir: null, preset: '1b',
  sequence_length: 1024, max_steps: 100, micro_batch_size: 1, gradient_accumulation_steps: 4,
  learning_rate: 0.0003, warmup_steps: 10, save_every: 20, eval_every: 20,
  log_every: 5, max_eval_batches: 4, device: 'auto', precision: 'auto', gradient_checkpointing: true,
  stream: {
    provider: 'fineweb-edu', subset: 'sample-10BT',
    revision: '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9',
    eval_fraction: 0.05, max_document_tokens: 8192, max_records: 20000,
    tokenizer_records: 2000, vocab_size: 32768,
  },
};

function JobModal({ onClose, onCreated }) {
  const [text, setText] = useState(JSON.stringify(DEFAULT_JOB, null, 2));
  const [error, setError] = useState(''); const [busy, setBusy] = useState(false);
  const submit = async () => { setBusy(true); setError(''); try { const config = JSON.parse(text); await api('/jobs', { method: 'POST', body: JSON.stringify({ config }) }); onCreated(); } catch (cause) { setError(cause.message); } finally { setBusy(false); } };
  return <Modal title="New training job" onClose={onClose} wide>
    <p className="muted">Edit the recipe JSON. Use <code>backend: "qlora"</code> or <code>"unsloth"</code> with a <code>base_checkpoint</code> for adapter tuning. Local input paths must already exist.</p>
    <div className="row" style={{ marginBottom: 12 }}>
      <button type="button" className="secondary" onClick={() => setText(JSON.stringify(DEFAULT_JOB, null, 2))}>Local token packs</button>
      <button type="button" className="secondary" onClick={() => setText(JSON.stringify(FINEWEB_EDU_JOB, null, 2))}>FineWeb-Edu stream</button>
    </div>
    <div className="info-note"><AlertTriangle size={16}/><span>FineWeb-Edu streaming needs the <code>stream</code> Python extra and network access. It tokenizes records on demand and creates no corpus JSONL/token packs. Each train/validation iterator defaults to 20,000 raw records. Resume requires an existing checkpoint and the same recipe/max_steps. The 100-step template is only an initial baseline; FineWeb-Edu has little code, so coding usefulness needs a follow-up code/instruction mixture and evaluation.</span></div>
    <textarea className="json-editor" rows={18} value={text} onChange={event => setText(event.target.value)} spellCheck={false}/>
    {error && <div className="error-note">{error}</div>}
    <div className="modal-actions"><button className="secondary" onClick={onClose}>Cancel</button><button className="primary" onClick={submit} disabled={busy}>{busy ? <Loader2 size={16} className="spin"/> : <Play size={16}/>} Queue job</button></div>
  </Modal>;
}
