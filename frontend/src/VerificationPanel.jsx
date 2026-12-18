import React, { useMemo, useState } from 'react';
import { AlertTriangle, Box, Check, ChevronDown, CircleHelp, FlaskConical, ShieldCheck, X } from 'lucide-react';

const icons = {
  passed: Check,
  failed: X,
  unverified: CircleHelp,
  skipped: ChevronDown,
};

export default function VerificationPanel({ report, onOpenScene, defaultOpen = false, title = 'Verification report' }) {
  const [open, setOpen] = useState(defaultOpen || report?.status === 'failed');
  const summary = useMemo(() => {
    const counts = { passed: 0, failed: 0, unverified: 0, skipped: 0 };
    for (const check of report?.checks || []) counts[check.status] = (counts[check.status] || 0) + 1;
    return { ...counts, ...(report?.summary || {}) };
  }, [report]);
  if (!report) return null;
  const StatusIcon = report.status === 'passed' ? ShieldCheck : report.status === 'failed' ? AlertTriangle : CircleHelp;
  const statusText = report.status === 'passed' ? 'Checks passed' : report.status === 'failed' ? 'Checks failed' : 'Partially verified';
  const tests = (report.tests || []).flatMap(group => (group.tests || []).map(test => ({ ...test, block: group.block })));

  return <div className={`verification-panel verification-${report.status}`}>
    <button type="button" className="verification-summary" onClick={() => setOpen(value => !value)} aria-expanded={open}>
      <StatusIcon size={17}/>
      <span><strong>{title}</strong><small>{statusText} · {summary.passed} passed{summary.failed ? ` · ${summary.failed} failed` : ''}{summary.unverified ? ` · ${summary.unverified} unverified` : ''}</small></span>
      <span className="verification-scope">{report.behavioral_checks_run ? 'Python executed' : 'Structural only'}</span>
      <ChevronDown size={15} className={open ? 'rotated' : ''}/>
    </button>
    {open && <div className="verification-details">
      <p className="verification-scope-note">{report.scope || 'Python checked the request and response artifacts. Semantic correctness is not guaranteed.'}</p>
      {!!report.intents?.length && <div className="verification-intents">{report.intents.map(intent => <span key={intent}>{intent}</span>)}</div>}
      {!!report.plan?.length && <div className="reasoning-plan"><h4>Concise plan <span>model-provided, not proof</span></h4><ol>{report.plan.map((step, index) => <li key={index}>{step}</li>)}</ol></div>}
      <div className="check-list">{(report.checks || []).map((check, index) => {
        const Icon = icons[check.status] || CircleHelp;
        return <div className={`check-item check-${check.status}`} key={`${check.id}-${index}`}>
          <Icon size={14}/><div><strong>{check.name || check.id}</strong>{check.detail && <p>{check.detail}</p>}</div>
          <span>{check.status}</span>
        </div>;
      })}</div>
      {!!tests.length && <div className="test-results"><h4><FlaskConical size={14}/> Executed Python tests</h4>{tests.map((test, index) => <div className={`test-result test-${test.status}`} key={`${test.name}-${index}`}>
        <div>{test.status === 'passed' ? <Check size={13}/> : <X size={13}/>}<strong>{test.name}</strong><span>{test.duration_ms?.toFixed?.(2) ?? '—'} ms</span></div>
        {test.error && <pre>{test.error}</pre>}
      </div>)}</div>}
      {!!report.warnings?.length && <div className="verification-warnings">{report.warnings.map((warning, index) => <p key={index}>{warning}</p>)}</div>}
      {report.scene && onOpenScene && <button type="button" className="secondary scene-open-button" onClick={() => onOpenScene(report)}><Box size={15}/> Open validated scene in 3D Lab</button>}
      <div className="verification-footnote"><span>{report.duration_ms == null ? '' : `${report.duration_ms.toFixed(1)} ms`}</span><span>{report.response_sha256 ? `response ${report.response_sha256.slice(0, 12)}` : 'local Python verification'}</span></div>
    </div>}
  </div>;
}
