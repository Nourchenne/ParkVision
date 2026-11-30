import type { CSSProperties, ReactNode } from 'react';
import { ArrowUpRight, Clock3 } from 'lucide-react';
import { Link } from 'react-router-dom';

export function StatusPill({ state, label }: { state: 'good' | 'bad' | 'wait' | 'neutral'; label: string }) {
  return <span className={`status-pill status-${state}`}><span className="status-dot" />{label}</span>;
}

export function Panel({ title, eyebrow, action, children, className = '', tone = 'default' }: {
  title: string; eyebrow?: string; action?: ReactNode; children: ReactNode; className?: string;
  tone?: 'default' | 'red' | 'blue' | 'dark';
}) {
  return <section className={`panel panel-tone-${tone} ${className}`}>
    <div className="panel-head">
      <span className="panel-bar" aria-hidden="true" />
      <div>{eyebrow && <p className="eyebrow">{eyebrow}</p>}<h2>{title}</h2></div>
      {action}
    </div>
    {children}
  </section>;
}

export function MetricCard({ label, value, detail, tone = 'neutral', icon }: {
  label: string; value: string | number; detail?: string; tone?: 'neutral' | 'green' | 'red' | 'amber'; icon: ReactNode;
}) {
  return <article className={`metric-card metric-${tone}`}>
    <div className="metric-top"><span>{label}</span><span className="metric-icon">{icon}</span></div>
    <strong>{value}</strong><small>{detail ?? '\u00a0'}</small>
  </article>;
}

/** Confidence as text plus an animated bar whose width follows the value (0 to 1). */
export function ConfidenceBar({ value, kind }: { value: number; kind: 'empty' | 'occupied' }) {
  const percent = Math.min(100, Math.max(0, value * 100));
  const label = percent.toFixed(1);
  return <div className="conf-cell">
    <span className="conf-value">{label}%</span>
    <span className="conf-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number(label)}
      aria-label={`${kind} confidence ${label}%`}>
      <span className={`conf-fill conf-${kind}`} style={{ '--conf': `${Number(label)}%` } as CSSProperties} />
    </span>
  </div>;
}

export function LatencyCard({ server, serverNote, client, clientNote, footnote }: {
  server: string; serverNote: string; client: string; clientNote: string; footnote?: string;
}) {
  return <article className="metric-card latency-card" aria-label="Latency, server and client">
    <div className="metric-top"><span>Latency</span><span className="metric-icon"><Clock3 size={19} /></span></div>
    <div className="latency-pair">
      <div><span className="latency-who">Server</span><strong>{server}</strong><small>{serverNote}</small></div>
      <div><span className="latency-who">Client</span><strong>{client}</strong><small>{clientNote}</small></div>
    </div>
    {footnote && <p className="latency-foot">{footnote}</p>}
  </article>;
}

export function PageIntro({ eyebrow, title, text, link }: {
  eyebrow: string; title: string; text: string; link?: { to: string; label: string };
}) {
  return <div className="page-intro">
    <div><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p>{text}</p></div>
    {link && <Link className="button button-primary" to={link.to}>{link.label}<ArrowUpRight size={17} /></Link>}
  </div>;
}

export function InfoRow({ label, value }: { label: string; value: ReactNode }) {
  return <div className="info-row"><span>{label}</span><strong>{value}</strong></div>;
}

export function Skeleton({ className = '' }: { className?: string }) {
  return <div className={`skeleton ${className}`} aria-hidden="true" />;
}
