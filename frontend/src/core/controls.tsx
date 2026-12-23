// Shared controls: icons, segmented switch, toggle, parameter fields, speed
// chips, and the side drawer.

import { type ReactNode, useEffect, useId } from "react";
import type { Config, ParamSpec } from "./api";

// ---------------------------------------------------------------- icons
const PATHS: Record<string, ReactNode> = {
  play: <path d="M7 4.5v15l12-7.5z" fill="currentColor" stroke="none" />,
  pause: <><rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none" /><rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none" /></>,
  step: <><path d="M5 5v14l10-7z" fill="currentColor" stroke="none" /><rect x="16.5" y="5" width="2.5" height="14" rx="1" fill="currentColor" stroke="none" /></>,
  restart: <><path d="M4 12a8 8 0 1 0 2.4-5.7" /><path d="M4 4v4.5h4.5" /></>,
  settings: <><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" /></>,
  close: <><path d="M6 6l12 12" /><path d="M18 6L6 18" /></>,
  check: <path d="M5 12.5l4.5 4.5L19 7.5" />,
  cross: <><path d="M7 7l10 10" /><path d="M17 7L7 17" /></>,
  train: <><path d="M3 17l5-5 4 4 8-9" /><path d="M15 7h5v5" /></>,
  test: <><path d="M9 3h6" /><path d="M10 3v6.5L4.8 18.2A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.8L14 9.5V3" /><path d="M7.5 14h9" /></>,
  chevron: <path d="M9 6l6 6-6 6" />,
  trash: <><path d="M4 7h16" /><path d="M9 7V4h6v3" /><path d="M6 7l1 13h10l1-13" /></>,
  pencil: <><path d="M4 20h4L19 9l-4-4L4 16z" /><path d="M13.5 6.5l4 4" /></>,
  shuffle: <><path d="M4 7h3l10 10h3" /><path d="M4 17h3l3-3" /><path d="M14 10l3-3h3" /><path d="M18 4.5L20.5 7 18 9.5" /><path d="M18 14.5l2.5 2.5-2.5 2.5" /></>,
  plus: <><path d="M12 5v14" /><path d="M5 12h14" /></>,
  save: <><path d="M5 3h11l3 3v13a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2z" /><path d="M8 3v5h7V3" /><rect x="8" y="13" width="8" height="5" rx="1" /></>,
  book: <><path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z" /><path d="M4 21V5" /></>,
  arrow: <><path d="M5 12h14" /><path d="M13 6l6 6-6 6" /></>,
  expand: <><path d="M4 9V4h5" /><path d="M20 9V4h-5" /><path d="M4 15v5h5" /><path d="M20 15v5h-5" /></>,
  eye: <><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z" /><circle cx="12" cy="12" r="3" /></>,
  "eye-off": <><path d="M9.9 5.2A10 10 0 0 1 12 5c6.4 0 10 7 10 7a17 17 0 0 1-3.2 4.1M6.6 6.6C3.8 8.4 2 12 2 12s3.6 7 10 7a9.6 9.6 0 0 0 5.4-1.6" /><path d="M9.9 9.9a3 3 0 0 0 4.2 4.2" /><path d="M3 3l18 18" /></>,
  info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5.5" /><circle cx="12" cy="7.6" r="0.6" fill="currentColor" /></>,
  shrink: <><path d="M9 4v5H4" /><path d="M15 4v5h5" /><path d="M9 20v-5H4" /><path d="M15 20v-5h5" /></>,
};

export function Icon({ name, size = 16 }: { name: keyof typeof PATHS | string; size?: number }) {
  return (
    <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {PATHS[name]}
    </svg>
  );
}

// ---------------------------------------------------------------- switches
export function Segmented<T extends string | number>({ value, options, onChange, size = "md", label }: {
  value: T;
  options: { value: T; label: ReactNode; title?: string }[];
  onChange: (v: T) => void;
  size?: "sm" | "md" | "lg";
  label?: string;
}) {
  return (
    <div className={`segmented ${size}`} role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.value)} role="radio" aria-checked={o.value === value} title={o.title}
          className={o.value === value ? "on" : ""} onClick={() => o.value !== value && onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label, id }: {
  checked: boolean; onChange: (v: boolean) => void; label?: ReactNode; id?: string;
}) {
  return (
    <label className="toggle">
      <input id={id} type="checkbox" role="switch" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="track"><span className="thumb" /></span>
      {label && <span className="toggle-label">{label}</span>}
    </label>
  );
}

// ---------------------------------------------------------------- params
const same = (a: unknown, b: unknown) => (typeof a === "number" && typeof b === "number" ? Math.abs(a - b) < 1e-9 : a === b);
const show = (v: unknown) => (typeof v === "boolean" ? (v ? "on" : "off") : String(v));

export function ParamField({ spec, value, onChange, note, fallback }: {
  spec: ParamSpec;
  value: unknown;
  onChange: (v: number | string | boolean) => void;
  note?: string;
  fallback?: unknown; // the default; when the value differs, offer to go back to it
}) {
  const id = useId();
  const changed = fallback !== undefined && !same(value, fallback);
  const head = (
    <label htmlFor={id} className="field-label">
      <span>{spec.label}</span>
      {changed && (
        <button type="button" className="field-default" title={`Changed. Click to restore the default, ${show(fallback)}`}
          onClick={(e) => { e.preventDefault(); onChange(fallback as number | string | boolean); }}>
          <Icon name="restart" size={11} /> default {show(fallback)}
        </button>
      )}
      {note && <span className="note">{note}</span>}
    </label>
  );
  if (spec.kind === "bool") {
    return (
      <div className={`field ${changed ? "changed" : ""}`}>
        <div className="field-row">
          {head}
          <Toggle id={id} checked={Boolean(value)} onChange={onChange} />
        </div>
        {spec.help && <p className="help">{spec.help}</p>}
      </div>
    );
  }
  let control: JSX.Element;
  if (spec.kind === "choice") {
    control = (
      <select id={id} value={String(value)} onChange={(e) => onChange(e.target.value)}>
        {spec.choices?.map((c) => <option key={c} value={c}>{c}</option>)}
      </select>
    );
  } else {
    const num = Number(value);
    const step = spec.step ?? (spec.kind === "int" ? 1 : 0.01);
    const parse = (s: string) => (spec.kind === "int" ? parseInt(s, 10) : parseFloat(s));
    const ranged = spec.min !== null && spec.max !== null;
    const fill = ranged ? ((num - spec.min!) / (spec.max! - spec.min!)) * 100 : 0;
    control = (
      <div className="num">
        {ranged && (
          <input type="range" min={spec.min!} max={spec.max!} step={step} value={num} aria-label={spec.label}
            style={{ "--fill": `${Math.max(0, Math.min(100, fill))}%` } as React.CSSProperties}
            onChange={(e) => onChange(parse(e.target.value))} />
        )}
        <input id={id} type="number" min={spec.min ?? undefined} max={spec.max ?? undefined} step={step}
          value={Number.isFinite(num) ? num : ""} onChange={(e) => {
            const v = parse(e.target.value);
            if (Number.isFinite(v)) onChange(v);
          }} />
      </div>
    );
  }
  return (
    <div className={`field ${changed ? "changed" : ""}`}>
      {head}
      {control}
      {spec.help && <p className="help">{spec.help}</p>}
    </div>
  );
}

export function ParamGroup({ title, subtitle, params, values, onChange, note, fallback }: {
  title: string;
  subtitle?: string;
  params: ParamSpec[];
  values: Config;
  onChange: (name: string, v: number | string | boolean) => void;
  note?: (p: ParamSpec) => string | undefined;
  fallback?: Config; // defaults: changed fields are marked and can be restored
}) {
  const changed = fallback ? params.filter((p) => p.name in fallback && !same(values[p.name], fallback[p.name])) : [];
  return (
    <section className="param-group">
      <header>
        <div>
          <h4>{title}</h4>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {changed.length > 0 && (
          <button type="button" className="btn ghost small" onClick={() => changed.forEach((p) => onChange(p.name, fallback![p.name]))}
            title={changed.map((p) => `${p.label}: ${show(values[p.name])} → ${show(fallback![p.name])}`).join("\n")}>
            <Icon name="restart" size={12} /> Restore {changed.length > 1 ? `${changed.length} ` : ""}default{changed.length > 1 ? "s" : ""}
          </button>
        )}
      </header>
      {sections(params).map(([section, ps]) => (
        <div key={section || "-"} className="param-section-block">
          {section && <h5 className="param-section">{section}</h5>}
          <div className="param-grid">
            {ps.map((p) => (
              <ParamField key={p.name} spec={p} value={values[p.name]} note={note?.(p)} fallback={fallback?.[p.name]}
                onChange={(v) => onChange(p.name, v)} />
            ))}
          </div>
        </div>
      ))}
    </section>
  );
}

/** Params in runs of the same section, in order. */
function sections(params: ParamSpec[]): [string, ParamSpec[]][] {
  const out: [string, ParamSpec[]][] = [];
  for (const p of params) {
    const s = p.section ?? "";
    if (out.length && out[out.length - 1][0] === s) out[out.length - 1][1].push(p);
    else out.push([s, [p]]);
  }
  return out;
}

export const defaults = (params: ParamSpec[]): Config =>
  Object.fromEntries(params.map((p) => [p.name, p.default as number | string | boolean]));

// ---------------------------------------------------------------- speed
// Multiples of real time. 0 = as fast as the CPU allows.
const SPEEDS = [0.125, 0.25, 0.5, 1, 4, 16, 0];
const SLOW: Record<number, string> = { 0.125: "⅛×", 0.25: "¼×", 0.5: "½×" };
export const speedLabel = (s: number) => (s <= 0 ? "Max" : SLOW[s] ?? (s < 1 ? `${s}×` : `${s}×`));

export function SpeedControl({ speed, onChange }: { speed: number; onChange: (s: number) => void }) {
  // Snap whatever is set to the nearest chip.
  const nearest = speed <= 0 ? 0 : SPEEDS.filter((s) => s > 0)
    .reduce((a, b) => (Math.abs(Math.log(b / speed)) < Math.abs(Math.log(a / speed)) ? b : a));
  return (
    <div className="speed" title="Simulation speed, as a multiple of real time. Max runs as fast as the CPU allows; the picture then shows a sample of frames.">
      <span className="speed-label">Speed</span>
      <Segmented size="sm" value={nearest} label="Speed" onChange={onChange}
        options={SPEEDS.map((s) => ({ value: s, label: speedLabel(s) }))} />
    </div>
  );
}

// ---------------------------------------------------------------- drawer
export function Drawer({ open, title, onClose, children, wide }: {
  open: boolean; title: string; onClose: () => void; children: ReactNode; wide?: boolean;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="drawer-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <aside className={`drawer ${wide ? "wide" : ""}`} role="dialog" aria-label={title}>
        <header className="drawer-head">
          <h3>{title}</h3>
          <button className="btn icon-only ghost" onClick={onClose} aria-label="Close" title="Close (Esc)">
            <Icon name="close" />
          </button>
        </header>
        <div className="drawer-body">{children}</div>
      </aside>
    </div>
  );
}

// ---------------------------------------------------------------- confirm
export type ConfirmAsk = { title: string; body: ReactNode; confirm: string; onConfirm: () => void };

/** A small centred dialog: Enter confirms, Esc or a click outside cancels. */
export function Confirm({ ask, onClose }: { ask: ConfirmAsk | null; onClose: () => void }) {
  useEffect(() => {
    if (!ask) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "Enter") { ask.onConfirm(); onClose(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [ask, onClose]);
  if (!ask) return null;
  return (
    <div className="drawer-backdrop confirm-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="confirm" role="alertdialog" aria-label={ask.title}>
        <h3>{ask.title}</h3>
        <div className="confirm-body">{ask.body}</div>
        <div className="confirm-actions">
          <button className="btn ghost" onClick={onClose}>Cancel</button>
          <button className="btn primary" autoFocus onClick={() => { ask.onConfirm(); onClose(); }}>{ask.confirm}</button>
        </div>
      </div>
    </div>
  );
}
