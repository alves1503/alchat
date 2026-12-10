// Gráfico de linhas em SVG puro (sem biblioteca): curvas de loss e histórico de inferência.
// Regras seguidas: um único eixo Y, linhas de 2px, marcadores ≥ 8px, grade discreta, legenda para ≥ 2
// séries + rótulo direto no fim de cada linha, tooltip com crosshair, e visão em tabela.

import { Table2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

export interface Series {
  name: string;
  color: string; // var(--series-n)
  points: { x: number; y: number }[];
  markers?: boolean;
}

interface Props {
  series: Series[];
  xLabel: string;
  yLabel: string;
  height?: number;
  formatY?: (v: number) => string;
  formatX?: (v: number) => string;
  title: string;
}

function niceTicks(min: number, max: number, count = 4): number[] {
  if (min === max) return [min];
  const span = max - min;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) ?? step0;
  const ticks: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(Number(v.toFixed(10)));
  return ticks;
}

export function LineChart({ series, xLabel, yLabel, height = 240, formatY = (v) => v.toFixed(2), formatX = (v) => String(v), title }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const [showTable, setShowTable] = useState(false);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(280, e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const visible = series.filter((s) => s.points.length);
  const all = visible.flatMap((s) => s.points);
  const pad = { l: 48, r: visible.length > 1 ? 92 : 16, t: 12, b: 34 };
  const iw = width - pad.l - pad.r;
  const ih = height - pad.t - pad.b;

  const { xMin, xMax, yMin, yMax, xs } = useMemo(() => {
    const xVals = all.map((p) => p.x);
    const yVals = all.map((p) => p.y);
    const lo = Math.min(...yVals);
    const hi = Math.max(...yVals);
    const margin = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
    return {
      xMin: Math.min(...xVals),
      xMax: Math.max(...xVals),
      yMin: Math.max(0, lo - margin),
      yMax: hi + margin,
      xs: [...new Set(xVals)].sort((a, b) => a - b),
    };
  }, [all]);

  if (!all.length) return <p className="text-sm text-muted">Sem pontos ainda.</p>;

  const sx = (x: number) => pad.l + (xMax === xMin ? iw / 2 : ((x - xMin) / (xMax - xMin)) * iw);
  const sy = (y: number) => pad.t + ih - ((y - yMin) / (yMax - yMin || 1)) * ih;
  const yTicks = niceTicks(yMin, yMax);
  const xTicks = niceTicks(xMin, xMax, Math.min(6, xs.length)).filter((t) => Number.isInteger(t) || xs.length < 6);

  const hoverValues = hoverX == null ? [] : visible.map((s) => ({ s, p: s.points.find((p) => p.x === hoverX) }));

  return (
    <figure className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <figcaption className="text-sm font-medium">{title}</figcaption>
        <button type="button" onClick={() => setShowTable((t) => !t)} className="inline-flex items-center gap-1 text-xs text-muted hover:text-text" aria-pressed={showTable}>
          <Table2 className="size-3.5" /> {showTable ? "Ver gráfico" : "Ver tabela"}
        </button>
      </div>
      {visible.length > 1 ? (
        <div className="flex flex-wrap gap-4 text-xs text-muted" aria-hidden>
          {visible.map((s) => (
            <span key={s.name} className="flex items-center gap-1.5">
              <span className="inline-block h-0.5 w-4 rounded" style={{ background: s.color }} />
              {s.name}
            </span>
          ))}
        </div>
      ) : null}

      {showTable ? (
        <div className="max-h-72 overflow-auto rounded-lg border border-line">
          <table className="w-full text-sm tabular-nums">
            <thead className="sticky top-0 bg-surface-2 text-left text-xs text-muted">
              <tr>
                <th className="px-3 py-1.5 font-medium">{xLabel}</th>
                {visible.map((s) => (
                  <th key={s.name} className="px-3 py-1.5 font-medium">
                    {s.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {xs.map((x) => (
                <tr key={x} className="border-t border-line">
                  <td className="px-3 py-1">{formatX(x)}</td>
                  {visible.map((s) => {
                    const p = s.points.find((pt) => pt.x === x);
                    return (
                      <td key={s.name} className="px-3 py-1">
                        {p ? formatY(p.y) : "—"}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div ref={wrap} className="relative">
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={`${title}: ${yLabel} por ${xLabel}`}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const px = e.clientX - rect.left;
              let best = xs[0];
              for (const x of xs) if (Math.abs(sx(x) - px) < Math.abs(sx(best) - px)) best = x;
              setHoverX(best);
            }}
            onMouseLeave={() => setHoverX(null)}
            className="block select-none"
          >
            {yTicks.map((t) => (
              <g key={t}>
                <line x1={pad.l} x2={pad.l + iw} y1={sy(t)} y2={sy(t)} stroke="var(--line)" strokeWidth={1} />
                <text x={pad.l - 8} y={sy(t)} dy="0.32em" textAnchor="end" fontSize={11} fill="var(--muted)">
                  {formatY(t)}
                </text>
              </g>
            ))}
            {xTicks.map((t) => (
              <text key={t} x={sx(t)} y={pad.t + ih + 18} textAnchor="middle" fontSize={11} fill="var(--muted)">
                {formatX(t)}
              </text>
            ))}
            <text x={pad.l + iw / 2} y={height - 2} textAnchor="middle" fontSize={11} fill="var(--muted)">
              {xLabel}
            </text>

            {hoverX != null ? <line x1={sx(hoverX)} x2={sx(hoverX)} y1={pad.t} y2={pad.t + ih} stroke="var(--line-strong)" strokeWidth={1} /> : null}

            {visible.map((s) => {
              const pts = [...s.points].sort((a, b) => a.x - b.x);
              const d = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.x)},${sy(p.y)}`).join(" ");
              const last = pts[pts.length - 1];
              return (
                <g key={s.name}>
                  {pts.length > 1 ? <path d={d} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" /> : null}
                  {(s.markers || pts.length === 1) &&
                    pts.map((p) => <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={s.color} stroke="var(--surface)" strokeWidth={2} />)}
                  {visible.length > 1 ? (
                    <text x={sx(last.x) + 8} y={sy(last.y)} dy="0.32em" fontSize={11} fill="var(--text)">
                      {s.name}
                    </text>
                  ) : null}
                </g>
              );
            })}

            {hoverValues.map(({ s, p }) =>
              p ? <circle key={s.name} cx={sx(p.x)} cy={sy(p.y)} r={4.5} fill={s.color} stroke="var(--surface)" strokeWidth={2} /> : null,
            )}
          </svg>
          {hoverX != null ? (
            <div
              className="pointer-events-none absolute top-1 rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs shadow-md"
              style={{ left: Math.min(sx(hoverX) + 10, width - 150) }}
            >
              <div className="mb-0.5 text-muted">
                {xLabel} {formatX(hoverX)}
              </div>
              {hoverValues.map(({ s, p }) => (
                <div key={s.name} className="flex items-center gap-1.5 tabular-nums">
                  <span className="inline-block size-2 rounded-full" style={{ background: s.color }} />
                  <span className="text-muted">{s.name}</span>
                  <span className="ml-auto pl-2">{p ? formatY(p.y) : "—"}</span>
                </div>
              ))}
            </div>
          ) : null}
        </div>
      )}
    </figure>
  );
}
