export interface StageSeries {
  key: string;
  name: string; // legend + lane label
  color: string; // CSS colour token
  shape: "square" | "circle" | "diamond";
  hollow?: boolean;
}

export interface StageRow {
  label: string;
  values: Record<string, number>; // stage key -> MRR@10
}

/**
 * MRR@10 per model under each evaluation stage, on one fixed 0-1 axis so the drop from the
 * generated proxy to human-written queries is visible at its true size. Each stage has its own
 * lane within a row, marker shape and legend entry, so identity is never colour alone; native
 * <title> gives hover text and the caller renders the same numbers as a table.
 */
export function StageComparison({ rows, stages }: { rows: StageRow[]; stages: StageSeries[] }) {
  const W = 640;
  const pad = { l: 96, r: 108, t: 12, b: 44 };
  const lane = 15;
  const rowH = lane * stages.length + 22;
  const H = pad.t + rows.length * rowH + pad.b;
  const x = (v: number) => pad.l + v * (W - pad.l - pad.r);
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  const mark = (s: StageSeries, cx: number, cy: number) => {
    const fill = s.hollow ? "var(--surface)" : s.color;
    const common = { fill, stroke: s.hollow ? s.color : "var(--surface)", strokeWidth: 2 };
    if (s.shape === "circle") return <circle cx={cx} cy={cy} r={5.5} {...common} />;
    if (s.shape === "square") return <rect x={cx - 5} y={cy - 5} width={10} height={10} rx={1.5} {...common} />;
    return <rect x={cx - 5} y={cy - 5} width={10} height={10} rx={1.5} transform={`rotate(45 ${cx} ${cy})`} {...common} />;
  };

  return (
    <figure>
      <ul className="mb-3 flex flex-wrap gap-x-6 gap-y-1 text-sm text-fg-2" aria-hidden>
        {stages.map((s) => (
          <li key={s.key} className="flex items-center gap-2">
            <svg width="14" height="14" aria-hidden>
              {mark(s, 7, 7)}
            </svg>
            {s.name}
          </li>
        ))}
      </ul>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="h-auto w-full"
        role="img"
        aria-label="MRR@10 for each model on the generated proxy, human validation and the final held-out test. Values are listed in the table."
      >
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={pad.t} y2={H - pad.b + 4} stroke="var(--line)" />
            <text x={x(t)} y={H - pad.b + 22} textAnchor="middle" fontSize="12" className="fill-fg-3 num">
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        <text x={(pad.l + W - pad.r) / 2} y={H - 6} textAnchor="middle" fontSize="12" className="fill-fg-3">
          MRR@10 (higher is better)
        </text>
        {rows.map((row, i) => {
          const cy0 = pad.t + i * rowH + 11;
          return (
            <g key={row.label}>
              <text x={0} y={cy0 + ((stages.length - 1) * lane) / 2 + 5} fontSize="14" className="fill-fg">
                {row.label}
              </text>
              {stages.map((s, j) => {
                const v = row.values[s.key];
                if (v === undefined) return null;
                const cy = cy0 + j * lane;
                return (
                  <g key={s.key}>
                    <title>{`${row.label}, ${s.name}: ${v.toFixed(3)}`}</title>
                    <line x1={x(0)} x2={x(v)} y1={cy} y2={cy} stroke="var(--line-strong)" strokeWidth="1" />
                    {mark(s, x(v), cy)}
                    {i === 0 && (
                      <text x={W - pad.r + 14} y={cy + 4} fontSize="11" className="fill-fg-3">
                        {s.name.split(" (")[0]}
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
