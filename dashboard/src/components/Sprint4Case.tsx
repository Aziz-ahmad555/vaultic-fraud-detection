import type { Sprint4Case } from "../api/types";

/** Sprint 4 (D249 section 5): the GraphSAGE score is never mixed with the evaluated system's scores. */
export const CHALLENGER_LABEL = "Challenger, not part of the evaluated MVAF";

const VARIANT: Record<string, string> = {
  primary: "card, device, billing region (pre-registered)",
  device: "device only (descriptive)",
  card_device: "card and device (descriptive)",
};

/** "Ring member" badge for the case header: the customer was in a ring of the transaction's day. */
export function RingBadge({ data }: { data: Sprint4Case | null }) {
  const r = data?.rings[data.primaryVariant];
  if (!r?.inRing) return null;
  return (
    <span className="badge" data-testid="ring-badge" title={`EXP-130-final ring rule, ${VARIANT[data!.primaryVariant] ?? data!.primaryVariant}`}>
      {r.flagged ? "Flagged ring member" : "Ring member"}
    </span>
  );
}

/** Ring features and the GraphSAGE challenger score of a test transaction. */
export function GraphChallenger({ data, error }: { data: Sprint4Case | null; error: Error | null }) {
  if (error) return <p className="muted small">Not available for this transaction ({error.message}).</p>;
  if (!data) return null;
  return (
    <div data-testid="sprint4-case">
      <p className="small" style={{ display: "flex", justifyContent: "space-between" }}>
        <span>GraphSAGE score</span>
        <span className="num">{data.gnnScore == null ? "not available" : data.gnnScore.toFixed(3)}</span>
      </p>
      <p className="mock-note xs" style={{ display: "inline-block" }} data-testid="challenger-label">
        {CHALLENGER_LABEL}
      </p>
      <p className="muted xs">
        {data.gnnLabel}: a label-free graph model that scored 0.128 PR-AUC below graph features + XGBoost on the test period. It does not change this decision.
      </p>
      <ul className="m0 p0" style={{ listStyle: "none" }}>
        {Object.entries(data.rings).map(([v, r]) => (
          <li key={v} className="small" style={{ display: "flex", justifyContent: "space-between", padding: "2px 0" }}>
            <span>Ring, {VARIANT[v] ?? v}</span>
            <span className={r.inRing ? "num" : "muted"}>
              {r.inRing ? `${r.customers} customers, score ${r.score!.toFixed(2)}${r.flagged ? ", flagged" : ""}` : "not in a ring"}
            </span>
          </li>
        ))}
      </ul>
      <p className="muted xs">Rings of the transaction's day, from earlier days only, labels with L = 30 days. Source: {data.ringSource}, {data.gnnSource}.</p>
    </div>
  );
}
