import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api, DATA_SOURCE } from "../api";
import type { NetworkNode, RingDetail, RingsAsOf } from "../api/types";
import { WhatIfBadge } from "../components/Badges";
import { NetworkGraph } from "../components/NetworkGraph";
import { Empty, ErrorState, Loading } from "../components/States";
import { fmtClock } from "../lib/format";
import { useData } from "../lib/useData";
import { asOfKey } from "../lib/whatIf";
import { useApp } from "../state/app";

/** Real-data mode: rings come from the Sprint 4 ring rule (EXP-130-final), not from the graph data. */
const SERVED_RINGS = DATA_SOURCE === "http";
/** Sprint 4 (D249 section 5): what the served rings are, said next to them. */
export const RINGS_SOURCE =
  "Rings of the as-of day from the EXP-130-final rule: customers linked through non-hub cards, devices or billing regions in the 30 days before the day, at least 3 customers. Score = mean rank of known-fraud share, density and growth against training-day rings; flagged = score at or above the threshold frozen on validation. As registered, flagged rings did not hold more later fraud (HR1 not supported).";
const VARIANT_LABEL: Record<string, string> = {
  primary: "Card, device, billing region (pre-registered)",
  device: "Device only (descriptive)",
  card_device: "Card and device (descriptive)",
};
const fmt2 = (x: number | null) => (x == null ? "–" : x.toFixed(2));

const TYPE_LABEL: Record<NetworkNode["type"], string> = {
  uid: "Customer",
  card: "Card",
  email: "Email domain",
  address: "Billing region",
  device: "Device",
};

export function Network() {
  const { asOf, range } = useApp();
  const [params] = useSearchParams();
  const [focus, setFocus] = useState<string | null>(params.get("focus"));
  const [selected, setSelected] = useState<string | null>(null);
  const [until, setUntil] = useState(asOf.time);
  useEffect(() => setUntil(asOf.time), [asOf.time]);
  const [variant, setVariant] = useState<string | undefined>(undefined);
  const [ring, setRing] = useState<RingDetail | null>(null);
  const raw = useData(() => api.network(asOf, focus ?? undefined), [asOfKey(asOf), focus]);
  const served = useData(
    () => (SERVED_RINGS && api.ringsAsOf ? api.ringsAsOf(asOf, variant) : Promise.resolve(null)),
    [asOf.time, asOf.labelDelayDays, variant],
  );
  useEffect(() => setRing(null), [asOf.time, variant]);
  // the chosen served ring's customers are drawn as ring members (thick border)
  const net = useMemo(() => {
    if (!raw.data || !ring) return raw;
    const members = new Set(ring.members.map((u) => `uid:${u}`));
    return { ...raw, data: { ...raw.data, nodes: raw.data.nodes.map((n) => (members.has(n.id) ? { ...n, ring: ring.id + 1 } : n)) } };
  }, [raw, ring]);
  const node = useMemo(() => net.data?.nodes.find((n) => n.id === selected) ?? null, [net.data, selected]);
  const nodeRing = node && ring && ring.members.includes(node.label) && node.type === "uid" ? ring : null;
  const showRing = (r: RingDetail) => {
    setRing(r);
    setSelected(null);
    if (r.members.length) setFocus(`uid:${r.members[0]}`);
  };
  const shownEdges = net.data?.edges.filter((e) => e.time <= until).length ?? 0;

  return (
    <div className="page">
      <div className="page-head">
        <h1>Fraud network</h1>
        <p className="muted small">
          Customers linked through cards, devices, email domains and billing regions. Only links seen by {fmtClock(until)} are drawn; fraud counts use
          labels known at the as-of time.
        </p>
      </div>
      <div className="toolbar">
        {net.data?.whatIf && <WhatIfBadge />}
        {focus ? (
          <>
            <button type="button" className="btn" onClick={() => { setFocus(null); setSelected(null); setRing(null); }}>
              {SERVED_RINGS ? "Back to today's holds and blocks" : "Show all rings"}
            </button>
            <span className="small">Showing two links around {focus.replace(":", " ")}</span>
          </>
        ) : (
          <span className="small muted">
            {SERVED_RINGS
              ? "Showing the entities of today's holds and blocks. Click an entity or a ring, then expand it."
              : "Showing rings: linked customers with at least two confirmed frauds. Click an entity, then expand it."}
          </span>
        )}
      </div>
      <div className="grid-network">
        <section className="pane" aria-label="Entity graph">
          {net.loading && !net.data && <Loading what="the network" />}
          {net.error && <ErrorState what="the network" error={net.error} onRetry={net.reload} />}
          {net.data && net.data.nodes.length === 0 && (
            SERVED_RINGS && ring ? (
              <Empty title={`No links of ring ${ring.id} in the served data yet`}>
                The ring was found from the 30 days before day {served.data?.day}; the served data holds the test period only (from day 151), so its
                earlier links are not drawn. Later test days show more of them.
              </Empty>
            ) : SERVED_RINGS ? (
              <Empty title="No holds or blocks at this as-of time">Move the as-of date forward.</Empty>
            ) : (
              <Empty title="No rings at this as-of time">
                Rings need at least two confirmed frauds, and labels arrive {asOf.labelDelayDays} days late. Move the as-of date forward or shorten the label
                delay.
              </Empty>
            )
          )}
          {net.data && net.data.nodes.length > 0 && (
            <NetworkGraph network={net.data} until={until} focus={focus} onSelect={setSelected} label={`Entity graph with ${net.data.nodes.length} entities and ${shownEdges} links`} />
          )}
          <div className="pane-body slider-row">
            <label htmlFor="net-time" className="small">Time</label>
            <input
              id="net-time"
              type="range"
              min={range.first}
              max={asOf.time}
              step={3600}
              value={until}
              onChange={(e) => setUntil(Number(e.target.value))}
              aria-valuetext={fmtClock(until)}
            />
            <output className="num small slider-out">
              <span>{fmtClock(until)}</span>
              <span className="muted">{shownEdges} links</span>
            </output>
          </div>
        </section>
        <aside className="pane" aria-label="Details">
          <div className="pane-head">
            <h2>{node ? TYPE_LABEL[node.type] : "Rings"}</h2>
          </div>
          <div className="pane-body">
            {node ? (
              <>
                <dl className="facts">
                  <dt>Entity</dt>
                  <dd>{node.label}</dd>
                  <dt>Transactions</dt>
                  <dd className="num">{node.transactions}</dd>
                  <dt>Confirmed frauds</dt>
                  <dd className="num">{node.knownFraud}</dd>
                  <dt>Ring</dt>
                  <dd>
                    {SERVED_RINGS
                      ? nodeRing
                        ? `Ring ${nodeRing.id} of day ${served.data?.day} (EXP-130-final)`
                        : "Not in the chosen ring"
                      : node.ring
                        ? `Ring ${node.ring}`
                        : "Not part of a ring"}
                  </dd>
                </dl>
                <div className="actions" style={{ marginTop: 12 }}>
                  <button type="button" className="btn btn-primary" onClick={() => setFocus(node.id)}>
                    Expand this entity
                  </button>
                  <button type="button" className="btn" onClick={() => setSelected(null)}>
                    Back to rings
                  </button>
                </div>
              </>
            ) : SERVED_RINGS ? (
              <ServedRings data={served} variant={variant} onVariant={setVariant} chosen={ring} onPick={showRing} />
            ) : net.data && net.data.rings.length ? (
              <table className="data">
                <caption className="visually-hidden">Rings with confirmed frauds</caption>
                <thead>
                  <tr>
                    <th scope="col">Ring</th>
                    <th scope="col" className="num">Customers</th>
                    <th scope="col" className="num">Confirmed frauds</th>
                  </tr>
                </thead>
                <tbody>
                  {net.data.rings.map((r) => (
                    <tr key={r.id}>
                      <td>Ring {r.id}</td>
                      <td className="num">{r.customers}</td>
                      <td className="num">{r.knownFrauds}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="muted small">No rings yet at this as-of time.</p>
            )}
            <ul className="legend" style={{ marginTop: 16 }}>
              <li>Circle: customer</li>
              <li>Square: card</li>
              <li>Diamond: device</li>
              <li>Triangle: email domain</li>
              <li>Hexagon: billing region</li>
              <li><span className="swatch" style={{ background: "var(--risk-3)" }} /> Has confirmed fraud</li>
              <li><span className="swatch" style={{ borderColor: "var(--risk-5)", borderWidth: 3 }} /> Ring member</li>
              <li><span className="swatch line" style={{ borderTopColor: "var(--view-relational)" }} /> Link (relational view colour)</li>
            </ul>
          </div>
        </aside>
      </div>
    </div>
  );
}

function ServedRings({ data, variant, onVariant, chosen, onPick }: {
  data: ReturnType<typeof useData<RingsAsOf | null>>;
  variant: string | undefined;
  onVariant: (v: string) => void;
  chosen: RingDetail | null;
  onPick: (r: RingDetail) => void;
}) {
  if (data.loading && !data.data) return <Loading what="rings" />;
  if (data.error) return <ErrorState what="rings" error={data.error} onRetry={data.reload} />;
  const r = data.data;
  if (!r) return <p className="muted small">Rings are served by the final-run backend only.</p>;
  return (
    <div data-testid="served-rings">
      <label className="small field-inline" style={{ display: "block", marginBottom: 8 }}>
        Entity set{" "}
        <select value={variant ?? r.variant} onChange={(e) => onVariant(e.target.value)}>
          {r.variants.map((v) => (
            <option key={v} value={v}>{VARIANT_LABEL[v] ?? v}</option>
          ))}
        </select>
      </label>
      <p className="small">
        Day {r.day}: {r.ringsToday} rings, {r.flaggedToday} flagged (score ≥ {r.flagThreshold.toFixed(3)}). Labels known by the start of the day, L = {r.labelDelayDays} days.
      </p>
      {r.delayNote && <p className="curtain xs" style={{ padding: "4px 6px" }} data-testid="ring-delay-note">{r.delayNote}</p>}
      {r.rings.length ? (
        <table className="data">
          <caption className="visually-hidden">Rings of the as-of day, highest score first</caption>
          <thead>
            <tr>
              <th scope="col">Ring</th>
              <th scope="col" className="num">Customers</th>
              <th scope="col" className="num">Known frauds / labels</th>
              <th scope="col" className="num">Score</th>
            </tr>
          </thead>
          <tbody>
            {r.rings.map((x) => (
              <tr key={x.id} aria-selected={chosen?.id === x.id}>
                <td>
                  <button type="button" className="btn-link" onClick={() => onPick(x)}>Ring {x.id}</button>
                  {x.flagged && <span className="badge" style={{ marginLeft: 6 }}>flagged</span>}
                </td>
                <td className="num">{x.customers}</td>
                <td className="num">{x.knownFrauds} / {x.knownLabels}</td>
                <td className="num">{fmt2(x.score)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="muted small">No rings on this day.</p>
      )}
      {chosen && (
        <dl className="facts" style={{ marginTop: 12 }} data-testid="ring-parts">
          <dt>Ring {chosen.id}</dt>
          <dd>{chosen.customers} customers, {chosen.entities} entities</dd>
          <dt>Known-fraud share</dt>
          <dd className="num">{fmt2(chosen.fraudShare)}</dd>
          <dt>Density</dt>
          <dd className="num">{fmt2(chosen.density)}</dd>
          <dt>Growth (new in 7 days)</dt>
          <dd className="num">{fmt2(chosen.growth)}</dd>
          <dt>Members</dt>
          <dd>{chosen.members.join(", ")}{chosen.membersTotal > chosen.members.length ? ` and ${chosen.membersTotal - chosen.members.length} more` : ""}</dd>
        </dl>
      )}
      <p className="mock-note xs" style={{ whiteSpace: "normal", marginTop: 8 }}>{RINGS_SOURCE} Source: {r.source}.</p>
    </div>
  );
}
