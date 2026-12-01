import type { Interval, PairedDiff, Sprint4Results } from "../api/types";
import { Legend, Lines } from "./Charts";

/**
 * Sprint 4 final-run tables in the Model lab (D249 section 5): E6 graph leakage, the label-delay
 * sweep, E7 GraphSAGE vs XGBoost, and the ring lift. Numbers are the committed
 * research/tables/sprint4/*.json files, unchanged; verdicts follow the pre-registration.
 */
const ci = (x: Interval) => `${x.mean.toFixed(4)} [${x.ci_low.toFixed(4)}, ${x.ci_high.toFixed(4)}]`;
const sign = (x: number) => `${x >= 0 ? "+" : ""}${x.toFixed(4)}`;
const diff = (d: PairedDiff) => `${sign(d.diff)} [${sign(d.ci_low)}, ${sign(d.ci_high)}]`;
const pHolm = (d: PairedDiff) => (d.p_holm == null ? "–" : d.p_holm < 0.001 ? "< 0.001" : d.p_holm.toFixed(3));

const E6_ARMS: [string, string][] = [
  ["A", "A: all edges, all labels"],
  ["B", "B: all edges, labels known by t − 30 days"],
  ["C", "C: past edges, labels known by t − 30 days"],
];
const E6_HYP: [string, string, string][] = [
  ["A-C", "H3a (primary)", "A > C"],
  ["A-B", "H3b", "A > B (label leakage)"],
  ["B-C", "H3c", "B > C (edge leakage)"],
];
const E7_MODELS: [string, string][] = [
  ["gnn", "GraphSAGE (reads no label)"],
  ["xgb", "Graph features + XGBoost"],
  ["xgb_no_label", "XGBoost without graph label columns (descriptive)"],
];
const RING_VARIANT: Record<string, string> = {
  primary: "Card, device, billing region (pre-registered)",
  device: "Device only (descriptive)",
  card_device: "Card and device (descriptive)",
};

/** The sweep's PR-AUC range with a margin: the differences are a few points, invisible from 0. */
function sweepDomain(values: number[]): [number, number] {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const pad = Math.max(0.005, (hi - lo) * 0.25);
  return [lo - pad, hi + pad];
}

/** A one-sided "greater" hypothesis is supported when its Holm-corrected p is below 0.05 and the gap is positive. */
function verdict(d: PairedDiff, twoSided = false) {
  const ok = (d.p_holm ?? d.p_value) < 0.05 && (twoSided || d.diff > 0);
  return ok ? "supported" : "not supported";
}

export function Sprint4Lab({ results }: { results: Sprint4Results }) {
  const { e6, e7, rings } = results;
  const sweep = (s: string) =>
    Object.values(e6.delay_sweep)
      .filter((p) => p.setting === s)
      .sort((a, b) => a.L - b.L)
      .map((p) => ({ x: p.L, y: p.mean }));
  return (
    <>
      <div className="grid-2" data-testid="sprint4-lab">
        <section className="pane">
          <div className="pane-head">
            <h2>Graph leakage, settings A / B / C <span className="muted small">{e6.experiment}, test period</span></h2>
          </div>
          <div className="table-wrap">
            <table className="data">
              <caption className="visually-hidden">E6 PR-AUC by graph leakage setting</caption>
              <thead>
                <tr>
                  <th scope="col">Setting</th>
                  <th scope="col" className="num">PR-AUC [95% CI]</th>
                </tr>
              </thead>
              <tbody>
                {E6_ARMS.map(([k, name]) => (
                  <tr key={k}>
                    <td>{name}</td>
                    <td className="num">{ci(e6.arms[k].pr_auc)}</td>
                  </tr>
                ))}
                <tr>
                  <td>B5, no graph features</td>
                  <td className="num">{ci(e6.b5_reference)}</td>
                </tr>
              </tbody>
            </table>
            <table className="data" style={{ marginTop: 12 }}>
              <caption className="visually-hidden">E6 hypotheses, Holm family F-E6</caption>
              <thead>
                <tr>
                  <th scope="col">Hypothesis</th>
                  <th scope="col" className="num">Gap [95% CI]</th>
                  <th scope="col" className="num">Holm p</th>
                  <th scope="col">Verdict</th>
                </tr>
              </thead>
              <tbody>
                {E6_HYP.map(([k, h, what]) => {
                  const d = e6.holm_family_F_E6[k];
                  return (
                    <tr key={k}>
                      <td>{h}: {what}</td>
                      <td className="num">{diff(d)}</td>
                      <td className="num">{pHolm(d)}</td>
                      <td>{verdict(d)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="muted xs pane-body">
            B − C with device-only or card-and-device entities (descriptive): {Object.entries(e6.entity_sets_D250).map(([k, v]) => `${k} ${diff(v["B-C"])}`).join("; ")}. {e6.note}
          </p>
        </section>
        <section className="pane">
          <div className="pane-head">
            <h2>Label-delay sweep <span className="muted small">{e6.experiment}, descriptive</span></h2>
          </div>
          <div className="pane-body">
            <Lines
              xLabel="label delay L (days)"
              yLabel="PR-AUC"
              yDomain={sweepDomain(Object.values(e6.delay_sweep).map((p) => p.mean))}
              format={(v) => v.toFixed(3)}
              series={[
                { name: "Setting B", color: "var(--ink)", dashed: false, points: sweep("B") },
                { name: "Setting C", color: "var(--graphite)", dashed: true, points: sweep("C") },
              ]}
            />
            <Legend items={[{ label: "Setting B", color: "var(--ink)", dashed: false }, { label: "Setting C", color: "var(--graphite)", dashed: true }]} />
            <p className="muted xs">L varies for the graph features only. No hypothesis is tested on this curve.</p>
          </div>
        </section>
      </div>
      <div className="grid-2">
        <section className="pane">
          <div className="pane-head">
            <h2>GraphSAGE vs graph features + XGBoost <span className="muted small">{e7.experiment}, test period</span></h2>
          </div>
          <div className="table-wrap">
            <table className="data">
              <caption className="visually-hidden">E7 PR-AUC</caption>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col" className="num">PR-AUC [95% CI]</th>
                </tr>
              </thead>
              <tbody>
                {E7_MODELS.map(([k, name]) => (
                  <tr key={k}>
                    <td>{name}</td>
                    <td className="num">{ci(e7.pr_auc[k])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <table className="data" style={{ marginTop: 12 }}>
              <caption className="visually-hidden">E7 hypotheses, Holm family F-E7</caption>
              <thead>
                <tr>
                  <th scope="col">Hypothesis (two-sided)</th>
                  <th scope="col" className="num">GraphSAGE − XGBoost</th>
                  <th scope="col" className="num">Holm p</th>
                  <th scope="col">Verdict</th>
                </tr>
              </thead>
              <tbody>
                {[["all_test_rows", "H7a (primary): all test rows"], ["graph_available_rows", "H7b: rows with graph evidence"]].map(([k, name]) => {
                  const d = e7.holm_family_F_E7[k];
                  return (
                    <tr key={k}>
                      <td>{name}</td>
                      <td className="num">{diff(d)}</td>
                      <td className="num">{pHolm(d)}</td>
                      <td>{verdict(d, true)}{d.diff < 0 ? ", GraphSAGE lower" : ""}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="muted xs pane-body">{e7.note}</p>
        </section>
        <section className="pane">
          <div className="pane-head">
            <h2>Fraud rings <span className="muted small">{rings.experiment}, test period</span></h2>
          </div>
          <div className="table-wrap">
            <table className="data">
              <caption className="visually-hidden">Ring lift and ring features added to B5</caption>
              <thead>
                <tr>
                  <th scope="col">Entity set</th>
                  <th scope="col" className="num">Flagged rows (frauds)</th>
                  <th scope="col" className="num">HR1 lift [95% CI]</th>
                  <th scope="col" className="num">HR2: B5 + rings − B5</th>
                </tr>
              </thead>
              <tbody>
                {Object.keys(rings.hr1).map((v) => {
                  const a = rings.hr1[v].transactions;
                  return (
                    <tr key={v}>
                      <td>{RING_VARIANT[v] ?? v}</td>
                      <td className="num">{a.flagged_rows} ({a.flagged_frauds})</td>
                      <td className="num">{a.lift == null ? "–" : `${a.lift.toFixed(2)} [${a.ci_low!.toFixed(2)}, ${a.ci_high!.toFixed(2)}]`}</td>
                      <td className="num">{diff(rings.hr2[v])}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="muted xs pane-body" data-testid="ring-verdicts">
            Holm family F-R (pre-registered entity set): HR1 p {rings.holm_family_F_R.HR1.p_holm.toFixed(3)},{" "}
            {rings.holm_family_F_R.HR1.p_holm < 0.05 ? "supported" : "not supported"}; HR2 p {rings.holm_family_F_R.HR2.p_holm.toFixed(3)},{" "}
            {rings.holm_family_F_R.HR2.p_holm < 0.05 ? "supported" : "not supported"}. Lift = fraud rate among flagged rows / test fraud rate (
            {(100 * rings.test_fraud_rate).toFixed(2)}% on {rings.test_rows.toLocaleString("en-US")} rows).
          </p>
        </section>
      </div>
    </>
  );
}
