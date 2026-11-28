import { useEffect, useState } from "react";
import { loadStreamDecisions, type StreamDecision } from "../api/streamDecisions";
import { DecisionBadge, RiskCell } from "./Badges";

const EVERY_MS = 5000;

/**
 * The Kafka stream scorer's newest decisions (D246), refreshed every 5 s. Hidden when the backend has none
 * to show (no platform backend, no PostgreSQL store, the mock data source).
 */
export function StreamDecisions() {
  const [rows, setRows] = useState<StreamDecision[] | null>(null);
  useEffect(() => {
    let live = true;
    const load = () => loadStreamDecisions(20).then((r) => live && setRows(r));
    load();
    const timer = setInterval(load, EVERY_MS);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, []);
  if (rows === null) return null;
  return (
    <section className="pane" aria-labelledby="stream-decisions-title">
      <div className="pane-head">
        <h2 id="stream-decisions-title">Kafka stream scorer</h2>
        <p className="muted small">
          Decisions of the stream scorer (frozen system, MVAF + E12), newest first. Start a replay with
          <code> python -m vaultic.infra.replay</code>.
        </p>
      </div>
      {rows.length === 0 ? (
        <p className="pane-body muted small">No stream decisions yet.</p>
      ) : (
        <div className="table-wrap">
          <table className="data">
            <caption className="visually-hidden">Stream-scored decisions, newest first</caption>
            <thead>
              <tr>
                <th scope="col">Transaction</th>
                <th scope="col" className="num">Risk</th>
                <th scope="col">Decision</th>
                <th scope="col">Scored at</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((d) => (
                <tr key={d.id}>
                  <td className="num">{d.transaction_id}</td>
                  <td className="num">{d.risk === null ? "-" : <RiskCell p={d.risk} />}</td>
                  <td>
                    <DecisionBadge action={d.action} />
                  </td>
                  <td className="muted small">{new Date(d.decided_at).toLocaleTimeString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
