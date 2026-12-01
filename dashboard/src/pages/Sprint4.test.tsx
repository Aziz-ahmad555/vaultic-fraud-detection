/**
 * Sprint 4 step 7 (D249 section 5), real-data mode: the fraud network shows the rings of the
 * as-of day with score parts and the source; the Model lab shows the committed E6 / E7 / ring
 * tables with their verdicts; the case shows a ring badge and the GraphSAGE score labelled as a
 * challenger, not part of the evaluated MVAF.
 */
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import type { RingsAsOf, Sprint4Case, Sprint4Results } from "../api/types";
import e6 from "../../../research/tables/sprint4/e6_final.json";
import e7 from "../../../research/tables/sprint4/e7_final.json";
import rings from "../../../research/tables/sprint4/exp130_final.json";

vi.mock("../components/NetworkGraph", () => ({ NetworkGraph: () => null }));
vi.mock("../components/Charts", async (orig) => ({ ...(await orig<object>()), Lines: () => null }));

const RESULTS = { e6, e7, rings } as unknown as Sprint4Results;
const RINGS: RingsAsOf = {
  day: 141, variant: "primary", variants: ["primary", "device"], primaryVariant: "primary", labelDelayDays: 30,
  delayNote: "Ring scores use the registered label delay L = 30 days; the selected L = 0 is not applied to rings.",
  flagThreshold: 0.9736, ringsToday: 2, flaggedToday: 1, source: "EXP-130-final/20261201-051041-666509",
  rings: [
    { id: 7, customers: 4, entities: 3, knownLabels: 9, knownFrauds: 3, fraudShare: 0.333, density: 0.5, growth: 0.25, score: 0.98, flagged: true, members: ["u1", "u2", "u3", "u4"], membersTotal: 4 },
    { id: 2, customers: 3, entities: 2, knownLabels: 0, knownFrauds: 0, fraudShare: 0, density: 0.67, growth: 0, score: 0.41, flagged: false, members: ["u5", "u6", "u7"], membersTotal: 3 },
  ],
};
const CASE: Sprint4Case = {
  transaction: 1, gnnScore: 0.214, gnnLabel: "GraphSAGE challenger (EXP-107-final), not part of the evaluated MVAF",
  gnnSource: "EXP-107-final/20261201-022513-465109", ringSource: "EXP-130-final/20261201-051041-666509", primaryVariant: "primary",
  rings: { primary: { inRing: true, flagged: false, score: 0.5, customers: 5 }, device: { inRing: false, flagged: false, score: null, customers: null } },
};
const ringsAsOf = vi.fn(async () => RINGS);

vi.mock("../api", async () => {
  const { createMockApi } = await import("../api/mock/mockApi");
  const real = createMockApi(7);
  return { DATA_SOURCE: "http", api: { ...real, ringsAsOf, sprint4Results: async () => RESULTS, sprint4Case: async () => CASE } };
});

const { AppProvider } = await import("../state/app");
const { Network, RINGS_SOURCE } = await import("./Network");
const { Lab } = await import("./Lab");
const { Case } = await import("./Case");
const { CHALLENGER_LABEL } = await import("../components/Sprint4Case");

function at(path: string, route: string, page: ReactNode) {
  window.localStorage.setItem("evidence-room-prefs-v1", JSON.stringify({ time: 141 * 86400 + 20 * 3600, labelDelayDays: 0 }));
  render(
    <AppProvider>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path={route} element={page} />
        </Routes>
      </MemoryRouter>
    </AppProvider>,
  );
}

describe("Sprint 4 dashboard (real-data mode)", () => {
  it("Fraud network: rings of the as-of day with score parts, the delay note and the source", async () => {
    at("/network", "/network", <Network />);
    const panel = await screen.findByTestId("served-rings");
    expect(screen.queryByText(/not yet built/)).toBeNull();
    expect(panel).toHaveTextContent("Day 141: 2 rings, 1 flagged");
    expect(screen.getByTestId("ring-delay-note")).toHaveTextContent("L = 0 is not applied");
    expect(panel).toHaveTextContent(RINGS_SOURCE);
    expect(panel).toHaveTextContent("EXP-130-final/20261201-051041-666509");
    const rows = within(panel).getAllByRole("row");
    expect(rows[1]).toHaveTextContent(/Ring 7\s*flagged/);
    fireEvent.click(within(panel).getByRole("button", { name: "Ring 7" }));
    const parts = await screen.findByTestId("ring-parts");
    expect(parts).toHaveTextContent("Known-fraud share0.33");
    expect(parts).toHaveTextContent("u1, u2, u3, u4");
    expect(ringsAsOf).toHaveBeenCalled();
  });

  it("Fraud network: switching the entity set asks for that variant", async () => {
    at("/network", "/network", <Network />);
    const panel = await screen.findByTestId("served-rings");
    fireEvent.change(within(panel).getByRole("combobox"), { target: { value: "device" } });
    await waitFor(() => expect(ringsAsOf).toHaveBeenLastCalledWith(expect.anything(), "device"));
  });

  it("Model lab: E6, E7 and ring tables from the committed results, with the registered verdicts", async () => {
    at("/lab", "/lab", <Lab />);
    const s4 = await screen.findByTestId("sprint4-lab");
    expect(s4).toHaveTextContent("H3a (primary): A > C+0.3541");
    expect(s4).toHaveTextContent(/H3c: B > C \(edge leakage\)\+0\.0057.*supported/);
    expect(screen.getByText("GraphSAGE (reads no label)").closest("tr")).toHaveTextContent("0.4230 [0.4064, 0.4408]");
    expect(screen.getByText(/H7a \(primary\)/).closest("tr")).toHaveTextContent("supported, GraphSAGE lower");
    expect(screen.getByTestId("ring-verdicts")).toHaveTextContent("HR1 p 0.920, not supported; HR2 p 0.920, not supported");
    expect(screen.getByText("Device only (descriptive)").closest("tr")).toHaveTextContent("4.33 [3.74, 4.87]");
  });

  it("Case: ring badge and the GraphSAGE score labelled as a challenger", async () => {
    at("/cases", "/cases", <Case />);
    expect(await screen.findByTestId("ring-badge")).toHaveTextContent("Ring member");
    const s4 = await screen.findByTestId("sprint4-case");
    expect(s4).toHaveTextContent("GraphSAGE score0.214");
    expect(screen.getByTestId("challenger-label")).toHaveTextContent(CHALLENGER_LABEL);
    expect(CHALLENGER_LABEL).toBe("Challenger, not part of the evaluated MVAF");
    expect(s4).toHaveTextContent("5 customers, score 0.50");
    expect(s4).toHaveTextContent("not in a ring");
  });
});
