import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { configureAuth, resetAuthForTests, setMockMode } from "../api/auth";
import { StreamDecisions } from "./StreamDecisions";

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

afterEach(() => resetAuthForTests());

describe("StreamDecisions (D246)", () => {
  it("lists the stream scorer's newest decisions", async () => {
    configureAuth("http://api", async (url: string) => {
      expect(url).toBe("http://api/api/stream/decisions?limit=20");
      return json(200, [{ id: 2, transaction_id: 3663550, action: "step_up", risk: 0.7, model_version: "v", decided_at: "2026-11-27T10:00:00+00:00" }]);
    });
    render(<StreamDecisions />);
    expect(await screen.findByText("3663550")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Kafka stream scorer" })).toBeTruthy();
  });

  it("stays hidden without stream decisions: 501, 404 or the mock data source", async () => {
    for (const res of [json(501, { detail: "needs VAULTIC_STORE=postgres" }), json(404, { detail: "Not Found" })]) {
      resetAuthForTests();
      configureAuth("http://api", async () => res.clone());
      const { container, unmount } = render(<StreamDecisions />);
      await new Promise((r) => setTimeout(r, 20));
      expect(container.innerHTML).toBe("");
      unmount();
    }
    resetAuthForTests();
    setMockMode();
    const { container } = render(<StreamDecisions />);
    await new Promise((r) => setTimeout(r, 20));
    expect(container.innerHTML).toBe("");
  });
});
