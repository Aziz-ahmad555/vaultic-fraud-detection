/**
 * Decisions of the Kafka stream scorer (D245, D246): GET /api/stream/decisions, newest first. They exist
 * only on the platform backend with VAULTIC_STORE=postgres; anywhere else (the plain demo backend, the
 * mock data source, a 501) this returns null and the panel stays hidden.
 */
import { apiBase, apiFetch, isMockSource, withAuth } from "./auth";
import { identityHeaders } from "./identity";
import type { Action } from "./types";

export interface StreamDecision {
  id: number;
  transaction_id: number;
  action: Action;
  risk: number | null;
  model_version: string;
  decided_at: string;
}

export async function loadStreamDecisions(limit = 20): Promise<StreamDecision[] | null> {
  if (isMockSource()) return null;
  try {
    const res = await withAuth(apiFetch())(`${apiBase()}/api/stream/decisions?limit=${limit}`, { headers: identityHeaders() });
    if (!res.ok) return null;
    const body = (await res.json()) as unknown;
    return Array.isArray(body) ? (body as StreamDecision[]) : null;
  } catch {
    return null;
  }
}
