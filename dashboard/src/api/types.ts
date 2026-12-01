/**
 * Typed API contract of the Evidence Room. The mock (api/mock) and the future FastAPI
 * client implement the same `Api` interface; switching is a one-line change in api/index.ts.
 *
 * Row schemas mirror the Python side exactly:
 *   ViewPredictionRow  <- src/vaultic/views/orchestrate.py view_table (decision D42)
 *   DecisionRecord     <- src/vaultic/trust/decision.py decide / CostModel (D43, D45, D46)
 *   Reason             <- src/vaultic/explain/reason_codes.py Reason (D38)
 */

export const VIEWS = ["tabular", "behavioral", "temporal", "graph", "anomaly"] as const;
export type View = (typeof VIEWS)[number];

/** Display names: the roadmap calls the graph view "relational". */
export const VIEW_LABEL: Record<View, string> = {
  tabular: "Tabular",
  behavioral: "Behavioral",
  temporal: "Temporal",
  graph: "Relational",
  anomaly: "Anomaly",
};

/** One row of the out-of-sample view-prediction table (D42). NaN on the Python side is null here. */
export interface ViewPredictionRow {
  TransactionID: number;
  TransactionDT: number; // seconds, relative dataset clock
  day: number;
  fold: string;
  /** "history": training-period context for timelines and the network, not a gate row */
  role: "gate_train" | "test" | "history";
  split: "train" | "validation" | "test" | "unused";
  /** null when the label is not known at the as-of time (label-delay curtain) */
  label: 0 | 1 | null;
  p_tabular: number | null;
  p_behavioral: number | null;
  p_temporal: number | null;
  p_graph: number | null;
  p_anomaly: number | null;
  m_tabular: 0 | 1;
  m_behavioral: 0 | 1;
  m_temporal: 0 | 1;
  m_graph: 0 | 1;
  m_anomaly: 0 | 1;
  c_tabular: number;
  c_behavioral: number;
  c_temporal: number;
  c_graph: number;
  c_anomaly: number;
  disagreement: number;
  ctx_log_amount: number;
  ctx_hist_n_past: number;
  ctx_has_identity: 0 | 1;
  ctx_product: number;
  ctx_hour: number;
}

export const ACTIONS = ["allow", "monitor", "step_up", "hold", "block"] as const;
export type Action = (typeof ACTIONS)[number];
export const ACTION_LABEL: Record<Action, string> = {
  allow: "Allow",
  monitor: "Monitor",
  step_up: "Step-up",
  hold: "Hold",
  block: "Block",
};

export type ConformalSet = "legit" | "fraud" | "uncertain" | "empty";

export interface CostModel {
  c_fp: number;
  c_rev: number;
  c_step: number;
  step_up_success_rate: number;
  legit_step_up_friction: number;
  /** share of held fraud actually stopped (D124); 1 or absent = the evaluated system (D43) */
  hold_success_rate?: number;
}

/**
 * Decision thresholds (expected loss in $, disagreement for t_dis). null = never (inf on the
 * Python side): cost may choose never to block, never to hold or step up by expected loss, or no
 * disagreement rule; every page renders null as "never" (D134).
 */
export interface Thresholds {
  t_monitor: number | null;
  t_step: number | null;
  t_hold: number | null;
  t_block: number | null;
  t_dis: number | null;
}

/** Decision engine output for one transaction (D43). */
export interface DecisionRecord {
  action: Action;
  p: number; // fused, calibrated fraud probability
  expected_loss: number; // p x amount
  conformal_set: ConformalSet;
  disagreement: number;
  /** true when made under the what-if cost mode (illustrative, not the evaluated system) */
  whatIf?: boolean;
}

export interface Reason {
  feature: string;
  text: string;
  points: number; // signed; + raises risk (PDO 20 points, D38)
  view: View;
}

export interface Entities {
  uid: string;
  card: string; // masked card fields combined
  email: string | null;
  address: string | null;
  device: string | null;
}

/** Everything the console shows about one transaction. */
export interface Transaction {
  row: ViewPredictionRow;
  amount: number;
  product: string;
  entities: Entities;
  /** MVAF gate weights; 0 for missing views; available weights sum to 1 */
  weights: Record<View, number>;
  decision: DecisionRecord;
  reasons: Reason[];
  /** the what-if costs that produced `decision` (absent or null: the evaluated system; D155) */
  whatIfCost?: CostModel | null;
  /** inputs of the scoring function, for counterfactuals and the simulator */
  inputs: ScoreInput;
}

/**
 * Inputs of the scoring model (mock: a fixed logistic model). On the real-data backend they are
 * computed from the frozen bundle only where it makes them exact (D126); null = not available,
 * and no page may state a fact from a null field.
 */
export interface ScoreInput {
  amount: number;
  usualAmount: number | null; // customer's median earlier amount; null = no history or not available
  deviceKnown: boolean | null; // seen on an earlier transaction; null = no device or not available
  velocity24h: number | null; // the customer's transactions in the 24 hours before; null = not available
  sharedEntities: number | null; // other customers on the same card in the 7 days before; null = not available
  historyCount: number;
  maskedC13: number | null; // null = not available
  available: Record<View, boolean>;
}

export interface ScoreResult {
  p: number;
  views: Record<View, number | null>;
  weights: Record<View, number>;
  reasons: Reason[];
  decision: DecisionRecord;
}

/** The label delays (days) the dashboard offers; the backend refuses any other (D125). */
export const LABEL_DELAYS = [0, 7, 30, 60] as const;

export interface AsOf {
  time: number; // seconds on the dataset clock
  labelDelayDays: number;
  /**
   * What-if cost parameters sent with the request (D128); null / absent = the evaluated system.
   * The server keeps no what-if state: every response says whether it is what-if (whatIf flags).
   */
  whatIf?: CostModel | null;
}

export interface DaySummary {
  day: number;
  transactions: number;
  alerts: number; // step-up + hold + block
  queue: number; // hold + step-up waiting
  byAction: Record<Action, number>;
  /**
   * One definition of loss (D136), with el = risk x amount per transaction and the share of fraud
   * each decision stops (allow / monitor 0, step-up its success rate, hold its success rate,
   * block 1): expectedFraudStopped = sum share x el; expectedLoss = sum (1 - share) x el =
   * cost.missedFraud. Stopped + loss = the day's expected fraud value.
   */
  expectedFraudStopped: number;
  expectedLoss: number;
  cost: { missedFraud: number; falsePositives: number; reviews: number; stepUps: number };
  riskByHour: { hour: number; count: number; meanRisk: number }[];
  viewAvailability: Record<View, number>; // share of transactions with the view
  /** true when the decisions and costs come from the what-if cost mode */
  whatIf?: boolean;
  /** the what-if costs and thresholds that produced these figures (D155) */
  whatIfCost?: CostModel | null;
  whatIfThresholds?: Thresholds | null;
}

export interface NetworkNode {
  id: string;
  type: "uid" | "card" | "email" | "address" | "device";
  label: string;
  knownFraud: number; // frauds known at as-of (matured labels)
  transactions: number;
  ring: number | null; // ring id when part of a highlighted ring
}
export interface NetworkEdge {
  id: string;
  source: string;
  target: string;
  time: number; // first time the link was seen
}
export interface Ring {
  id: number;
  customers: number;
  knownFrauds: number;
}
export interface Network {
  nodes: NetworkNode[];
  edges: NetworkEdge[];
  rings: Ring[];
  /** true when the entities were picked from what-if decisions (today's holds and blocks) */
  whatIf?: boolean;
}

/** Review budgets K (cases per day) the routing weights were frozen for (E12); no other K (D133). */
export const ROUTING_BUDGETS = [50, 100, 200, 500] as const;

export const POLICIES = ["R1", "R2", "R3", "R4"] as const;
export type Policy = (typeof POLICIES)[number];
export const POLICY_LABEL: Record<Policy, string> = {
  R1: "Top-K by risk",
  R2: "Top-K by expected loss",
  R3: "Expected loss + uncertainty",
  R4: "Expected loss + uncertainty + disagreement",
};
export interface PolicyQueue {
  policy: Policy;
  day: number;
  cases: Transaction[];
  /** outcome on the latest day whose labels are known (as-of minus L) */
  matured: { day: number | null; fraudValueCaught: number; fraudCaught: number; reviews: number };
}

export interface DriftSeriesPoint {
  day: number;
  value: number;
}
export interface DriftAlarm {
  day: number;
  detector: "ADWIN" | "Page-Hinkley" | "PSI" | "Disagreement";
  /** EXP-310 simulation (D220): the policy and seed the alarm belongs to */
  policy?: string;
  seed?: number;
}
export interface RetrainEvent {
  day: number;
  trigger: "schedule" | "alarm";
  /** null where the source does not store it (EXP-310 stores the gain, not both PR-AUCs) */
  prChampion: number | null;
  prChallenger: number | null;
  gainCiLow: number | null;
  gainCiHigh: number | null;
  costChampion: number | null;
  costChallenger: number | null;
  accepted: boolean;
  policy?: string;
  seed?: number;
  /** the gate's reason, e.g. "insufficient evidence" (EXP-310) */
  reason?: string | null;
  gain?: number | null;
}
/** Where the Drift monitor's alarms and retraining come from in http mode (D220). */
export interface DriftSimulation {
  label: string;
  sourceRun: string;
  sourceFile: string;
  seed: number;
  delay: number;
  policies: string;
  /** D221: the model EXP-310 retrains (the frozen B5), not the MVAF this page serves */
  champion?: string;
}
export interface DriftReport {
  /** what today is compared with; never data after the as-of time (D130) */
  reference?: string;
  featurePsi: { feature: string; psi: number }[];
  scorePsi: DriftSeriesPoint[];
  disagreement: DriftSeriesPoint[];
  alarms: DriftAlarm[];
  injected: { day: number; kind: string }[];
  retrains: RetrainEvent[];
  simulation?: DriftSimulation | null;
}

export interface Run {
  id: string;
  name: string;
  kind: "baseline" | "fusion" | "ablation";
  prAuc: number;
  ciLow: number;
  ciHigh: number;
  recallAt1: number;
  cost: number;
  pr: { recall: number; precision: number }[];
  calibration: { predicted: number; observed: number; count: number }[];
}
export interface CostCell {
  c_fp: number;
  step_up_success_rate: number;
  cost: number;
}
/** One ablation row; in http mode from the stage-2 ladder (D121, D220), with its source file. */
export interface AblationRow {
  step: string;
  runId: string;
  source?: string;
  /** this rung minus the previous one (PR-AUC, paired bootstrap, Holm across four steps) */
  stepDiff?: number;
  stepCiLow?: number;
  stepCiHigh?: number;
  stepPHolm?: number;
  stepSupported?: boolean;
  stepSource?: string;
}
export interface Lab {
  runs: Run[];
  ablation: AblationRow[];
  sensitivity: CostCell[];
}

export type Role = "analyst" | "admin";
/** One entry of the persistent audit log (D208): append-only and hash-chained on the server. */
export interface AuditEntry {
  id?: number;
  time: string; // wall-clock ISO time of the action
  analyst: string; // the named analyst ("unknown" when none was set)
  role: Role | "unknown";
  action: string;
  target?: string | null;
  before?: unknown;
  after?: unknown;
  detail: string;
  hash?: string;
}
export interface AuditFilter {
  analyst?: string;
  action?: string;
  limit?: number;
}
export interface AuditVerify {
  ok: boolean;
  entries: number;
  first_bad: number | null;
  reason: string | null;
}
/** Client-side actions the server cannot see; the dashboard reports them explicitly (D208). */
export type AuditEvent = "report_printed" | "whatif_applied" | "whatif_cleared";
export type Feedback = "fraud" | "legit" | "unsure";

/** What-if cost mode (D122, D128): thresholds re-chosen on the calibration days for other costs. */
export interface WhatIf {
  active: boolean;
  available: boolean;
  cost: CostModel;
  thresholds: Thresholds | null;
  note: string;
}

/** About the data source (real-data backend only). */
export interface SourceInfo {
  source: string;
  /** why the decisions contain no Block (cost model), or null */
  noBlockNote: string | null;
  whatIfAvailable: boolean;
}

/** Sprint 4 (D249 section 5): rings of the as-of day from the EXP-130-final rule. */
export interface RingDetail {
  id: number;
  customers: number;
  entities: number;
  knownLabels: number;
  knownFrauds: number;
  fraudShare: number | null;
  density: number | null;
  growth: number | null;
  score: number | null;
  flagged: boolean;
  members: string[];
  membersTotal: number;
}
export interface RingsAsOf {
  day: number;
  variant: string;
  variants: string[];
  primaryVariant: string;
  labelDelayDays: number;
  delayNote: string | null;
  flagThreshold: number;
  ringsToday: number;
  flaggedToday: number;
  source: string;
  rings: RingDetail[];
}
/** Sprint 4: a test transaction's ring features (EXP-130-final) and GraphSAGE challenger score (EXP-107-final). */
export interface Sprint4Case {
  transaction: number;
  gnnScore: number | null;
  gnnLabel: string;
  gnnSource: string;
  rings: Record<string, { inRing: boolean; flagged: boolean; score: number | null; customers: number | null }>;
  ringSource: string;
  primaryVariant: string;
}
export interface Interval {
  mean: number;
  ci_low: number;
  ci_high: number;
}
export interface PairedDiff {
  diff: number;
  ci_low: number;
  ci_high: number;
  p_value: number;
  p_holm?: number;
}
export interface Lift {
  lift: number | null;
  ci_low: number | null;
  ci_high: number | null;
  p_one_sided: number;
  flagged_rows: number;
  flagged_frauds: number;
}
/** The committed Sprint 4 final-run tables (research/tables/sprint4/*.json), unchanged. */
export interface Sprint4Results {
  e6: {
    experiment: string;
    arms: Record<string, { pr_auc: Interval }>;
    holm_family_F_E6: Record<string, PairedDiff>;
    entity_sets_D250: Record<string, Record<string, PairedDiff>>;
    b5_reference: Interval;
    delay_sweep: Record<string, Interval & { L: number; setting: string }>;
    note: string;
  };
  e7: {
    experiment: string;
    pr_auc: Record<string, Interval>;
    holm_family_F_E7: Record<string, PairedDiff>;
    descriptive: Record<string, PairedDiff>;
    note: string;
  };
  rings: {
    experiment: string;
    test_rows: number;
    test_fraud_rate: number;
    holm_family_F_R: Record<string, { p_value: number; p_holm: number }>;
    hr1: Record<string, { transactions: Lift; uid_cluster: Lift }>;
    hr2: Record<string, PairedDiff & { b5_rings_pr_auc: Interval }>;
  };
}

export interface Api {
  /** dataset clock range covered by the data */
  range(): Promise<{ first: number; last: number }>;
  daySummary(asOf: AsOf): Promise<DaySummary>;
  /** transactions with TransactionDT in (from, to], never after as-of */
  stream(asOf: AsOf, from: number, to: number): Promise<Transaction[]>;
  transaction(id: number, asOf: AsOf): Promise<Transaction | null>;
  /** today's alerts (step-up, hold, block), highest risk first */
  alerts(asOf: AsOf): Promise<Transaction[]>;
  customerHistory(uid: string, asOf: AsOf): Promise<Transaction[]>;
  network(asOf: AsOf, focus?: string): Promise<Network>;
  queues(asOf: AsOf, k: number): Promise<PolicyQueue[]>;
  drift(asOf: AsOf): Promise<DriftReport>;
  lab(): Promise<Lab>;
  score(input: ScoreInput): Promise<ScoreResult>;
  /** frozen = true: the evaluated system's thresholds, read-only (real-data backend, D129) */
  thresholds(): Promise<{ thresholds: Thresholds; cost: CostModel; frozen?: boolean }>;
  saveThresholds(t: Thresholds, role: Role): Promise<void>;
  feedback(id: number, label: Feedback, role: Role): Promise<void>;
  auditLog(filter?: AuditFilter): Promise<AuditEntry[]>;
  /** optional: check the audit log's hash chain and anchor (real backend only; tamper-evident, D209) */
  auditVerify?(): Promise<AuditVerify>;
  /** optional: the audit log as CSV (the export is itself recorded; audit "failed" = fail-open, D209) */
  auditExport?(): Promise<{ csv: string; audit?: "failed" }>;
  /** optional: record a client-side action */
  auditEvent?(event: AuditEvent, detail?: string): Promise<void>;
  /** optional (real-data backend): data-source notes */
  info?(): Promise<SourceInfo>;
  /** optional (real-data backend): what-if status for a cost setting (null = the evaluated system) */
  whatIf?(cost: CostModel | null): Promise<WhatIf>;
  /** optional (real-data backend, Sprint 4): rings of the as-of day (EXP-130-final rule) */
  ringsAsOf?(asOf: AsOf, variant?: string): Promise<RingsAsOf>;
  /** optional (real-data backend, Sprint 4): the E6 / E7 / ring final-run tables */
  sprint4Results?(): Promise<Sprint4Results>;
  /** optional (real-data backend, Sprint 4): ring badge and GraphSAGE challenger score of a test transaction */
  sprint4Case?(id: number): Promise<Sprint4Case>;
}
