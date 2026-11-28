"""Platform measurements on one laptop (Sprint 3 step 3.6, D246). Not a capacity claim; the large load test
stays dropped (D31).

    python -m vaultic.infra.bench                 real data; Docker (PostgreSQL, Redis, Kafka) running
    python -m vaultic.infra.bench --synthetic --out <file>    CI: synthetic data, only that it runs

Per run (three runs; the README reports the median of the runs):
- stream: one window of test-period transactions through Kafka into the stream scorer (the frozen system,
  D245). The first 120 are sent at 1 per second: end-to-end latency per event = producer send to the
  scorer's tx.scored delivery, p50 / p95 / p99. The next 500 are sent at once: sustained throughput of one
  scorer (events per second while it works through the backlog).
- API: the main routes (day summary, alerts, network, queues) over real HTTP (uvicorn, the platform server),
  30 requests each after a warm-up, without Redis and with Redis (VAULTIC_CACHE=redis: hits after the
  first request).
- login: POST /api/auth/login (Argon2id) 20 times, on a throwaway PostgreSQL schema with a generated bench
  user and secret, dropped afterwards.
The result, with the commit and the machine, goes to research/tables/platform/bench.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "research" / "tables" / "platform" / "bench.json"
RUNS = 3
PACED, BURST = 120, 500
API_ROUTES = ("/api/day-summary", "/api/alerts", "/api/network", "/api/queues")
API_REPEATS = 30
LOGINS = 20


def pct(values, qs=(50, 95, 99)) -> dict:
    v = np.asarray(values, dtype=float)
    if not len(v):
        return {f"p{q}": None for q in qs}
    return {f"p{q}": round(float(np.percentile(v, q)), 2) for q in qs}


def machine() -> dict:
    import psutil

    return {"os": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
            "python": platform.python_version()}  # fmt: skip


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=REPO, check=True).stdout.strip()  # fmt: skip
    except Exception:  # noqa: BLE001
        return "unknown"


# ---- stream --------------------------------------------------------------------------------------------
def stream_run(window, process, env=None, topics=None, log=print) -> dict:
    """Send the window (the first PACED rows at 1 per second, the rest at once) and score it with
    `process(decoded message) -> result dict`; returns latency and throughput."""
    from confluent_kafka import KafkaError, TopicPartition

    from vaultic.infra import kafka
    from vaultic.infra.stream import decode, encode, raw_columns

    topics = tuple(topics or kafka.TOPICS)
    kafka.recreate_topics(env, topics)
    cols = raw_columns(window.columns)
    run = uuid.uuid4().hex[:12]
    sent_at: dict[int, float] = {}
    delivered: dict[int, float] = {}

    def produce():
        p = kafka.producer(env)
        start = time.perf_counter()
        for i, (_, row) in enumerate(window.iterrows()):
            if i < PACED:
                wait = start + i * 1.0 - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            sent_at[i] = time.perf_counter()
            p.produce(topics[0], encode(i, run, row, cols))
            p.poll(0)
        p.flush(60)

    sender = threading.Thread(target=produce, daemon=True)
    c = kafka.consumer(f"vaultic-bench-{run}", env)
    c.assign([TopicPartition(topics[0], 0, 0)])
    out = kafka.producer(env)
    sender.start()
    done, burst_start = 0, None
    try:
        while done < len(window):
            m = c.poll(5.0)
            if m is None:
                continue
            if m.error():
                if m.error().code() == KafkaError._PARTITION_EOF:
                    continue
                raise RuntimeError(str(m.error()))
            msg = decode(m.value())
            if msg["seq"] == PACED:
                burst_start = time.perf_counter()
            result = process(msg)
            seq = msg["seq"]

            def on_delivery(err, _m, seq=seq):
                if err is None:
                    delivered[seq] = time.perf_counter()

            out.produce(topics[1], json.dumps(result).encode(), on_delivery=on_delivery)
            if seq < PACED:
                # wait for the broker's acknowledgement now: the delivery callback fires only inside
                # poll/flush, so without this the next event's scoring would be counted as latency
                out.flush(10)
            else:
                out.poll(0)
            done += 1
            if done % 100 == 0:
                log(f"bench stream {done}/{len(window)}")
    finally:
        out.flush(60)
        c.close()
        sender.join(60)
    burst_end = time.perf_counter()
    lat = [
        (delivered[i] - sent_at[i]) * 1000 for i in range(min(PACED, len(window))) if i in delivered
    ]
    n_burst = len(window) - PACED
    return {"end_to_end_ms": pct(lat), "paced_events": len(lat),
            "throughput_eps": round(n_burst / (burst_end - burst_start), 3) if burst_start and n_burst > 0 else None,
            "burst_events": n_burst}  # fmt: skip


def real_stream(log=print) -> tuple:
    """(window, a factory of fresh scorers) on the real data: the first PACED + BURST test transactions."""
    from vaultic.infra.replay import test_rows
    from vaultic.infra.scorer import StreamScorer, load_base

    store, system = load_base(log)
    window = test_rows(rows=PACED + BURST)

    def fresh():
        s = StreamScorer(store, system, decisions=None, log=log)
        s.start(int(window["TransactionDT"].iloc[0]), None)  # built before the clock starts
        return lambda msg: s.process(msg)[0]

    return window, fresh


# ---- API -----------------------------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """The platform server in its own process (uvicorn, python -m vaultic.infra.serve)."""

    def __init__(self, env: dict, log=print):
        self.port = _free_port()
        self.log_path = Path(os.environ.get("TEMP", ".")) / f"vaultic_bench_api_{self.port}.log"
        full = {**os.environ, "PYTHONPATH": str(REPO / "src"), **env}
        self.proc = subprocess.Popen([sys.executable, "-m", "vaultic.infra.serve", "--port", str(self.port)],
                                     cwd=REPO, env=full, stdout=open(self.log_path, "w"),
                                     stderr=subprocess.STDOUT)  # fmt: skip
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        import httpx

        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the API did not start; see {self.log_path}")
            try:
                if httpx.get(self.url + "/api/health", timeout=2).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"the API did not answer in 180 s; see {self.log_path}")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def api_latency(cache: bool, log=print) -> dict:
    import httpx

    with Server(
        {"VAULTIC_CACHE": "redis" if cache else "", "VAULTIC_AUTH": "", "VAULTIC_STORE": ""}, log
    ) as s:
        with httpx.Client(base_url=s.url, timeout=60) as c:
            last = c.get("/api/range").json()["last"]
            out = {}
            for route in API_ROUTES:
                params = (
                    {"time": last, "L": 30}
                    if route != "/api/queues"
                    else {"time": last, "L": 30, "k": 50}
                )
                c.get(route, params=params)  # warm-up (and, with Redis, the miss)
                ms = []
                for _ in range(API_REPEATS):
                    t0 = time.perf_counter()
                    r = c.get(route, params=params)
                    ms.append((time.perf_counter() - t0) * 1000)
                    r.raise_for_status()
                out[route] = {
                    **pct(ms, (50, 95)),
                    "cache": r.headers.get("x-vaultic-cache", "none"),
                }
            return out


def login_latency(log=print) -> dict:
    import httpx

    from vaultic.infra import db
    from vaultic.infra.auth import hash_password

    url = db.db_url()
    schema = f"bench_{uuid.uuid4().hex[:10]}"
    password = secrets.token_urlsafe(18)
    conn = db.connect(url)
    try:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.execute(f"SET search_path TO {schema}")
        db.migrate(conn, log=lambda *_: None)
        conn.execute("INSERT INTO users (username, password_hash, role) VALUES ('bench1', %s, 'analyst')",
                     (hash_password(password),))  # fmt: skip
        scoped = f"{url}{'&' if '?' in url else '?'}options=-csearch_path%3D{schema}"
        env = {"VAULTIC_AUTH": "jwt", "VAULTIC_JWT_SECRET": secrets.token_urlsafe(48),
               "VAULTIC_DB_URL": scoped, "VAULTIC_CACHE": "", "VAULTIC_STORE": ""}  # fmt: skip
        with Server(env, log) as s, httpx.Client(base_url=s.url, timeout=60) as c:
            ms = []
            for _ in range(LOGINS):
                t0 = time.perf_counter()
                r = c.post("/api/auth/login", json={"username": "bench1", "password": password})
                ms.append((time.perf_counter() - t0) * 1000)
                r.raise_for_status()
        return pct(ms, (50, 95))
    finally:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.close()


# ---- runs ----------------------------------------------------------------------------------------------
def median_of_runs(runs: list[dict]):
    """The median, per number, across the runs (same structure as one run)."""
    first = runs[0]
    if isinstance(first, dict):
        return {k: median_of_runs([r[k] for r in runs]) for k in first}
    if isinstance(first, int | float) and not isinstance(first, bool):
        vals = [r for r in runs if r is not None]
        return round(float(np.median(vals)), 3) if vals else None
    return first


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true", help="CI: synthetic data, stream part only")
    ap.add_argument("--runs", type=int, default=RUNS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not a.synthetic:
        sys.path.insert(0, str(REPO / "tools"))
        from disk_space import problems

        bad = problems()
        if bad:
            raise SystemExit("not starting (D239): " + "; ".join(bad))
    runs = []
    if a.synthetic:
        window, fresh = synthetic_stream()
    else:
        window, fresh = real_stream()
    for i in range(a.runs):
        print(f"run {i + 1} of {a.runs}", flush=True)
        r = {"stream": stream_run(window, fresh(),
                                  topics=None if not a.synthetic else tuple(f"vaultic-bench.{t}" for t in
                                                                            ("tx.raw", "tx.scored", "alerts", "feedback")))}  # fmt: skip
        if not a.synthetic:
            r["api_no_redis"] = api_latency(False)
            r["api_redis"] = api_latency(True)
            r["login"] = login_latency()
        runs.append(r)
    result = {
        "step": "Sprint 3 step 3.6 (D246)", "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit(), "machine": machine(), "synthetic": bool(a.synthetic),
        "conditions": "one laptop CPU, Docker running (PostgreSQL, Redis, Kafka), copilot off, one scorer"
                      if not a.synthetic else "CI runner, synthetic data: only shows the benchmark runs",
        "window": {"paced_events": PACED, "paced_rate_per_s": 1, "burst_events": BURST,
                   "api_repeats": API_REPEATS, "logins": LOGINS},
        "runs": runs, "median_of_runs": median_of_runs(runs),
        "note": "measured, not a capacity claim; end-to-end = producer send to the scorer's tx.scored "
                "delivery; API = HTTP request time from a client on the same machine",
    }  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")


def synthetic_stream():
    """A synthetic window and a trivial scorer (the StreamHistory only): CI shows the benchmark runs."""
    import pandas as pd

    from vaultic.data.load import SECONDS_PER_DAY as DAY

    n = PACED + BURST
    rows = pd.DataFrame({"TransactionID": np.arange(n), "TransactionDT": 151 * DAY + np.arange(n),
                         "TransactionAmt": np.linspace(1, 100, n), "card1": 7.0, "isFraud": 0})  # fmt: skip

    def fresh():
        last = {"seq": -1}

        def process(msg):
            if msg["seq"] != last["seq"] + 1:
                raise RuntimeError("out of order")
            last["seq"] = msg["seq"]
            return {"seq": msg["seq"], "risk": 0.0}

        return process

    return rows, fresh


if __name__ == "__main__":
    main()
