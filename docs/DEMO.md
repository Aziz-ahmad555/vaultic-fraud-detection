# Demo guide: the platform end to end

The commands start everything, log in, show a streamed decision and the copilot, then shut everything
down. Run them in PowerShell from the repository root. Details are in [PLATFORM.md](PLATFORM.md).

## Before the first demo (once)

1. Docker Desktop is running.
2. `.env` at the repository root holds:
   - `POSTGRES_PASSWORD`;
   - `VAULTIC_STORE=postgres`;
   - `VAULTIC_AUTH=jwt`;
   - `VAULTIC_JWT_SECRET`, at least 32 random characters;
   - `VAULTIC_SEED_PASSWORD_ANALYST1` and `VAULTIC_SEED_PASSWORD_ADMIN1`, at least 12 characters each.

   Never commit `.env`. Without the two seed passwords, `up` does not create the test users. In that
   case run `python -m vaultic.infra.users seed` once yourself; it prints a generated password once.

   `up` never changes an existing user's password. **After changing a seed password in `.env`**, apply
   it (nothing is printed):

   ```powershell
   $env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m vaultic.infra.users seed --reset-password
   ```
3. **For the copilot only:** Ollama 0.40.10 is in `E:\Ollama`, with the model
   `qwen2.5:7b-instruct-q4_K_M` (D222, D223) in `E:\ollama\models`. Step 4 starts it.
4. Check the free space on drives C and E; each needs at least 10 GB (D239):

   ```powershell
   .venv\Scripts\python.exe tools\disk_space.py
   ```

## 1. Start everything

```powershell
$env:VAULTIC_COPILOT = "1"
powershell -ExecutionPolicy Bypass -File tools\platform.ps1 up
```

The first line turns on the copilot routes; leave it out for a demo without the copilot. `up` does the
following:
- checks the disk space;
- starts PostgreSQL, Redis and Kafka (compose project `vaultic`) and waits until they are healthy;
- applies any pending migration;
- seeds the test users;
- starts the API on http://127.0.0.1:8000 and the dashboard on http://127.0.0.1:5173.

The logs are under `E:\dev-cache\platform`. The API takes about a minute to load the demo bundle.

Check that everything is healthy:

```powershell
powershell -ExecutionPolicy Bypass -File tools\platform.ps1 status
```

The output should show:
- the three services as `healthy`;
- `api running` and `dashboard running`;
- a `health` line with `api`, `postgres` and `redis` all `up`.

## 2. Log in

1. Open http://127.0.0.1:5173, not `localhost`. The refresh cookie belongs to the API on 127.0.0.1, and a
   page on `localhost` is another site, so the session could not be refreshed there (D247).
2. Log in as `analyst1` with the password from `VAULTIC_SEED_PASSWORD_ANALYST1`. `admin1` also sees the
   admin pages.
3. A wrong password returns an error. Repeated failures are rate-limited.
4. The session refreshes by itself and ends after 12 hours.

## 3. Show a live streamed decision

Run the replay first, then the scorer, in a second PowerShell window opened at the repository root.
**The order matters.** The replay deletes and recreates the topics, and the scorer reads `tx.raw` from its
start. A scorer started first reads the previous run's messages, and then the topic is replaced under
it.

**1. The replay.** It sends the first 300 test-period transactions of day 151 to `tx.raw` in about 10 s.
Only the raw IEEE-CIS columns are sent: no label, feature or score.

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m vaultic.infra.replay --start-day 151 --rows 300 --speed max
```

It prints `replay <run id>: 300 messages in ... s`.

**2. The scorer.** It loads the frozen system (about 1 minute and about 3.4 GB of RAM), then scores
`tx.raw` from the start. It prints nothing until 500 events, so watch the panel instead.

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m vaultic.infra.scorer
```

In the dashboard, open **Live**.
- The **stream decisions** panel lists the newest decisions the scorer wrote to PostgreSQL (source
  `stream`) and refreshes every 5 seconds.
- Each decision is allow, monitor or step-up, from the frozen E12 policy.
- The scorer takes about 1 second per transaction on this laptop (measured in the parity run, and again
  in the walkthrough of 2026-11-29). The panel therefore fills at about one row per second; 300 take
  about 5 minutes.
- Talking point: the scorer's history holds only the rows before the replay and the events it has
  consumed. It stops on a gap or an out-of-order message. Parity on 10,000 transactions matched the
  offline features within 3.0e-8 (`research/tables/platform/stream_parity.json`).

When all 300 are in, stop the scorer with Ctrl+C. It would wait for more otherwise, and the copilot
needs its memory. To run it again, replay first, then start the scorer again. The decisions table is
append-only, so earlier runs' rows stay; the panel shows the newest.

## 4. Show the copilot

This needs `VAULTIC_COPILOT=1` from step 1. Stop the scorer first: the model needs about 4.4 GB of RAM,
and both together do not fit in this laptop's 16 GB. Then start Ollama; it listens on 127.0.0.1 only and
keeps its models on drive E:

```powershell
Start-Process -FilePath "E:\ollama\start_ollama.cmd" -WindowStyle Hidden
```

1. Open **Cases** and pick a case, for example a step-up decision from the stream panel or the queue.
2. The case page shows:
   - the key facts, rendered by code from the case's evidence;
   - the suggested next checks, labelled "rules, not AI";
   - the copilot panel, with a one-click case summary and a question box with suggested questions.
3. Ask a question about the case, for example "Which views were missing and why does that matter?".
   - The answer arrives as checked facts only, each with citation chips that highlight its evidence
     line.
   - It uses only this case's evidence, the same as-of cut and the same label curtain as the page.
4. Every question and answer is written to the PostgreSQL audit log. As `admin1`,
   `GET /api/audit/verify` checks the hash chain.
5. The first answer loads the model: about 1 minute in the walkthrough of 2026-11-29, for 2 checked facts.
   If Ollama is not running, the panel says so and questions are disabled.

## 5. Shut down

```powershell
powershell -ExecutionPolicy Bypass -File tools\platform.ps1 down
Remove-Item Env:VAULTIC_COPILOT -ErrorAction SilentlyContinue
Get-Process ollama -ErrorAction SilentlyContinue | Stop-Process
```

The last line stops Ollama, which `down` does not touch.

`down` stops the API, the dashboard and the `vaultic` containers. The data stays in the `vaultic-*`
volumes. `down -Wipe` lists those volumes and deletes them only after you type `WIPE`; don't use it
after a demo.

## Notes

- **No Docker:** the plain demo still runs with
  `uvicorn services.api.demo_server:app --port 8000`. It has no login, no stream and an in-memory label
  store.
- **Audit log:** the SQLite log (`E:\dev-cache\audit\audit.sqlite`) was copied to PostgreSQL on
  2026-11-28 and is kept as a backup. A `.migrated.json` marker next to it makes the SQLite store refuse
  new writes, so the two logs cannot split.
- **Measured numbers** (one laptop, median of 3 runs) are in the README's Platform section. They are not
  capacity claims.
