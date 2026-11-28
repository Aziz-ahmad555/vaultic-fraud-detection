# Run from the repository root with the virtual environment active.
# On Windows without make: powershell -File tools/paper_results.ps1
PYTHON ?= python
export PYTHONPATH := src

.PHONY: paper-results paper-results-list test platform-up platform-down platform-status

paper-results:  ## regenerate every paper table and figure from existing harness runs
	$(PYTHON) -m vaultic.reports.paper_results

paper-results-list:
	$(PYTHON) -m vaultic.reports.paper_results --list

test:
	$(PYTHON) -m pytest -q

# ---- platform (Sprint 3 step 3.6, D246): the steps of tools/platform.ps1 for Linux and CI -----------------
# make platform-up [PROFILE=db|cache|stream|full] [ENV_FILE=.env]; the API only (start the dashboard with
# `cd dashboard && VITE_DATA_SOURCE=http npm run dev`). Every compose command has -p vaultic.
ENV_FILE ?= .env
PROFILE ?= full
STATE_DIR ?= /tmp/vaultic-platform
COMPOSE = docker compose -p vaultic --env-file $(ENV_FILE) -f docker-compose.yml
PROFILE_ARGS = $(if $(filter db,$(PROFILE)),,--profile $(PROFILE))

platform-up:
	$(PYTHON) tools/disk_space.py
	$(COMPOSE) $(PROFILE_ARGS) up -d --wait
	VAULTIC_ENV_FILE=$(ENV_FILE) $(PYTHON) -m vaultic.infra.db migrate
	@if grep -Eq '^VAULTIC_SEED_PASSWORD_ANALYST1=.+' $(ENV_FILE) && grep -Eq '^VAULTIC_SEED_PASSWORD_ADMIN1=.+' $(ENV_FILE); then 	  VAULTIC_ENV_FILE=$(ENV_FILE) $(PYTHON) -m vaultic.infra.users seed; 	else echo "not seeding: set VAULTIC_SEED_PASSWORD_ANALYST1 and _ADMIN1 in $(ENV_FILE)"; fi
	mkdir -p $(STATE_DIR)
	VAULTIC_ENV_FILE=$(ENV_FILE) $(if $(filter cache full,$(PROFILE)),VAULTIC_CACHE=redis,) nohup $(PYTHON) -m vaultic.infra.serve --port 8000 > $(STATE_DIR)/api.log 2>&1 & echo $$! > $(STATE_DIR)/api.pid
	@echo "API http://127.0.0.1:8000 (health /api/health); test users analyst1, admin1 (passwords in $(ENV_FILE))"

platform-down:
	-@test -f $(STATE_DIR)/api.pid && kill `cat $(STATE_DIR)/api.pid` && rm -f $(STATE_DIR)/api.pid
	$(COMPOSE) --profile full down

platform-status:
	$(COMPOSE) ps
	-@curl -s http://127.0.0.1:8000/api/health || echo "the API does not answer"
