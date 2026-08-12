# Agent MS

The LangGraph orchestration layer for topic-taxonomy maintenance. Agent MS has
**no database of its own** — it is a stateless client that calls Topic MS over
HTTP for every fact, reasons about merge/split candidates with Claude (on
Bedrock), and writes proposals back to Topic MS for human review.

## Taxonomy-maintenance agent

- [app/tools.py](app/tools.py) — one thin async httpx wrapper per Topic MS
  endpoint; unwraps the `{"data": ...}` envelope.
- [app/state.py](app/state.py) — LangGraph `TypedDict` state schemas
  (orchestrator + merge/split subgraphs).
- [app/graph.py](app/graph.py) — a `StateGraph`: the orchestrator discovers
  candidates and fans out (via `Send`) to a MERGE subgraph per similar pair and
  a SPLIT subgraph per topic that clears the size gate.
- [app/run.py](app/run.py) — entrypoint that runs one full pass and prints a
  summary. This is what a scheduler (Airflow, cron, manual trigger) calls.

### Flow

1. **Orchestrator** calls `get_similar(0.85)` and `get_distribution()`.
   Gate 1 (in code): a topic is split-eligible if its article count is at/above
   the 90th percentile **and** `>= SPLIT_ABSOLUTE_FLOOR`.
2. **Merge subgraph** checks rejection history *first* (skips silently if the
   pair was already rejected — no Claude call), otherwise samples articles from
   both topics and asks Claude whether the *content* (not just the labels)
   genuinely overlaps. On yes → `propose_merge`.
3. **Split subgraph** checks coherence (Gate 2): a topic is only split if
   coherence is measurable **and** below `SPLIT_COHERENCE_THRESHOLD` (0.55).
   If so, Claude identifies 2–4 sub-themes; a stable split → `propose_split`.

Thresholds (`MERGE_SIMILARITY_THRESHOLD`, `SPLIT_PERCENTILE`,
`SPLIT_ABSOLUTE_FLOOR`, `SPLIT_COHERENCE_THRESHOLD`) live in
[app/configs/constants.py](app/configs/constants.py); `SPLIT_ABSOLUTE_FLOOR` is
an env var so it can be retuned without a redeploy.

### Run a pass

First activate the project virtualenv (this is a plain virtualenv, **not** a
conda env — `conda activate ./.venv` will not work):

```powershell
.\.venv\Scripts\Activate.ps1
```

Then run a pass (or the offline smoke test / unit tests):

```
python -m app.run          # full pass — hits Topic MS + Bedrock
python smoke_test.py       # offline wiring check, no network
python -m pytest           # offline unit tests
```

A pass requires `TOPIC_MS_BASE_URL`, `AWS_REGION`, and `AWS_BEARER_TOKEN_BEDROCK`
set (see [.env.template](.env.template)).

### Self-scheduling (heartbeat)

Passes can also run on an automatic cadence. [app/heartbeat.py](app/heartbeat.py)
is a cheap check (no Claude calls) that reads a shared schedule from Topic MS and
runs a pass only when one is due, then writes back the next-due time (sooner when
the last pass created proposals, later when the taxonomy looked healthy, always
clamped to `[SCHEDULE_MIN_INTERVAL_HOURS, SCHEDULE_MAX_INTERVAL_HOURS]`).

Wire it to an external scheduler on a short fixed interval — the heartbeat itself
decides whether it's actually time to run:

```
python -m app.heartbeat      # run every 15-30 min via cron / Windows Task Scheduler
```

This is separate from and additive to the manual `POST /v1/passes` trigger, which
still works unchanged.

---

# Template MS

Base microservice template. Includes:

- FastAPI setup
- Pydantic
- Pytest config and sample
- Middleware
  - processing of jwt token
  - logging of request info
- Logging
  - logging of request info
  - logging of function wrapper
  - OTEL auto-instrumentation configuration
- Utilities
  - auth
  - logging

## Port Allocation for Development & Ingress Routes for Production/Staging

| Microservice       | Port | Route            |
| ------------------ | ---- | ---------------- |
| topic-ms           | 8000 | /topic           |
| model-ms           | 8001 | /model           |

## Project Structure

    template-ms/
    ├── app/
    |   ├── configs/        # Define reusable class (e.g. client, constant)
    |   ├── controllers/    # Define endpoint route
    |   ├── services/       # Define business logic
    |   ├── models/         # Define pydantic schemas
    |   ├── utils/          # Define reusable functions
    |   ├── main.py         # Entry point to the app
    ├── tests/              # Define all the test case
    ├── Dockerfile
    ├── pyproject.toml
    ├── .gitlab-ci.yml
    ├── .dockerignore
    ├── .gitignore
    ├── README.md

## Project Dependencies

| Dependency        | Group   | Remarks                                                                                                                                   |
| ----------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| fastapi           | default | High-performance web framework for building APIs with Python, supporting asynchronous request handling and automatic data validation      |
| uvicorn           | default | Fast ASGI server that enables asynchronous request handling for FastAPI applications, allowing for efficient handling of high concurrency |
| opentelemetry     | default | Provides distributed tracing for monitoring and observability (Consists of various libraries)                                             |
| pydantic          | default | Data validation and parsing library for Python, used extensively by FastAPI                                                               |
| pydantic-settings | default | Manages application configuration using environment variables and settings models                                                         |
| pytest            | default | Testing framework for writing unit and integration tests                                                                                  |
| httpx             | default | Asynchronous HTTP client for making API requests                                                                                          |
| pyjwt             | default | Library to encode and decode JSON Web Tokens (JWT) for authentication                                                                     |
| tzdata            | default | (optional: some device require this to access ZoneInfo) Provides time zone database support for date and time operations                  |
| commitizen        | dev     | Tool to manage and enforce conventional commit messages                                                                                   |
| gitlint           | dev     | Linter to enforce standards for Git commit messages                                                                                       |
| pre-commit        | dev     | Framework to manage and run Git pre-commit hooks                                                                                          |
| ruff              | dev     | Fast Python linter to enforce code style and find errors                                                                                  |
| pip-audit         | dev     | Scans for and reports vulnerabilities in Python dependencies                                                                              |
| pytest-asyncio    | dev     | Plugin to enable `async` test support in pytest for testing asynchronous code                                                             |

## Setup

### Install Python and PDM (One time effort)

1. Download latest stable version of [Python](https://www.python.org/downloads/)
2. Run Python installer, ensure to check "add python.exe to PATH"
3. After successful install, restart your shell, install PDM
   ```
   pip install pdm
   ```

### Install Miniconda (One time effort)

1. Run the following commands in Powershell

   ```
   curl https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe -o miniconda.exe
   Start-Process -FilePath ".\miniconda.exe" -ArgumentList "/S" -Wait
   del miniconda.exe
   ```

2. After installing, open the “Anaconda Powershell Prompt (miniconda3)”.
3. Run the following command in the Anaconda Powershell Prompt, then restart the shell
   ```
   conda init
   ```

### Setup & Create Virtual Environment (for each MS)

1. Check if conda is installed

   ```
   conda -V
   ```

2. Check if conda is up to date

   ```
   conda update conda
   ```

3. Create a virtual environment
   ```
   conda create -p ./.venv python=3.13
   ```

### Install PDM after activating Virtual Environment (for each MS)

1. Activate the virtual environment

   ```
   conda activate ./.venv
   ```

2. Setup and Install Packages using PDM
   ```
   pdm run setup
   ```

## CI/CD Setup Requirements

### Make Shell Scripts Executable (One time effort)

Before committing changes, ensure the following shell scripts have executable permissions for the CI/CD pipeline:

```bash
git update-index --chmod=+x k8s-pre-apply.sh
git update-index --chmod=+x k8s-post-apply.sh
```

**Note**: This is required for the TBC CI/CD execution. Without executable permissions, you may encounter deployment errors like:

```
chmod: changing permissions of './k8s-pre-apply.sh': Operation not permitted
[WARN] ... could not make ./k8s-pre-apply.sh executable: please do it (chmod +x)
```

## Run manually or with VSCode Task

### Run MS manually after activating Virtual Environment

1. Activate the virtual environment (For VSCode, terminal will auto detect venv and activate)

   ```
   conda activate ./.venv
   ```

2. Run FastAPI's service
   ```
   pdm run start
   ```

### Run MS with VSCode Task

Open VSCode Task menu `Ctrl+Shift+B` and run task for each MS

## Update Dependencies Strategies

refer to [pdm docs](https://pdm-project.org/latest/usage/dependency/#update-existing-dependencies)

### Update all dependencies at once

```
# Update all default + dev-dependencies
pdm update -d -u --save-exact
```

### Update dependencies selectively

1. Identify which dependencies is outdated

   ```
   pdm outdated
   ```

2. Update outdated dependency one by one
   ```
   pdm add {dependency} --save-exact
   ```

## View API Documentation

There are two interactive API docs supported by FastAPI out of the box

1. Swagger UI: [http://localhost:8001/docs](http://localhost:{PORT}/docs)
2. ReDoc: [http://localhost:8001/redoc](http://localhost:{PORT}/redoc)

## OpenTelemetry

### Dependencies

- `opentelemetry-api`
  - Allows developers to leverage Opentelemetry APIs to interface with Opentelemetry
    objects like traces using code.
  - This can be confused with `opentelemetry-sdk` which is one level lower allowing
    developers to customize the Opentelemetry code for more customized use cases.
- `opentelemetry-distro`
  - Starter package that sets up important libraries (`opentelemetry-instrumentation`,
    `opentelemetry-sdk`, `opentelemetry-semantic-conventions`
    ) allowing the use of
    auto-instrumentation
  - More info can be seen here, https://opentelemetry.io/docs/languages/python/distro/
- `opentelemetry-exporter-otlp-proto-http`
  - For more granular usage when exporting traces to an OTLP collector
  - https://opentelemetry-python.readthedocs.io/en/latest/exporter/otlp/otlp.html

### Things to take note

- The command `opentelemetry-instrument` is added to the Dockerfile to run
  auto-instrumentation with the application
  - By right, the Opentelemetry Operator should auto-instrument the application.
    However, this does not happen and we suspect that there is a race condition with
    FastAPI. Adding the command addresses this issue.
- Versioning of the opentelemetry libraries must be compatible
  - https://github.com/open-telemetry/opentelemetry-python/releases

## Reference

Potential useful reference links:

- [awesome-fastapi](https://github.com/mjhea0/awesome-fastapi)
- [fastapi-restful](https://fastapi-restful.netlify.app/) - alternative to fastapi-utils
