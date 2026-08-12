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

1. Swagger UI: [http://localhost:8000/docs](http://localhost:{PORT}/docs)
2. ReDoc: [http://localhost:8000/redoc](http://localhost:{PORT}/redoc)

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

## Troubleshooting

### Commit fails with `gitlint: command not found` / `No module named 'gitlint'`

**Symptom:** every `git commit` prints errors like the following, and the commit is
aborted (you have to fall back to `git commit --no-verify`):

```
.git/hooks/commit-msg: line 22: gitlint: command not found
Fallback to python module execution
python.exe: ... No module named 'gitlint'
```

**Cause:** `gitlint` is installed inside the project's PDM/conda virtual environment
(`.venv`), but the `commit-msg` hook invokes bare `gitlint` / `python`, which resolve
to interpreters that are _not_ the venv (e.g. system Python). It is a PATH mismatch,
not a missing install.

**Fix:** point the hook at the venv Python. Edit `.git/hooks/commit-msg` so the gitlint
invocation uses the venv interpreter:

```sh
REPO_ROOT="$(git rev-parse --show-toplevel)"
VENV_PY="$REPO_ROOT/.venv/python.exe"   # .venv/bin/python on macOS/Linux

if [ -x "$VENV_PY" ]; then
    "$VENV_PY" -m gitlint.cli --staged --msg-filename "$1" run-hook
    exit_code=$?
else
    # ... original bare-`gitlint` fallback ...
fi
```

**Notes:**

- `.git/hooks/` is local and not version-controlled, so this fix is per-machine — each
  developer needs to apply it after cloning.
- Re-running `pdm run setup_gitlint` regenerates the hook and may overwrite this fix; if
  commit errors return, re-apply it.
- Commit messages must follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`type(optional-scope): description`, e.g. `feat: add article consumer`). Valid types
  include `feat`, `fix`, `chore`, `docs`, `refactor`, `test`.

## Reference

Potential useful reference links:

- [awesome-fastapi](https://github.com/mjhea0/awesome-fastapi)
- [fastapi-restful](https://fastapi-restful.netlify.app/) - alternative to fastapi-utils
