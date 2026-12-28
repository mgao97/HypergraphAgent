<h1 align="center">HypergraphAgent</h1>
<p align="center"><strong>A Hypergraph Data Agent for Construction, Analysis, and Learning</strong></p>

<p align="center">
  <a href="https://hyperagent-docs.hyperagentdocs.workers.dev"><strong>📄 Technical Report</strong></a> &nbsp;·&nbsp;
  <a href="docs/guides/DEPLOYMENT.md"><strong>🚀 Deployment Guide</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/mgao97/HypergraphAgent/issues"><strong>💬 Feedback</strong></a>
</p>

<p align="center">
  <a href="https://hyperagent-docs.hyperagentdocs.workers.dev"><img src="https://img.shields.io/badge/Technical_Report-Read_Online-176B87" alt="Read the technical report online"></a>
  <a href="docs/guides/DEPLOYMENT.md"><img src="https://img.shields.io/badge/Deployment-Local_or_Docker-2496ED?logo=docker&amp;logoColor=white" alt="Deploy locally or with Docker"></a>
  <a href="https://pypi.org/project/HypergraphAgent/"><img src="https://img.shields.io/badge/PyPI-HypergraphAgent-blue" alt="Install from PyPI"></a>
  <a href="https://github.com/mgao97/HypergraphAgent/stargazers"><img src="https://img.shields.io/github/stars/mgao97/HypergraphAgent?style=flat&amp;color=E9B44C" alt="GitHub stars"></a>
</p>

**HypergraphAgent is a Hypergraph Data Agent** that brings hypergraph construction, classical analysis, and hypergraph machine learning into one local-first workspace.
Start with an incidence-matrix hypergraph or a built-in dataset, ask a question in natural language, and let the agent plan the analysis,
call tools, and return results you can inspect over HTTP, MCP, or the agent runtime.
The current release includes ready-to-run paths for **Structure Analysis**, **Hypergraph Learning**, and **Multi-channel Access**.

<p align="center">
  <img src="docs/assets/hypergraph-overview.png" width="100%" alt="HypergraphAgent overview: clients and data on the left; Agent Runtime and MCP Service each call Hyper Engine over HTTP via EngineClient for structure analysis and HGNN.">
</p>
<p align="center"><em>From hypergraph data to tools, from questions to evidence.</em></p>

## 🔥 News

- **[2026/12/14]** The first release of **HypergraphAgent** brought a local-first hypergraph engine, HGNN family models, and HTTP / MCP / Agent tool layers together in one package. See the [changelog](CHANGELOG.md).
- **Technical report:** Explore the agent workflow, system design, and hypergraph tools in the [online technical report](https://hyperagent-docs.hyperagentdocs.workers.dev).

## 💡 What is HypergraphAgent?

- **Build your hypergraph.** Load incidence-matrix data, clear or inspect a session graph, or start from a built-in labeled dataset.
- **Ask and explore.** Investigate node degrees, hyperedge cardinality, s-connected components, communities, paths, similarity, and native hypergraph PageRank through tools or natural language.
- **Analyze and learn.** Train and run HGNN / HyperGCN / HNHN / UniGNN for node classification, then inspect saved model artifacts.
- **Connect your stack.** Use the same 25-tool catalog over FastAPI, MCP (stdio), or an OpenAI-compatible agent loop — lightweight and local-first, with no external graph database required.

## 🧭 Built-in experiences

Try three built-in experiences with prepared datasets and example workflows:

| Experience | What you can explore |
| --- | --- |
| **Structure Analysis** | Load `hypergraph-small`, inspect degrees and communities, expand to clique/star graphs, and rank nodes with hypergraph PageRank. |
| **Hypergraph Learning** | Train HGNN-family models on built-in labeled datasets (`hypergraph-small`, `hypergraph-cora-mini`, `hypergraph-citeseer-mini`), then run inference and list artifacts. |
| **Multi-channel Access** | Call the same tools via HTTP (`/sessions/{sid}/tools/{name}`), MCP stdio, or `agent_runtime` with an OpenAI-compatible model gateway. |

Choose a demo script to start exploring, or bring your own hypergraph files and datasets.

## 🚀 Get started

This quick start installs HypergraphAgent with `pip`; **no source checkout is required**.
Linux, macOS, and WSL share one Bash/Zsh flow; Windows uses a separate PowerShell flow.

**Only one terminal is needed:** the engine runs in the background, and a `.env` file in your working directory is loaded automatically by the engine, the demo, and the Agent. No per-window `export` / `$env:` and no source download.

### Linux / macOS / WSL (Bash or Zsh)

#### 1. Install and configure

Python 3.10+ is required; Docker is optional.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --upgrade HypergraphAgent

# Create a starter .env in the current directory
.venv/bin/python -m hyper_engine init
```

Open the generated `.env` in an editor and set the model gateway:

```dotenv
HYPER_LLM_BASE_URL=https://your-model-provider.example/v1
HYPER_LLM_API_KEY=your-api-key
HYPER_LLM_MODEL=your-model-name
```

- `HYPER_LLM_BASE_URL` is required for the Agent. `HYPER_LLM_API_KEY` can stay blank for a local gateway that does not require authentication.
- For the default `native` mode, choose a model that supports function calling; otherwise use `--mode text`.
- Keep the generated local defaults (`HYPER_ENGINE_HOST=127.0.0.1`, `HYPER_ENGINE_PORT=21121`, empty `HYPER_ENGINE_API_KEY`) for this quick start.
- `.env` is read from the current directory or its closest parent. It persists across new terminals; do not commit it to Git.

#### 2. Start the engine in the background, then run the demo or Agent

Run these commands in the same terminal:

```bash
# Start the engine in the background
.venv/bin/python -m hyper_engine api >engine.log 2>&1 &
ENGINE_PID=$!

# Wait up to ~15 seconds for the engine to become healthy
for i in {1..30}; do
  if curl -fsS http://127.0.0.1:21121/health >/dev/null; then break; fi
  sleep 0.5
done
curl -fsS http://127.0.0.1:21121/health

# End-to-end demo (no LLM required; shipped inside the package)
.venv/bin/python -m hyper_engine demo

# Agent (reads the model settings from .env)
.venv/bin/python -m agent_runtime "Load hypergraph-small and describe its communities"
```

- The `&` sends the engine to the background; `ENGINE_PID` stores its process ID. If the engine never becomes healthy, inspect `engine.log`.
- To use interactive Agent mode instead, run `.venv/bin/python -m agent_runtime`; use `:reset` to clear memory and `:quit` to exit.
- The generated `.env` is used automatically; there is nothing to export in each new terminal.

#### 3. Inspect results and stop the engine

While the engine is still running, open the live API docs at <http://127.0.0.1:21121/docs>.

When finished, stop the background engine:

```bash
kill "$ENGINE_PID"
```



### Windows native (PowerShell)

#### 1. Install and configure

Python 3.10+ is required; Docker is optional. Open **one PowerShell window** in the directory where you want to keep `.env` and the demo data:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --upgrade HypergraphAgent

# Create a starter .env in the current directory
.\.venv\Scripts\python.exe -m hyper_engine init
notepad .env
```

In `.env`, set the model gateway:

```dotenv
HYPER_LLM_BASE_URL=https://your-model-provider.example/v1
HYPER_LLM_API_KEY=your-api-key
HYPER_LLM_MODEL=your-model-name
```

- `HYPER_LLM_BASE_URL` is required for the Agent. `HYPER_LLM_API_KEY` can stay blank for a local gateway that does not require authentication.
- For the default `native` mode, choose a model that supports function calling; otherwise use `--mode text`.
- Keep the generated local defaults (`HYPER_ENGINE_HOST=127.0.0.1`, `HYPER_ENGINE_PORT=21121`, empty `HYPER_ENGINE_API_KEY`) for this quick start.
- `.env` is read from the current directory or its closest parent. It persists across new PowerShell windows; do not commit it to Git.

#### 2. Start the engine in the background, then run the demo or Agent

Run this in the same PowerShell window:

```powershell
# Start the engine as a hidden background process
$python = (Resolve-Path ".\.venv\Scripts\python.exe").Path
$engine = Start-Process -FilePath $python -ArgumentList "-m", "hyper_engine", "api" -PassThru -WindowStyle Hidden -RedirectStandardOutput "engine.log" -RedirectStandardError "engine.err"

# Wait up to ~20 seconds for the engine to become healthy
$health = $null
for ($i = 0; $i -lt 40; $i++) {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:21121/health" -TimeoutSec 2
        if ($health.status -eq "ok") { break }
    } catch { }
    Start-Sleep -Milliseconds 500
}
if ($health.status -ne "ok") { throw "Engine did not become ready; inspect engine.log and engine.err." }
Invoke-RestMethod -Uri "http://127.0.0.1:21121/health"

# End-to-end demo (no LLM required; shipped inside the package)
& $python -m hyper_engine demo

# Agent (reads the model settings from .env)
& $python -m agent_runtime "Load hypergraph-small and describe its communities"
```

- `Start-Process` runs the engine in the background, so you stay in one window; `$engine` stores the process object. If the engine never becomes healthy, inspect `engine.log` and `engine.err`.
- To use interactive Agent mode instead, run `& $python -m agent_runtime`; use `:reset` to clear memory and `:quit` to exit.
- The generated `.env` is used automatically; there are no `$env:HYPER_*` variables to re-enter in each window.

#### 3. Inspect results and stop the engine

While the engine is still running, open the live API docs at <http://127.0.0.1:21121/docs>.

When finished, stop the background engine with:

```powershell
Stop-Process -Id $engine.Id
```

---

The core path is **local-first**: file storage by default, one Python process, no external graph database.
See the [local development guide](docs/guides/LOCAL_DEV.md) for editable installs and debugging, and the
[Deployment Guide](docs/guides/DEPLOYMENT.md) for API keys, reverse proxies, Docker Compose, and systemd.

For the broader design and capabilities, read the **[Technical Report](https://hyperagent-docs.hyperagentdocs.workers.dev)**.
For implementation notes in the repository, see [ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md). Local docs-site preview: `cd docs-site && npm run build && npm run dev`.

> **Version note:** `hyper_engine init` and the built-in `hyper_engine demo` are included from the package release built from this branch onward. If `pip install --upgrade HypergraphAgent` does not recognize these commands yet, the newer release has not been published to PyPI yet.

## 📬 Contact

### GitHub

Questions, feedback, and discussion are welcome via
[GitHub Issues](https://github.com/mgao97/HypergraphAgent/issues).

If you use HypergraphAgent in research or products, see [CITATION.cff](CITATION.cff) for citation metadata.
License: MIT — see [LICENSE](LICENSE).

## 🌟 Star History

If HypergraphAgent is useful for your work, consider giving the project a star.

<a href="https://www.star-history.com/?type=date&repos=mgao97%2FHypergraphAgent">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=mgao97/HypergraphAgent&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=mgao97/HypergraphAgent&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=mgao97/HypergraphAgent&type=date&legend=top-left" />
 </picture>
</a>
