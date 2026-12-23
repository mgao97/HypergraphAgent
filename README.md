<h1 align="center">HypergraphAgent</h1>
<p align="center"><strong>A Hypergraph Data Agent for Construction, Analysis, and Learning</strong></p>

<p align="center">
  <a href="docs-site/"><strong>📄 Technical Report</strong></a> &nbsp;·&nbsp;
  <a href="docs/guides/DEPLOYMENT.md"><strong>🚀 Deployment Guide</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/mgao97/HypergraphAgent/issues"><strong>💬 Feedback</strong></a>
</p>

<p align="center">
  <a href="docs-site/"><img src="https://img.shields.io/badge/Technical_Report-Docs_Site-176B87" alt="Read the technical report docs site"></a>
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

- **[2026/12/14]** The first release of **HypergraphAgent** (`v0.1.0`) brought a local-first hypergraph engine, HGNN family models, and HTTP / MCP / Agent tool layers together in one package. See the [0.1.0 changelog](CHANGELOG.md).
- **Technical report:** Explore the agent workflow, system design, and hypergraph tools in the bilingual [docs site](docs-site/) (`cd docs-site && npm run build && npm run dev`).

## 💡 What is HypergraphAgent?

- **Build your hypergraph.** Load incidence-matrix data (`hypergraph_data.v1` / NPZ), clear or inspect a session graph, or start from a built-in labeled dataset.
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

1. Install and start the engine (Python 3.10+, Linux / macOS / WSL; Docker optional):

```bash
pip install HypergraphAgent
hyperagent api            # http://127.0.0.1:21121
curl http://127.0.0.1:21121/health
```

2. Run a no-LLM end-to-end demo, or talk to the agent after setting `HYPER_LLM_*` and `HYPER_ENGINE_URL`:

```bash
python scripts/demo_hyperagent.py
python -m agent_runtime "Load hypergraph-small and describe its communities"
```

3. Inspect results in the live API docs at `http://127.0.0.1:21121/docs`, or walk through the curl case in `scripts/case_demo.sh`.

The core path is **local-first**: file storage by default, one Python process, no external graph database.
See the [local development guide](docs/guides/LOCAL_DEV.md) for editable installs and debugging, and the
[Deployment Guide](docs/guides/DEPLOYMENT.md) for API keys, reverse proxies, Docker Compose, and systemd.

For the broader design and capabilities, read the **[Technical Report](docs-site/)** (build and preview with `cd docs-site && npm run build && npm run dev`).
For implementation notes in the repository, see [ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md).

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
