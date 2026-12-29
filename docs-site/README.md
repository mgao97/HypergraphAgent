# HypergraphAgent 独立技术文档站 / Standalone documentation

这里只构建和部署 **HypergraphAgent 的技术文档网站**。不部署 Hyper Engine、Agent Runtime、MCP 服务或数据目录；不连接任何应用 API。

This directory builds and deploys **documentation about HypergraphAgent only**. It does not deploy the Hyper Engine, Agent Runtime, MCP service, or data directories, and it calls no application API.

## 预览 / Preview

需要 Node.js >= 22.12.0。

```sh
cd docs-site
npm ci
npm run build
npm run check
npm run dev
```

本地预览也可用 Node 内置脚本（不强制先装依赖）：`node scripts/build.mjs`、`node scripts/check.mjs`、`node scripts/serve.mjs`。发布前再执行 `npm ci` 安装 `wrangler`。

打开 [本地文档站封面](http://127.0.0.1:4173/)，默认显示英文；可在页眉切换中文。点击「Start reading / 开始阅读」进入文档。修改内容后重新 build 并刷新。也可用 `npm run preview` 验证 Wrangler 静态资产服务。

Open the [local docs cover](http://127.0.0.1:4173/) and select “Start reading” to enter the documentation. English is the default; switch language in the header. Rebuild and refresh after editing content. `npm run preview` runs the Wrangler static asset server.

## 发布 / Publish

当前线上地址：

https://hypergraphagent.github.io

只把构建结果 `dist/` 发布到组织仓库 [hypergraphagent/hypergraphagent.github.io](https://github.com/hypergraphagent/hypergraphagent.github.io) 的默认分支根目录。不要把整个 HypergraphAgent 源码仓库放进去。发布前设置 `SITE_URL`，让 sitemap 和 canonical 使用这个域名。`dist` 根目录需要有 `.nojekyll`，避免 GitHub Pages 的 Jekyll 忽略下划线资源。

Publish only the built `dist/` directory to the root of [hypergraphagent/hypergraphagent.github.io](https://github.com/hypergraphagent/hypergraphagent.github.io). Do not put the full HypergraphAgent source repository there. Set `SITE_URL` before building so sitemap and canonical links use this origin. Keep a `.nojekyll` file at the root of `dist`.

```powershell
$env:SITE_URL = 'https://hypergraphagent.github.io'
npm run build
npm run check
# copy dist to a checkout of hypergraphagent/hypergraphagent.github.io, then commit and push
```

当前源码仓库的 GitHub Actions CI 不构建或发布文档站。修改文档后在本地构建并检查，再更新 Pages 仓库。

The source repository's GitHub Actions CI does not build or publish the docs site. Build and check locally, then update the Pages repository.

## 内容与页面 / Content and pages

文档以「超图数据智能体」为主线：从关联矩阵超图或内置数据集出发，经 Agent / MCP / HTTP 调用同一套引擎工具，完成结构分析与超图学习，并返回可检视结果。核心链路本地优先，无需外部图数据库。

The documentation presents HypergraphAgent as a hypergraph data agent: start from an incidence-matrix hypergraph or a built-in dataset, call one engine tool catalog over Agent / MCP / HTTP, run structure analysis and hypergraph learning, and return inspectable results. The core path is local-first—no external graph database.

- `content.json`：12 篇中英双语文档（overview、quickstart、architecture、agent-runtime、hyper-engine、tools、hypergraph-ml、api、configuration、extending、deployment、changelog）。相同 slug 与 section ID 在语言切换时保持章节位置。
- `scripts/content.mjs`：加载页面数据；`scripts/build.mjs` 生成中英文封面与文档页、根入口、404、Markdown 导出、搜索索引、`llms.txt` / `llms-full.txt`、可选 sitemap。
- `scripts/cover.mjs`：中英文封面文案、导航与静态点云后备图。根地址默认进入 `/en/`；用户切换语言后可记住选择。直接访问 `/zh/` 或 `/en/` 保留对应语言。
- `assets/cover.css`、`assets/cover.js`：封面布局与主题 / 语言切换。`assets/particles.js` 与 `assets/cloud-geometry.js` 绘制封面超图点云；页面不可见时停止动画。
- `assets/`：文档布局、深浅主题、本地全文搜索（Ctrl/Cmd+K）、复制按钮与站点脚本样式。
- `scripts/check.mjs`：语言完整性、内部链接、搜索目标、JS 语法与静态资源体积检查。
- `scripts/serve.mjs`：本地静态预览服务（默认 `127.0.0.1:4173`）。

All pages have complete HTML for reading and navigation without JavaScript; search, copy controls, theme/language preferences, and the animated cover cloud require JavaScript. No remote fonts, analytics, CDN scripts, or backend requests are used.

Cloudflare 官方要求见 [静态资产](https://developers.cloudflare.com/workers/static-assets/) 与 [计费/限制](https://developers.cloudflare.com/workers/static-assets/billing-and-limitations/)。

修改内容后，执行 `npm run build` 与 `npm run check`，并预览中英文页面。需要发布时，先核对 Cloudflare 账号和 Worker 名称，再运行 `npm run deploy`。本地构建成功不等于网站已经发布。

After editing content, run `npm run build` and `npm run check`, then preview the affected Chinese and English pages. To publish, verify the Cloudflare account and Worker name before running `npm run deploy`. A successful local build does not publish the site.

## 内容维护约定 / Editorial conventions

- 以仓库中的工具目录、引擎 HTTP 面、Agent / MCP 入口和配置项为准。更新功能说明时同步中英文；不要把未实现的能力写成已上线功能。
- 中文先写操作与用途，再补实现细节。术语保持与代码一致：Hyper Engine、Agent Runtime、MCP、incidence matrix、hyperedge、HGNN 等可保留英文专名或首次出现时中英并列。
- API 路径、参数名、枚举、模型名、环境变量和文件名保持原样（例如 `HYPER_ENGINE_PORT`、`load_dataset`、`hypergraph-small`）。正文可解释含义，不能翻译标识符本身。
- 补充能力时写清入口、前提、结果和限制。区分会话图与内置数据集、结构分析与超图学习、引擎工具与 Agent 自然语言循环。

Use the tool catalog, engine HTTP surface, Agent / MCP entrypoints, and configuration as the source of truth. Keep factual changes aligned in both languages, and never translate identifiers or literal configuration values. Describe how to access a capability, its prerequisites, its output, and its limits.
