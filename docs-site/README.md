# HypergraphAgent documentation site

Builds the bilingual **technical report** site for HypergraphAgent (cover + docs, EN/ZH). It does not host the engine API.

## Preview (B1)

Requires Node.js >= 22.12.0.

```sh
cd docs-site
node scripts/build.mjs
node scripts/check.mjs
node scripts/serve.mjs
# or: npm run build && npm run check && npm run dev
```

Build/check/serve use only Node builtins (no `npm install` required for local preview). Install `wrangler` only when you later deploy (`npm install`).

Open http://127.0.0.1:4173/ (defaults to English; switch language in the header).

## Publish later (B2)

When you have a Cloudflare account:

```sh
npx wrangler login
npm run deploy
```

Optional: set `SITE_URL=https://hyperagent-docs.<account>.workers.dev` before deploy for sitemap/canonical links.

## Content

- `content.json` — bilingual pages (A1 core set)
- `scripts/cover.mjs` — EN/ZH cover
- `scripts/build.mjs` / `check.mjs` / `serve.mjs` — build, validate, local preview
