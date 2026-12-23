import { sampleHypergraph, projectCloudPoint, convexHull } from '../assets/cloud-geometry.js';

const escape = value => String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
const arrow = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12h15m-6-6 6 6-6 6"/></svg>';
const globe = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/></svg>';

export function renderCover(locale, { origin = '', rootEntry = false } = {}) {
  const zh = locale === 'zh';
  const text = (cn, en) => zh ? cn : en;
  const other = zh ? 'en' : 'zh';
  const title = text('HypergraphAgent · 超图数据智能体', 'HypergraphAgent · Hypergraph data agent');
  const description = text(
    'HypergraphAgent 是本地优先的超图数据智能体：把超图数据、经典算法与 HGNN 封装为引擎工具，经 HTTP / MCP / Agent 编排，形成自然语言到可检视结果的闭环。',
    'HypergraphAgent is a local-first hypergraph data agent: it wraps hypergraph data, classic algorithms, and HGNN models as engine tools, orchestrated over HTTP, MCP, or an agent loop from natural language to inspectable results.'
  );
  const chapters = [
    ['agent-runtime', '01', 'Agent 运行时', 'Agent runtime', '规划、工具调用与结果解释', 'Planning, tools, and interpretation'],
    ['hyper-engine', '02', '超图引擎', 'Hyper Engine', '超图数据、算法与 HGNN', 'Hypergraph data, algorithms, and HGNN'],
    ['tools', '03', '多通道工具', 'Multi-channel tools', 'HTTP · MCP · Agent 同一目录', 'One catalog over HTTP, MCP, and Agent'],
  ];
  return `<!doctype html>
<html lang="${zh ? 'zh-CN' : 'en'}" data-locale="${locale}">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${escape(title)}</title><meta name="description" content="${escape(description)}">
<meta name="theme-color" content="#f8fbff"><meta name="color-scheme" content="light dark">
<link id="site-favicon" rel="icon" href="/assets/hyperagent-logo-light.jpg" type="image/jpeg">
<link rel="stylesheet" href="/assets/cover.css"><script src="/assets/theme.js"></script>
${rootEntry ? '<script src="/assets/entry.js"></script>' : ''}
<script type="module" src="/assets/cover.js"></script>
${origin ? `<link rel="canonical" href="${origin}/${locale}/"><link rel="alternate" hreflang="zh-CN" href="${origin}/zh/"><link rel="alternate" hreflang="en" href="${origin}/en/"><link rel="alternate" hreflang="x-default" href="${origin}/">` : ''}
<meta property="og:title" content="${escape(title)}"><meta property="og:description" content="${escape(description)}"><meta property="og:type" content="website">
</head>
<body class="cover-page">
<div class="cover-backdrop" aria-hidden="true">
  <div class="cloud-stage" data-cloud-ready="false">
    <img class="cloud-fallback" src="/assets/point-cloud-fallback.svg" width="1440" height="1000" alt="">
    <canvas id="point-cloud" aria-hidden="true"></canvas>
  </div>
  <div class="cloud-veil"></div>
</div>
<a class="skip-link" href="#cover-content">${text('跳转到正文', 'Skip to content')}</a>
<header class="cover-header">
  <a class="cover-brand" href="/${locale}/" aria-label="${text('HypergraphAgent 首页', 'HypergraphAgent home')}"><span class="cover-logo" aria-hidden="true"><img class="logo-light" src="/assets/hyperagent-logo-light.jpg" width="44" height="44" alt=""><img class="logo-dark" src="/assets/hyperagent-logo-dark.jpg" width="44" height="44" alt=""></span><span>HypergraphAgent</span><small>Docs</small></a>
  <nav class="cover-nav" aria-label="${text('主导航', 'Main navigation')}"><a href="/${locale}/overview/">${text('技术文档', 'Documentation')}</a><a href="/${locale}/agent-runtime/">${text('Agent 工作流', 'Agent workflow')}</a><a href="/${locale}/tools/">${text('超图工具', 'Hypergraph tools')}</a><a href="/${locale}/architecture/">${text('架构', 'Architecture')}</a></nav>
  <div class="cover-preferences"><a class="cover-language" href="/${other}/" hreflang="${other}" aria-label="${zh ? 'Switch to English' : '切换到中文'}">${globe}<span>${zh ? 'EN' : '中文'}</span></a><button class="cover-theme" type="button" aria-label="${text('切换主题', 'Toggle theme')}" aria-pressed="false" hidden><svg class="theme-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></svg><svg class="theme-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z"/></svg></button></div>
</header>
<main id="cover-content" tabindex="-1">
  <section class="cover-hero" aria-labelledby="cover-title">
    <div class="hero-copy">
      <p class="hero-eyebrow"><span></span>${text('超图数据智能体 · 技术文档', 'HYPERGRAPH DATA AGENT · DOCUMENTATION')}</p>
      <h1 id="cover-title">HypergraphAgent<span class="title-period">.</span></h1>
      <h2><span>${text('面向超图的数据智能体', 'Hypergraph data agent')}</span></h2>
      <p class="hero-description">${text('从关联矩阵超图或内置数据集出发，让智能体围绕问题调用结构分析与 HGNN 工具，经 HTTP、MCP 或 Agent 运行时返回可检视的结果。核心链路本地优先，无需外部图数据库。', 'Start from an incidence-matrix hypergraph or a built-in dataset. Let the agent call structure-analysis and HGNN tools, then return inspectable results over HTTP, MCP, or the agent runtime. The core path is local-first—no external graph database.')}</p>
      <div class="hero-actions"><a class="start-reading" href="/${locale}/overview/">${text('开始阅读', 'Start reading')}${arrow}</a><a class="read-report" href="/${locale}/tools/">${text('探索超图工具', 'Explore hypergraph tools')}${arrow}</a></div>
      <p class="hero-principles"><span>${text('超图表示', 'Hypergraph data')}</span><span>${text('分析与学习', 'Analysis')}</span><span>${text('多通道接入', 'Multi-channel access')}</span></p>
    </div>
  </section>
  <nav class="chapter-nav" aria-label="${text('探索技术章节', 'Explore technical chapters')}">${chapters.map(([slug,n,cn,en,cnDesc,enDesc])=>`<a href="/${locale}/${slug}/"><span class="chapter-number">${n}</span><span class="chapter-copy"><strong>${text(cn,en)}</strong><small>${text(cnDesc,enDesc)}</small></span>${arrow}</a>`).join('')}</nav>
</main>
<footer class="cover-footer"><span>HypergraphAgent <span class="footer-divider">/</span> ${text('技术文档', 'Documentation')}</span><a href="/${locale}/changelog/">${text('文档更新记录', 'Documentation updates')}${arrow}</a></footer>
</body></html>`;
}

export function renderCloudFallback() {
  const { nodes, hyperedges } = sampleHypergraph({ nodeCount: 220, edgeCount: 36 });
  const projected = nodes.map(point => ({ ...point, ...projectCloudPoint(point, 1440, 1000) }));
  const edgeFills = ['rgba(49,102,186,.14)', 'rgba(24,139,159,.13)', 'rgba(79,70,229,.12)'];
  const edgeStrokes = ['rgba(49,102,186,.32)', 'rgba(24,139,159,.30)', 'rgba(79,70,229,.28)'];
  const edgePaths = hyperedges.map((edge, index) => {
    const pts = edge.members.map(i => projected[i]);
    const hull = convexHull(pts);
    if (hull.length < 2) return '';
    let cx = 0;
    let cy = 0;
    for (const p of hull) {
      cx += p.x;
      cy += p.y;
    }
    cx /= hull.length;
    cy /= hull.length;
    const padded = hull.map(p => {
      const dx = p.x - cx;
      const dy = p.y - cy;
      const dist = Math.hypot(dx, dy) || 1;
      const pad = 16 + Math.min(18, dist * 0.16);
      return { x: cx + dx + (dx / dist) * pad, y: cy + dy + (dy / dist) * pad };
    });
    const d = padded.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ') + ' Z';
    return `<path d="${d}" fill="${edgeFills[index % 3]}" stroke="${edgeStrokes[index % 3]}" stroke-width="1.2"/>`;
  }).join('');
  const nodeMarks = projected
    .map((p, i) => {
      const radius = Math.min(3.2, (1.2 + 0.9 * p.weight + 1.1 * p.depth) * p.perspective);
      const opacity = (0.35 + 0.55 * p.depth).toFixed(2);
      const fill = i % 11 === 0 ? '#4f46e5' : (i % 2 === 0 ? '#3166ba' : '#188b9f');
      return `<circle cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="${radius.toFixed(2)}" fill="${fill}" opacity="${opacity}"/>`;
    })
    .join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 1000">${edgePaths}${nodeMarks}</svg>`;
}
