import assert from 'node:assert/strict';
import { readFile, readdir, stat } from 'node:fs/promises';
import { resolve, relative, extname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { loadPages, toolsIn } from './content.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const out = resolve(root, 'dist');
const pages = await loadPages(root);

function checkLocales(value) {
  if (!value || typeof value !== 'object') return;
  if ('zh' in value || 'en' in value) {
    assert.equal(typeof value.zh, 'string', 'Missing Chinese content');
    assert.equal(typeof value.en, 'string', 'Missing English content');
    assert.ok(value.zh.trim() && value.en.trim(), 'Empty translation');
  }
  for (const child of Object.values(value)) checkLocales(child);
}
checkLocales(pages);
assert.equal(new Set(pages.map(page => page.slug)).size, pages.length, 'Duplicate page slug');
for (const page of pages) {
  assert.match(page.slug, /^[a-z0-9-]+$/);
  assert.ok(groupsHas(page.group), `Unknown group: ${page.group}`);
  assert.equal(new Set(page.sections.map(section => section.id)).size, page.sections.length, 'Duplicate section anchor');
  for (const section of page.sections) {
    for (const block of section.blocks) {
      if (block.type === 'code' && block.language === 'json') assert.doesNotThrow(() => JSON.parse(block.code), `Invalid JSON example: ${page.slug}#${section.id}`);
      if (block.type === 'cards') for (const item of block.items) assert.ok(pages.some(p => p.slug === item.slug), `Missing card target ${item.slug}`);
      if (block.type === 'table') for (const row of block.rows) assert.equal(row.length, block.headers.length, 'Invalid table row');
      if (block.type === 'tools') {
        for (const tool of block.items) {
          assert.match(tool.name, /^[a-z0-9_]+$/);
          assert.equal(new Set(tool.parameters.map(param => param.name)).size, tool.parameters.length, 'Duplicate tool parameter');
          assert.ok(tool.result.zh && tool.result.en, 'Missing tool result');
        }
      }
    }
  }
}
function groupsHas(group) {
  return ['start', 'engine', 'reference', 'ship'].includes(group);
}
async function filesAt(dir) {
  const entries = await readdir(dir, { withFileTypes: true });
  return (await Promise.all(entries.map(entry => (entry.isDirectory() ? filesAt(resolve(dir, entry.name)) : resolve(dir, entry.name))))).flat();
}
const files = await filesAt(out);
assert.ok(files.length < 20000, 'Cloudflare Free static file count exceeded');
let total = 0;
let checkedLinks = 0;
for (const file of files) {
  const size = (await stat(file)).size;
  total += size;
  assert.ok(size <= 25 * 1024 * 1024, `Cloudflare single-file limit: ${file}`);
  assert.ok(!/\.(env|py|pt|graphml|sqlite)$/i.test(file), 'Application data must not be published');
  if (extname(file) !== '.html') continue;
  const body = await readFile(file, 'utf8');
  const ids = [...body.matchAll(/\sid="([^"]+)"/g)].map(match => match[1]);
  assert.equal(new Set(ids).size, ids.length, `Duplicate HTML id: ${file}`);
  assert.ok(!/>\s*undefined\s*</.test(body) && !/="undefined"/.test(body), `Undefined content rendered: ${relative(out, file)}`);
  assert.ok(!/<script(?![^>]*\bsrc=)[^>]*>\s*[^<\s]/.test(body), 'Inline script violates CSP');
  const base = 'https://docs.invalid/' + relative(out, file).replaceAll('\\', '/');
  for (const match of body.matchAll(/\s(?:href|src|data-markdown)="([^"]+)"/g)) {
    const value = match[1];
    if (/^(https?:|mailto:|data:)/.test(value)) continue;
    const url = new URL(value, base);
    let target = resolve(out, '.' + url.pathname);
    try {
      const info = await stat(target);
      if (info.isDirectory()) target = resolve(target, 'index.html');
      await stat(target);
    } catch {
      assert.fail(`Broken link ${value} in ${relative(out, file)}`);
    }
    if (url.hash) {
      const linked = await readFile(target, 'utf8');
      assert.ok(linked.includes(`id="${url.hash.slice(1)}"`), `Missing anchor ${url.hash} for ${value} in ${relative(out, file)}`);
    }
    checkedLinks += 1;
  }
}
assert.ok(total < 25 * 1024 * 1024 * 25, 'Cloudflare Free total size exceeded');
assert.ok(checkedLinks > 20, 'Expected internal links to be checked');
for (const locale of ['zh', 'en']) {
  assert.ok(files.some(file => relative(out, file).replaceAll('\\', '/') === `${locale}/index.html`));
  assert.ok(files.some(file => relative(out, file).replaceAll('\\', '/') === `${locale}/overview/index.html`));
}
for (const script of ['assets/site.js', 'assets/cover.js', 'assets/theme.js', 'assets/entry.js', 'assets/particles.js', 'assets/cloud-geometry.js']) {
  execFileSync(process.execPath, ['--check', resolve(root, script)], { stdio: 'pipe' });
}
const toolNames = pages.flatMap(page => page.sections.flatMap(section => toolsIn(section).map(tool => tool.name)));
assert.equal(new Set(toolNames).size, toolNames.length, 'Duplicate tool name across pages');
console.log(`Checked ${pages.length} pages, ${checkedLinks} links, ${files.length} files (${(total / 1024).toFixed(1)} KiB).`);
