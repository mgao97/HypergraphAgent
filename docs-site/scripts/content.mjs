import { readFile } from 'node:fs/promises';
import { join } from 'node:path';

export async function loadPages(root) {
  return JSON.parse(await readFile(join(root, 'content.json'), 'utf8'));
}

export const toolsIn = section =>
  section.blocks.filter(block => block.type === 'tools').flatMap(block => block.items);
