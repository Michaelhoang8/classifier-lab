// Packs the page, the beans and the lettering into one file: node beans/build.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { lineFor, read, split } from './beans.js';

const here = (p) => new URL(p, import.meta.url), text = (p) => readFileSync(here(p), 'utf8').replaceAll('\r\n', '\n');
const font = (n) => readFileSync(here(`fonts/${n}.woff2`)).toString('base64');
export const SHARE = 0.15;

export function facts() {
  const practice = read(text('practice.csv')), test = read(text('test.csv')), line = lineFor(practice, SHARE), s = split(test, line), unsure = test.filter((b) => b.sure < 0.7);
  return { line, beans: test.length, ...s, askedShare: Math.round((s.asked / test.length) * 100), fewer: Math.round((1 - s.wrong / s.all) * 100), mix: test.filter((b) => !b.right && [b.truth, b.first].sort().join() === '3,6').length, topTwo: Math.round((unsure.filter((b) => b.right || b.truth === b.second).length / unsure.length) * 100) };
}

export function page() {
  const f = facts(), n = (x) => x.toLocaleString('en-CA');
  const put = { FAT: font('corben-latin-700-normal'), TEXT: font('onest-latin-500-normal'), BOLD: font('onest-latin-700-normal'), CODE: (text('beans.js') + text('page/page.js')).replaceAll('export ', ''), BEANS: JSON.stringify(text('test.csv').trim()), LINE: String(Math.round(f.line * 100)), COUNT: n(f.beans), WRONG: f.all, LEFT: f.wrong, SHARE: f.askedShare, FEWER: f.fewer, MIX: f.mix, TOPTWO: f.topTwo };
  return text('page/source.html').replace(/@@([A-Z]+)@@/g, (_, k) => { if (!(k in put)) throw new Error(k); return put[k]; });
}

if (process.argv[1]?.endsWith('build.mjs')) { writeFileSync(here('index.html'), page()); console.log(facts()); }
