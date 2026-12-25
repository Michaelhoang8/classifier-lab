// Takes the beans nobody trained on, and the ones used to choose settings, out of the full study: node beans/prepare.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { KINDS } from './beans.js';

const here = (p) => new URL(p, import.meta.url), rows = readFileSync(here('../artifacts/records.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
export function beans(part) {
  return rows.filter((r) => r.split === part).map((r) => {
    const [a, b] = r.probabilities.map((p, i) => [p, i]).sort((x, y) => y[0] - x[0]);
    return [KINDS.indexOf(r.truth), a[1], b[1], Math.floor(a[0] * 1000), Math.round(r.x[2] * 10), Math.round(r.x[3] * 10)].join(',');
  }).join('\n') + '\n';
}
if (process.argv[1]?.endsWith('prepare.mjs')) { writeFileSync(here('test.csv'), beans('test')); writeFileSync(here('practice.csv'), beans('calibration')); }
