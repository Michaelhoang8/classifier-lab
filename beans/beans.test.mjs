import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { lineFor, outline, read, split } from './beans.js';
import { beans } from './prepare.mjs';
import { SHARE, facts, page } from './build.mjs';

const text = (p) => readFileSync(new URL(p, import.meta.url), 'utf8').replaceAll('\r\n', '\n'), test2 = read(text('test.csv'));
const few = read('0,0,1,900,100,50\n0,1,0,600,100,50\n2,2,3,500,100,50\n4,5,4,950,100,50');

test('beans it is unsure of go to a person, and the rest are counted', () => {
  assert.deepEqual(split(few, 0), { alone: 4, asked: 0, wrong: 2, all: 2 });
  assert.deepEqual(split(few, 0.7), { alone: 2, asked: 2, wrong: 1, all: 2 });
  assert.equal(lineFor(few, 0.5), 0.9);
});

test('asking more never leaves more mistakes', () => {
  let last = Infinity;
  for (let v = 0; v < 100; v++) { const s = split(test2, v / 100); assert.ok(s.wrong <= last && s.alone + s.asked === test2.length); last = s.wrong; }
});

test('the line was set on other beans', () => { const f = facts(); assert.equal(f.line, lineFor(read(text('practice.csv')), SHARE)); assert.ok(f.fewer > 70 && f.askedShare < 20); });

test('a bean is drawn at its measured size', () => {
  const o = outline(200, 100, 0.13, 400), x = o.map((p) => p[0]), y = o.map((p) => p[1]);
  assert.ok(Math.abs(Math.max(...x) - Math.min(...x) - 200) < 1e-9 && Math.min(...y) === -50 && Math.max(...y) < 50 && Math.max(...y) > 38);
});

test('the lists match the full study, and its published score', () => {
  assert.equal(text('test.csv'), beans('test')); assert.equal(text('practice.csv'), beans('calibration'));
  const study = JSON.parse(text('../artifacts/study.json'));
  assert.ok(JSON.stringify(study).includes(String(test2.filter((b) => b.right).length / test2.length).slice(0, 8)));
});
test('the committed page is current', () => assert.equal(text('index.html'), page()));
