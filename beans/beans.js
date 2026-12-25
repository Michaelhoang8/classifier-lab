// When should the computer ask for help? Each bean carries what it really is, the computer's first and second guess, and how sure it was.
export const KINDS = ['BARBUNYA', 'BOMBAY', 'CALI', 'DERMASON', 'HOROZ', 'SEKER', 'SIRA'];
export const read = (text) => text.trim().split('\n').map((l) => { const [truth, first, second, sure, long, wide] = l.split(',').map(Number); return { truth, first, second, sure: sure / 1000, long: long / 10, wide: wide / 10, right: truth === first }; });

// Beans it's less sure of than `line` go to a person. What's left is what it decided alone.
export function split(beans, line) {
  const alone = beans.filter((b) => b.sure >= line), asked = beans.length - alone.length, wrong = alone.filter((b) => !b.right).length;
  return { alone: alone.length, asked, wrong, all: beans.filter((b) => !b.right).length };
}

// Where to set the line so that a person sees no more than `share` of the beans.
export function lineFor(beans, share) {
  const s = beans.map((b) => b.sure).sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(share * s.length))];
}

// The outline of a bean from its two measured lengths: an oval with a dent in one long side.
export function outline(long, wide, dent = 0.13, steps = 40) {
  return Array.from({ length: steps }, (_, i) => { const a = (i / steps) * 2 * Math.PI, y = Math.sin(a); return [(Math.cos(a) * long) / 2, (y * wide) / 2 - (y > 0 ? dent * wide * Math.exp(-((Math.cos(a) / 0.42) ** 2)) : 0)]; });
}
