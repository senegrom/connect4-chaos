// A variant of the replay's own JavaScript solver, for a measurement only: the same search, table and rules, but it tries
// first the drops that decided other positions (`learn`), and with `threats` those that leave the most drops that win.
// The order cannot change a value. `learn` keeps what it learned through the whole walk, `fresh` forgets it at each
// handoff, `halve` halves it there, `slow` and `slower` halve it at every 256th and 4,096th. `threats` is learn with threats, `both` halve with threats.
export function orderedSource(source, way) {
  const once = (text, from, to) => {
    if (text.split(from).length !== 2) throw new Error(`not found exactly once: ${from.slice(0, 80)}`);
    return text.replace(from, () => to);
  };
  let text = once(source, '  function visit() {\n', `  // By side and cell, how early a drop there is tried; and the columns still to try at each ply, best first.
  const learned = new Int32Array(128);
  let solved = 0;
  const plan = new Int32Array(8 * (cellCount + 1));
  const worth = new Int32Array(8 * (cellCount + 1));
  const bitCount = Uint8Array.from({ length: 256 }, (_, n) => n.toString(2).replaceAll('0', '').length);
  function visit() {\n`);
  text = once(text, `    for (let at = 0; at < columns; at += 1) {
      const column = order[at];
      if ((safe & (1 << column)) === 0) continue;
      const low = column < 4 ? lowMoves & (255 << (8 * column)) : 0;
      const high = column < 4 ? 0 : highMoves & (255 << (8 * (column - 4)));
`, `    const base = 8 * moves;
    const side = 64 * (moves & 1);
    let count = 0;
    for (let at = 0; at < columns; at += 1) {
      const column = order[at];
      if ((safe & (1 << column)) === 0) continue;
      const low = column < 4 ? lowMoves & (255 << (8 * column)) : 0;
      const high = column < 4 ? 0 : highMoves & (255 << (8 * (column - 4)));
      const cell = low !== 0 ? 31 - Math.clz32(low) : 63 - Math.clz32(high);
      const value = learned[side + cell] - 8 * at + ${way === 'threats' || way === 'both'
    ? '128 * bitCount[winningColumns(lowMask | low, highMask | high, lowStones | low, highStones | high)]' : '0'};
      let to = count;
      while (to > 0 && worth[base + to - 1] < value) {
        worth[base + to] = worth[base + to - 1];
        plan[base + to] = plan[base + to - 1];
        to -= 1;
      }
      worth[base + to] = value;
      plan[base + to] = 8 * cell + column;
      count += 1;
    }
    for (let at = 0; at < count; at += 1) {
      const column = plan[base + at] & 7;
      const low = column < 4 ? lowMoves & (255 << (8 * column)) : 0;
      const high = column < 4 ? 0 : highMoves & (255 << (8 * (column - 4)));
`);
  text = once(text, `      if (value >= beta) {
        store(index, lowKey, highKey, value, 0);`, `      if (value >= beta) {
        for (let before = 0; before < at; before += 1) learned[side + (plan[base + before] >> 3)] -= 1;
        learned[side + (plan[base + at] >> 3)] += at;
        store(index, lowKey, highKey, value, 0);`);
  const forget = { fresh: 'learned.fill(0);', halve: 'for (let i = 0; i < 128; i += 1) learned[i] >>= 1;', both: 'for (let i = 0; i < 128; i += 1) learned[i] >>= 1;',
    slow: 'solved += 1; if ((solved & 255) === 0) for (let i = 0; i < 128; i += 1) learned[i] >>= 1;',
    slower: 'solved += 1; if ((solved & 4095) === 0) for (let i = 0; i < 128; i += 1) learned[i] >>= 1;' }[way];
  if (forget) text = once(text, '    const [lowStones, highStones] = halves(position.current);\n', `    const [lowStones, highStones] = halves(position.current);\n    ${forget}\n`);
  return text;
}
