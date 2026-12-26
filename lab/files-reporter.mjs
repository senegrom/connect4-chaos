// Wall time of each test file in the ordinary parallel run.
export default async function* files(source) {
  const rows = [];
  for await (const { type, data } of source) {
    if (type === 'test:summary') rows.push([data.duration_ms, data.file?.split('/').pop() ?? 'ALL', data.counts.tests]);
    if (type === 'test:fail') yield `FAILED ${data.file?.split('/').pop()} ${data.name}\n`;
  }
  rows.sort((a, b) => b[0] - a[0]);
  yield `files ${rows.length - 1}\n`;
  for (const [ms, file, tests] of rows.slice(0, 40)) yield `${(ms / 1000).toFixed(2).padStart(8)} s  ${file} (${tests} tests)\n`;
}
