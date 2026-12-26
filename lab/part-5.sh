# The gate as it is, then the same with the largest policies first: nothing but the order of the manifest differs.
source lab/gate.sh
node lab/sorted.mjs
timed node lab/split.mjs 7x5:2 js 22
gate 'as it is' . data/perfect-classic/manifest.json
grep -E 'verified (7x6|6x6|5x7)' gate.err
gate 'largest first' . data/perfect-classic/lab-largest-first.json
gate 'largest first, its option for a larger table' . data/perfect-classic/lab-largest-first.json --verify-table-bits 24
