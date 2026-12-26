# The gate with the page's solver in place of its own.
source lab/gate.sh
node lab/sorted.mjs
page_copy
timed node lab/split.mjs 7x5:2 js 22
for bits in 16 auto; do PAGE_BITS=$bits gate "page solver, bits $bits, largest first" ../page data/perfect-classic/lab-largest-first.json; done
PAGE_BITS=auto gate 'page solver, bits auto, order as it is' ../page data/perfect-classic/manifest.json
(cd ../page && PAGE_BITS=16 timed node scripts/perfect-strategy.mjs prove --input assets/perfect-strategy.bin | grep -E 'value|exactNodes|rootValue|handoffStates')
gate 'own solver, largest first' . data/perfect-classic/lab-largest-first.json
timed node scripts/perfect-strategy.mjs prove --input assets/perfect-strategy.bin | grep -E 'value|exactNodes|rootValue|handoffStates'
