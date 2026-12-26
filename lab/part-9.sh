# The gate on one machine: as it is, with a better order in its own JavaScript, and with the page's solver.
source lab/gate.sh
node lab/sorted.mjs
for way in learn threats page; do changed_copy $way; done
largest=data/perfect-classic/lab-largest-first.json
gate 'better order (learn)' ../learn data/perfect-classic/manifest.json
gate 'better order (learn), largest first' ../learn $largest
gate 'as it is' . data/perfect-classic/manifest.json
gate 'better order (threats and learn), largest first' ../threats $largest
PAGE_BITS=auto gate 'page solver, largest first' ../page $largest
gate 'better order (learn), largest first, 20 bits' ../learn $largest --verify-table-bits 20
gate 'better order (learn), largest first, 24 bits' ../learn $largest --verify-table-bits 24
gate 'better order (learn), again' ../learn data/perfect-classic/manifest.json
