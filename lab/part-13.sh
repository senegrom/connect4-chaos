# The gate on one machine: as it is, with a better order in its own JavaScript, and with the page's solver.
source lab/gate.sh
node lab/sorted.mjs
for way in learn slow page; do changed_copy $way; done
committed=data/perfect-classic/manifest.json
largest=data/perfect-classic/lab-largest-first.json
gate 'better order (learn)' ../learn $committed
gate 'as it is' . $committed
gate 'better order (slow)' ../slow $committed
PAGE_BITS=auto gate 'page solver' ../page $committed
gate 'better order (slow), largest first' ../slow $largest
PAGE_BITS=auto gate 'page solver, largest first' ../page $largest
gate 'better order (slow), again' ../slow $committed
