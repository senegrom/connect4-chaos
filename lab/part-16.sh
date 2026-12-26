# The strategy proof with the better order, and the 5x7 win beside it; then the whole test job's other long part.
source lab/gate.sh
for way in slow page; do changed_copy $way; done
prove() { (cd "$1" && timed node scripts/perfect-strategy.mjs prove --input assets/perfect-strategy.bin | grep -E 'value|exactNodes'); }
echo 'better order (slow)'; prove ../slow
echo 'as it is'; prove .
echo 'page solver'; PAGE_BITS=16 prove ../page
(cd ../slow && node lab/side-by-side.mjs both)
(cd ../page && PAGE_BITS=16 node lab/side-by-side.mjs both)
node lab/side-by-side.mjs both
timed node --max-old-space-size=8192 scripts/perfect-chaos-complete.mjs verify-reference | tail -1
timed node lab/boards.mjs
