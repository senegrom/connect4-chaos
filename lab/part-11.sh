# The strategy proof, as it is, with the better order, with the page's solver; then the 5x7 win beside it.
source lab/gate.sh
for way in learn page; do changed_copy $way; done
prove() { (cd "$1" && timed node scripts/perfect-strategy.mjs prove --input assets/perfect-strategy.bin | grep -E 'value|exactNodes'); }
echo 'as it is'; prove .
echo 'better order (learn)'; prove ../learn
echo 'page solver'; PAGE_BITS=16 prove ../page
echo 'as it is again'; prove .
node lab/side-by-side.mjs after
node lab/side-by-side.mjs both
(cd ../learn && node lab/side-by-side.mjs both)
