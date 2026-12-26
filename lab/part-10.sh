# Only the order of the policies: as it is and largest first, in turn.
source lab/gate.sh
node lab/sorted.mjs
largest=data/perfect-classic/lab-largest-first.json
gate 'largest first' . $largest
gate 'as it is' . data/perfect-classic/manifest.json
gate 'largest first' . $largest
gate 'as it is' . data/perfect-classic/manifest.json
gate 'largest first, three at a time' . $largest --workers 3
