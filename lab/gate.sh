# The gate's own runner on the whole catalog, then its summary's main numbers.
gate() { local label=$1 folder=$2 manifest=$3; shift 3
  (cd "$folder" && node scripts/verify-perfect-classic-parallel.mjs --reference "$manifest" --workers 4 "$@" 2> gate.err > gate.json); local code=$?
  node lab/gate-summary.mjs "$label" "$folder" "$code"; }
# A copy of the repository in which the gate runs changed: `page` calls the page's solver, the others try the drops in a better order.
changed_copy() { rm -rf "../$1" && mkdir "../$1" && cp -r package.json assets data lab scripts src tests "../$1/" && node lab/patch.mjs "$1" "../$1"; }
