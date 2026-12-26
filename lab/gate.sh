# The gate's own runner on the whole catalog, its progress lines with the time, then the summary's main numbers.
gate() { local label=$1 folder=$2 manifest=$3 start; start=$(date +%s.%N); shift 3
  (cd "$folder" && node scripts/verify-perfect-classic-parallel.mjs --reference "$manifest" --workers 4 "$@" 2> gate.err > gate.json); local code=$?
  node -e '
    const { readFileSync } = require("node:fs");
    const [label, folder, code] = process.argv.slice(1);
    if (code !== "0") { console.log(label, "FAILED", readFileSync(`${folder}/gate.err`, "utf8").slice(-600)); process.exit(); }
    const s = JSON.parse(readFileSync(`${folder}/gate.json`, "utf8"));
    console.log(`GATE ${label}: ${(s.elapsedMs / 1000).toFixed(1)} s, ${s.policyCount} policies, ${s.exactNodes.toLocaleString()} positions, table bits ${s.verifyTableBits}; the largest two: ${s.replay.filter((r) => r.rows === 7 && r.columns === 6).map((r) => `${r.exactNodes.toLocaleString()}`).join(' and ')}`);
  ' "$label" "$folder" "$code"; }
# A copy of the repository in which the gate runs changed: `page` calls the page's solver, `learn` and `threats` try the drops in a better order.
changed_copy() { rm -rf "../$1" && mkdir "../$1" && cp -r package.json assets data lab scripts src tests "../$1/" && node lab/patch.mjs "$1" "../$1"; }
