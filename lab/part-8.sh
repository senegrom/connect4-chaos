timed node lab/split.mjs 7x5:2 js 22
for name in 7x6:2 7x6:1 5x7:2 6x6:1; do timed node lab/noticed.mjs $name 16; done
for name in 5x7:2 6x6:2 5x6:2 4x7:1; do timed node lab/sweep.mjs $name 0 200 '' 14,16,18,20 18; done
timed node lab/quarters.mjs 7x6:2 4 22
for skip in 0 200000; do timed node lab/kept.mjs 7x6:2 2500 22 $skip; done
export NEURAL_MODEL_DOWNLOAD=1
folder=$(mktemp -d); node --cpu-prof --cpu-prof-dir="$folder" tests/neural-model.test.js | grep -E 'ms\)'; node lab/profile-summary.mjs "$folder" 14 file
