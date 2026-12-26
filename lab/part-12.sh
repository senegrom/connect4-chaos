# The better order policy by policy, and the largest policy alone.
for name in 7x6:2 7x6:1; do timed node lab/order.mjs $name 40000 18,20,22,24 'as it is,learn'; done
for name in 5x7:2 6x6:1 6x6:2 7x5:2 5x6:2 4x7:1; do timed node lab/order.mjs $name 3000 22 'as it is,learn,threats'; done
node lab/patch.mjs learn .
node lab/patch.mjs hook
timed node lab/split.mjs 7x6:2 js 22
timed node lab/split.mjs 7x6:2 page 16
