# The Chaos tools.
profile 22 file scripts/perfect-chaos-win.mjs
profile 26 file --max-old-space-size=8192 scripts/perfect-chaos-complete.mjs verify-reference | grep -v -E '^ {2,}"|^ +[{}]|^[{}]| \]'
timed node lab/boards.mjs
timed npm run --silent chaos:prefix:verify | tail -3
profile 16 file scripts/perfect-chaos-prefix.mjs verify-reference | grep -v -E '^ {2,}"|^ +[{}]|^[{}]| \]'
