# The tests, by file.
export NEURAL_MODEL_DOWNLOAD=1
timed npm run --silent check | tail -2
timed node --test --test-reporter=./lab/files-reporter.mjs --test-reporter-destination=stdout
timed npm run --silent classic:verify | tail -1
timed npm run --silent classic:policy:verify | tail -1
timed python3 lab/by_file.py
profile 14 file tests/neural-model.test.js | grep -v -E '^#|^ok|^  '
