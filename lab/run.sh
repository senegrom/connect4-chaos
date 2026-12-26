#!/usr/bin/env bash
# Where the time of a Neural move goes. WHAT says which part this machine does.
uname -m; { sysctl -n machdep.cpu.brand_string || lscpu | grep 'Model name'; } 2>/dev/null; echo "$(nproc 2>/dev/null || sysctl -n hw.ncpu) cores, node $(node --version)"
part() { echo; echo "### $* ($SECONDS s so far)"; }
case $WHAT in
node)
  part four threads; node lab/split.mjs 4 16x1:6,64x8:4 four.json
  part the search alone; node lab/alone-node.mjs four.json 1.5
  part 800 simulations with the real network; node lab/split.mjs 4 800x1:1,800x8:1 long.json chaos-6x7 classic-10x10 && node lab/alone-node.mjs long.json 1 16x1
  part own time in the search alone, Chaos and classic
  for rules in chaos classic; do
    node -e "const fs = require('fs'); fs.writeFileSync('some.json', JSON.stringify(JSON.parse(fs.readFileSync('four.json')).filter((move) => move.rules.startsWith('$rules'))))"
    rm -rf profile; echo "$rules"; node --cpu-prof --cpu-prof-interval 100 --cpu-prof-dir=profile lab/alone-node.mjs some.json 4 64x1 > /dev/null && node lab/top.mjs profile 18
  done
  ;;
alone)
  part Node here; node lab/split.mjs 1 16x1:5 one.json && node lab/alone-node.mjs one.json 1.5
  for engine in webkit chromium; do part the search alone in $engine; python lab/alone-page.py $engine one.json 1.5; done
  ;;
page)
  part what the browsers offer; python lab/look.py
  part Node here; node lab/split.mjs 1 16x1:4 one.json && node lab/alone-node.mjs one.json 1
  part the page on a phone in WebKit, later visits; python lab/page.py webkit phone later cpu 5 6,7,chaos 6,7,classic 10,10,chaos 10,10,classic
  part the page on a phone in WebKit, first visit; python lab/page.py webkit phone first cpu 4 6,7,chaos 6,7,classic
  if [ -f gpu.env ]; then . ./gpu.env; part the page in Chromium with the card; python lab/page.py chromium desktop later gpu 6 6,7,chaos 6,7,classic 10,10,chaos 10,10,classic; fi
  part the page on a phone in Chromium; python lab/page.py chromium phone later cpu 4 6,7,chaos
  ;;
blood)
  python3 -m venv ~/lab-env && ~/lab-env/bin/pip -q install onnx numpy onnxruntime onnxconverter-common 2>&1 | tail -2
  export BLOOD_QUERY_V2_COLD=1
  part one convolution of the network, the page runtime against a plain kernel in Blood
  mkdir -p race && ~/lab-env/bin/python lab/kernel/one.py race
  for level in 2 3; do
    (cd lab/kernel && blood build kernel --target wasm32-unknown-unknown --emit cdylib --opt $level -o ../../race/kernel.wasm 2>&1 | cut -c1-400 | tail -25)
    ls -l race/kernel.wasm | cut -c1-120; echo "--opt $level"; node lab/kernel/race.mjs race 1; node lab/kernel/race.mjs race 4
  done
  part memory that several workers share; (cd lab/kernel && bash threads.sh)
  part the network with its convolutions rewritten
  node -e "import('./scripts/model-source.mjs').then((source) => source.readModelBytes({ allowDownload: true })).then((bytes) => console.log(bytes.length, 'bytes'))"
  MODEL=$(ls .model-cache/*.onnx); ~/lab-env/bin/python lab/to32.py "$MODEL" single.onnx && ~/lab-env/bin/python lab/winograd.py single.onnx rewritten.onnx --check
  for threads in 1 4; do for level in basic all; do for model in released single.onnx rewritten.onnx; do node lab/runtimes.mjs plain $threads $level $model; done; done; done
  node lab/runtimes.mjs plain 4 basic released 8; node lab/runtimes.mjs plain 4 basic rewritten.onnx 8
  ;;
esac
part done
