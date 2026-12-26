#!/usr/bin/env bash
# Where the time of a Neural move goes. WHAT says which part this machine does.
uname -m; { sysctl -n machdep.cpu.brand_string || lscpu | grep 'Model name'; } 2>/dev/null; echo "$(nproc 2>/dev/null || sysctl -n hw.ncpu) cores, node $(node --version)"
part() { echo; echo "### $* ($SECONDS s so far)"; }
case $WHAT in
node)
  part one thread; node lab/split.mjs 1 16x1:5,64x8:2 one.json
  part four threads; node lab/split.mjs 4 16x1:5,64x8:3 four.json
  part the search alone; node lab/alone-node.mjs four.json 1.5
  part 800 simulations with the real network; node lab/split.mjs 4 800x1:1 long.json && node lab/alone-node.mjs long.json 1 16x1
  part own time in the search alone, Chaos and classic
  for rules in chaos classic; do
    node -e "const fs = require('fs'); fs.writeFileSync('some.json', JSON.stringify(JSON.parse(fs.readFileSync('four.json')).filter((move) => move.rules.startsWith('$rules'))))"
    rm -rf profile; echo "$rules"; node --cpu-prof --cpu-prof-interval 100 --cpu-prof-dir=profile lab/alone-node.mjs some.json 4 64x1 > /dev/null && node lab/top.mjs profile 16
  done
  part the network by runtime, threads and level
  python3 -m venv ~/lab-env && ~/lab-env/bin/pip -q install onnx numpy && ~/lab-env/bin/python lab/to32.py "$(ls .model-cache/*.onnx)" single.onnx
  for build in page plain; do for threads in 1 2 4; do node lab/runtimes.mjs $build $threads basic released; done; done
  for threads in 1 4; do node lab/runtimes.mjs page $threads all released; node lab/runtimes.mjs page $threads basic single.onnx; node lab/runtimes.mjs page $threads all single.onnx; done
  node lab/runtimes.mjs page 1 basic released 8; node lab/runtimes.mjs page 4 basic released 8
  ;;
page)
  part what the browsers offer; python lab/look.py
  part Node here; node lab/split.mjs 1 16x1:4 one.json && node lab/alone-node.mjs one.json 1
  part the page on a phone in WebKit, later visits; python lab/page.py webkit phone later cpu 5 6,7,chaos 6,7,classic 10,10,chaos 10,10,classic
  part the page on a phone in WebKit, first visit; python lab/page.py webkit phone first cpu 4 6,7,chaos 6,7,classic
  if [ -f gpu.env ]; then . ./gpu.env; part the page in Chromium with the card; python lab/page.py chromium desktop later gpu 6 6,7,chaos 6,7,classic 10,10,chaos 10,10,classic; fi
  part the page on a phone in Chromium; python lab/page.py chromium phone later cpu 4 6,7,chaos
  ;;
esac
part done
