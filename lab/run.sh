#!/usr/bin/env bash
# Where the time of a Neural move goes. WHAT says which part this machine does.
uname -m; { sysctl -n machdep.cpu.brand_string || lscpu | grep 'Model name'; } 2>/dev/null; echo "$(nproc 2>/dev/null || sysctl -n hw.ncpu) cores, node $(node --version)"
part() { echo; echo "### $* ($SECONDS s so far)"; }
models() {
  node -e "import('./scripts/model-source.mjs').then((source) => source.readModelBytes({ allowDownload: true })).then((bytes) => console.log(bytes.length, 'bytes'))"
  MODEL=$(ls .model-cache/*.onnx); ~/lab-env/bin/python lab/to32.py "$MODEL" single.onnx && ~/lab-env/bin/python lab/winograd.py single.onnx rewritten.onnx --check 2>&1 | grep -v device_discovery
  ~/lab-env/bin/python lab/winograd.py "$MODEL" rewritten-half.onnx --check 2>&1 | grep -v device_discovery; ls -l ./*.onnx | cut -c 20-120
}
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
  part one convolution of the network, the page runtime against two kernels in Blood
  mkdir -p race && ~/lab-env/bin/python lab/kernel/one.py race
  (cd lab/kernel && blood build kernel --target wasm32-unknown-unknown --emit cdylib --opt 3 -o ../../race/kernel.wasm 2>&1 | cut -c1-400 | tail -40)
  ls -l race/kernel.wasm | cut -c1-120; for again in 1 2; do node lab/kernel/race.mjs race 1; done; node lab/kernel/race.mjs race 4
  if [ "$(uname -m)" = x86_64 ]; then gzip -9 -c race/kernel.wasm | base64 -w 0 | fold -w 4000 | sed 's/^/DATA /'; echo; fi
  part the network with its convolutions rewritten; models
  for threads in 1 2 4; do for level in basic all; do for model in released single.onnx rewritten.onnx rewritten-half.onnx; do node --expose-gc lab/runtimes.mjs plain $threads $level $model; done; done; done
  ;;
models)
  python -m venv ~/lab-env && ~/lab-env/bin/pip -q install onnx numpy onnxruntime onnxconverter-common 2>&1 | tail -2
  part the network with its convolutions rewritten; models
  for threads in 1 3; do part WebKit, $threads threads; python lab/models-page.py webkit wasm $threads 1 released single.onnx rewritten.onnx rewritten-half.onnx; done
  export GPU_ARGS='["--enable-unsafe-webgpu", "--ignore-gpu-blocklist"]' GPU_CHANNEL=chromium
  part Chromium with the card, eight positions a call; python lab/models-page.py chromium webgpu 1 8 released rewritten.onnx rewritten-half.onnx
  ;;
card)
  part recorded answers; node lab/split.mjs 1 16x1:5 one.json
  part the page with a card that takes 20.2 ms a call; python lab/page.py chromium desktop later card 10 6,7,chaos 6,7,classic 10,10,chaos 10,10,classic
  ;;
engines)
  python -m venv ~/lab-env && ~/lab-env/bin/pip -q install onnx numpy onnxruntime 2>&1 | grep -v notice
  mkdir -p race && ~/lab-env/bin/python lab/kernel/one.py race && cp lab/kernel/kernel.wasm race/
  part one convolution of the network; for again in 1 2; do node lab/kernel/race.mjs race 1; python lab/kernel/race-page.py webkit race; python lab/kernel/race-page.py chromium race; done
  part the network with its convolutions rewritten; models
  for again in 1 2 3; do part "round $again"
    for model in released rewritten.onnx rewritten-half.onnx; do python lab/models-page.py webkit wasm 1 1 $model; done
    for level in basic all; do for model in released rewritten.onnx rewritten-half.onnx; do node --expose-gc lab/runtimes.mjs page 1 $level $model; done; done
  done
  for again in 1 2; do for model in released rewritten.onnx rewritten-half.onnx; do python lab/models-page.py webkit wasm 2 1 $model; done; done
  ;;
pause)
  V=21; [ -x /usr/bin/clang-21 ] || V=18; command -v wasm-ld-$V > /dev/null || { sudo apt-get update -qq && sudo apt-get install -yqq --no-install-recommends lld-$V > /dev/null; }
  export BLOOD_CC=/usr/bin/clang-$V BLOOD_WASM_LD=/usr/bin/wasm-ld-$V BLOOD_QUERY_V2_COLD=1
  part a call that waits; (cd lab/pause && blood build pause --target wasm32-unknown-unknown --emit cdylib --opt 2 -o pause.wasm 2>&1 | cut -c1-500 | tail -30)
  ls -l lab/pause/pause.wasm; python lab/pause/pause-page.py chromium webkit
  ;;
esac
part done
