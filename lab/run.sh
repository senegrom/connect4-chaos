#!/usr/bin/env bash
# The measurements of one machine; JOB says which.
set -u
uname -sm; (grep -m1 'model name' /proc/cpuinfo || lscpu 2>/dev/null | grep -m1 'Model name' || sysctl -n machdep.cpu.brand_string) 2>/dev/null; node --version
mkdir -p person && cp -r src person/src
case "$JOB" in
  node)
    echo "== warm, the page's own code"; time node lab/moves.mjs src 400 1
    echo "== warm, with the parts named"; node lab/instrument.mjs srctimed; node lab/moves.mjs srctimed 400 1
    echo "== a new worker for each round"; time node lab/worker.mjs src 24 2
    echo "== the steps before a first move"; time node lab/start.mjs 7
    ;;
  page)
    bash scripts/build-site.sh _site > /dev/null && node lab/site.mjs _site _site_lab
    python lab/page.py first "$ENGINE" 5 lab=_site_lab as-it-is=_site live=https://senegrom.github.io/connect4-chaos/
    python lab/page.py turns "$ENGINE" 2 _site_lab
    python lab/page.py steps "$ENGINE" 5 _site_lab
    ;;
esac
