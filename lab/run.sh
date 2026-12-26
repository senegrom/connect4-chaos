#!/usr/bin/env bash
# The measurements of one machine; JOB says which.
set -u
uname -sm; (grep -m1 'model name' /proc/cpuinfo || lscpu 2>/dev/null | grep -m1 'Model name' || sysctl -n machdep.cpu.brand_string) 2>/dev/null; node --version
bash scripts/build-site.sh _site > /dev/null
node lab/site.mjs _site _site_parts && node lab/instrument.mjs _site_parts/src here
node lab/site.mjs _site _site_loop loop && node lab/instrument.mjs _site_loop/src here
python lab/page.py can "$ENGINE" 1 _site_parts
echo "== with fine clocks"
ISOLATED=1 ONLY='chaos brutal,classic easy' WORKERS=allow python lab/page.py first "$ENGINE" 9 parts=_site_parts loop=_site_loop
ISOLATED=1 ONLY='chaos easy,chaos brutal,classic brutal,classic perfect,chaos perfect 4x5' python lab/page.py turns "$ENGINE" 4 _site_parts
exit 0
