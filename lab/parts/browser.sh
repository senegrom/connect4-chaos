# The browser tests: how much of their time is Python's own.
python3 -m venv /tmp/py && /tmp/py/bin/pip -q install -r scripts/browser-requirements.txt 2>&1 | tail -1
/tmp/py/bin/python -m playwright install --with-deps chromium > /tmp/install.log 2>&1 || tail -5 /tmp/install.log
export BROWSER_ENGINE=chromium BROWSER=chromium
for script in browser-regressions ui-browser-regressions review-browser-regressions failure-browser-regressions handoff-browser-regressions rereview-browser-regressions; do
  timeout 200 /tmp/py/bin/python lab/own_cpu.py scripts/$script.py > /tmp/$script.log 2>&1; echo "$script: exit $?"; grep -a "^OWN" /tmp/$script.log || tail -3 /tmp/$script.log | cut -c1-250
done
