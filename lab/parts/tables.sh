# The Chaos table solver: its speed with and without the processor's popcount, and where its time goes. Then the Python samples.
set -e
if [ "$(uname -m)" = x86_64 ]; then ARCH=-march=x86-64-v3; else ARCH=-march=armv8.2-a+dotprod; fi
g++ -std=c++20 -O3 -pthread -o /tmp/paired native/perfect-chaos-paired.cpp      # as neural/modal_app.py builds it
g++ -std=c++20 -O3 -pthread $ARCH -o /tmp/paired-new native/perfect-chaos-paired.cpp
g++ -std=c++20 -O3 -pthread -o /tmp/parts lab/cpp/paired_parts.cpp
g++ -std=c++20 -O3 -pthread $ARCH -o /tmp/parts-new lab/cpp/paired_parts.cpp
echo "- parts, -O3, then -O3 $ARCH"
for block in "6 6 18 10" "6 7 21 11"; do /tmp/parts $block; /tmp/parts-new $block; done
for round in 1 2; do for program in paired paired-new; do
  rm -rf /tmp/t; mkdir -p /tmp/t; echo "$program: $(/tmp/$program --rows 4 --columns 5 --connect 4 --threads 1 --output /tmp/t)"
done; done
for program in paired paired-new; do rm -rf /tmp/t5; mkdir -p /tmp/t5; echo "$program, 4 threads: $(/tmp/$program --rows 5 --columns 5 --connect 4 --threads 4 --output /tmp/t5)"; done
du -sh /tmp/t /tmp/t5
python3 -m venv /tmp/py && /tmp/py/bin/pip -q install --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' neural/requirements.txt)" 2>&1 | tail -2
/tmp/py/bin/pip -q install numpy 2>&1 | tail -1
/tmp/py/bin/python scripts/build-pair-rank-sidecars.py /tmp/t /tmp/t5
/tmp/py/bin/python -c "import sys, torch; print(sys.version.split()[0], torch.__version__)"
PYTHONPATH=. /tmp/py/bin/python lab/python_parts.py /tmp/t 4 5 5000
PYTHONPATH=. /tmp/py/bin/python lab/python_parts.py /tmp/t5 5 5 5000 | head -24
