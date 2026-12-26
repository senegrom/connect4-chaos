# The page's own Chaos solver in Blood on every board that Perfect plays, from both of its sides, against the committed values.
printf 'Workspace {\n    members: ["search", "tablebench"]\n    toolchain: "0.0.21"\n}\n' > lab/ws/workspace.blood
(cd lab/ws && blood build tablebench.main -o /tmp/blood-table 2>&1 | tail -5 | cut -c1-300)
solve() { /tmp/blood-table $1 $2 $3 $4 >> /tmp/out-$5.txt; }
start=$(date +%s)
( solve 4 6 4 164000000 1; solve 4 4 3 40000 1; solve 4 4 4 250000 1; solve 4 5 3 600000 1; solve 5 4 3 600000 1 ) &
( solve 6 4 4 164000000 2; solve 4 5 4 8400000 2; solve 5 4 4 8400000 2; solve 4 6 3 6200000 2; solve 6 4 3 6200000 2 ) &
( solve 5 5 4 99000000 3; solve 4 7 3 74000000 3; solve 7 4 3 74000000 3; solve 5 6 3 68000000 3; solve 6 5 3 68000000 3; solve 4 5 5 18700000 3; solve 5 4 5 18700000 3; solve 5 5 3 3100000 3 ) &
wait
echo "all of them: $(( $(date +%s) - start )) s, three at once"
cat /tmp/out-*.txt > /tmp/out.txt; cat /tmp/out.txt
python3 - <<'PY'
import json, re
documented = {(4, 4, 4): 239230, (4, 4, 3): 31523, (4, 5, 4): 8312306, (4, 5, 3): 585418, (4, 5, 5): 18631592, (5, 5, 4): 98688100, (5, 5, 3): 3017155,
              (4, 6, 4): 163155815, (4, 6, 3): 6080450, (4, 7, 3): 73763416, (5, 6, 3): 67692003}
roots = {(p['rows'], p['columns'], p['connect']): p['rootValue'] for p in json.load(open('data/perfect-chaos-complete/manifest.json'))['policies'] if p['role'] == 1}
right = 0
for line in open('/tmp/out.txt'):
    r, c, k, states, root = map(int, re.match(r'blood: (\d+)x(\d+) connect (\d+): states (\d+) .* root (-?\d+),', line).groups())
    same = states == documented[min(r, c), max(r, c), k] and root == roots.pop((r, c, k))
    right += same
    if not same: print('DIFFERS', line)
print(f'{right} starting boards with the documented number of positions and the committed root value; not solved: {sorted(roots)}')
PY
