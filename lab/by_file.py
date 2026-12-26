"""Every test file alone, one after the other: wall time, processor time, and how much of that is Node's own and how much other programs' (compilers, solvers)."""
import glob, json, os, resource, subprocess, sys, tempfile, time
root = os.getcwd()
log = os.path.join(tempfile.mkdtemp(), 'cpu.jsonl')
rows = []
for path in sorted(glob.glob('tests/*.test.js') + glob.glob('tests/*.test.mjs')):
    open(log, 'w').close()
    environment = dict(os.environ, CPU_LOG=log, NODE_OPTIONS=f'--import {root}/lab/cpu-on-exit.mjs')
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    done = subprocess.run(['node', path], env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    wall, after = time.time() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    lines = [json.loads(line) for line in open(log)]
    own = sum(line['cpu'] for line in lines)
    rows.append((wall, cpu, own, max(cpu - own, 0), len(lines), done.returncode, os.path.basename(path)))
rows.sort(reverse=True)
total = [sum(row[i] for row in rows) for i in range(4)]
print(f'{len(rows)} files alone, one after the other: wall {total[0]:.1f} s, processor {total[1]:.1f} s, of it Node {total[2]:.1f} s, other programs {total[3]:.1f} s')
print('   wall    cpu   node  other  node-processes')
for wall, cpu, own, other, count, code, name in rows[:45]:
    print(f'{wall:7.2f}{cpu:7.2f}{own:7.2f}{other:7.2f}  {count:3d}  {name}{"" if code == 0 else f"  EXIT {code}"}')
