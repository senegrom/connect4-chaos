"""Runs a script and says how much of its time its own Python worked, and how much the browser and other children did."""
import atexit
import os
import resource
import runpy
import sys
import time

started = time.time()


def report():
    own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    print(f'OWN {os.path.basename(sys.argv[0])}: {time.time() - started:.1f} s, of them this Python {own.ru_utime + own.ru_stime:.1f} s of processor time'
          f' (children that have ended: {children.ru_utime + children.ru_stime:.1f} s)', flush=True)


atexit.register(report)
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name='__main__')
