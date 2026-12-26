# The largest policy, alone on the machine: the replay as the gate runs it, with a profile, then with the page's solver.
profile 16 replay lab/split.mjs 7x6:2 js 22
timed node lab/split.mjs 7x6:2 page 12
timed node lab/split.mjs 7x6:2 kernel 12
timed node lab/split.mjs 7x6:2 kernel 14
