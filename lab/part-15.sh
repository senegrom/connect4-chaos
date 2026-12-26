# Every handoff of every larger policy, one by one: the page's solver and the replay's own, with the better order for its speed.
for name in 7x6:1 5x7:1 5x7:2 6x6:1 6x6:2 7x5:1 7x5:2 5x6:1 5x6:2 6x5:1 6x5:2 4x7:1 4x7:2 7x4:1 7x4:2 4x6:1 4x6:2 6x4:1 6x4:2 5x5:1 5x5:2 4x5:1 4x5:2 5x4:1 5x4:2 4x4:1 4x4:2 7x6:2; do
  node lab/order.mjs $name 1000000 22 slow
done
# And the replay's own as it is in the repository, on the smaller half of them.
for name in 5x7:1 6x6:1 6x6:2 7x5:1 7x5:2 5x6:1 5x6:2 6x5:1 6x5:2 7x4:1 7x4:2; do node lab/order.mjs $name 1000000 22 'as it is'; done
