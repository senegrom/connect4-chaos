"""The released network with its 3 by 3 convolutions written as Winograd products, F(2x2, 3x3): the same answers with 2.25 times fewer
multiplications, for the runtime the page already ships. winograd.py <in.onnx> <out.onnx> [--check]"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BT = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.float32)
G = np.array([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]], np.float32)
AT = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.float32)
SIDE, TILES = 10, 5

# Along one side: 10 cells (with a border of zeros) into 4 numbers for each of 5 tiles, and 4 numbers of 5 tiles back into 10 cells.
into = np.zeros((SIDE, 4 * TILES), np.float32)
back = np.zeros((4 * TILES, SIDE), np.float32)
for f in range(4):
    for t in range(TILES):
        for a in range(4):
            cell = 2 * t + a - 1
            if 0 <= cell < SIDE:
                into[cell, f * TILES + t] += BT[f, a]
        for a in range(2):
            back[f * TILES + t, 2 * t + a] += AT[a, f]

model = onnx.load(sys.argv[1])
graph = model.graph
kept = {t.name: t for t in graph.initializer}
nodes, added, gone = [], [], set()


# The numbers of the model's own precision: half in the released one, single in what to32.py makes of it.
PRECISION = next(numpy_helper.to_array(t).dtype for t in graph.initializer if list(t.dims) == [384, 384, 3, 3])


def constant(name, array):
    added.append(numpy_helper.from_array(array.astype(PRECISION) if array.dtype == np.float32 else array, name))
    return name


constant('wino_into', into)
constant('wino_back', back)
constant('wino_shape_split', np.array([0, 0, 4, TILES, 4, TILES], np.int64))
constant('wino_shape_tiles', np.array([16, -1, 25, 384], np.int64))
constant('wino_shape_back', np.array([4, 4, -1, TILES, TILES, 384], np.int64))
constant('wino_shape_plane', np.array([-1, 384, 4 * TILES, 4 * TILES], np.int64))
count = 0
for node in graph.node:
    w = kept.get(node.input[1]) if node.op_type == 'Conv' else None
    if w is None or list(w.dims) != [384, 384, 3, 3]:
        nodes.append(node)
        continue
    count += 1
    p = f'wino{count}_'
    g = numpy_helper.to_array(w).astype(np.float32)                                         # out, in, 3, 3
    freq = np.einsum('ia,jb,ocab->ijco', G, G, g).reshape(16, 1, 384, 384)                   # 16, 1, in, out
    gone.add(node.input[1])
    make = lambda op, inputs, output, **more: nodes.append(helper.make_node(op, inputs, [p + output], name=p + output, **more))
    make('MatMul', [node.input[0], 'wino_into'], 'a')                                        # n, c, 10, 20
    make('Transpose', [p + 'a'], 'b', perm=[0, 1, 3, 2])
    make('MatMul', [p + 'b', 'wino_into'], 'c')                                              # n, c, across 20, down 20
    make('Reshape', [p + 'c', 'wino_shape_split'], 'd')                                      # n, c, 4, 5, 4, 5
    make('Transpose', [p + 'd'], 'e', perm=[4, 2, 0, 5, 3, 1])                               # down 4, across 4, n, down 5, across 5, c
    make('Reshape', [p + 'e', 'wino_shape_tiles'], 'f')                                      # 16, n, 25, c
    make('MatMul', [p + 'f', constant(p + 'w', freq)], 'g')
    make('Reshape', [p + 'g', 'wino_shape_back'], 'h')                                       # 4, 4, n, 5, 5, c
    make('Transpose', [p + 'h'], 'i', perm=[2, 5, 1, 4, 0, 3])                               # n, c, across 4, across 5, down 4, down 5
    make('Reshape', [p + 'i', 'wino_shape_plane'], 'j')                                      # n, c, across 20, down 20
    make('MatMul', [p + 'j', 'wino_back'], 'k')                                              # n, c, across 20, down 10
    make('Transpose', [p + 'k'], 'l', perm=[0, 1, 3, 2])
    out = p + 'm' if len(node.input) > 2 else node.output[0]
    nodes.append(helper.make_node('MatMul', [p + 'l', 'wino_back'], [out], name=out))        # n, c, down 10, across 10
    if len(node.input) > 2:
        bias = numpy_helper.to_array(kept[node.input[2]]).reshape(1, 384, 1, 1).astype(np.float32)
        gone.add(node.input[2])
        nodes.append(helper.make_node('Add', [out, constant(p + 'bias', bias)], [node.output[0]], name=p + 'add'))
del graph.node[:]
graph.node.extend(nodes)
rest = [t for t in graph.initializer if t.name not in gone]
del graph.initializer[:]
graph.initializer.extend(rest + added)
del graph.value_info[:]
print(f'{count} convolutions rewritten; numbers kept {sum(int(np.prod(t.dims)) for t in graph.initializer) / 1e6:.1f} million')
onnx.save(model, sys.argv[2])
if '--check' in sys.argv:
    import onnxruntime
    random = np.random.default_rng(3)
    planes = np.zeros((3, 7, 10, 10), np.float32)
    planes[:, 2] = 1
    planes[:, 0] = random.random((3, 10, 10)) < .3
    planes[:, 1] = (random.random((3, 10, 10)) < .3) & (planes[:, 0] == 0)
    planes[:, 3] = .4
    answers = [onnxruntime.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, {'planes': planes}) for path in sys.argv[1:3]]
    print('largest differences of the answers:', [f'{np.abs(a - b).max():.1e}' for a, b in zip(*answers)], 'of numbers up to', [f'{np.abs(a).max():.1f}' for a in answers[0]])
