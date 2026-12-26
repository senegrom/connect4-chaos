"""The released model with its numbers in single precision, and what it is made of: to32.py <in.onnx> <out.onnx>"""
import sys
from collections import Counter

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, numpy_helper

model = onnx.load(sys.argv[1])
graph = model.graph
shapes = {t.name: list(t.dims) for t in graph.initializer}
print('nodes', dict(Counter(node.op_type for node in graph.node).most_common()))
macs = 0
for node in graph.node:
    if node.op_type == 'Conv':
        out, into, high, wide = shapes[node.input[1]]
        macs += out * into * high * wide * 100
    if node.op_type in ('Gemm', 'MatMul'):
        macs += int(np.prod(next((shapes[name] for name in node.input if name in shapes and len(shapes[name]) == 2), [0])))
print(f'multiplications for one position on the 10 by 10 canvas: {macs / 1e9:.2f} billion; convolutions', dict(Counter(str(shapes[n.input[1]]) for n in graph.node if n.op_type == 'Conv').most_common(6)))
def widen(tensor):
    if tensor.data_type == TensorProto.FLOAT16:
        tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), tensor.name))
for tensor in graph.initializer:
    widen(tensor)
for node in graph.node:
    for attribute in node.attribute:
        if attribute.name == 'to' and attribute.i == TensorProto.FLOAT16:
            attribute.i = TensorProto.FLOAT
        if attribute.type == AttributeProto.TENSOR:
            widen(attribute.t)
del graph.value_info[:]
onnx.checker.check_model(model)
onnx.save(model, sys.argv[2])
