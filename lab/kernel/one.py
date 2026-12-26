"""One convolution of the network as an ONNX model, with random weights, and its answer: one.py <folder>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

folder = sys.argv[1]
random = np.random.default_rng(1)
weights = (0.05 * random.standard_normal((384, 384, 3, 3))).astype(np.float32)
image = random.standard_normal((1, 384, 10, 10)).astype(np.float32)
graph = helper.make_graph([helper.make_node('Conv', ['x', 'w'], ['y'], kernel_shape=[3, 3], pads=[1, 1, 1, 1])], 'one',
                          [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 384, 10, 10])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 384, 10, 10])],
                          [numpy_helper.from_array(weights, 'w')])
onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8), f'{folder}/one.onnx')
weights.tofile(f'{folder}/weights.bin')
image.tofile(f'{folder}/image.bin')
