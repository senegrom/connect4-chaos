// One convolution of the network: the runtime the page ships against two kernels in Blood, each with one thread. For Node and browsers.
const MACS = 384 * 384 * 9 * 100;
const median = (list) => [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)];
const show = (ms) => `${ms.toFixed(2)} ms (${(MACS / ms / 1e6).toFixed(1)} billion multiplications of the plain way a second)`;

/** `files` has one (ONNX bytes), weights and image (Float32Array) and kernel (WebAssembly bytes). */
export async function race(ort, files, say, { sets = 8, rounds = 40, skip = 10 } = {}) {
  const { one, weights, image, kernel } = files;
  const session = await ort.InferenceSession.create(one, { executionProviders: ['wasm'], graphOptimizationLevel: 'basic' });
  let theirs, times = [];
  for (let i = 0; i < rounds + skip; i += 1) {
    const tensor = new ort.Tensor('float32', image, [1, 384, 10, 10]);
    const from = performance.now();
    const { y } = await session.run({ x: tensor });
    if (i >= skip) times.push(performance.now() - from);
    theirs = Float32Array.from(y.data);
  }
  const runtime = median(times);
  say(`the page's runtime, ${ort.env.wasm.numThreads} thread(s): ${show(runtime)}`);
  if (!kernel) return;

  const { exports } = new WebAssembly.Instance(new WebAssembly.Module(kernel), {});
  exports.__wasm_call_ctors?.();
  const place = (length) => { const at = exports.blood_alloc(length * 4, 16) >>> 0; if (!at) throw new Error('no memory'); return { at, length }; };
  const view = ({ at, length }) => new Float32Array(exports.memory.buffer, at, length);
  const call = (name, ...places) => exports[name](...places.flatMap(({ at, length }) => [at, length]));

  // The plain way. Several copies of the weights in turn, as the network has another set for each of its 40 convolutions.
  const plain = Array.from({ length: sets }, () => place(9 * 96 * 384 * 4));
  const first = view(plain[0]);
  for (let near = 0; near < 9; near += 1) for (let row = 0; row < 384; row += 1) for (let channel = 0; channel < 384; channel += 1) {
    first[(near * 96 + (row >> 2)) * 1536 + channel * 4 + (row & 3)] = weights[(row * 384 + channel) * 9 + near];
  }
  for (const copy of plain.slice(1)) view(copy).set(view(plain[0]));
  const bordered = place(384 * 144), input = place(9 * 13 * 3072), out = place(96 * 13 * 32);
  let numbers = view(bordered);
  for (let channel = 0; channel < 384; channel += 1) for (let cell = 0; cell < 100; cell += 1) numbers[channel * 144 + (Math.floor(cell / 10) + 1) * 12 + cell % 10 + 1] = image[channel * 100 + cell];
  times = [];
  for (let i = 0; i < rounds + skip; i += 1) {
    const from = performance.now();
    call('arrange', bordered, input);
    call('convolve', plain[i % sets], input, out);
    if (i >= skip) times.push(performance.now() - from);
  }
  let ours = view(out), worst = 0;
  for (let row = 0; row < 384; row += 1) for (let cell = 0; cell < 100; cell += 1) worst = Math.max(worst, Math.abs(theirs[row * 100 + cell] - ours[((row >> 2) * 13 + (cell >> 3)) * 32 + (row & 3) * 8 + (cell & 7)]));
  say(`Blood, the plain way, one thread: ${show(median(times))}, ${(runtime / median(times)).toFixed(2)} times as fast; largest difference ${worst.toExponential(1)}`);

  // Winograd's way.
  const G = [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]];
  const few = Array.from({ length: sets }, () => place(16 * 384 * 384));
  const turned = view(few[0]);
  for (let down = 0; down < 4; down += 1) for (let across = 0; across < 4; across += 1) {
    const factors = Array.from({ length: 9 }, (_, near) => G[down][Math.floor(near / 3)] * G[across][near % 3]);
    for (let row = 0; row < 384; row += 1) for (let channel = 0; channel < 384; channel += 1) {
      const from = (row * 384 + channel) * 9;
      let sum = 0;
      for (let near = 0; near < 9; near += 1) sum += factors[near] * weights[from + near];
      turned[((down * 4 + across) * 48 + (row >> 3)) * 3072 + channel * 8 + (row & 7)] = sum;
    }
  }
  for (const copy of few.slice(1)) view(copy).set(view(few[0]));
  const cells = place(144 * 384), tiles = place(16 * 25 * 384), products = place(16 * 25 * 384), united = place(100 * 384);
  numbers = view(cells);
  for (let channel = 0; channel < 384; channel += 1) for (let cell = 0; cell < 100; cell += 1) numbers[((Math.floor(cell / 10) + 1) * 12 + cell % 10 + 1) * 384 + channel] = image[channel * 100 + cell];
  times = [];
  const middle = [];
  for (let i = 0; i < rounds + skip; i += 1) {
    const from = performance.now();
    call('divide', cells, tiles);
    const divided = performance.now();
    call('multiply', few[i % sets], tiles, products);
    const multiplied = performance.now();
    call('unite', products, united);
    if (i >= skip) { times.push(performance.now() - from); middle.push(multiplied - divided); }
  }
  ours = view(united); worst = 0;
  for (let row = 0; row < 384; row += 1) for (let cell = 0; cell < 100; cell += 1) worst = Math.max(worst, Math.abs(theirs[row * 100 + cell] - ours[cell * 384 + row]));
  say(`Blood, Winograd's way, one thread: ${show(median(times))}, ${(runtime / median(times)).toFixed(2)} times as fast (its products alone ${median(middle).toFixed(2)} ms); largest difference ${worst.toExponential(1)}`);
}
