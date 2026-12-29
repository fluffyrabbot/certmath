// Run a certmath function on this device's GPU, fingerprint the output per 1/16th chunk, and
// optionally compare the WGSL built-in against the proven integer reference with separated
// finite-ULP, lowest-binade flush, wrong-sign, unexpected NaN/Inf, and WGSL-spec-domain metrics.

const MAX_BATCH = 2 ** 24;
const MIN_BATCH = 2 ** 18;
const CALIBRATION_BATCH = 2 ** 19;
const PER_INVOCATION = 256;
const WORKGROUP_SIZE = 64;
const TARGET_BATCH_MS = 150;
const SLOT_COUNT = 16;

// WGSL Floating Point Accuracy contracts (https://www.w3.org/TR/WGSL/#floating-point-accuracy).
// `inSpec`: WGSL expression in (v: f32, ax: u32, ay: u32) defining where the spec bounds accuracy
// (excluding the lowest normal binade ay < 0x01000000u where permitted subnormal FTZ dominates).
// `violation`: WGSL expression in (v, b, y, bf, yf, dist) true when an in-spec finite result
// violates the numeric bound (NaN/Inf inside spec are always counted separately as violations).
export const WGSL_BUILTINS = {
  exp: {
    expr: "exp(v)",
    domainLabel: "normal (|y| >= 2^-125)",
    boundLabel: "3 + 2|x| ULP",
    inSpec: "ax >= 0x01000000u && ay >= 0x01000000u",
    violation: "dist > u32(min(4294967000.0, ceil(3.0 + 2.0 * abs(v))))",
  },
  exp2: {
    expr: "exp2(v)",
    domainLabel: "normal (|y| >= 2^-125)",
    boundLabel: "3 + 2|x| ULP",
    inSpec: "ax >= 0x01000000u && ay >= 0x01000000u",
    violation: "dist > u32(min(4294967000.0, ceil(3.0 + 2.0 * abs(v))))",
  },
  log: {
    expr: "log(v)",
    domainLabel: "x > 0 (|y| >= 2^-125)",
    boundLabel: "2^-21 on [0.5, 2], 3 ULP outside",
    inSpec: "v > 0.0 && ay >= 0x01000000u",
    violation: "select(dist > 3u, abs(bf - yf) > 4.76837158203125e-7, v >= 0.5 && v <= 2.0)",
  },
  log2: {
    expr: "log2(v)",
    domainLabel: "x > 0 (|y| >= 2^-125)",
    boundLabel: "2^-21 on [0.5, 2], 3 ULP outside",
    inSpec: "v > 0.0 && ay >= 0x01000000u",
    violation: "select(dist > 3u, abs(bf - yf) > 4.76837158203125e-7, v >= 0.5 && v <= 2.0)",
  },
  sin: {
    expr: "sin(v)",
    domainLabel: "|x| <= pi",
    boundLabel: "2^-11 abs",
    inSpec: "abs(v) <= 3.14159274 && ay >= 0x01000000u",
    violation: "abs(bf - yf) > 0.00048828125",
  },
  cos: {
    expr: "cos(v)",
    domainLabel: "|x| <= pi",
    boundLabel: "2^-11 abs",
    inSpec: "abs(v) <= 3.14159274 && ay >= 0x01000000u",
    violation: "abs(bf - yf) > 0.00048828125",
  },
  tan: {
    expr: "tan(v)",
    domainLabel: "|x| <= pi",
    boundLabel: "inherited (sin/cos)",
    inSpec: "abs(v) <= 3.14159274 && ay >= 0x01000000u",
    violation: "false",
  },
  asin: {
    expr: "asin(v)",
    domainLabel: "|x| <= 1",
    boundLabel: "inherited polynomial",
    inSpec: "abs(v) <= 1.0 && ay >= 0x01000000u",
    violation: "false",
  },
  acos: {
    expr: "acos(v)",
    domainLabel: "|x| <= 1",
    boundLabel: "inherited polynomial",
    inSpec: "abs(v) <= 1.0 && ay >= 0x01000000u",
    violation: "false",
  },
  atan: {
    expr: "atan(v)",
    domainLabel: "normal (|y| >= 2^-125)",
    boundLabel: "4096 ULP",
    inSpec: "ax >= 0x01000000u && ay >= 0x01000000u",
    violation: "dist > 4096u",
  },
  sinh: {
    expr: "sinh(v)",
    domainLabel: "normal (|y| >= 2^-125)",
    boundLabel: "inherited",
    inSpec: "ax >= 0x01000000u && ay >= 0x01000000u",
    violation: "false",
  },
  cosh: {
    expr: "cosh(v)",
    domainLabel: "normal (|y| >= 2^-125)",
    boundLabel: "inherited",
    inSpec: "ax >= 0x01000000u && ay >= 0x01000000u",
    violation: "false",
  },
  tanh: {
    expr: "tanh(v)",
    domainLabel: "normal (|y| >= 2^-125)",
    boundLabel: "inherited (finite everywhere)",
    inSpec: "ax >= 0x01000000u && ay >= 0x01000000u",
    violation: "false",
  },
  asinh: {
    expr: "asinh(v)",
    domainLabel: "normal (|y| >= 2^-125)",
    boundLabel: "inherited",
    inSpec: "ax >= 0x01000000u && ay >= 0x01000000u",
    violation: "false",
  },
  acosh: {
    expr: "acosh(v)",
    domainLabel: "x >= 1 (|y| >= 2^-125)",
    boundLabel: "inherited",
    inSpec: "v >= 1.0 && ay >= 0x01000000u",
    violation: "false",
  },
  atanh: {
    expr: "atanh(v)",
    domainLabel: "|x| < 1 (|y| >= 2^-125)",
    boundLabel: "inherited",
    inSpec: "abs(v) < 1.0 && ay >= 0x01000000u",
    violation: "false",
  },
  sqrt: {
    expr: "sqrt(v)",
    domainLabel: "x >= 0 (|y| >= 2^-125)",
    boundLabel: "inherited (1/inverseSqrt)",
    inSpec: "v >= 0.0 && ay >= 0x01000000u",
    violation: "false",
  },
  rsqrt: {
    expr: "inverseSqrt(v)",
    domainLabel: "x > 0 (|y| >= 2^-125)",
    boundLabel: "2 ULP",
    inSpec: "v > 0.0 && ay >= 0x01000000u",
    violation: "dist > 2u",
  },
};

function normalizeSpec(builtin) {
  if (!builtin) return null;
  if (typeof builtin === "string") {
    return { expr: builtin, inSpec: "ax >= 0x01000000u && ay >= 0x01000000u", violation: "false" };
  }
  return builtin;
}

/**
 * The compute shader for one function.
 * `builtin` may be null, a WGSL expression string, or a spec object from WGSL_BUILTINS.
 */
export function shader(library, name, builtin) {
  const spec = normalizeSpec(builtin);
  return `${library}
@group(0) @binding(0) var<storage, read_write> total: array<atomic<u32>, ${SLOT_COUNT}>;
@group(0) @binding(1) var<uniform> batch: vec4<u32>;   // first input, stride

fn certmath_ordered_f32(u: u32) -> u32 {
  let u0 = select(u, 0u, (u & 0x7fffffffu) == 0u);
  return select(u0 + 0x80000000u, 0x80000000u - (u0 & 0x7fffffffu), (u0 & 0x80000000u) != 0u);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  var d0 = 0u; var d1 = 0u;
  var compared = 0u; var differ = 0u; var finite_worst = 0u;
  var nonfinite = 0u; var flushed = 0u; var wrong_sign = 0u;
  var spec_compared = 0u; var spec_differ = 0u; var spec_worst = 0u;
  var spec_nonfinite = 0u; var spec_wrong_sign = 0u; var spec_violations = 0u;
  var nonfinite_x = 0xffffffffu; var violation_x = 0xffffffffu;
  for (var i = 0u; i < ${PER_INVOCATION}u; i++) {
    let x = batch.x + (id.x * ${PER_INVOCATION}u + i) * batch.y;
    let y = certmath_${name}_bits(x);
    var h = (y ^ (x * 0x9E3779B1u)) * 0x85EBCA6Bu;
    h ^= h >> 15u;
    d0 += h;
    d1 += (h * 0xC2B2AE35u) ^ (h >> 13u);
    ${spec ? `
    let ax = x & 0x7fffffffu;
    let ay = y & 0x7fffffffu;
    if (ax >= 0x00800000u && ax < 0x7f800000u && ay >= 0x00800000u && ay < 0x7f800000u) {
      compared++;
      let v = bitcast<f32>(x);
      let bf = ${spec.expr};
      let b = bitcast<u32>(bf);
      let yf = bitcast<f32>(y);
      let in_spec = (${spec.inSpec});
      if (in_spec) { spec_compared++; }
      if (b != y) {
        differ++;
        if (in_spec) { spec_differ++; }
        let ab = b & 0x7fffffffu;
        if (ab >= 0x7f800000u) {
          nonfinite++;
          nonfinite_x = min(nonfinite_x, x);
          if (in_spec) {
            spec_nonfinite++;
            spec_violations++;
            violation_x = min(violation_x, x);
          }
        } else if (ab == 0u && ay < 0x01000000u) {
          flushed++;
        } else {
          let ob = certmath_ordered_f32(b);
          let oy = certmath_ordered_f32(y);
          let dist = max(ob, oy) - min(ob, oy);
          finite_worst = max(finite_worst, dist);
          let bad_sign = (ab != 0u) && (((b ^ y) & 0x80000000u) != 0u);
          if (bad_sign) { wrong_sign++; }
          if (in_spec) {
            spec_worst = max(spec_worst, dist);
            if (bad_sign) { spec_wrong_sign++; }
            if (${spec.violation} || (ab == 0u && ay >= 0x01000000u) || bad_sign) {
              spec_violations++;
              violation_x = min(violation_x, x);
            }
          }
        }
      }
    }` : ""}
  }
  atomicAdd(&total[0], d0);
  atomicAdd(&total[1], d1);
  atomicAdd(&total[2], compared);
  atomicAdd(&total[3], differ);
  atomicMax(&total[4], finite_worst);
  atomicAdd(&total[5], nonfinite);
  atomicAdd(&total[6], flushed);
  atomicAdd(&total[7], wrong_sign);
  atomicAdd(&total[8], spec_compared);
  atomicAdd(&total[9], spec_differ);
  atomicMax(&total[10], spec_worst);
  atomicAdd(&total[11], spec_nonfinite);
  atomicAdd(&total[12], spec_wrong_sign);
  atomicAdd(&total[13], spec_violations);
  if (nonfinite_x != 0xffffffffu) { atomicMin(&total[14], nonfinite_x); }
  if (violation_x != 0xffffffffu) { atomicMin(&total[15], violation_x); }
}`;
}

/** Evaluate a single witness input on the GPU to capture exact (x, expectedBits, builtinBits). */
export async function probeWitness(device, library, name, builtin, x) {
  const spec = normalizeSpec(builtin);
  if (!spec || x === null || x === undefined) return null;
  const code = `${library}
@group(0) @binding(0) var<storage, read_write> out: array<u32, 2>;
@group(0) @binding(1) var<uniform> inp: vec4<u32>;
@compute @workgroup_size(1)
fn main() {
  let x = inp.x;
  out[0] = certmath_${name}_bits(x);
  let v = bitcast<f32>(x);
  out[1] = bitcast<u32>(${spec.expr});
}`;
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module, entryPoint: "main" },
  });
  const usage = GPUBufferUsage;
  const out = device.createBuffer({ size: 8, usage: usage.STORAGE | usage.COPY_SRC });
  const inp = device.createBuffer({ size: 16, usage: usage.UNIFORM | usage.COPY_DST });
  const read = device.createBuffer({ size: 8, usage: usage.MAP_READ | usage.COPY_DST });
  try {
    device.queue.writeBuffer(inp, 0, new Uint32Array([x >>> 0, 0, 0, 0]));
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: out } }, { binding: 1, resource: { buffer: inp } }],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(out, 0, read, 0, 8);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(read.getMappedRange().slice(0));
    const dv = new DataView(new ArrayBuffer(12));
    dv.setUint32(0, x >>> 0, true);
    dv.setUint32(4, words[0], true);
    dv.setUint32(8, words[1], true);
    const xFloat = dv.getFloat32(0, true);
    const expectedFloat = dv.getFloat32(4, true);
    const builtinFloat = dv.getFloat32(8, true);
    const fmt = (v) => (Number.isFinite(v) ? v : String(v));
    return {
      xHex: hex(x),
      xFloat: fmt(xFloat),
      expectedHex: hex(words[0]),
      expectedFloat: fmt(expectedFloat),
      builtinHex: hex(words[1]),
      builtinFloat: fmt(builtinFloat),
    };
  } finally {
    for (const b of [out, inp, read]) b.destroy();
  }
}

const hex = (n) => (n >>> 0).toString(16).padStart(8, "0");

function clampPowerOfTwo(n, lo, hi) {
  let p = lo;
  while (p < hi && p * 2 <= n) p *= 2;
  return p;
}

/**
 * Fingerprint one function on `chunks` (default all 16 chunks = 2^32 inputs at stride 1).
 * Uses adaptive batch sizing to avoid GPU watchdogs and guarantees buffer cleanup on error/cancel.
 */
export async function certify(device, library, name, {
  builtin = null,
  stride = 1,
  chunks: chunkIndices = null,
  targetBatchMs = TARGET_BATCH_MS,
  signal = null,
  onProgress = null,
} = {}) {
  if (!(Number.isInteger(Math.log2(stride)) && stride >= 1 && stride <= 2 ** 14)) {
    throw new RangeError("stride must be a power of two up to 2^14");
  }
  const activeChunks = chunkIndices ?? Array.from({ length: 16 }, (_, i) => i);
  if (!Array.isArray(activeChunks) || activeChunks.length === 0 ||
      activeChunks.some((c) => !Number.isInteger(c) || c < 0 || c > 15)) {
    throw new RangeError("chunks must be a non-empty list of integers in [0, 15]");
  }
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");

  device.pushErrorScope("validation");
  const module = device.createShaderModule({ code: shader(library, name, builtin) });
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module, entryPoint: "main" },
  }).catch((e) => e);
  const invalid = await device.popErrorScope();
  if (invalid || pipeline instanceof Error) {
    const info = await module.getCompilationInfo?.();
    throw new Error([`${name}: ${invalid?.message ?? pipeline.message}`,
      ...(info?.messages ?? []).map((m) => `${m.lineNum}: ${m.message}`)].join("\n"));
  }

  const slotBytes = SLOT_COUNT * 4;
  const usage = GPUBufferUsage;
  const total = device.createBuffer({ size: slotBytes, usage: usage.STORAGE | usage.COPY_SRC | usage.COPY_DST });
  const batch = device.createBuffer({ size: 16, usage: usage.UNIFORM | usage.COPY_DST });
  const read = device.createBuffer({
    size: activeChunks.length * slotBytes,
    usage: usage.MAP_READ | usage.COPY_DST,
  });

  const zeroSlots = new Uint32Array(SLOT_COUNT);
  zeroSlots[14] = 0xffffffff;
  zeroSlots[15] = 0xffffffff;

  try {
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: total } }, { binding: 1, resource: { buffer: batch } }],
    });
    const perChunk = 2 ** 28 / stride;
    let batchSize = Math.min(CALIBRATION_BATCH, perChunk);
    let calibrated = false;
    const start = performance.now();

    for (let idx = 0; idx < activeChunks.length; idx++) {
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const chunk = activeChunks[idx];
      device.queue.writeBuffer(total, 0, zeroSlots);
      let done = 0;
      while (done < perChunk) {
        if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
        const count = Math.min(batchSize, perChunk - done);
        const dispatchStart = performance.now();
        device.queue.writeBuffer(batch, 0, new Uint32Array([(chunk * 2 ** 28 + done * stride) >>> 0, stride, 0, 0]));
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(count / PER_INVOCATION / WORKGROUP_SIZE);
        pass.end();
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        const elapsed = Math.max(1, performance.now() - dispatchStart);
        done += count;
        if (!calibrated && count === batchSize) {
          const desired = Math.floor(count * (targetBatchMs / elapsed));
          batchSize = clampPowerOfTwo(desired, Math.min(MIN_BATCH, perChunk), Math.min(MAX_BATCH, perChunk));
          calibrated = true;
        }
      }
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(total, 0, read, idx * slotBytes, slotBytes);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      onProgress?.((idx + 1) / activeChunks.length);
    }

    await read.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(read.getMappedRange().slice(0));
    const seconds = (performance.now() - start) / 1000;

    let d0 = 0, d1 = 0, compared = 0, differ = 0, finiteWorst = 0;
    let nonfinite = 0, flushed = 0, wrongSign = 0;
    let specCompared = 0, specDiffer = 0, specWorst = 0;
    let specNonfinite = 0, specWrongSign = 0, specViolations = 0;
    let nonfiniteX = null, violationX = null;
    const chunks = [];

    for (let i = 0; i < activeChunks.length; i++) {
      const o = i * SLOT_COUNT;
      chunks.push(hex(words[o + 1]) + hex(words[o]));
      d0 = (d0 + words[o]) >>> 0;
      d1 = (d1 + words[o + 1]) >>> 0;
      compared += words[o + 2];
      differ += words[o + 3];
      finiteWorst = Math.max(finiteWorst, words[o + 4]);
      nonfinite += words[o + 5];
      flushed += words[o + 6];
      wrongSign += words[o + 7];
      specCompared += words[o + 8];
      specDiffer += words[o + 9];
      specWorst = Math.max(specWorst, words[o + 10]);
      specNonfinite += words[o + 11];
      specWrongSign += words[o + 12];
      specViolations += words[o + 13];
      if (words[o + 14] !== 0xffffffff && (nonfiniteX === null || words[o + 14] < nonfiniteX)) {
        nonfiniteX = words[o + 14];
      }
      if (words[o + 15] !== 0xffffffff && (violationX === null || words[o + 15] < violationX)) {
        violationX = words[o + 15];
      }
    }

    const witnesses = {};
    if (builtin && nonfiniteX !== null) {
      witnesses.nonfinite = await probeWitness(device, library, name, builtin, nonfiniteX);
    }
    if (builtin && violationX !== null && violationX !== nonfiniteX) {
      witnesses.specViolation = await probeWitness(device, library, name, builtin, violationX);
    }

    return {
      digest: hex(d1) + hex(d0),
      chunks,
      chunksChecked: activeChunks,
      stride,
      seconds,
      compared,
      differ,
      worst: finiteWorst,
      nonfinite,
      flushed,
      wrongSign,
      spec: builtin ? {
        compared: specCompared,
        differ: specDiffer,
        worst: specWorst,
        nonfinite: specNonfinite,
        wrongSign: specWrongSign,
        violations: specViolations,
      } : null,
      witnesses: Object.keys(witnesses).length ? witnesses : null,
    };
  } finally {
    for (const b of [total, batch, read]) b.destroy();
  }
}
