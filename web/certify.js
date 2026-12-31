/* @ts-self-types="./certify.d.ts" */
// Run a certmath function on this device's GPU, fingerprint the output per 1/16th chunk, and
// optionally compare the WGSL built-in with the proven integer reference.
//
// Every built-in is measured over all inputs where x and the true result are normal floats. Beyond that,
// a built-in is judged only where WGSL states a bound for it directly:
//   kind "spec"      an explicit WGSL bound, checked so that a conforming device can never fail it;
//   kind "anomaly"   no direct bound; only results that no use could tolerate are counted, as anomalies;
//   kind "unjudged"  WGSL derives its accuracy from other expressions. Measured, and no verdict given.

const MAX_BATCH = 2 ** 24;
const MIN_BATCH = 2 ** 18;
const CALIBRATION_BATCH = 2 ** 19;
const PER_INVOCATION = 256;
const WORKGROUP_SIZE = 64;
const TARGET_BATCH_MS = 150;
const SLOT_COUNT = 16;
const NONE = 0xffffffff;

const NORMAL = "x and result normal";
const unjudged = (expr, basis) => ({
  expr, kind: "unjudged", domainLabel: NORMAL, boundLabel: `inherited from ${basis}`, domain: "false", fails: "false",
});

// https://www.w3.org/TR/WGSL/#floating-point-accuracy
// `domain` and `fails` are WGSL conditions over v = x, ax and ay = the bits of |x| and |reference|,
// err = |built-in - reference| and half_ulps, the same distance in half ULPs of the reference, rounded
// down. The reference is itself up to half an ULP from the true value, so each limit allows that much more.
// Where the true result falls in the lowest normal binade, a permitted error may turn it subnormal and a
// permitted flush then into zero, so ULP bounds are checked from 2^-125 up.
const ULP_DOMAIN = "ay >= 0x01000000u";
// Within a factor of two of overflow, a permitted error may also reach infinity.
const EXP = {
  kind: "spec",
  domainLabel: "2^-125 <= result < 2^127",
  boundLabel: "3 + 2|x| ULP",
  domain: `${ULP_DOMAIN} && ay < 0x7f000000u`,
  fails: "half_ulps > 2u * u32(ceil(3.0 + 2.0 * abs(v))) + 1u",
};
// For exp2 at exact integer inputs, 2^v is an exact power of two with zero reference rounding
// error and WGSL's ULP is the smaller gap below 2^v (1 half-ULP of ay's binade).
const EXP2 = {
  ...EXP,
  fails: "half_ulps > select(2u * u32(ceil(3.0 + 2.0 * abs(v))) + 1u, u32(3.0 + 2.0 * abs(v)), v == trunc(v))",
};
const LOG = {
  kind: "spec",
  domainLabel: "0.5 <= x <= 2",
  boundLabel: "2^-21 absolute",
  domain: "x >= 0x3f000000u && x <= 0x40000000u",
  fails: "err > 5.07e-7",                         // 2^-21 + 2^-25
};
const SINE = {
  kind: "spec",
  domainLabel: "|x| <= 3.1415925",                // the largest float below pi
  boundLabel: "2^-11 absolute",
  domain: "ax <= 0x40490fdau",
  fails: "err > 0.0004884",                       // 2^-11 + 2^-25
};

export const WGSL_BUILTINS = {
  exp: { expr: "exp(v)", ...EXP },
  exp2: { expr: "exp2(v)", ...EXP2 },
  log: { expr: "log(v)", ...LOG },
  log2: { expr: "log2(v)", ...LOG },
  sin: { expr: "sin(v)", ...SINE },
  cos: { expr: "cos(v)", ...SINE },
  tan: unjudged("tan(v)", "sin(x) / cos(x)"),
  asin: unjudged("asin(v)", "atan2(x, sqrt(1 - x * x))"),
  acos: unjudged("acos(v)", "atan2(sqrt(1 - x * x), x)"),
  atan: {
    expr: "atan(v)",
    kind: "spec",
    domainLabel: "|result| >= 2^-125",
    boundLabel: "4096 ULP",
    domain: ULP_DOMAIN,
    fails: "half_ulps > 8193u",
  },
  sinh: unjudged("sinh(v)", "(exp(x) - exp(-x)) * 0.5"),
  cosh: unjudged("cosh(v)", "(exp(x) + exp(-x)) * 0.5"),
  tanh: {
    expr: "tanh(v)",
    kind: "anomaly",
    domainLabel: "|x| <= 80",
    boundLabel: "NaN, infinity or off by more than 0.001",
    domain: "ax <= 0x42a00000u",
    fails: "err > 1e-3",
  },
  asinh: unjudged("asinh(v)", "log(x + sqrt(x * x + 1))"),
  acosh: unjudged("acosh(v)", "log(x + sqrt(x * x - 1))"),
  atanh: unjudged("atanh(v)", "log((1 + x) / (1 - x)) * 0.5"),
  sqrt: unjudged("sqrt(v)", "1 / inverseSqrt(x)"),
  rsqrt: {
    expr: "inverseSqrt(v)",
    kind: "spec",
    domainLabel: "x > 0",
    boundLabel: "2 ULP",
    domain: "x < 0x80000000u",
    // At a power of two WGSL's ULP is the smaller gap, the one below it. The result is exactly a power of
    // two, known without rounding, when x is one too; then 2 ULP are 2 half ULPs of the binade above.
    fails: "half_ulps > select(5u, 2u, ((ax | ay) & 0x007fffffu) == 0u)",
  },
};

function normalizeSpec(builtin) {
  if (builtin === null || builtin === undefined) return null;
  if (typeof builtin === "string") {
    const expr = builtin.trim();
    if (!expr) throw new RangeError("builtin expression must be a non-empty string");
    return { ...unjudged(expr, "its definition"), boundLabel: "not judged" };
  }
  return { ...builtin };
}

const COMPARE_FUNCTIONS = `
fn probe_ordered(u: u32) -> u32 {
  let u0 = select(u, 0u, (u & 0x7fffffffu) == 0u);
  return select(u0 + 0x80000000u, 0x80000000u - (u0 & 0x7fffffffu), (u0 & 0x80000000u) != 0u);
}
// |b - y| in half ULPs of y's binade for normal |y|, never too big: past the next binade it stops counting.
fn probe_half_ulps(ab: u32, ay: u32) -> u32 {
  let low = ay & 0x7f800000u;
  let high = low + 0x00800000u;
  if (ab < low) { return 2u * (ay - low) + min(low - ab, 0x00800000u); }
  if (ab >= high) { return 2u * (high - ay) + 4u * min(ab - high, 0x00800000u); }
  return 2u * (max(ab, ay) - min(ab, ay));
}`;

/** WGSL statements that judge one input. Shared by the sweep and the replay, so both mean the same. */
const compare = (spec) => `
      let v = bitcast<f32>(x);
      let bf = ${spec.expr};
      let b = bitcast<u32>(bf);
      let yf = bitcast<f32>(y);
      let ab = b & 0x7fffffffu;
      let is_nonfinite = ab >= 0x7f800000u;
      let is_wrong_sign = ab != 0u && ((b ^ y) & 0x80000000u) != 0u;
      let half_ulps = select(probe_half_ulps(ab, ay), 0xffffffffu, is_wrong_sign);
      let err = abs(bf - yf);
      let in_domain = (${spec.domain});
      let is_failure = in_domain && b != y && (is_nonfinite || (${spec.fails}));`;

const IS_NORMAL = "ax >= 0x00800000u && ax < 0x7f800000u && ay >= 0x00800000u && ay < 0x7f800000u";

/**
 * The compute shader for one function.
 * `builtin` may be null, a WGSL expression in v, or a spec object like those in WGSL_BUILTINS.
 */
export function shader(library, name, builtin) {
  const spec = normalizeSpec(builtin);
  return `${library}
@group(0) @binding(0) var<storage, read_write> total: array<atomic<u32>, ${SLOT_COUNT}>;
@group(0) @binding(1) var<uniform> batch: vec4<u32>;   // first input, stride
${COMPARE_FUNCTIONS}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  var d0 = 0u; var d1 = 0u;
  var compared = 0u; var differ = 0u; var worst = 0u;
  var nonfinite = 0u; var flushed = 0u; var wrong_sign = 0u;
  var domain_compared = 0u; var domain_differ = 0u; var domain_worst = 0u;
  var domain_nonfinite = 0u; var domain_wrong_sign = 0u; var failures = 0u;
  var nonfinite_x = 0xffffffffu; var failure_x = 0xffffffffu;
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
    if (${IS_NORMAL}) {${compare(spec)}
      compared++;
      if (in_domain) { domain_compared++; }
      if (b != y) {
        differ++;
        if (in_domain) { domain_differ++; }
        if (is_nonfinite) {
          nonfinite++;
          nonfinite_x = min(nonfinite_x, x);
          if (in_domain) { domain_nonfinite++; }
        } else if (ab == 0u && ay < 0x01000000u) {
          flushed++;
        } else {
          let ob = probe_ordered(b);
          let oy = probe_ordered(y);
          let dist = max(ob, oy) - min(ob, oy);
          worst = max(worst, dist);
          if (is_wrong_sign) { wrong_sign++; }
          if (in_domain) {
            domain_worst = max(domain_worst, dist);
            if (is_wrong_sign) { domain_wrong_sign++; }
          }
        }
        if (is_failure) {
          failures++;
          failure_x = min(failure_x, x);
        }
      }
    }` : ""}
  }
  atomicAdd(&total[0], d0);
  atomicAdd(&total[1], d1);
  atomicAdd(&total[2], compared);
  atomicAdd(&total[3], differ);
  atomicMax(&total[4], worst);
  atomicAdd(&total[5], nonfinite);
  atomicAdd(&total[6], flushed);
  atomicAdd(&total[7], wrong_sign);
  atomicAdd(&total[8], domain_compared);
  atomicAdd(&total[9], domain_differ);
  atomicMax(&total[10], domain_worst);
  atomicAdd(&total[11], domain_nonfinite);
  atomicAdd(&total[12], domain_wrong_sign);
  atomicAdd(&total[13], failures);
  atomicMin(&total[14], nonfinite_x);
  atomicMin(&total[15], failure_x);
}`;
}

/**
 * Evaluate one input again by itself: the exact bits of x, the reference and the built-in, and how the
 * built-in's answer is judged this time (`nonfinite`, `failure`).
 */
export async function probeWitness(device, library, name, builtin, x) {
  const spec = normalizeSpec(builtin);
  if (!spec || x === null || x === undefined) return null;
  const code = `${library}
@group(0) @binding(0) var<storage, read_write> out: array<u32, 4>;
@group(0) @binding(1) var<uniform> inp: vec4<u32>;
${COMPARE_FUNCTIONS}
@compute @workgroup_size(1)
fn main() {
  let x = inp.x;
  let y = certmath_${name}_bits(x);
  let ax = x & 0x7fffffffu;
  let ay = y & 0x7fffffffu;
  let is_normal = ${IS_NORMAL};${compare(spec)}
  out[0] = y;
  out[1] = b;
  out[2] = select(0u, 1u, is_normal && is_nonfinite);
  out[3] = select(0u, 1u, is_normal && is_failure);
}`;
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module, entryPoint: "main" },
  });
  const usage = GPUBufferUsage;
  const out = device.createBuffer({ size: 16, usage: usage.STORAGE | usage.COPY_SRC });
  const inp = device.createBuffer({ size: 16, usage: usage.UNIFORM | usage.COPY_DST });
  const read = device.createBuffer({ size: 16, usage: usage.MAP_READ | usage.COPY_DST });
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
    encoder.copyBufferToBuffer(out, 0, read, 0, 16);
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
      nonfinite: words[2] === 1,
      failure: words[3] === 1,
    };
  } finally {
    for (const b of [out, inp, read]) b.destroy();
  }
}

/** The lowest input bit pattern of one category that the sweep came across, replayed to confirm it. */
async function witness(device, library, name, builtin, x, category, range) {
  const { nonfinite, failure, ...seen } = await probeWitness(device, library, name, builtin, x);
  return {
    category, range, selection: "first found",
    reproduced: category === "nonfinite" ? nonfinite : failure,
    ...seen,
  };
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
  if (!Number.isSafeInteger(stride) || stride < 1 || stride > 2 ** 14 || (stride & (stride - 1)) !== 0) {
    throw new RangeError("stride must be a power of two up to 2^14");
  }
  const activeChunks = chunkIndices === null || chunkIndices === undefined
    ? Array.from({ length: 16 }, (_, i) => i)
    : (Array.isArray(chunkIndices) ? Array.from(chunkIndices) : chunkIndices);
  if (!Array.isArray(activeChunks) || activeChunks.length === 0 ||
      // Array.from above materialized holes as undefined so every() checks all slots
      !activeChunks.every((c) => Number.isInteger(c) && c >= 0 && c <= 15) ||
      new Set(activeChunks).size !== activeChunks.length) {
    throw new RangeError("chunks must be a non-empty list of distinct integers in [0, 15]");
  }
  const spec = normalizeSpec(builtin);
  const checkAborted = () => {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
  };
  checkAborted();

  device.pushErrorScope("validation");
  const module = device.createShaderModule({ code: shader(library, name, spec) });
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto", compute: { module, entryPoint: "main" },
  }).catch((e) => e);
  const invalid = await device.popErrorScope();
  if (invalid || pipeline instanceof Error) {
    const info = await module.getCompilationInfo?.();
    throw new Error([`${name}: ${invalid?.message ?? pipeline.message}`,
      ...(info?.messages ?? []).map((m) => `${m.lineNum}: ${m.message}`)].join("\n"));
  }
  checkAborted();

  const slotBytes = SLOT_COUNT * 4;
  const usage = GPUBufferUsage;
  const total = device.createBuffer({ size: slotBytes, usage: usage.STORAGE | usage.COPY_SRC | usage.COPY_DST });
  const batch = device.createBuffer({ size: 16, usage: usage.UNIFORM | usage.COPY_DST });
  const read = device.createBuffer({
    size: activeChunks.length * slotBytes,
    usage: usage.MAP_READ | usage.COPY_DST,
  });

  const zeroSlots = new Uint32Array(SLOT_COUNT);
  zeroSlots[14] = NONE;
  zeroSlots[15] = NONE;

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
        done += count;
        if (done === perChunk) encoder.copyBufferToBuffer(total, 0, read, idx * slotBytes, slotBytes);
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        checkAborted();
        const elapsed = Math.max(1, performance.now() - dispatchStart);
        if (!calibrated && count === batchSize) {
          const desired = Math.floor(count * (targetBatchMs / elapsed));
          batchSize = clampPowerOfTwo(desired, Math.min(MIN_BATCH, perChunk), Math.min(MAX_BATCH, perChunk));
          calibrated = true;
        }
      }
      onProgress?.((idx + 1) / activeChunks.length);
      checkAborted();
    }

    await read.mapAsync(GPUMapMode.READ);
    checkAborted();
    const words = new Uint32Array(read.getMappedRange().slice(0));
    const seconds = (performance.now() - start) / 1000;

    const chunks = activeChunks.map((_, i) => hex(words[i * SLOT_COUNT + 1]) + hex(words[i * SLOT_COUNT]));
    const slot = (k) => activeChunks.map((_, i) => words[i * SLOT_COUNT + k]);
    const sum = (k) => slot(k).reduce((a, b) => a + b, 0);
    const max = (k) => Math.max(...slot(k));
    const first = (k) => Math.min(...slot(k));
    const result = {
      digest: hex(sum(1) % 2 ** 32) + hex(sum(0) % 2 ** 32),
      chunks,
      chunksChecked: [...activeChunks],
      stride,
      seconds,
    };
    if (!spec) return result;

    const judged = spec.kind !== "unjudged";
    const witnesses = {};
    if (first(14) !== NONE) {
      checkAborted();
      witnesses.nonfinite = await witness(device, library, name, spec, first(14), "nonfinite", NORMAL);
      checkAborted();
    }
    if (first(15) !== NONE) {
      checkAborted();
      const key = spec.kind === "spec" ? "specViolation" : "anomaly";
      witnesses[key] = await witness(device, library, name, spec, first(15), key, spec.domainLabel);
      checkAborted();
    }
    return {
      ...result,
      compared: sum(2),
      differ: sum(3),
      worst: max(4),
      nonfinite: sum(5),
      flushed: sum(6),
      wrongSign: sum(7),
      spec: {
        kind: spec.kind,
        domain: spec.domainLabel,
        bound: spec.boundLabel,
        compared: judged ? sum(8) : null,
        differ: judged ? sum(9) : null,
        worst: judged ? max(10) : null,
        nonfinite: judged ? sum(11) : null,
        wrongSign: judged ? sum(12) : null,
        violations: spec.kind === "spec" ? sum(13) : null,
        anomalies: spec.kind === "anomaly" ? sum(13) : null,
      },
      witnesses: Object.keys(witnesses).length ? witnesses : null,
    };
  } finally {
    for (const b of [total, batch, read]) b.destroy();
  }
}
