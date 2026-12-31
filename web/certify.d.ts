// SPDX-License-Identifier: MIT OR Apache-2.0

/** A WebGPU `GPUDevice`, typed loosely so that no particular version of the WebGPU typings is needed. */
export interface DeviceLike {
  readonly queue: any;
  createShaderModule(descriptor: any): any;
  createComputePipelineAsync(descriptor: any): Promise<any>;
  createBuffer(descriptor: any): any;
  createBindGroup(descriptor: any): any;
  createCommandEncoder(descriptor?: any): any;
  pushErrorScope(filter: any): void;
  popErrorScope(): Promise<any>;
}

/**
 * How a WGSL built-in is compared with the reference.
 * - `spec`: against a bound that WGSL states directly, so that a conforming device never fails;
 * - `anomaly`: only for results no use could tolerate, which are not claimed to violate WGSL;
 * - `unjudged`: measured, without a verdict, because WGSL derives its accuracy from other expressions.
 */
export interface BuiltinSpec {
  /** The built-in applied to `v`, an f32. */
  expr: string;
  kind: "spec" | "anomaly" | "unjudged";
  domainLabel: string;
  boundLabel: string;
  /** WGSL condition over `v`, `x`, `ax` and `ay`: where the built-in is judged. */
  domain: string;
  /** WGSL condition over those and `err` and `half_ulps`: when it fails there. */
  fails: string;
}

export type WgslBuiltinName =
  | "exp" | "exp2" | "log" | "log2" | "sin" | "cos" | "tan"
  | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh"
  | "asinh" | "acosh" | "atanh" | "sqrt" | "rsqrt";

/** The WGSL built-ins with a certmath counterpart, by certmath name. */
export declare const WGSL_BUILTINS: Readonly<Record<WgslBuiltinName, BuiltinSpec>> & {
  readonly [name: string]: BuiltinSpec | undefined;
};

export interface Probe {
  xHex: string;
  /** A number, or "NaN", "Infinity" or "-Infinity". */
  xFloat: number | string;
  expectedHex: string;
  expectedFloat: number | string;
  builtinHex: string;
  builtinFloat: number | string;
}

export interface Witness extends Probe {
  category: "nonfinite" | "specViolation" | "anomaly";
  /** The inputs it was picked from. */
  range: string;
  /** The lowest input bit pattern the sweep came across; not the worst case. */
  selection: "first found";
  /** Whether evaluating it again by itself gave a result of the same category. */
  reproduced: boolean;
}

export interface CertifyOptions {
  /** Also compare this WGSL built-in: an entry of `WGSL_BUILTINS`, or a WGSL expression in `v`. */
  builtin?: BuiltinSpec | string | null;
  /** Check every `stride`-th input: a power of two up to 2^14. Only 1 is exhaustive. */
  stride?: number;
  /** Which sixteenths of the 2^32 inputs to check, by the top 4 bits of x: distinct integers in [0, 15]. */
  chunks?: number[] | null;
  /** How long one GPU submission should take. */
  targetBatchMs?: number;
  signal?: AbortSignal | null;
  /** Called with the fraction done. */
  onProgress?: ((fraction: number) => void) | null;
}

export interface Fingerprint {
  /** Sum of `chunks`. Comparable with certs.json only for all 16 chunks at stride 1. */
  digest: string;
  chunks: string[];
  chunksChecked: number[];
  stride: number;
  seconds: number;
}

/** Over all inputs where x and the true result are normal floats; `spec` over the judged ones. */
export interface BuiltinComparison {
  compared: number;
  differ: number;
  /** Largest distance in floats, among finite results that are not a lowest-binade flush to zero. */
  worst: number;
  nonfinite: number;
  flushed: number;
  wrongSign: number;
  spec: {
    kind: BuiltinSpec["kind"];
    domain: string;
    bound: string;
    compared: number | null;
    differ: number | null;
    worst: number | null;
    nonfinite: number | null;
    wrongSign: number | null;
    /** null unless `kind` is "spec". */
    violations: number | null;
    /** null unless `kind` is "anomaly". */
    anomalies: number | null;
  };
  witnesses: { nonfinite?: Witness; specViolation?: Witness; anomaly?: Witness } | null;
}

/** Fingerprint one function on this GPU, and compare the built-in with it if one is given. */
export declare function certify(
  device: DeviceLike, library: string, name: string,
  options: CertifyOptions & { builtin: BuiltinSpec | string },
): Promise<Fingerprint & BuiltinComparison>;
export declare function certify(
  device: DeviceLike, library: string, name: string, options?: CertifyOptions,
): Promise<Fingerprint & Partial<BuiltinComparison>>;

/** Evaluate the reference and the built-in on the input with bits `x`. */
export declare function probeWitness(
  device: DeviceLike, library: string, name: string, builtin: BuiltinSpec | string, x: number,
): Promise<Probe & { nonfinite: boolean; failure: boolean }>;

/** The WGSL compute shader `certify` runs. */
export declare function shader(library: string, name: string, builtin?: BuiltinSpec | string | null): string;
