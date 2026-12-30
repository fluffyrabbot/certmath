// deno run --unstable-webgpu --allow-read certify_deno.js LIBRARY STRIDE NAME...
import { certify } from "./certify.js";

const [library, stride, ...names] = Deno.args;
const adapter = await navigator.gpu?.requestAdapter();
if (!adapter) Deno.exit(77);
const info = adapter.info ?? {};
console.error(
  `adapter: vendor ${info.vendor || ""}, arch ${info.architecture || ""}, device ${info.device || ""}, ${info.description || ""}, fallback ${Boolean(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter ?? false)}`,
);
const device = await adapter.requestDevice();
try {
  const code = await Deno.readTextFile(library);
  for (const name of names) {
    const r = await certify(device, code, name, { stride: Number(stride) });
    console.log(name, r.digest, r.seconds.toFixed(3), ...r.chunks);
  }
} finally {
  device.destroy();
}
Deno.exit(0);
