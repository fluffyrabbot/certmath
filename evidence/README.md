# Device Verification Evidence

Each JSON file in `devices/` records an exhaustive (`step = 1`, all `2^32` inputs per function across 16 chunks) execution of all 40 functions on real hardware:

| File | Hardware | Backend | Coverage |
|---|---|---|---|
| [`apple_m4_pro_chrome_webgpu.json`](devices/apple_m4_pro_chrome_webgpu.json) | Apple M4 Pro (macOS 26.7.4) | Chrome WebGPU (Dawn Metal) | 40/40 functions, 640/640 chunks |
| [`amd_780m_linux_chromium_webgpu.json`](devices/amd_780m_linux_chromium_webgpu.json) | AMD Radeon 780M (Mesa 26.3.2) | Chromium WebGPU (ANGLE Vulkan) | 40/40 functions, 640/640 chunks |
| [`amd_780m_linux_deno_webgpu.json`](devices/amd_780m_linux_deno_webgpu.json) | AMD Radeon 780M (Mesa 26.3.2) | Deno WebGPU (wgpu Vulkan) | 40/40 functions, 640/640 chunks |
| [`amd_860m_windows_chrome_webgpu.json`](devices/amd_860m_windows_chrome_webgpu.json) | AMD Radeon 860M (Win 11, 32.0.22042.20000) | Chrome WebGPU (Dawn D3D12) | 40/40 functions, 640/640 chunks |
| [`nvidia_t4_cuda_webgpu.json`](devices/nvidia_t4_cuda_webgpu.json) | NVIDIA Tesla T4 (580.82.07) | CUDA (`nvcc` 13.0) + Deno WebGPU (Vulkan) | 40/40 functions × 2, 1,280/1,280 chunks |

Files marked `"historical_pre_rename_run": true` were collected on `2026-12-22` prior to the standalone rename from `gcm` to `certmath` (identical integer IR and bit-for-bit identical digests and chunks). `tests/test_certmath.py` verifies every file's 40 digests and 640 chunks against [`../certs.json`](../certs.json).
