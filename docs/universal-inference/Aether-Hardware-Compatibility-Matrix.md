# Hardware compatibility matrix

| Target | Code or integration | Device execution observed for Aether here | Performance measured here |
|---|---|---|---|
| Intel x86-64 AVX2, FMA, F16C | Native, Torch, optional exact packing | Yes | Yes |
| Intel CPU graph providers | ORT and OpenVINO benchmark adapter | Yes | Yes, includes host KV |
| AMD x86-64, AVX-512 machines | CPU kernels and BLAS subject to feature gates | No | No |
| ARM64 / NEON / SVE | Portable CPU paths subject to libraries and toolchain. New x86 code excluded | No | No |
| RISC-V | Targeting and IR, incomplete execution adapter | No | No |
| NVIDIA CUDA | Torch vendor adapter and separate native CUDA path with constraints | No | No |
| AMD ROCm | Torch vendor adapter | No | No |
| Apple Metal / MPS | Torch vendor adapter and distinct MLX integration | No | No |
| Intel GPU | Device discovery and optional provider paths | No | No |
| Vulkan | KVLM external experiment, no new Aether execution backend | No | No |
| DirectML | Existing optional ORT provider path | No | No |
| OpenVINO GPU / NPU | Graph compilation where available. No general generation adapter certified | No | No |
| Qualcomm QNN, FPGA, RISC-V NPU | Target names and explicit unavailable execution paths | No | No |

Neither compiler targeting nor device discovery substitutes for testing. No claim about Turing, Ampere, Hopper, Blackwell, AMD MI/RDNA or Apple Silicon throughput follows from the CPU rows.
