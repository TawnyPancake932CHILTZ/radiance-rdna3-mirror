# RDNA3 mirror and experiment branches

This repository is a **GitHub mirror of the Codeberg Radiance upstream**, not a GitHub-native fork.

- Upstream: `https://codeberg.org/StillDeadcode/radiance.git`
- Pinned upstream revision for these experiments: `ddcb9c69bb6c9ff270f8436bd4c059fba88ac6b7`
- Public mirror purpose: make the independently tested RDNA3 branches reproducible and reviewable.
- Source archive: `radiance-ddcb9c69bb6c9ff270f8436bd4c059fba88ac6b7.tar.gz`, SHA256 `D7EE41A82CD7DBBF0549C80FCF445747476026E42BDB05DC12CDABEAAEF5D67E`.
- Provenance: the pinned offline archive is the same input used for the verified cleanroom build. Codeberg Git-history retrieval was not available during publication, so this mirror preserves the source tree rather than upstream Git history.
- Upstream contribution endpoint: a native Codeberg fork and a Codeberg PR. This GitHub mirror is not the endpoint for requesting upstream merge.

> **Other RDNA3 GPU users and developers are welcome to reproduce, port, and cross-validate this work in their own forks.**
>
> **This is an experimental release: long-term maintenance is not promised, and usability on other RDNA3 GPU models is not guaranteed.** The purpose of this release is to explore the possibility of running IQ8R quantization on more older RDNA3 GPUs and to accumulate verifiable experience in deploying local large models on a wider range of GPU models.

## Branch contract

- `main`: clean source snapshot of the pinned upstream revision, with no experimental changes. The mirror commit ID is not the upstream commit ID; upstream Git history is not included.
- `base/kvmem-v2-rdna3`: the five ordered KVMem integration patches pinned by KVMem `ecfcc82f75348f453982a21352397e2d39c45a25`; shared base for the experiments.
- `feat/libr3diqr-rdna3-iq8r-g256`: only the Group256 change on top of the shared base. Numerical regression and MiniCPM5-2B real-model validation passed on RX 7800 XT.
- `perf/libr3d-bf16-attn-split16`: only the 16-split attention change on top of the shared base. It does not include the Group256 commit. Historical validation used Group256 and 16-split together, so standalone real-model qualification is not claimed.
- `lab/qwen35-ornith-gdn`: WIP only, based on the Group256 branch with the recorded h256/gqa4 and GDN candidates. **Unverified, not requesting merge, not part of baseline.**

The Group256 compatibility result, the 16-split performance result, and IQ8R/BF16 quantization performance are separate. Do not multiply or combine their speedups.

Validation reports and sanitized evidence: `https://github.com/TawnyPancake932CHILTZ/rdna3-iq8r-lab`

All work is **AI-assisted, human-directed hardware validation**. This material is **experimental, not production-ready, and not upstream-reviewed**; it may not be continuously maintained. Only the exact GPU, models, configurations, and test scopes in the reports are covered. Publication here preserves reproducible evidence and candidates; it does not claim mature upstream contributions.

## Other RDNA3 GPUs — untested portability hypothesis

| Target | Status | Evidence required before claiming support |
|---|---|---|
| RX 7800 XT / gfx1101 / Windows | Tested only with MiniCPM5-2B and the documented configurations | Numerical regression, real-model loading/generation, and scoped performance evidence already recorded |
| Other RDNA3 GPUs, including gfx1100 and gfx1102 | **UNTESTED — architectural portability is only an unverified hypothesis** | Independent numerical regression, real-model loading/generation, and performance tests on each target GPU and environment |

The patches target the RDNA3/gfx11 kernel path, so other RDNA3 GPUs are reasonable candidates for further experiments. However, the current hardware coverage is one RX 7800 XT. No other RDNA3 GPU is available for numerical regression, real-model loading, or performance testing. Different GPU models, VRAM capacities, drivers, and ROCm environments therefore remain unverified, and operability, numerical correctness, and performance cannot be guaranteed.

This is an experimental-coverage limitation, not a software restriction. Even if another GPU runs the patch, that would not establish compatibility with other IQ8R models, context lengths, concurrency levels, or ROCm versions. **Do not describe this work as general RDNA3 support.**
