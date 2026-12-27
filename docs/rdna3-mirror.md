# RDNA3 mirror and experiment branches

This repository is a **GitHub mirror of the Codeberg Radiance upstream**, not a GitHub-native fork.

- Upstream: `https://codeberg.org/StillDeadcode/radiance.git`
- Pinned upstream revision for these experiments: `ddcb9c69bb6c9ff270f8436bd4c059fba88ac6b7`
- Public mirror purpose: make the independently tested RDNA3 branches reproducible and reviewable.
- Source archive: `radiance-ddcb9c69bb6c9ff270f8436bd4c059fba88ac6b7.tar.gz`, SHA256 `D7EE41A82CD7DBBF0549C80FCF445747476026E42BDB05DC12CDABEAAEF5D67E`.
- Provenance: the pinned offline archive is the same input used for the verified cleanroom build. Codeberg Git-history retrieval was not available during publication, so this mirror preserves the source tree rather than upstream Git history.
- Upstream contribution endpoint: a native Codeberg fork and a Codeberg PR. This GitHub mirror is not the endpoint for requesting upstream merge.

## Branch contract

- `main`: clean source snapshot of the pinned upstream revision, with no experimental changes. The mirror commit ID is not the upstream commit ID; upstream Git history is not included.
- `base/kvmem-v2-rdna3`: the five ordered KVMem integration patches pinned by KVMem `ecfcc82f75348f453982a21352397e2d39c45a25`; shared base for the experiments.
- `feat/libr3diqr-rdna3-iq8r-g256`: only the Group256 change on top of the shared base. Numerical regression and MiniCPM5-2B real-model validation passed on RX 7800 XT.
- `perf/libr3d-bf16-attn-split16`: only the 16-split attention change on top of the shared base. It does not include the Group256 commit. Historical validation used Group256 and 16-split together, so standalone real-model qualification is not claimed.
- `lab/qwen35-ornith-gdn`: WIP only, based on the Group256 branch with the recorded h256/gqa4 and GDN candidates. **Unverified, not requesting merge, not part of baseline.**

The Group256 compatibility result, the 16-split performance result, and IQ8R/BF16 quantization performance are separate. Do not multiply or combine their speedups.

Validation reports and sanitized evidence: `https://github.com/TawnyPancake932CHILTZ/rdna3-iq8r-lab`

All work is **AI-assisted, human-directed hardware validation**. This material is **experimental, not production-ready, and not upstream-reviewed**; it may not be continuously maintained. Only the exact GPU, models, configurations, and test scopes in the reports are covered. Publication here preserves reproducible evidence and candidates; it does not claim mature upstream contributions.
