# Ornith / Qwen3.5 GDN Group256 validation index

> **UNVERIFIED — NOT REQUESTING MERGE — NOT PART OF BASELINE.**
>
> This is an experiment-status index, not a pass matrix. A historical build or partial regression does not validate the current unbuilt checkpoint.

## Branch relationship

- Direct base: `feat/libr3diqr-rdna3-iq8r-g256`, commit `913710356902756bf75b81dd06e6bc6d72f87dbc`.
- Ornith-only review: compare this branch against that feature branch.
- Comparison against `main` also includes the shared KVMem base and Group256 changes.
- The separate 16-split performance branch is not included.

## Evidence and current status

| Item | Historical evidence | Current qualification |
|---|---|---|
| Group256 architecture declaration | The patched source passed the Ornith declaration stage; the same-source original was rejected there | Declaration-stage result only, not end-to-end generation |
| h256/gqa4/BF16 candidate build | Built previously | Not rebuilt from the current WIP checkpoint |
| Host attention contracts | 66 checks passed previously | Not rerun after the latest `libr3d` changes |
| gqa6 GPU regression | 28 cases passed previously | Not rerun after the latest `libr3d` changes |
| gqa4 FP64 numerical comparison | 14 comparisons passed previously | Not rerun after the latest `libr3d` changes |
| Ornith prefill admission | About 9.62 GiB per card; gqa4 decode/prefill selected; first prefill produced logits | Stopped later at `gdn_conv_recurrent_update_had` with `group=256` |
| Original GDN group128 regression | All eight cases passed with the first GDN candidate | Must be retained in the next complete regression |
| First GDN group256 numerical attempt | Stopped in the unfused reference entry with `RAD_E_UNSUPPORTED (-18)` | Fused group256 numerical comparison was not reached |
| Current one-line admission fix | Limits rejection to the `_had` entry while preserving unfused-reference behavior | **Not rebuilt; not rerun through numerical regression** |
| Ornith end-to-end generation | Not established | **Unverified** |
| Answer quality and performance | Not established | **Unverified** |
| 8-split versus 16-split comparison | No controlled result for this branch | **Unverified; 16-split is intentionally excluded** |

## Public-source integrity checks

- Public files use LF line endings for reviewable diffs.
- The public Group256 source matched the fixed MiniCPM validation snapshot after CRLF/LF normalization.
- The Ornith public source matched the preserved candidate after normalization except for three documented files containing older split16 changes in the historical directory: `libr3d/r3d_attn_paged_h128.hip`, `libr3d/r3d_rows.cpp`, and `libr3d/r3d_rows_qualification.cpp`.
- Three downloadable LF patches are indexed in [`patches/README.md`](../patches/README.md). Reverse application checks passed in reverse order. Forward application from an exact archive of the required feature-branch commit also passed; the resulting source matched the WIP tree after normalization, excluding publication documents and the root README warning.

These checks establish source identity only. They do not replace compilation, numerical regression, or real-model tests.

## Required next gate

1. Rebuild the current checkpoint.
2. Run the complete IQR/GDN regression, including all original group128 cases and independent group256 numerical comparisons.
3. Rerun gqa4/gqa6 attention regressions against the new `libr3d` binary.
4. Only after those pass, retry Ornith generation in a fresh controlled runtime directory.
5. Keep generation, quality, performance, and split-KV claims separate.

## Evidence links

- [WIP scope and provenance](ornith-qwen35-gdn-wip.md)
- [Downloadable candidate patches](../patches/README.md)
- [Sanitized external evidence](https://github.com/TawnyPancake932CHILTZ/rdna3-iq8r-lab/tree/main/evidence/ornith-wip/sanitized)

AI-assisted, human-directed experimental material; not production-ready or upstream-reviewed; may not be continuously maintained.
