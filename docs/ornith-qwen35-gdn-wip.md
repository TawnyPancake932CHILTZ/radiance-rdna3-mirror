# Ornith / Qwen3.5 GDN Group256 — WIP

> **UNVERIFIED — NOT REQUESTING MERGE — NOT PART OF BASELINE.**
>
> **未验证、不求合并、不进 baseline。**

This branch preserves an experimental checkpoint for Ornith-1.5-9B IQ8R on RX 7800 XT／gfx1101／Windows. It is not a completed GDN Group256 implementation.

- [Validation index](ornith-qwen35-gdn-validation.md): historical evidence, current gaps, and the next required gate.
- [Downloadable patches](../patches/README.md): public LF patch files, hashes, required base, and application order.
- Direct base: `feat/libr3diqr-rdna3-iq8r-g256`; compare against that branch rather than `main` to isolate the Ornith delta.

## What has evidence

- The Group256 patch passed the Ornith architecture-declaration stage while the same-source original was rejected at that stage.
- The h256/gqa4/BF16 candidate previously built and passed 66 host contract checks, 28 gqa6 GPU regression cases, and 14 gqa4 FP64 numerical comparisons.
- Ornith loaded at about 9.62 GiB per card, selected the gqa4 decode/prefill kernels, and produced logits in its first prefill step before being rejected by `gdn_conv_recurrent_update_had` with `group=256`.
- The first GDN Group256 candidate built. All eight original group128 GDN cases passed, but the first group256 case stopped in the unfused reference entry with `RAD_E_UNSUPPORTED (-18)` before fused group256 numerical comparison.

## Current unbuilt checkpoint

The source after the last build contains a one-line admission fix that limits the group rejection to the `_had` entry, preserving the unfused reference behavior.

**That current source has not been recompiled, has not passed a complete numerical regression, and has not generated an Ornith response.** The attention regressions have also not been rerun after the latest `libr3d` changes. End-to-end generation, answer quality, performance, and 8/16-split comparisons remain unverified.

The branch applies two preserved snapshot diffs and intentionally does **not** include the separate 16-split performance branch. The historical candidate directory contains older split16 changes in `libr3d/r3d_attn_paged_h128.hip`, `libr3d/r3d_rows.cpp`, and `libr3d/r3d_rows_qualification.cpp`; those three files are documented exclusions in the normalized full-tree comparison. All other source files match the preserved candidate after CRLF/LF normalization.

1. h256/gqa4 candidate, original snapshot diff SHA256 `2F494B07991D798A0C7BED51A0D894167AABEC24D9C929A0A92EFFC3F0BFCCD`;
2. GDN current unbuilt candidate, original snapshot diff SHA256 `8470B7FF4A7AD394FE42E8D26816EB3CB1AAF48B76A14085FACF994188645370`.

The transformed h256/gqa4 patch SHA256 is `F37F9AF4256CD0CAACCD78FC0F438EE05ABADF64C74AB8B202DE03195953A355`; the separate GQA4 test-registration context patch is `9C98B544BBA9E19A64829760B8A11522C743153B5403C7E8C7261A70096E78DB`; the transformed GDN patch is `A56A46CBE2996E850C2CE6DC8E258A14C381C7086D4E2E168D321965B84B4146`. The transformation removes duplicated `work/src-baseline` snapshot entries and rewrites candidate path prefixes. Because the Group256 base already contains `libr3diqr/CMakeLists.txt`, only the candidate's five GQA4 test-registration lines are retained for that file; other candidate source bytes are preserved.

Downloadable public LF versions are in [`patches/`](../patches/README.md). Their SHA256 values are listed there; the h256/gqa4 and GDN hashes differ from the transformed values above only because the public files normalize CRLF to LF.

## Required next steps

1. Rebuild the current source and run the complete IQR/GDN regression, retaining group128 and independently checking group256 numerics.
2. Rerun the gqa4/gqa6 attention regressions against the new `libr3d` binary.
3. Only after those pass, use a fresh controlled runtime directory to retry Ornith generation.
4. Do not claim 8/16-split improvement unless the relevant path is actually selected and a controlled A/B completes.

Full sanitized evidence: `https://github.com/TawnyPancake932CHILTZ/rdna3-iq8r-lab/tree/main/evidence/ornith-wip/sanitized`

AI-assisted experimental material; may not be continuously maintained.
