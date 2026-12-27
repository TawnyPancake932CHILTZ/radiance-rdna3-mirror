# Downloadable Ornith candidate patches

> **UNVERIFIED — NOT REQUESTING MERGE — NOT PART OF BASELINE.**

These three files represent only the Ornith h256/gqa4 and GDN candidate delta. They do not include the Group256 patch or the shared KVMem integration base.

## Required base

Start from exactly [`feat/libr3diqr-rdna3-iq8r-g256`](https://github.com/TawnyPancake932CHILTZ/radiance-rdna3-mirror/tree/feat/libr3diqr-rdna3-iq8r-g256), commit `913710356902756bf75b81dd06e6bc6d72f87dbc`.

Do not apply these files to `main`, the shared base, or the 16-split performance branch. The WIP branch intentionally excludes the separate 16-split changes.

## Application order

Download the three patch files outside the source checkout, then run from the root of the required feature-branch checkout:

```bash
git apply --check /path/to/ornith-h256-gqa4.patch
git apply /path/to/ornith-h256-gqa4.patch

git apply --check /path/to/ornith-h256-gqa4-cmake.patch
git apply /path/to/ornith-h256-gqa4-cmake.patch

git apply --check /path/to/ornith-gdn-group256-unbuilt.patch
git apply /path/to/ornith-gdn-group256-unbuilt.patch
```

The public patches use LF line endings. Reverse application checks against the WIP source passed in the order GDN → GQA4 CMake registration → h256/gqa4. A forward application test from an exact archive of the required feature-branch commit also passed; the resulting source matched the WIP tree after normalization, excluding publication documents and the root README warning.

| Order | Patch | Public LF SHA256 |
|---|---|---|
| 1 | `ornith-h256-gqa4.patch` | `2C6DBE1E94BA14137DB1F93453D5EE08D0458C5C3D74CB6600FF085A448529B3` |
| 2 | `ornith-h256-gqa4-cmake.patch` | `9C98B544BBA9E19A64829760B8A11522C743153B5403C7E8C7261A70096E78DB` |
| 3 | `ornith-gdn-group256-unbuilt.patch` | `88A66D56ACB736FE64148470FF5D7C6C54E5753DF47176AE6B3F290ABA593D96` |

Patch 2 contains only the five GQA4 test-registration lines because the required Group256 base already contains `libr3diqr/CMakeLists.txt`.

Applying these patches does not imply successful compilation, numerical correctness, or Ornith generation. See the [validation index](../docs/ornith-qwen35-gdn-validation.md) before running an experiment.
