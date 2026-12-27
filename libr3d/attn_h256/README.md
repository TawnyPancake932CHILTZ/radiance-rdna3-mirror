# h256 / GQA6 attention port

Imported from Radiance v2.0.0 `ddcb9c69bb6c9ff270f8436bd4c059fba88ac6b7`,
`libhalo`'s gfx11 WMMA implementation. `PORT-PROVENANCE.json` records the original
SHA256 for every imported file. The import only renames `halo` / `Halo` / `HALO`
to private `r3da` / `R3da` / `R3DA` identifiers and adds provenance comments.
Kernel arithmetic and the upstream option masks are unchanged.

Four new `libr3d` rows serve BF16 query/output with either BF16 or E4M3 KV:

* Decode and multi-token verification: `q_len` 1 through 10.
* Prefill: `q_len` 11 and above, including the project default 256-token chunk.
* Head dimension 256, six query heads per KV head, block size 16, window 0.
* Uniform and ragged batches, causal attention only; ordinary launches only.
* Decode uses split-KV scratch. Prefill can run unsplit if scratch is absent.

The new wrapper rejects dtype, geometry, optional descale and integer-range
mismatches before calling the imported reader. Scratch declaration can use only
parameters; tools supplying tensor descriptors can use the tensor fallback.
No device pointer is dereferenced on the host. Device-side block-table indices,
sequence lengths and cumulative query lengths must satisfy the existing ABI's
valid-input contract.

For portable bounds in the imported helpers, heads and sequences are at most
65535, each operand at most INT_MAX logical elements, and strides at most
INT_MAX elements. `total_q * n_head` is bounded by `INT_MAX / (256 * 520)` for
decode and `INT_MAX / 256` for prefill; declaration applies the same bound to
`max_seqs * q_len * n_head`. Explicit decode splits are 0 (automatic) through
256. These are admission limits, not measured performance limits. BF16 operands
are folded through the upstream f16 WMMA path; this is not an arbitrary-range,
bit-identical BF16 implementation.

Not included: int8 or mixed low-bit KV, windowed attention, other GQA ratios,
chained launches, gated/quantized attention output, and model/runtime upgrades.
The imported template body still contains unused variants for provenance;
they are not registered as supported rows.

## Validation

`../tests/h256_contract.cpp` tests host admission and scratch declaration without
a GPU. `../tests/h256_gpu.cpp` is a standalone HIP qualification runner. It uses
synthetic data, no weights, and an independent FP64 softmax attention oracle over
the actual represented BF16/E4M3 values. Its 22 cases include q_len 1/2/10/11,
63/64/65/256, ragged and uniform batches, non-identity pages, causal masks,
non-unit FP8 descales, missing/short decode scratch, and unsplit prefill.
It also checks a guard after the output allocation. The declared tolerance is
`abs(error) <= 0.003 + 0.02 * abs(reference)`; it must not be widened merely to
make a failing device pass.

The runner requires explicit `--run-gpu` and refuses devices outside
gfx1100/gfx1101/gfx1102. Check occupancy first and select the intended card with
the runtime's visibility configuration. It records model, architecture and UUID.
Compile its code object for that exact architecture. Passing on one chip is not
a result for every RX7000 card.

The main `libr3d/CMakeLists.txt` builds the new unit with the existing gfx11 target
selection. For isolated Linux qualification with an installed ROCm toolchain:

```sh
hipcc -O2 -std=c++17 -ffp-contract=off --offload-arch=gfx1100 \
  -Iabi -Ilibr3d -x hip -c libr3d/r3d_attn_paged_h256_gqa6.hip -o attention.o
hipcc -O2 -std=c++17 --offload-arch=gfx1100 -Iabi -Ilibr3d \
  libr3d/tests/h256_gpu.cpp attention.o -o qualification
./qualification --run-gpu
```

The task's `build_focused.py` provides a pinned, audited Windows cross-build.
Compilation does not qualify numerical accuracy, graph replay, memory safety or
performance on RDNA3. See the task-level audit for actual validation results.
