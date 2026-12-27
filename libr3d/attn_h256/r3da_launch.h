/* Imported from libhalo/halo_launch.h at Radiance v2.0.0 / ddcb9c69.
 * Mechanical halo -> r3da identifier rename; arithmetic unchanged.
 * See PORT-PROVENANCE.json. gfx110x execution is not yet qualified. */
/* Derived from libr4d/r4d_launch.h by the libr3da rename transform (2026-10-26);
 * see libr3da/README.md. Op schemas, row names and stored weight layouts are
 * shared with libr4d by design. Everything else in this file is libr3da's own
 * and diverges as it is measured on gfx1151. */
/* r3da_launch.h -- the kernel-launch spelling for the libr3da units tests/r3da_emu runs on the host:
 * the windowed paged attention, pair_argmax, the sandwich-norm joins, expert_scale and the QSA
 * block selection.
 *
 * R3DA_KNAME wraps a template kernel name containing commas, as HIP_KERNEL_NAME does for
 * hipLaunchKernelGGL. A test may define R3DA_KLAUNCH to drive the same sources through a host SIMT
 * emulator; a build does not, and gets the triple-chevron launch, which the engine services via
 * hipLaunchKernel on its own queues (docs/PLUGIN.md §5).
 *
 * R3DA_DYN_LDS declares a kernel's dynamic LDS, sized by the launch: `extern __shared__` in a
 * build. The emulator has no such storage class and defines its own. */
#ifndef R3DA_LAUNCH_H
#define R3DA_LAUNCH_H
#define R3DA_KNAME(...) __VA_ARGS__
#ifndef R3DA_KLAUNCH
#define R3DA_KLAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#endif
#ifndef R3DA_DYN_LDS
#define R3DA_DYN_LDS(type, name) extern __shared__ type name[]
#endif
#endif
