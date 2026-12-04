# sycl-inkling2-batched-prefill

A record of a llama.cpp branch. Nothing here installs, runs, or imports — there is no code in this repository
except this README and the licence. Every number below is a number the branch's own commits report, and each
one names the commit it came from. No new measurement is added here.

Branch: `ejnewbury/llama.cpp`, `sycl-inkling2-batched-prefill`, head `f5a768b5`.
Machine and build-directory names that appear in the commits are left out here on purpose; the build
configuration is kept, because a number without its configuration is not a number.

## What the branch changes

**1. The batched SYCL matmul takes f32, not only f16** (`58058b85`).
`ggml_sycl_mul_mat_batched_sycl` was f16-only, so every f32 multi-batch `mul_mat` fell through to the
per-slice path and issued one oneMKL gemm per slice. The branch accepts f32 src0/src1 in the batched
function, keeps them f32 end to end (no f16 conversion), and dispatches the whole node as one
`dpct::gemm_batch` call. The f16 path is unchanged: same conversion, same strides, same kernels. The
pointer-arithmetic kernel now takes untyped pointers because it only does byte maths; src1 batch strides are
rescaled only when src1 was actually converted to f16, and the oneDNN wrapper (half-only) stays on the f16
path.

Shapes this applies to, as the commit names them: the `mix()` score tensors `[2,2,*]`, `[3,1,*]`, `[4,1,*]`,
`[2304,1,*]`, `[2304,2,*]` and the `kq_b` table `[1025,24,*]`.

**2. The pointer array's contents are read on the host, not inside the kernel** (`f5a768b5`).
`k_compute_batched_ptrs` filled `ptrs_src`/`ptrs_dst` on the device and was handed a `ggml_tensor` pointer,
dereferencing `src0->data` inside the kernel. `src0` is a plain host allocation (`ggml_new_tensor`), not a USM
allocation, so that dereference is a device read of host memory. The fix takes the same value the f16 path
already takes (`src0_f16 = src0->data`) on the host before the submit and passes it into the kernel, so the
device gets a device address. Addresses are unchanged.

**3. Non-contiguous activation views are made contiguous before the chain** (`e0fb57d9`).
The merged `gate_up` matmul returns a `[2*n_ff, n_expert_used, n_tokens]` tensor and the activation branch
takes row-strided views of it (gate at offset 0, up at offset `n_ff*4`, both with `nb1 = 2*n_ff*4`). SYCL
refuses `SCALE` when src0 is not contiguous, so the two scale nodes fell back to the CPU and the following
tanh nodes read host memory. The branch copies each non-contiguous view once with `ggml_cont` before the
tanh/sigmoid nodes, which keeps the whole chain on the device. The already-contiguous separate gate/up path is
untouched, so no extra copy is added there.

**4. A per-node op timer** (`304420ac`). `GGML_SYCL_OP_TIMING=1`, env-gated, off by default. Each dispatched
node is synchronised individually and logged with op name, shape, type and wall-clock duration; at the end of
the graph it prints the top-10 op/shape pairs by cumulative time and the graph total. Graph replay collapses
the graph into a single launch, so while the timer is enabled it forces the eager path and says so once.

**5. The looped architecture, and this model's variant of it** (`636ba6c3`, `6196d980`). A looped model runs
the layers `[loop.core_start, loop.core_end)` `num_loops` times; the GGUF holds one block per layer visit, so
each visit keeps its own KV cache and recurrent state while the weights stay per physical layer. The loader
validates the layout, the generic scale pass runs over physical layers, every visit shares its layer's weights,
and the graph node budget scales with the pass count. This model's looped variant restarts later passes from
the prelude state and mixes in the previous pass through low-rank message controllers. The converter registers
the architecture with its own calls rather than editing the shared register lines.

## The numbers, as the commits report them

From `f5a768b5`, observed on a SYCL build (f16, oneDNN off), model buffer 15279.39 MiB resident, first prefill
ubatch of a pp512 bench:

- the batch path failed with `UR_RESULT_ERROR_OUT_OF_RESOURCES` (error 40) from `ggml_sycl_mul_mat_batched_sycl`;
- that is not a size problem: at 512 slices the path asks for 12,288 B of pointer slots, and a standalone
  512-batch `gemm_batch` of the same shapes left device free memory unchanged — 1980 MiB before, 1980 MiB
  after, completed with about 2 GB free. Only the contents of the array were bad.

From `58058b85`, before the change: 512 host submissions per node, measured at **12.5 µs per slice**, which
was **51.6% of prefill**.

From `e0fb57d9`, per layer per ubatch, from the op-timer logs:

| node | strided device view | contiguous device tensor |
|---|---|---|
| tanh on the gate view | 1.96 ns/elem (1.72 at 512 tokens) | 0.04 ns/elem |
| tanh on the up view | 0.74 ns/elem (0.49 at 512 tokens) | 0.04 ns/elem |
| sigmoid on the same strided view | 0.03 ns/elem | — |

The sigmoid number is the one that shows the mechanism: a strided device view is not expensive by itself. The
cost is the host round trip that the refused `SCALE` causes.

## What is not claimed here

- **No end-to-end speed-up.** None of the commits reports a before/after prefill total. What they report is a
  per-slice submission cost that this path removes, and per-op costs that fall when a node stops reading host
  memory. Saying "prefill is X% faster" would be arithmetic on those numbers, not a measurement.
- **The perplexity gate is still open.** It has not been run yet. Until it runs, this branch is correctness-and-shape work plus a timer; it is not a
  verified quality result, and nothing here says the outputs match a reference.
- **Nothing was re-run for this write-up.** The build configuration and the numbers belong to the branch's commits,
  and they are quoted as such.
- **There is no CLI in this repository**, so there is no exit code to guarantee. The repository holds
  this README and the licence only.

## How a reader would reproduce a number

```
GGML_SYCL_OP_TIMING=1 llama-bench -m <model> -ng 1 -fa 1 -ub 512 -pg 512
```

The timer prints per-node durations and a top-10 table; it forces the eager path while enabled, so the numbers
are per-node wall-clock, not graph-replay totals. That is the only measurement tool the branch itself adds.

MIT licensed.
