# min_fa3_demo

This directory contains a minimal forward-only Hopper FlashAttention demo copied and trimmed from the existing `hopper/` implementation in this repository.

## Source provenance

The demo is built by copying Hopper forward sources into `hopper/min_fa3_demo/` and trimming them down to a fixed configuration.

The top-level params structure is also copied from the original Hopper forward params path and trimmed, not rewritten from scratch.

## Main copied sources

- `hopper/flash.h`
- `hopper/flash_api.cpp`
- `hopper/flash_fwd_launch_template.h`
- `hopper/flash_fwd_kernel_sm90.h`
- `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`
- `hopper/epilogue_fwd.hpp`
- `hopper/tile_scheduler.hpp`
- `hopper/tile_size.h`
- `hopper/named_barrier.hpp`
- `hopper/instantiations/flash_fwd_hdim128_bf16_sm90.cu`

## Mapping to original Hopper code

- `hopper/flash.h` -> `hopper/min_fa3_demo/include/min_fa3_params.h`
- `hopper/flash_fwd_launch_template.h` -> `hopper/min_fa3_demo/include/min_fa3_launch.h`
- `hopper/flash_fwd_kernel_sm90.h` -> `hopper/min_fa3_demo/include/min_fa3_kernel.h`
- `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` -> `hopper/min_fa3_demo/include/min_fa3_mainloop.h`
- `hopper/epilogue_fwd.hpp` -> `hopper/min_fa3_demo/include/min_fa3_epilogue.h`
- `hopper/tile_scheduler.hpp` -> `hopper/min_fa3_demo/include/min_fa3_scheduler.h`
- `hopper/tile_size.h` -> `hopper/min_fa3_demo/include/min_fa3_traits.h`
- `hopper/named_barrier.hpp` -> `hopper/min_fa3_demo/include/min_fa3_named_barrier.h`
- `hopper/flash_fwd_kernel_sm90.h` -> `hopper/min_fa3_demo/include/min_fa3_prologue.h`
- `hopper/instantiations/flash_fwd_hdim128_bf16_sm90.cu` -> `hopper/min_fa3_demo/csrc/min_fa3_kernel.cu`

## Fixed supported configuration

- Architecture: Hopper / SM90 only
- Direction: forward only
- Dtype: `torch.bfloat16`
- Head dim: `128`
- Layout: external API is fixed to `BSHD`
- Q/K/V/O shapes:
  - `q: [B, Sq, H, 128]`
  - `k: [B, Sk, H, 128]`
  - `v: [B, Sk, H, 128]`
  - `o: [B, Sq, H, 128]`
- Modes: `is_causal=False` and `is_causal=True`

## Retained Hopper forward features

- SM90 WGMMA / GMMA path
- TMA for Q, K, and V
- Warp-specialized producer/consumer structure
- Online softmax state in the copied mainloop
- Scheduler barrier logic from the copied SM90 mainloop
- Separate copied prologue, mainloop, epilogue, kernel wrapper, and launch layers

## What was trimmed away

- Backward pass
- Varlen
- Paged KV
- Append KV / KV cache growth
- Rotary
- Qv path
- FP8
- Split-KV
- PackGQA
- Softcap
- Local attention
- Non-128 head dims
- Non-bf16 dtypes
- Non-SM90 architectures

## BSHD mapping

The public API accepts BSHD tensors directly. The demo does not require the Python caller to permute inputs.

BSHD is adapted using the copied Hopper stride-based interface:

- `row_stride = stride(-3)`
- `head_stride = stride(-2)`
- `batch_stride = stride(0)`

These strides are then fed into the copied Hopper launch path to build the internal CuTe tensor descriptors.

## Build

```bash
cd hopper/min_fa3_demo
make
```

## Test

```bash
cd hopper/min_fa3_demo
python test_min_fa3.py
```

Parameterized test examples:

```bash
cd hopper/min_fa3_demo
python test_min_fa3.py --b 1 --seqlen 128 --qhead 8 --kvhead 8 --headdim 128 --mode both
python test_min_fa3.py --b 2 --seqlen 256 --qhead 16 --kvhead 8 --headdim 128 --mode causal
```

## Benchmark

```bash
cd hopper/min_fa3_demo
python benchmark.py
```

Parameterized benchmark examples:

```bash
cd hopper/min_fa3_demo
python benchmark.py --b 4 --seqlen 512,1024,2048 --qhead 32 --kvhead 32 --headdim 128 --mode both
python benchmark.py --b 4 --seqlen 256 --qhead 16 --kvhead 8 --headdim 128 --mode causal
python benchmark.py --b 4 --seqlen 512,1024,2048 --qhead 32 --kvhead 32 --headdim 128 --mode noncausal
```

## Slurm

Default test submission:

```bash
cd hopper/min_fa3_demo
sbatch run.slurm
```

## Python usage

```python
import torch
import min_fa3_op

q = torch.randn(1, 128, 8, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 128, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, 128, 8, 128, device="cuda", dtype=torch.bfloat16)

o = min_fa3_op.forward(q, k, v, False)
print(o.shape)
```

## Current limitations

- The demo currently requires contiguous BSHD tensors.
- The output LSE is allocated internally and not exposed.
- The demo fixes cluster size to `1` to keep the standalone launch path small while preserving the original SM90 forward mainloop and kernel structure.
