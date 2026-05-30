#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cmath>

#include "min_fa3_params.h"

namespace {

void check_bshd(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must have dtype torch.bfloat16");
    TORCH_CHECK(t.dim() == 4, name, " must have shape [B, S, H, D]");
    TORCH_CHECK(t.size(3) == 128, name, " must have head_dim D=128");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous BSHD");
}

Flash_fwd_params make_params(const torch::Tensor& q,
                             const torch::Tensor& k,
                             const torch::Tensor& v,
                             torch::Tensor& out,
                             torch::Tensor& softmax_lse,
                             torch::Tensor& tile_count_semaphore,
                             bool is_causal) {
    Flash_fwd_params params{};
    params = {};

    params.is_bf16 = q.dtype() == torch::kBFloat16;

    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr();
    params.q_row_stride = q.stride(-3);
    params.k_row_stride = k.stride(-3);
    params.v_row_stride = v.stride(-3);
    params.q_head_stride = q.stride(-2);
    params.k_head_stride = k.stride(-2);
    params.v_head_stride = v.stride(-2);
    params.v_dim_stride = v.stride(-1);
    params.q_batch_stride = q.stride(0);
    params.k_batch_stride = k.stride(0);
    params.v_batch_stride = v.stride(0);

    params.o_ptr = out.data_ptr();
    params.o_row_stride = out.stride(-3);
    params.o_head_stride = out.stride(-2);
    params.o_batch_stride = out.stride(0);

    params.softmax_lse_ptr = softmax_lse.data_ptr();

    params.b = q.size(0);
    params.seqlen_q = q.size(1);
    params.seqlen_k = k.size(1);
    params.h = q.size(2);
    params.h_k = k.size(2);
    params.d = q.size(3);
    params.dv = v.size(3);
    params.seqlen_q_rounded = params.seqlen_q;
    params.seqlen_k_rounded = params.seqlen_k;
    params.d_rounded = params.d;
    params.dv_rounded = params.dv;
    params.scale_softmax = 1.0f / std::sqrt(static_cast<float>(params.d));

    params.is_causal = is_causal;
    params.is_local = false;
    params.window_size_left = params.seqlen_k - 1;
    params.window_size_right = is_causal ? 0 : params.seqlen_q - 1;
    params.attention_chunk = 0;

    params.num_splits = 1;
    params.tile_count_semaphore = tile_count_semaphore.defined() ? tile_count_semaphore.data_ptr<int>() : nullptr;

    auto* props = at::cuda::getCurrentDeviceProperties();
    params.arch = props->major * 10 + props->minor;
    params.num_sm = props->multiProcessorCount;

    return params;
}

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool is_causal) {
    check_bshd(q, "q");
    check_bshd(k, "k");
    check_bshd(v, "v");

    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "q, k, v must be on the same CUDA device");
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(0) == v.size(0), "q, k, v must have the same batch size B");
    TORCH_CHECK(k.size(1) == v.size(1), "k and v must have the same sequence length Sk");
    TORCH_CHECK(k.size(2) == v.size(2), "k and v must have the same KV head count");
    TORCH_CHECK(q.size(2) % k.size(2) == 0,
                "This demo requires qhead % kvhead == 0 for GQA/MQA. Got qhead=",
                q.size(2), ", kvhead=", k.size(2));
    TORCH_CHECK(v.size(3) == 128, "v must have head_dim D=128");

    c10::cuda::CUDAGuard device_guard(q.device());
    auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 9 && props->minor == 0,
                "min_fa3_demo only supports Hopper SM90. Current device capability is ",
                props->major, ".", props->minor);

    auto out = torch::empty_like(q);
    auto lse = torch::empty({q.size(0), q.size(2), q.size(1)}, q.options().dtype(torch::kFloat));
    auto semaphore = is_causal ? torch::zeros({1}, q.options().dtype(torch::kInt32)) : torch::Tensor();

    auto params = make_params(q, k, v, out, lse, semaphore, is_causal);
    run_min_fa3_fwd(params, at::cuda::getDefaultCUDAStream(q.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

PYBIND11_MODULE(_min_fa3_op, m) {
    m.def("forward", &forward, "Minimal Hopper forward-only FlashAttention demo");
}
