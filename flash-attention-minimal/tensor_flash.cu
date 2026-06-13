#include <torch/types.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <nvToolsExt.h>

#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>

using namespace nvcuda;

static int get_env_int(const char* name, int default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    int parsed = std::atoi(value);
    return parsed >= 0 ? parsed : default_value;
}

template <typename T>
__device__ __forceinline__ T* align_ptr(unsigned char*& ptr) {
    uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    raw = (raw + 15u) & ~static_cast<uintptr_t>(15u);
    ptr = reinterpret_cast<unsigned char*>(raw);
    T* out = reinterpret_cast<T*>(ptr);
    return out;
}

template <int D>
__device__ __forceinline__
void copy_half_tile_32b(half* smem_tile, const int smem_stride,
                        const half* gmem_tile, const int rows) {
    constexpr int kElemsPerCopy = sizeof(int4) / sizeof(half);
    constexpr int kElemsPerChunk = 2 * kElemsPerCopy;
    constexpr int kChunksPerRow = D / kElemsPerChunk;
    const int chunk_count = rows * kChunksPerRow;

    // 每个 loop iteration 搬 32B；实际由两次 16B vector load/store 组成。
    for (int chunk_idx = threadIdx.x; chunk_idx < chunk_count; chunk_idx += blockDim.x) {
        const int row = chunk_idx / kChunksPerRow;
        const int col = (chunk_idx - row * kChunksPerRow) * kElemsPerChunk;
        const int elem = row * D + col;
        const int4 value0 = *reinterpret_cast<const int4*>(gmem_tile + elem);
        const int4 value1 = *reinterpret_cast<const int4*>(gmem_tile + elem + kElemsPerCopy);
        half* smem_ptr = smem_tile + row * smem_stride + col;
        *reinterpret_cast<int4*>(smem_ptr) = value0;
        *reinterpret_cast<int4*>(smem_ptr + kElemsPerCopy) = value1;
    }
}

template <int D>
__device__ __forceinline__
void wmma_qk_32x32(const half* Qs, const half* Ks, float* S,
                   const int q_stride, const int k_stride, const int s_stride,
                   const float softmax_scale) {
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WMMA_K = 16;

    const int warp_id = threadIdx.x >> 5;
    const int tile_m = warp_id >> 1;
    const int tile_n = warp_id & 1;
    const int row_start = tile_m * WMMA_M;
    const int col_start = tile_n * WMMA_N;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> s_frag;

    wmma::fill_fragment(s_frag, 0.0f);
    // k_start = 0, 16, 32, 48
    for (int k_start = 0; k_start < D; k_start += WMMA_K) {
        const half* q_tile = Qs + row_start * q_stride + k_start;
        const half* k_tile = Ks + col_start * k_stride + k_start;
        wmma::load_matrix_sync(a_frag, q_tile, q_stride);
        wmma::load_matrix_sync(b_frag, k_tile, k_stride);
        wmma::mma_sync(s_frag, a_frag, b_frag, s_frag);
    }

    for (int i = 0; i < s_frag.num_elements; ++i) {
        s_frag.x[i] *= softmax_scale;
    }

    float* s_tile = S + col_start * s_stride + row_start;
    wmma::store_matrix_sync(s_tile, s_frag, s_stride, wmma::mem_col_major);
}

template <int D>
__device__ __forceinline__
void wmma_pv_32xd(const half* P_h, const half* Vs, float* O_smem,
                  const float* scale_old,
                  const int p_stride, const int v_stride, const int o_stride) {
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WMMA_K = 16;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int n_tiles = D >> 4;
    constexpr int total_tiles = 2 * n_tiles;

    for (int tile_idx = warp_id; tile_idx < total_tiles; tile_idx += 4) {
        const int tile_m = tile_idx / n_tiles;
        const int tile_n = tile_idx - tile_m * n_tiles;
        const int row_start = tile_m * WMMA_M;
        const int col_start = tile_n * WMMA_N;

        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> p_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> v_frag;
        wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> o_frag;

        float* o_tile = O_smem + row_start * o_stride + col_start;
        for (int elem = lane; elem < WMMA_M * WMMA_N; elem += 32) {
            const int row = elem / WMMA_N;
            const int col = elem - row * WMMA_N;
            O_smem[(row_start + row) * o_stride + col_start + col] *= scale_old[row_start + row];
        }
        __syncwarp();
        wmma::load_matrix_sync(o_frag, o_tile, o_stride, wmma::mem_row_major);

        for (int k_start = 0; k_start < 32; k_start += WMMA_K) {
            const half* p_tile = P_h + k_start * p_stride + row_start;
            const half* v_tile = Vs + k_start * v_stride + col_start;
            wmma::load_matrix_sync(p_frag, p_tile, p_stride);
            wmma::load_matrix_sync(v_frag, v_tile, v_stride);
            wmma::mma_sync(o_frag, p_frag, v_frag, o_frag);
        }

        wmma::store_matrix_sync(o_tile, o_frag, o_stride, wmma::mem_row_major);
    }
}

template <int D>
__device__ __forceinline__
void forward_kernel_tc_body(const half* Q, const half* K, const half* V, const int N,
                            const int Tc, const int Tr, const float softmax_scale,
                            float* l, float* m, half* O) {
    constexpr int Bc = 32;
    constexpr int Br = 32;
    const int tx = threadIdx.x;
    const int q_block = blockIdx.x;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;

    const int qkv_offset = ((batch * gridDim.y + head) * N * D);
    const int lm_offset = ((batch * gridDim.y + head) * N);
    constexpr int tile_size = Bc * D;
    constexpr int q_stride = D + 8;
    constexpr int k_stride = D + 8;
    constexpr int v_stride = D + 8;
    constexpr int o_stride = D + 4;
    constexpr int s_stride = Br + 4;
    constexpr int p_stride = Br + 8;

    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* cursor = smem;

    half* Qs = align_ptr<half>(cursor);
    cursor += Br * q_stride * sizeof(half);
    half* Ks = align_ptr<half>(cursor);
    cursor += Bc * k_stride * sizeof(half);
    half* Vs = align_ptr<half>(cursor);
    cursor += Bc * v_stride * sizeof(half);
    float* S = align_ptr<float>(cursor);
    cursor += Bc * s_stride * sizeof(float);
    half* P_h = align_ptr<half>(cursor);
    cursor += Bc * p_stride * sizeof(half);
    float* O_smem = align_ptr<float>(cursor);
    cursor += Br * o_stride * sizeof(float);
    float* row_m = align_ptr<float>(cursor);
    cursor += Br * sizeof(float);
    float* row_l = align_ptr<float>(cursor);
    cursor += Br * sizeof(float);
    float* scale_old = align_ptr<float>(cursor);

    const int q_tile_offset = qkv_offset + tile_size * q_block;
    // Q 从 compact global 搬到 padded shared；O_smem 单独清零，避免破坏 32B copy。
    copy_half_tile_32b<D>(Qs, q_stride, Q + q_tile_offset, Br);
    for (int idx = tx; idx < Br * D; idx += blockDim.x) {
        const int row = idx / D;
        const int col = idx - row * D;
        O_smem[row * o_stride + col] = 0.0f;
    }
    // init the 32 Q-rows "m, l" status
    if (tx < Br) {
        row_m[tx] = -INFINITY;
        row_l[tx] = 0.0f;
        scale_old[tx] = 0.0f;
    }
    __syncthreads();
    
    // Tc = (N + Bc - 1) / Bc;
    for (int j = 0; j < Tc; j++) {
        const int kv_tile_offset = qkv_offset + tile_size * j;
        // K/V 从 compact global tile 搬到 padded shared tile；32B copy 降低 staging loop 开销。
        copy_half_tile_32b<D>(Ks, k_stride, K + kv_tile_offset, Bc);
        copy_half_tile_32b<D>(Vs, v_stride, V + kv_tile_offset, Bc);
        __syncthreads();

        wmma_qk_32x32<D>(Qs, Ks, S, q_stride, k_stride, s_stride, softmax_scale);
        __syncthreads();

        // only 32 threads used, each thread in charge of one row (Br × Bc)
        if (tx < Br) {
            const int row = tx;
            // find max for present row
            float tile_m = -INFINITY;
            for (int col = 0; col < Bc; col++) {
                tile_m = fmaxf(tile_m, S[col * s_stride + row]);
            }
            // merge it with history max
            const float new_m = fmaxf(row_m[row], tile_m);
            const float old_scale = __expf(row_m[row] - new_m);
            float tile_l = 0.0f;
            for (int col = 0; col < Bc; col++) {
                const float p = __expf(S[col * s_stride + row] - new_m);
                P_h[col * p_stride + row] = __float2half(p);
                tile_l += p;
            }
            row_l[row] = old_scale * row_l[row] + tile_l;
            row_m[row] = new_m;
            scale_old[row] = old_scale;
        }
        __syncthreads();

        wmma_pv_32xd<D>(P_h, Vs, O_smem, scale_old, p_stride, v_stride, o_stride);
        __syncthreads();
    }

    const int o_tile_offset = qkv_offset + tile_size * q_block;
    for (int idx = tx; idx < Br * D; idx += blockDim.x) {
        const int row = idx / D;
        const int col = idx - row * D;
        O[o_tile_offset + idx] = __float2half(O_smem[row * o_stride + col] / row_l[row]);
    }

    if (tx < Br) {
        m[lm_offset + Br * q_block + tx] = row_m[tx];
        l[lm_offset + Br * q_block + tx] = row_m[tx] + __logf(row_l[tx]);
    }
}

__global__
void forward_kernel_tc(const half* Q, const half* K, const half* V, const int N, const int d,
                       const int Tc, const int Tr, const int Bc, const int Br,
                       const float softmax_scale, float* l, float* m, half* O) {
    (void)Bc;
    (void)Br;

    switch (d) {
    case 16:
        forward_kernel_tc_body<16>(Q, K, V, N, Tc, Tr, softmax_scale, l, m, O);
        break;
    case 32:
        forward_kernel_tc_body<32>(Q, K, V, N, Tc, Tr, softmax_scale, l, m, O);
        break;
    case 48:
        forward_kernel_tc_body<48>(Q, K, V, N, Tc, Tr, softmax_scale, l, m, O);
        break;
    case 64:
        forward_kernel_tc_body<64>(Q, K, V, N, Tc, Tr, softmax_scale, l, m, O);
        break;
    }
}

torch::Tensor forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    const int Bc = 32;
    const int Br = 32;

    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Q, K, V must be contiguous");
    TORCH_CHECK(Q.scalar_type() == torch::kFloat16
             && K.scalar_type() == torch::kFloat16
             && V.scalar_type() == torch::kFloat16, "Q, K, V must be torch.float16");
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4, "Q, K, V must have shape [B, nh, N, d]");
    TORCH_CHECK(Q.sizes() == K.sizes() && Q.sizes() == V.sizes(), "Q, K, V must have the same shape");

    const int B = Q.size(0);
    const int nh = Q.size(1);
    const int N = Q.size(2);
    const int d = Q.size(3);
    TORCH_CHECK(N % Br == 0 && N % Bc == 0, "N must be divisible by 32 in this kernel");
    TORCH_CHECK(d > 0 && d <= 64 && d % 16 == 0, "d must be one of the current FP16 Tensor Core path supported multiples: 16, 32, 48, or 64");

    const int Tc = (N + Bc - 1) / Bc;
    const int Tr = (N + Br - 1) / Br;
    const int q_stride = d + 8;
    const int k_stride = d + 8;
    const int v_stride = d + 8;
    const int o_stride = d + 4;
    const int s_stride = Br + 4;
    const int p_stride = Br + 8;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(d));

    auto O = torch::zeros_like(Q);
    auto stats_options = Q.options().dtype(torch::kFloat32);
    auto l = torch::zeros({B, nh, N}, stats_options);
    auto m = torch::full({B, nh, N}, -INFINITY, stats_options);

    constexpr int align_slack = 16 * 8;
    const int sram_size =
        (Br * q_stride * static_cast<int>(sizeof(half))) +
        (Bc * k_stride * static_cast<int>(sizeof(half))) +
        (Bc * v_stride * static_cast<int>(sizeof(half))) +
        (Bc * s_stride * static_cast<int>(sizeof(float))) +
        (Bc * p_stride * static_cast<int>(sizeof(half))) +
        (Br * o_stride * static_cast<int>(sizeof(float))) +
        (3 * Br * static_cast<int>(sizeof(float))) +
        align_slack;

    int max_sram_size = 0;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    static int last_sram_B = -1;
    static int last_sram_nh = -1;
    static int last_sram_N = -1;
    static int last_sram_d = -1;
    if (last_sram_B != B || last_sram_nh != nh || last_sram_N != N || last_sram_d != d) {
        printf("Tensor Core max shared memory: %d, requested shared memory: %d\n", max_sram_size, sram_size);
        fflush(stdout);
        last_sram_B = B;
        last_sram_nh = nh;
        last_sram_N = N;
        last_sram_d = d;
    }

    dim3 grid_dim(Tr, nh, B);
    dim3 block_dim(128);

    const char* measure_env = std::getenv("MEASURE_KERNEL_TIME");
    const bool measure_kernel_time = (measure_env != nullptr) && (measure_env[0] == '1');
    static bool timing_configured = false;
    static int warmup_skip = 0;
    static int target_launches = 1;
    static int total_launches = 0;
    static int timed_launches = 0;
    static double total_us = 0.0;
    static bool printed_kernel_time = false;
    static cudaEvent_t start_event;
    static cudaEvent_t stop_event;
    static bool events_ready = false;
    static int last_timing_B = -1;
    static int last_timing_nh = -1;
    static int last_timing_N = -1;
    static int last_timing_d = -1;

    if (measure_kernel_time
        && (last_timing_B != B || last_timing_nh != nh || last_timing_N != N || last_timing_d != d)) {
        timing_configured = false;
        warmup_skip = 0;
        target_launches = 1;
        total_launches = 0;
        timed_launches = 0;
        total_us = 0.0;
        printed_kernel_time = false;
        last_timing_B = B;
        last_timing_nh = nh;
        last_timing_N = N;
        last_timing_d = d;
    }

    if (measure_kernel_time && !timing_configured) {
        warmup_skip = get_env_int("MEASURE_KERNEL_SKIP", 0);
        target_launches = get_env_int("MEASURE_KERNEL_ITERS", 1);
        if (target_launches < 1) {
            target_launches = 1;
        }
        timing_configured = true;
    }

    const bool should_time = measure_kernel_time
        && !printed_kernel_time
        && total_launches >= warmup_skip
        && timed_launches < target_launches;

    if (measure_kernel_time && !events_ready) {
        cudaEventCreate(&start_event);
        cudaEventCreate(&stop_event);
        events_ready = true;
    }

    if (should_time) {
        cudaEventRecord(start_event);
    }

    nvtxRangePushA("tensor_attn_forward");
    forward_kernel_tc<<<grid_dim, block_dim, sram_size>>>(
        reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(K.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(V.data_ptr<at::Half>()),
        N, d, Tc, Tr, Bc, Br, softmax_scale,
        l.data_ptr<float>(), m.data_ptr<float>(),
        reinterpret_cast<half*>(O.data_ptr<at::Half>())
    );
    nvtxRangePop();

    if (should_time) {
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start_event, stop_event);
        total_us += static_cast<double>(ms) * 1000.0;
        timed_launches += 1;
        if (timed_launches == target_launches) {
            double avg_us = total_us / static_cast<double>(target_launches);
            printf("Kernel runtime avg (forward_kernel_tc, %d launches): %.3f us\n", target_launches, avg_us);
            fflush(stdout);
            printed_kernel_time = true;
        }
    }

    if (measure_kernel_time) {
        total_launches += 1;
    }
    return O;
}
