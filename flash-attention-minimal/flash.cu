#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvToolsExt.h>
#include <cstdlib>

static int get_env_int(const char* name, int default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    int parsed = std::atoi(value);
    return parsed >= 0 ? parsed : default_value;
}

__global__
void forward_kernel_v2(const float* Q, const float* K, const float* V, const int N, const int d,
                    const int Tc, const int Tr, const int Bc, const int Br, const float softmax_scale,
                    float* l, float *m, float* O) {
    int tx = threadIdx.x;
    int bx = blockIdx.x; int by = blockIdx.y;  // batch and head index

    // Offset into Q,K,V,O,l,m - different for each batch and head
    int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d);  // gridDim.y = nh // 跳过 bx 个 完整的 batch + 在当前 batch 跳过 by 个 head 找到当前 block 负责的 head 的起点
    int lm_offset = (bx * gridDim.y * N) + (by * N);  // offset for l and m // 同理计算 l, m 的偏移量
    // QKVO => 每个 token 有 d 维向量
    // l, m => 每个 token 只需要 1 个标量
                        
    // Define SRAM for Q,K,V,S with padded strides to avoid bank conflicts
    extern __shared__ float sram[];
    const int Q_stride = d + 1;
    const int K_stride = d + 1;
    const int V_stride = d + 1;
    const int S_stride = Bc + 1;
    const int Qi_sram = Bc * Q_stride;
    const int Kj_sram = Bc * K_stride;
    const int Vj_sram = Bc * V_stride;
    const int S_sram  = Bc * S_stride;
    const int tile_size = Bc * d;  // HBM stride, no padding
    float* Qi = sram;
    float* Kj = &sram[Qi_sram];
    float* Vj = &sram[Qi_sram + Kj_sram];
    float* S  = &sram[Qi_sram + Kj_sram + Vj_sram];

    // FA2: outer loop over Q blocks, inner loop over K/V blocks
    // O accumulates in registers across all K/V blocks, written to HBM once at the end
    float O_reg[64];  // per-thread accumulator for O row (max d=64)

    for (int i = 0; i < Tr; i++) {

        // Load Qi to SRAM via float4 (coalesced HBM read)
        const int Qi_tile_offset = qkv_offset + (tile_size * i);
        for (int x = 0; x < d; x += 4) {
            float4 q_val = reinterpret_cast<const float4*>(Q)[(Qi_tile_offset + tx * d + x) / 4];
            Qi[tx * Q_stride + x + 0] = q_val.x;
            Qi[tx * Q_stride + x + 1] = q_val.y;
            Qi[tx * Q_stride + x + 2] = q_val.z;
            Qi[tx * Q_stride + x + 3] = q_val.w;
        }
        __syncthreads();

        // FA2: initialize O, l, m in registers (not from HBM)
        float row_m = -INFINITY;
        float row_l = 0.0f;
        for (int x = 0; x < d; x++) {
            O_reg[x] = 0.0f;
        }

        // Inner loop over K/V blocks
        for (int j = 0; j < Tc; j++) {

            // Load Kj, Vj to SRAM via float4 (coalesced HBM read)
            const int KV_tile_offset = qkv_offset + (tile_size * j);
            for (int x = 0; x < d; x += 4) {
                float4 k_val = reinterpret_cast<const float4*>(K)[(KV_tile_offset + tx * d + x) / 4];
                float4 v_val = reinterpret_cast<const float4*>(V)[(KV_tile_offset + tx * d + x) / 4];
                Kj[tx * K_stride + x + 0] = k_val.x;
                Kj[tx * K_stride + x + 1] = k_val.y;
                Kj[tx * K_stride + x + 2] = k_val.z;
                Kj[tx * K_stride + x + 3] = k_val.w;
                Vj[tx * V_stride + x + 0] = v_val.x;
                Vj[tx * V_stride + x + 1] = v_val.y;
                Vj[tx * V_stride + x + 2] = v_val.z;
                Vj[tx * V_stride + x + 3] = v_val.w;
            }
            __syncthreads();

            // S = QK^T, find rowmax
            float row_m_new = -INFINITY;
            for (int y = 0; y < Bc; y++) {          // 外循环：第 tx 个线程重复 y 次操作，将自己负责的这一行 Qi 和 32 行 Kj 相乘算点积，一个循环就是第 y 行
                float sum = 0;
                for (int x = 0; x < d; x++) {
                    sum += Qi[tx * Q_stride + x] * Kj[y * K_stride + x];  // 42% warp stall sampling
                    /*
                        tx=0:  Qi[0*64 + x]    → shared memory word 地址 (0*64+x)   → bank = (0+x)%32 = x
                        tx=1:  Qi[1*64 + x]    → word 地址 (64+x)                   → bank = (64+x)%32 = x
                        tx=2:  Qi[2*64 + x]    → word 地址 (128+x)                  → bank = (128+x)%32 = x
                        ...
                        tx=31: Qi[31*64 + x]   → bank = x

                        32 个线程全部打到 bank x 上，32-way bank conflict。 本该 1 拍的 shared memory 读，被串行化成 32 拍。
                    */
                   /*
                        Shared Load Bank Conflicts      Est. Local Speedup: 93.96%
                        Shared Store Bank Conflicts     Est. Local Speedup: 96.90%
                        l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum    9.82992e+07
                        l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum    5.35728e+06
                   */
                  /*
                        l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum    24019
                        l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum    7776
                  */
                }
                sum *= softmax_scale;
                S[tx * S_stride + y] = sum;     // st conflict fixed 
                if (sum > row_m_new)
                    row_m_new = sum;
            }
            
            // online softmax 的两步，取 exp 然后求和
            // P_tilde = exp(S - row_m_new), row_l_new = rowsum(P_tilde)
            float row_l_new = 0.0f;
            for (int y = 0; y < Bc; y++) {
                S[tx * S_stride + y] = __expf(S[tx * S_stride + y] - row_m_new);
                row_l_new += S[tx * S_stride + y];
            }

            // 把之前 tile 累积的 O 从旧的数值空间平移到新 tile 的数值空间
            // FA2: rescale old O by exp(row_m - row_m_new)
            float scale_old = __expf(row_m - row_m_new);
            for (int x = 0; x < d; x++) {
                O_reg[x] = scale_old * O_reg[x];
            }

            // FA2: accumulate P_tilde * V into O (no normalization yet)
            for (int x = 0; x < d; x++) {
                float pv = 0;
                for (int y = 0; y < Bc; y++) {
                    pv += S[tx * S_stride + y] * Vj[y * V_stride + x];      // 42% warp stall sampling
                }
                float scale_curr = __expf(row_m_new - row_m_new);  // = 1.0
                O_reg[x] += pv;  // exp(0) = 1, so just add pv
            }

            // Update global accumulators
            row_l = (__expf(row_m - row_m_new) * row_l) + row_l_new;
            row_m = row_m_new;
        }

        // FA2: final normalization — O_reg / row_l, write to HBM via float4 (coalesced)
        const int O_tile_offset = qkv_offset + (tile_size * i);
        for (int x = 0; x < d; x += 4) {
            reinterpret_cast<float4*>(O)[(O_tile_offset + tx * d + x) / 4] = make_float4(
                O_reg[x + 0] / row_l,
                O_reg[x + 1] / row_l,
                O_reg[x + 2] / row_l,
                O_reg[x + 3] / row_l
            );
        }
        m[lm_offset + (Br * i) + tx] = row_m;
        l[lm_offset + (Br * i) + tx] = row_m + __logf(row_l);  // logsumexp for backward
    }
}

// Q => (B, T, h_num, h_dim) 
torch::Tensor forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    // TODO: determine Bc, Br dynamically
    const int Bc = 32; const int Br = 32;

    const int B = Q.size(0); const int nh = Q.size(1);
    const int N = Q.size(2); const int d = Q.size(3);

    const int Tc = ceil((float) N / Bc); const int Tr = ceil((float) N / Br);
    const float softmax_scale = 1.0 / sqrt(d);

    // Initialize O, l, m to HBM
    auto O = torch::zeros_like(Q);
    auto l = torch::zeros({B, nh, N});
    auto m = torch::full({B, nh, N}, -INFINITY);
    torch::Device device(torch::kCUDA);
    l = l.to(device); m = m.to(device);

    // Calculate SRAM size needed per block (padded strides to avoid bank conflict)
    const int sram_size = (3 * Bc * (d + 1) + Bc * (Bc + 1)) * sizeof(float);
    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    static bool printed_sram_info = false;
    if (!printed_sram_info) {
        printf("Max shared memory: %d, requested shared memory: %d\n", max_sram_size, sram_size);
        printed_sram_info = true;
    }

    dim3 grid_dim(B, nh);  // batch_size x num_heads
    dim3 block_dim(Bc);  // Bc threads per block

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

    nvtxRangePushA("minimal_attn_forward");
    forward_kernel_v2<<<grid_dim, block_dim, sram_size>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        N, d, Tc, Tr, Bc, Br, softmax_scale,
        l.data_ptr<float>(), m.data_ptr<float>(), O.data_ptr<float>()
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
            printf("Kernel runtime avg (forward_kernel_v2, %d launches): %.3f us\n", target_launches, avg_us);
            printed_kernel_time = true;
        }
    }

    if (measure_kernel_time) {
        total_launches += 1;
    }
    return O;
}