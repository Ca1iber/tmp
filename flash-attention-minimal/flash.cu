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
    int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d);
    int lm_offset = (bx * gridDim.y * N) + (by * N);

    /*
     * 解耦 blockDim 和 tile row count：
     * - Bc=Br=32 (tile row count)，blockDim=128 (threads)
     * - 每 4 个线程协作处理一个 Q/K/V row，分 d 维度为 4 段 (sub_lane)
     * - 内积通过 warp shuffle 归约 4 个部分和
     *
     * threadIdx.x → row = tx/4 (哪个 token 行), sub_lane = tx%4 (d 维度的哪一段)
     * warp 0: threads 0-3→row0, 4-7→row1, ..., 28-31→row7
     * warp 1: threads 32-35→row8, ... 类推
     */
    const int THREADS_PER_ROW = 4;  // 4 线程共担一行 d 维点积
    const int N_SUB_D = d / THREADS_PER_ROW;  // 每线程负责 d 维度段长：16
    const int row = tx / THREADS_PER_ROW;      // 当前线程负责的 Q/V/K 行
    const int sub_lane = tx % THREADS_PER_ROW; // 当前线程在 d 维段的编号 (0~3)

    // Define SRAM for Q,K,V,S with padded strides to avoid bank conflicts
    extern __shared__ float sram[];
    const int Q_stride = d + 1;
    const int K_stride = d + 1;
    const int V_stride = d + 1;
    const int S_stride = Bc + 1;
    const int Qi_sram = Br * Q_stride;
    const int Kj_sram = Bc * K_stride;
    const int Vj_sram = Bc * V_stride;
    const int S_sram  = Br * S_stride;
    const int tile_size = Bc * d;  // HBM stride, no padding
    float* Qi = sram;
    float* Kj = &sram[Qi_sram];
    float* Vj = &sram[Qi_sram + Kj_sram];
    float* S  = &sram[Qi_sram + Kj_sram + Vj_sram];

    /*
     * O_reg 大小为 N_SUB_D (16)，而不是 d (64)：
     * 每个线程只累积自己负责的 d 段，减少寄存器压力
     */
    float O_reg[64];  // 实际只用前 N_SUB_D 个 (16)

    for (int i = 0; i < Tr; i++) {

        /*
         * 加载 Qi 到 SRAM：
         * 128 线程覆盖 Br=32 行，每行 4 线程，每人用 float4 搬 4 次 (共 16 个 float)
         */
        const int Qi_tile_offset = qkv_offset + (tile_size * i);
        for (int x = 0; x < N_SUB_D; x += 4) {
            float4 q_val = reinterpret_cast<const float4*>(Q)[(Qi_tile_offset + row * d + sub_lane * N_SUB_D + x) / 4];
            Qi[row * Q_stride + sub_lane * N_SUB_D + x + 0] = q_val.x;
            Qi[row * Q_stride + sub_lane * N_SUB_D + x + 1] = q_val.y;
            Qi[row * Q_stride + sub_lane * N_SUB_D + x + 2] = q_val.z;
            Qi[row * Q_stride + sub_lane * N_SUB_D + x + 3] = q_val.w;
        }
        __syncthreads();

        // FA2: 每行用 row_m (log-sum-exp 参考点) 和 row_l (概率和)
        float row_m = -INFINITY;
        float row_l = 0.0f;
        for (int x = 0; x < N_SUB_D; x++) {
            O_reg[x] = 0.0f;  // 只清零自己的段
        }

        // 内循环：遍历 K/V tile
        for (int j = 0; j < Tc; j++) {

            /*
             * 加载 Kj, Vj 到 SRAM：
             * 128 线程覆盖 Bc=32 行，每行 4 线程
             */
            const int KV_tile_offset = qkv_offset + (tile_size * j);
            for (int x = 0; x < N_SUB_D; x += 4) {
                float4 k_val = reinterpret_cast<const float4*>(K)[(KV_tile_offset + row * d + sub_lane * N_SUB_D + x) / 4];
                float4 v_val = reinterpret_cast<const float4*>(V)[(KV_tile_offset + row * d + sub_lane * N_SUB_D + x) / 4];
                Kj[row * K_stride + sub_lane * N_SUB_D + x + 0] = k_val.x;
                Kj[row * K_stride + sub_lane * N_SUB_D + x + 1] = k_val.y;
                Kj[row * K_stride + sub_lane * N_SUB_D + x + 2] = k_val.z;
                Kj[row * K_stride + sub_lane * N_SUB_D + x + 3] = k_val.w;
                Vj[row * V_stride + sub_lane * N_SUB_D + x + 0] = v_val.x;
                Vj[row * V_stride + sub_lane * N_SUB_D + x + 1] = v_val.y;
                Vj[row * V_stride + sub_lane * N_SUB_D + x + 2] = v_val.z;
                Vj[row * V_stride + sub_lane * N_SUB_D + x + 3] = v_val.w;
            }
            __syncthreads();

            float row_m_new = -INFINITY;

            /*
             * S = QK^T: 每线程算出自己 d 段的局部点积,
             * 然后用 warp shuffle (xor 2, xor 1) 把 4 个部分和归约成全量
             */
            for (int y = 0; y < Bc; y++) {
                float local_sum = 0;
                for (int x = 0; x < N_SUB_D; x++) {
                    local_sum += Qi[row * Q_stride + sub_lane * N_SUB_D + x]
                               * Kj[y   * K_stride + sub_lane * N_SUB_D + x];
                }
                // warp shuffle 归约: 4 线程的部分和 → 完整点积
                float sum = local_sum;
                sum += __shfl_xor_sync(0xffffffff, sum, 2);  // sub_lane 0<->2, 1<->3
                sum += __shfl_xor_sync(0xffffffff, sum, 1);  // sub_lane 0<->1, 2<->3
                // 此时 4 个线程的 sum 完全相同
                /**
                 *  对，tx 是 0~127。128 个线程，每 4 线程一行：
                    tx=0,1,2,3     → row 0 (sub_lane 0,1,2,3)
                    tx=4,5,6,7     → row 1
                    ...
                    tx=28..31      → row 7  ← warp 0 结束 (8行 × 4人 = 32 = 1 warp)
                    ─────────────────────────
                    tx=32..35      → row 8  ← warp 1 开始
                    ...
                    tx=60..63      → row 15
                    ─────────────────────────
                    tx=64..95      → row 16~23 ← warp 2
                    ─────────────────────────
                    tx=96..127     → row 24~31 ← warp 3

                    128 线程 = 4 warps × 8 行/warp × 4 子线程/行 = 32 行 = Br。完美覆盖，没有浪费任何一个线程。每个 warp 里的 8 行各自独立做 shuffle 归约，互不干扰。
                 */
                sum *= softmax_scale;
                // sub_lane==0 写入 S，避免 4x 冗余写
                if (sub_lane == 0) {
                    S[row * S_stride + y] = sum;
                }
                if (sum > row_m_new)
                    row_m_new = sum;  // 4 线程同值，不会冲突
            }

            /*
             * 将 S 原地改写为 P_tilde = exp(S - row_m_new), 同时求 row_l_new
             * 只 sub_lane==0 执行以避免冗余计算
             */
            float row_l_new = 0.0f;
            if (sub_lane == 0) {
                for (int y = 0; y < Bc; y++) {
                    S[row * S_stride + y] = __expf(S[row * S_stride + y] - row_m_new);
                    row_l_new += S[row * S_stride + y];
                }
            }
            const int lane = threadIdx.x & 31;      // tx 在 warp 中的编号（0 ~ 31）
            const int row_base = lane & ~3;         /**
                                                    把低两位清零 0, 0, 0, 0, 
                                                               4, 4, 4, 4, 
                                                               8, 8, 8, 8...*/ 
            row_l_new = __shfl_sync(0xffffffff, row_l_new, row_base);
            row_m_new = __shfl_sync(0xffffffff, row_m_new, row_base);
            float scale_old = __expf(row_m - row_m_new);
            for (int x = 0; x < N_SUB_D; x++) {
                O_reg[x] = scale_old * O_reg[x];
            }

            /*
             * Accumulate P_tilde * V into O:
             * 每线程只负责自己 d 段 (N_SUB_D 列) 的加权累加
             */
            for (int x = 0; x < N_SUB_D; x++) {
                float pv = 0;
                for (int y = 0; y < Bc; y++) {
                    pv += S[row * S_stride + y]           // P[y], sub_lane==0 写完后所有线程读
                        * Vj[y * V_stride + sub_lane * N_SUB_D + x];
                }
                O_reg[x] += pv;
            }

            // 更新循环不变值 (4 线程同值)
            row_l = (__expf(row_m - row_m_new) * row_l) + row_l_new;
            row_m = row_m_new;
            __syncthreads();
        }

        /*
         * 最终归一化：O_reg / row_l，float4 写回 HBM
         * 每线程只写自己 d 段对应的 O 列
         */
        const int O_tile_offset = qkv_offset + (tile_size * i);
        for (int x = 0; x < N_SUB_D; x += 4) {
            reinterpret_cast<float4*>(O)[(O_tile_offset + row * d + sub_lane * N_SUB_D + x) / 4] = make_float4(
                O_reg[x + 0] / row_l,
                O_reg[x + 1] / row_l,
                O_reg[x + 2] / row_l,
                O_reg[x + 3] / row_l
            );
        }
        // 统计值 (l, m) 只由 sub_lane==0 写入
        if (sub_lane == 0) {
            m[lm_offset + (Br * i) + row] = row_m;
            l[lm_offset + (Br * i) + row] = row_m + __logf(row_l);
        }
        __syncthreads();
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

    const int THREADS_PER_ROW = 4;  // 每行 Q 由 4 线程分 d 维度协作
    dim3 grid_dim(B, nh);          // (batch, head)
    dim3 block_dim(Br * THREADS_PER_ROW);  // 128 threads per block (4 warps)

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