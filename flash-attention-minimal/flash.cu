#include <torch/types.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvToolsExt.h>
#include <cstdlib>
#include <cmath>

static int get_env_int(const char* name, int default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    int parsed = std::atoi(value);
    return parsed >= 0 ? parsed : default_value;
}

union Half2Bits {
    unsigned int u;
    half2 h;
};

__device__ __forceinline__
void load_half4_as_float4(const half* ptr, float& f0, float& f1, float& f2, float& f3) {
    uint2 bits = *reinterpret_cast<const uint2*>(ptr);
    Half2Bits lo;
    Half2Bits hi;
    lo.u = bits.x;
    hi.u = bits.y;

    float2 v01 = __half22float2(lo.h);
    float2 v23 = __half22float2(hi.h);
    f0 = v01.x;
    f1 = v01.y;
    f2 = v23.x;
    f3 = v23.y;
}

__device__ __forceinline__
unsigned long long pack_half4(half h0, half h1, half h2, half h3) {
    return (static_cast<unsigned long long>(__half_as_ushort(h0))      ) |
           (static_cast<unsigned long long>(__half_as_ushort(h1)) << 16) |
           (static_cast<unsigned long long>(__half_as_ushort(h2)) << 32) |
           (static_cast<unsigned long long>(__half_as_ushort(h3)) << 48);
}

__global__
void forward_kernel_v2(const half* Q, const half* K, const half* V, const int N, const int d,
                    const int Tc, const int Tr, const int Bc, const int Br, const float softmax_scale,
                    float* l, float *m, half* O) {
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

    // Define SRAM for Q,K,V,S. Q/K/V use per-sub-lane padding to avoid segment-stride bank conflicts.
    extern __shared__ float sram[];
    const int Q_sub_stride = N_SUB_D + 1;
    const int K_sub_stride = N_SUB_D + 1;
    const int V_sub_stride = N_SUB_D + 1;
    const int Q_row_stride = THREADS_PER_ROW * Q_sub_stride;
    const int K_row_stride = THREADS_PER_ROW * K_sub_stride;
    const int V_row_stride = THREADS_PER_ROW * V_sub_stride;
    const int S_stride = Bc + 1;
    const int Qi_sram = Br * Q_row_stride;
    const int Kj_sram = Bc * K_row_stride;
    const int Vj_sram = Bc * V_row_stride;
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
    float O_reg[16];  // 实际只用前 N_SUB_D 个 (16)

    for (int i = 0; i < Tr; i++) {

        /*
         * 加载 Qi 到 SRAM：
         * 128 线程覆盖 Br=32 行，每行 4 线程；HBM half 标量读入，转为 float 写 shared
         */
        const int Qi_tile_offset = qkv_offset + (tile_size * i);
        for (int x = 0; x < N_SUB_D; x += 4) { // x = 0, 4, 8, 12
            const int col = x * THREADS_PER_ROW + sub_lane * 4; // 这里每个x迭代，每个线程就从自己负责的16个half里拿连续的四个转换类型然后放进SRAM 
            // x * THREADS_PER_ROW 是控制拿第几组“4 个 float”，sub_lane * 4 控制的是
            // 我在纸上画了一下，x = 0 时 sub_lane 0 搬运了Q[0-3]，sub_lane 1 搬运了Q[4-7], sub_lane 2 搬运了Q[8-11]，sub_lane 3 搬运了Q[12-15]而这四个 sublane 对应的就是
            // tx0-3，所以x等于0就是四个线程搬完了属于tx = 0 处理的那16个元素
            const int q_idx = Qi_tile_offset + row * d + col;
            float q0, q1, q2, q3;
            load_half4_as_float4(Q + q_idx, q0, q1, q2, q3); // => 四条 load 指令合成一条，解决 global load access pattern
            const int q_seg = col / N_SUB_D;
            const int q_seg_col = col - q_seg * N_SUB_D;
            const int q_smem = row * Q_row_stride + q_seg * Q_sub_stride + q_seg_col;
            const int q_off0 = sub_lane;
            const int q_off1 = (sub_lane + 1) & 3;
            const int q_off2 = (sub_lane + 2) & 3;
            const int q_off3 = (sub_lane + 3) & 3;
            const float q_val0 = (q_off0 == 0) ? q0 : ((q_off0 == 1) ? q1 : ((q_off0 == 2) ? q2 : q3));
            const float q_val1 = (q_off1 == 0) ? q0 : ((q_off1 == 1) ? q1 : ((q_off1 == 2) ? q2 : q3));
            const float q_val2 = (q_off2 == 0) ? q0 : ((q_off2 == 1) ? q1 : ((q_off2 == 2) ? q2 : q3));
            const float q_val3 = (q_off3 == 0) ? q0 : ((q_off3 == 1) ? q1 : ((q_off3 == 2) ? q2 : q3));
            Qi[q_smem + q_off0] = q_val0;
            Qi[q_smem + q_off1] = q_val1;
            Qi[q_smem + q_off2] = q_val2;
            Qi[q_smem + q_off3] = q_val3;
            /**
             * v8 baseline scalar-load pattern was:
             *   instruction 1: Q[0], Q[4], Q[8], Q[12]
             *   instruction 2: Q[1], Q[5], Q[9], Q[13]
             *   instruction 3: Q[2], Q[6], Q[10], Q[14]
             *   instruction 4: Q[3], Q[7], Q[11], Q[15]
             * This packed-load experiment replaces those four global loads with one 64-bit load.
             */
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
             * 128 线程覆盖 Bc=32 行，每行 4 线程；HBM half 标量读入，转为 float 写 shared
             */
            const int KV_tile_offset = qkv_offset + (tile_size * j);
            for (int x = 0; x < N_SUB_D; x += 4) {      // x = 0, 4, 8, 12
                const int col = x * THREADS_PER_ROW + sub_lane * 4;
                const int kv_idx = KV_tile_offset + row * d + col;
                float k0, k1, k2, k3;
                float v0, v1, v2, v3;
                load_half4_as_float4(K + kv_idx, k0, k1, k2, k3);
                load_half4_as_float4(V + kv_idx, v0, v1, v2, v3);
                const int kv_seg = col / N_SUB_D;
                // const int kv_seg_col = col - kv_seg * N_SUB_D;
                const int kv_seg_col = col % N_SUB_D;
                const int k_smem = row * K_row_stride + kv_seg * K_sub_stride + kv_seg_col;
                const int v_smem = row * V_row_stride + kv_seg * V_sub_stride + kv_seg_col;
                /**
                 *   row0:  0,  4,  8, 12
                     row1:  4,  8, 12, 16
                     row2:  8, 12, 16, 20
                     row3: 12, 16, 20, 24
                     row4: 16, 20, 24, 28
                     row5: 20, 24, 28,  0
                     row6: 24, 28,  0,  4
                     row7: 28,  0,  4,  8
                 */
                int off0 = sub_lane;
                int off1 = (sub_lane + 1) & 3;
                int off2 = (sub_lane + 2) & 3;
                int off3 = (sub_lane + 3) & 3;

                float k_val0 = (off0 == 0) ? k0 : ((off0 == 1) ? k1 : ((off0 == 2) ? k2 : k3)); float v_val0 = (off0 == 0) ? v0 : ((off0 == 1) ? v1 : ((off0 == 2) ? v2 : v3));
                float k_val1 = (off1 == 0) ? k0 : ((off1 == 1) ? k1 : ((off1 == 2) ? k2 : k3)); float v_val1 = (off1 == 0) ? v0 : ((off1 == 1) ? v1 : ((off1 == 2) ? v2 : v3));
                float k_val2 = (off2 == 0) ? k0 : ((off2 == 1) ? k1 : ((off2 == 2) ? k2 : k3)); float v_val2 = (off2 == 0) ? v0 : ((off2 == 1) ? v1 : ((off2 == 2) ? v2 : v3));
                float k_val3 = (off3 == 0) ? k0 : ((off3 == 1) ? k1 : ((off3 == 2) ? k2 : k3)); float v_val3 = (off3 == 0) ? v0 : ((off3 == 1) ? v1 : ((off3 == 2) ? v2 : v3));
                Kj[k_smem + off0] = k_val0;
                Kj[k_smem + off1] = k_val1;
                Kj[k_smem + off2] = k_val2;
                Kj[k_smem + off3] = k_val3;
                Vj[v_smem + off0] = v_val0;
                Vj[v_smem + off1] = v_val1;
                Vj[v_smem + off2] = v_val2;
                Vj[v_smem + off3] = v_val3;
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
                    local_sum += Qi[row * Q_row_stride + sub_lane * Q_sub_stride + x]
                               * Kj[y   * K_row_stride + sub_lane * K_sub_stride + x];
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
            for (int x = 0; x < N_SUB_D; x++) {  // 当前 thread 依次计算自己负责的 16 个输出列
                float pv = 0;
                for (int y = 0; y < Bc; y++) {
                    pv += S[row * S_stride + y]           // P[y], sub_lane==0 写完后所有线程读
                        * Vj[y * V_row_stride + sub_lane * V_sub_stride + x];
                }
                O_reg[x] += pv;
            }

            // 更新循环不变值 (4 线程同值)
            row_l = (__expf(row_m - row_m_new) * row_l) + row_l_new;
            row_m = row_m_new;
            __syncthreads();
        }

        /*
         * 最终归一化：O_reg / row_l，cast 为 half 写回 HBM
         * 每线程只写自己 d 段对应的 O 列
         */
        const int O_tile_offset = qkv_offset + (tile_size * i);
        if (N_SUB_D == 16) {
            /*
             * d=64 writeback transpose:
             * 每个 sub_lane 原本持有 4 个 packed chunk：
             *   packed0/1/2/3 = O_reg[0:4] / O_reg[4:8] / O_reg[8:12] / O_reg[12:16]
             *
             * 原始 chunk 布局是 [sub_lane][sub_sub_lane]，写 HBM 时会变成
             * sub_lane 0/1/2/3 分别写 col 0/16/32/48，仍然只使用每个 32B sector 的 8B。
             *
             * 这里做 4x4 transpose：
             *   new_sub_lane     = old_sub_sub_lane
             *   new_sub_sub_lane = old_sub_lane
             * 等价于 sub_sub_lane_resort = 4 * old_sub_sub_lane + old_sub_lane。
             * transpose 后，同一轮 4 个 sub_lane 写 col 0~15、16~31、32~47、48~63，
             * 每轮 4 * 8B = 32B，刚好填满一个 global store sector。
             */
            const unsigned int row_mask = 0xffffffffu;
            unsigned long long packed0 = pack_half4(
                __float2half(O_reg[0] / row_l), __float2half(O_reg[1] / row_l),
                __float2half(O_reg[2] / row_l), __float2half(O_reg[3] / row_l));
            unsigned long long packed1 = pack_half4(
                __float2half(O_reg[4] / row_l), __float2half(O_reg[5] / row_l),
                __float2half(O_reg[6] / row_l), __float2half(O_reg[7] / row_l));
            unsigned long long packed2 = pack_half4(
                __float2half(O_reg[8] / row_l), __float2half(O_reg[9] / row_l),
                __float2half(O_reg[10] / row_l), __float2half(O_reg[11] / row_l));
            unsigned long long packed3 = pack_half4(
                __float2half(O_reg[12] / row_l), __float2half(O_reg[13] / row_l),
                __float2half(O_reg[14] / row_l), __float2half(O_reg[15] / row_l));

            // Stage 1: exchange bit0 inside each 4-lane row group: 0<->1, 2<->3.
            const unsigned long long exchange01 = __shfl_xor_sync(
                row_mask, (sub_lane & 1) == 0 ? packed1 : packed0, 1, THREADS_PER_ROW);
            const unsigned long long exchange23 = __shfl_xor_sync(
                row_mask, (sub_lane & 1) == 0 ? packed3 : packed2, 1, THREADS_PER_ROW);
            if ((sub_lane & 1) == 0) {
                packed1 = exchange01;
                packed3 = exchange23;
            } else {
                packed0 = exchange01;
                packed2 = exchange23;
            }

            // Stage 2: exchange bit1 inside each 4-lane row group: 0<->2, 1<->3.
            const unsigned long long exchange02 = __shfl_xor_sync(
                row_mask, (sub_lane & 2) == 0 ? packed2 : packed0, 2, THREADS_PER_ROW);
            const unsigned long long exchange13 = __shfl_xor_sync(
                row_mask, (sub_lane & 2) == 0 ? packed3 : packed1, 2, THREADS_PER_ROW);
            if ((sub_lane & 2) == 0) {
                packed2 = exchange02;
                packed3 = exchange13;
            } else {
                packed0 = exchange02;
                packed1 = exchange13;
            }

            // After transpose, packed0/1/2/3 are coalesced chunks for col 0~15/16~31/32~47/48~63.
            *reinterpret_cast<unsigned long long*>(O + O_tile_offset + row * d + sub_lane * 4) = packed0;
            *reinterpret_cast<unsigned long long*>(O + O_tile_offset + row * d + N_SUB_D + sub_lane * 4) = packed1;
            *reinterpret_cast<unsigned long long*>(O + O_tile_offset + row * d + 2 * N_SUB_D + sub_lane * 4) = packed2;
            *reinterpret_cast<unsigned long long*>(O + O_tile_offset + row * d + 3 * N_SUB_D + sub_lane * 4) = packed3;
        } else {
            // Non-d64 fallback keeps v13 packed store; d32 is a 4x2 layout, not the 4x4 case above.
            for (int x = 0; x < N_SUB_D; x += 4) {  // 每次循环打包 4 个连续的 O_reg 元素。
                const int o_idx = O_tile_offset + row * d + sub_lane * N_SUB_D + x;
                const half o0 = __float2half(O_reg[x + 0] / row_l);     //当前 thread 负责的输出段里，连续 4 个列的结果。
                const half o1 = __float2half(O_reg[x + 1] / row_l);
                const half o2 = __float2half(O_reg[x + 2] / row_l);
                const half o3 = __float2half(O_reg[x + 3] / row_l);
                const unsigned long long packed = pack_half4(o0, o1, o2, o3);
                *reinterpret_cast<unsigned long long*>(O + o_idx) = packed;
            }
        }
        // 统计值 (l, m) 只由 sub_lane==0 写入
        if (sub_lane == 0) {
            m[lm_offset + (Br * i) + row] = row_m;
            l[lm_offset + (Br * i) + row] = row_m + __logf(row_l);
        }
        __syncthreads();
    }
}

__global__
void forward_kernel_d64(const half* Q, const half* K, const half* V, const int N,
                    const int Tc, const int Tr, const int Bc, const int Br, const float softmax_scale,
                    float* l, float *m, half* O) {
    int tx = threadIdx.x;
    int bx = blockIdx.x; int by = blockIdx.y;

    const int d = 64;
    const int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d);
    const int lm_offset = (bx * gridDim.y * N) + (by * N);

    const int THREADS_PER_ROW = 4;
    const int N_SUB_D = 16;
    const int row = tx / THREADS_PER_ROW;
    const int sub_lane = tx % THREADS_PER_ROW;

    extern __shared__ float sram[];
    const int Q_sub_stride = N_SUB_D + 1;
    const int K_sub_stride = N_SUB_D + 1;
    const int V_sub_stride = N_SUB_D + 1;
    const int Q_row_stride = THREADS_PER_ROW * Q_sub_stride;
    const int K_row_stride = THREADS_PER_ROW * K_sub_stride;
    const int V_row_stride = THREADS_PER_ROW * V_sub_stride;
    const int S_stride = Bc + 1;
    const int Qi_sram = Br * Q_row_stride;
    const int Kj_sram = Bc * K_row_stride;
    const int Vj_sram = Bc * V_row_stride;
    const int tile_size = Bc * d;
    float* Qi = sram;
    float* Kj = &sram[Qi_sram];
    float* Vj = &sram[Qi_sram + Kj_sram];
    float* S  = &sram[Qi_sram + Kj_sram + Vj_sram];

    for (int i = 0; i < Tr; i++) {
        const int Qi_tile_offset = qkv_offset + (tile_size * i);
        for (int x = 0; x < N_SUB_D; x += 4) {
            const int col = x * THREADS_PER_ROW + sub_lane * 4;
            const int q_idx = Qi_tile_offset + row * d + col;
            float q0, q1, q2, q3;
            load_half4_as_float4(Q + q_idx, q0, q1, q2, q3);
            const int q_seg = col / N_SUB_D;
            const int q_seg_col = col - q_seg * N_SUB_D;
            const int q_smem = row * Q_row_stride + q_seg * Q_sub_stride + q_seg_col;
            const int q_off0 = sub_lane;
            const int q_off1 = (sub_lane + 1) & 3;
            const int q_off2 = (sub_lane + 2) & 3;
            const int q_off3 = (sub_lane + 3) & 3;
            const float q_val0 = (q_off0 == 0) ? q0 : ((q_off0 == 1) ? q1 : ((q_off0 == 2) ? q2 : q3));
            const float q_val1 = (q_off1 == 0) ? q0 : ((q_off1 == 1) ? q1 : ((q_off1 == 2) ? q2 : q3));
            const float q_val2 = (q_off2 == 0) ? q0 : ((q_off2 == 1) ? q1 : ((q_off2 == 2) ? q2 : q3));
            const float q_val3 = (q_off3 == 0) ? q0 : ((q_off3 == 1) ? q1 : ((q_off3 == 2) ? q2 : q3));
            Qi[q_smem + q_off0] = q_val0;
            Qi[q_smem + q_off1] = q_val1;
            Qi[q_smem + q_off2] = q_val2;
            Qi[q_smem + q_off3] = q_val3;
        }
        __syncthreads();

        float row_m = -INFINITY;
        float row_l = 0.0f;

        // d64 specialized path: keep the 16 per-thread O accumulators as named scalars.
        float o0 = 0.0f;
        float o1 = 0.0f;
        float o2 = 0.0f;
        float o3 = 0.0f;
        float o4 = 0.0f;
        float o5 = 0.0f;
        float o6 = 0.0f;
        float o7 = 0.0f;
        float o8 = 0.0f;
        float o9 = 0.0f;
        float o10 = 0.0f;
        float o11 = 0.0f;
        float o12 = 0.0f;
        float o13 = 0.0f;
        float o14 = 0.0f;
        float o15 = 0.0f;

        for (int j = 0; j < Tc; j++) {
            const int KV_tile_offset = qkv_offset + (tile_size * j);
            for (int x = 0; x < N_SUB_D; x += 4) {
                const int col = x * THREADS_PER_ROW + sub_lane * 4;
                const int kv_idx = KV_tile_offset + row * d + col;
                float k0, k1, k2, k3;
                float v0, v1, v2, v3;
                load_half4_as_float4(K + kv_idx, k0, k1, k2, k3);
                load_half4_as_float4(V + kv_idx, v0, v1, v2, v3);
                const int kv_seg = col / N_SUB_D;
                const int kv_seg_col = col % N_SUB_D;
                const int k_smem = row * K_row_stride + kv_seg * K_sub_stride + kv_seg_col;
                const int v_smem = row * V_row_stride + kv_seg * V_sub_stride + kv_seg_col;
                int off0 = sub_lane;
                int off1 = (sub_lane + 1) & 3;
                int off2 = (sub_lane + 2) & 3;
                int off3 = (sub_lane + 3) & 3;

                float k_val0 = (off0 == 0) ? k0 : ((off0 == 1) ? k1 : ((off0 == 2) ? k2 : k3)); float v_val0 = (off0 == 0) ? v0 : ((off0 == 1) ? v1 : ((off0 == 2) ? v2 : v3));
                float k_val1 = (off1 == 0) ? k0 : ((off1 == 1) ? k1 : ((off1 == 2) ? k2 : k3)); float v_val1 = (off1 == 0) ? v0 : ((off1 == 1) ? v1 : ((off1 == 2) ? v2 : v3));
                float k_val2 = (off2 == 0) ? k0 : ((off2 == 1) ? k1 : ((off2 == 2) ? k2 : k3)); float v_val2 = (off2 == 0) ? v0 : ((off2 == 1) ? v1 : ((off2 == 2) ? v2 : v3));
                float k_val3 = (off3 == 0) ? k0 : ((off3 == 1) ? k1 : ((off3 == 2) ? k2 : k3)); float v_val3 = (off3 == 0) ? v0 : ((off3 == 1) ? v1 : ((off3 == 2) ? v2 : v3));
                Kj[k_smem + off0] = k_val0;
                Kj[k_smem + off1] = k_val1;
                Kj[k_smem + off2] = k_val2;
                Kj[k_smem + off3] = k_val3;
                Vj[v_smem + off0] = v_val0;
                Vj[v_smem + off1] = v_val1;
                Vj[v_smem + off2] = v_val2;
                Vj[v_smem + off3] = v_val3;
            }
            __syncthreads();

            float row_m_new = -INFINITY;
            for (int y = 0; y < Bc; y++) {
                float local_sum = 0;
                for (int x = 0; x < N_SUB_D; x++) {
                    local_sum += Qi[row * Q_row_stride + sub_lane * Q_sub_stride + x]
                               * Kj[y   * K_row_stride + sub_lane * K_sub_stride + x];
                }
                float sum = local_sum;
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                sum *= softmax_scale;
                if (sub_lane == 0) {
                    S[row * S_stride + y] = sum;
                }
                if (sum > row_m_new) {
                    row_m_new = sum;
                }
            }

            float row_l_new = 0.0f;
            if (sub_lane == 0) {
                for (int y = 0; y < Bc; y++) {
                    S[row * S_stride + y] = __expf(S[row * S_stride + y] - row_m_new);
                    row_l_new += S[row * S_stride + y];
                }
            }
            const int lane = threadIdx.x & 31;
            const int row_base = lane & ~3;
            row_l_new = __shfl_sync(0xffffffff, row_l_new, row_base);
            row_m_new = __shfl_sync(0xffffffff, row_m_new, row_base);

            const float scale_old = __expf(row_m - row_m_new);
            o0 *= scale_old;
            o1 *= scale_old;
            o2 *= scale_old;
            o3 *= scale_old;
            o4 *= scale_old;
            o5 *= scale_old;
            o6 *= scale_old;
            o7 *= scale_old;
            o8 *= scale_old;
            o9 *= scale_old;
            o10 *= scale_old;
            o11 *= scale_old;
            o12 *= scale_old;
            o13 *= scale_old;
            o14 *= scale_old;
            o15 *= scale_old;

            /*
             * 原 v14 这里是 O_reg[x] += pv，x 是运行时变量，所以 O_reg 被放到 local memory。
             * v15 把 x 维度完全展开成 o0~o15，避免动态索引；同时 y 放到外层，
             * 每次读取一个 S[row,y] 后连续更新 16 个输出累加器。
             */
            for (int y = 0; y < Bc; y++) {
                const float p = S[row * S_stride + y];
                const int v_base = y * V_row_stride + sub_lane * V_sub_stride;
                o0  += p * Vj[v_base + 0];
                o1  += p * Vj[v_base + 1];
                o2  += p * Vj[v_base + 2];
                o3  += p * Vj[v_base + 3];
                o4  += p * Vj[v_base + 4];
                o5  += p * Vj[v_base + 5];
                o6  += p * Vj[v_base + 6];
                o7  += p * Vj[v_base + 7];
                o8  += p * Vj[v_base + 8];
                o9  += p * Vj[v_base + 9];
                o10 += p * Vj[v_base + 10];
                o11 += p * Vj[v_base + 11];
                o12 += p * Vj[v_base + 12];
                o13 += p * Vj[v_base + 13];
                o14 += p * Vj[v_base + 14];
                o15 += p * Vj[v_base + 15];
            }

            row_l = (__expf(row_m - row_m_new) * row_l) + row_l_new;
            row_m = row_m_new;
            __syncthreads();
        }

        const int O_tile_offset = qkv_offset + (tile_size * i);
        const unsigned int row_mask = 0xffffffffu;
        unsigned long long packed0 = pack_half4(
            __float2half(o0 / row_l), __float2half(o1 / row_l),
            __float2half(o2 / row_l), __float2half(o3 / row_l));
        unsigned long long packed1 = pack_half4(
            __float2half(o4 / row_l), __float2half(o5 / row_l),
            __float2half(o6 / row_l), __float2half(o7 / row_l));
        unsigned long long packed2 = pack_half4(
            __float2half(o8 / row_l), __float2half(o9 / row_l),
            __float2half(o10 / row_l), __float2half(o11 / row_l));
        unsigned long long packed3 = pack_half4(
            __float2half(o12 / row_l), __float2half(o13 / row_l),
            __float2half(o14 / row_l), __float2half(o15 / row_l));

        const unsigned long long exchange01 = __shfl_xor_sync(
            row_mask, (sub_lane & 1) == 0 ? packed1 : packed0, 1, THREADS_PER_ROW);
        const unsigned long long exchange23 = __shfl_xor_sync(
            row_mask, (sub_lane & 1) == 0 ? packed3 : packed2, 1, THREADS_PER_ROW);
        if ((sub_lane & 1) == 0) {
            packed1 = exchange01;
            packed3 = exchange23;
        } else {
            packed0 = exchange01;
            packed2 = exchange23;
        }

        const unsigned long long exchange02 = __shfl_xor_sync(
            row_mask, (sub_lane & 2) == 0 ? packed2 : packed0, 2, THREADS_PER_ROW);
        const unsigned long long exchange13 = __shfl_xor_sync(
            row_mask, (sub_lane & 2) == 0 ? packed3 : packed1, 2, THREADS_PER_ROW);
        if ((sub_lane & 2) == 0) {
            packed2 = exchange02;
            packed3 = exchange13;
        } else {
            packed0 = exchange02;
            packed1 = exchange13;
        }

        *reinterpret_cast<unsigned long long*>(O + O_tile_offset + row * d + sub_lane * 4) = packed0;
        *reinterpret_cast<unsigned long long*>(O + O_tile_offset + row * d + N_SUB_D + sub_lane * 4) = packed1;
        *reinterpret_cast<unsigned long long*>(O + O_tile_offset + row * d + 2 * N_SUB_D + sub_lane * 4) = packed2;
        *reinterpret_cast<unsigned long long*>(O + O_tile_offset + row * d + 3 * N_SUB_D + sub_lane * 4) = packed3;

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

    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Q, K, V must be contiguous");
    TORCH_CHECK(Q.scalar_type() == torch::kFloat16
             && K.scalar_type() == torch::kFloat16
             && V.scalar_type() == torch::kFloat16, "Q, K, V must be torch.float16");
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4, "Q, K, V must have shape [B, nh, N, d]");
    TORCH_CHECK(Q.sizes() == K.sizes() && Q.sizes() == V.sizes(), "Q, K, V must have the same shape");

    const int B = Q.size(0); const int nh = Q.size(1);
    const int N = Q.size(2); const int d = Q.size(3);
    TORCH_CHECK(N % Br == 0 && N % Bc == 0, "N must be divisible by 32 in this kernel");
    TORCH_CHECK(d > 0 && d <= 64 && d % 16 == 0, "d must be one of the current FP16 path supported multiples: 16, 32, 48, or 64");

    const int Tc = static_cast<int>(std::ceil(static_cast<float>(N) / Bc));
    const int Tr = static_cast<int>(std::ceil(static_cast<float>(N) / Br));
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(d));

    // Initialize O, l, m to HBM
    auto O = torch::zeros_like(Q);
    auto stats_options = Q.options().dtype(torch::kFloat32);
    auto l = torch::zeros({B, nh, N}, stats_options);
    auto m = torch::full({B, nh, N}, -INFINITY, stats_options);

    // Calculate SRAM size needed per block (Q/K/V use per-sub-lane padding)
    const int THREADS_PER_ROW = 4;
    const int N_SUB_D = d / THREADS_PER_ROW;
    const int qkv_row_stride = THREADS_PER_ROW * (N_SUB_D + 1);
    const int sram_size = (Br * qkv_row_stride + 2 * Bc * qkv_row_stride + Br * (Bc + 1)) * sizeof(float);
    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    static bool printed_sram_info = false;
    if (!printed_sram_info) {
        printf("Max shared memory: %d, requested shared memory: %d\n", max_sram_size, sram_size);
        printed_sram_info = true;
    }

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
    const char* kernel_name = "forward_kernel_v2";
    if (d == 64) {
        kernel_name = "forward_kernel_d64";
        forward_kernel_d64<<<grid_dim, block_dim, sram_size>>>(
            reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V.data_ptr<at::Half>()),
            N, Tc, Tr, Bc, Br, softmax_scale,
            l.data_ptr<float>(), m.data_ptr<float>(),
            reinterpret_cast<half*>(O.data_ptr<at::Half>())
        );
    } else {
        forward_kernel_v2<<<grid_dim, block_dim, sram_size>>>(
            reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(K.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(V.data_ptr<at::Half>()),
            N, d, Tc, Tr, Bc, Br, softmax_scale,
            l.data_ptr<float>(), m.data_ptr<float>(),
            reinterpret_cast<half*>(O.data_ptr<at::Half>())
        );
    }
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
            printf("Kernel runtime avg (%s, %d launches): %.3f us\n", kernel_name, target_launches, avg_us);
            printed_kernel_time = true;
        }
    }

    if (measure_kernel_time) {
        total_launches += 1;
    }
    return O;
}
