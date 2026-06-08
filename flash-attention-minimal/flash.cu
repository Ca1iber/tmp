#include <torch/types.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvToolsExt.h>
#include <cstdlib>
#include <cmath>

/*
 * flash.cu
 * --------
 * This file implements minimal_attn.forward(q, k, v), exposed through the
 * PyTorch C++ extension.
 *
 * Tensor contract:
 *   Q, K, V, O: [B, nh, N, d], contiguous, FP16.
 *   The current kernel fixes Br=Bc=32 and requires N to be divisible by 32.
 *   d supports 16/32/48/64; d=64 uses the specialized forward_kernel_d64 path.
 *
 * Kernel structure:
 *   1. Each CUDA block handles one Q tile, Br x d, for one (batch, head) plane.
 *   2. 128 threads form 4 warps; every 4 threads cooperate on one token row.
 *   3. Each thread owns one quarter of the d dimension. Partial dot products are
 *      reduced inside the 4-thread row group with warp shuffles.
 *   4. K/V tiles are streamed along the sequence dimension. The online softmax
 *      state row_m/row_l is maintained per row, so the full N x N attention
 *      matrix is never materialized.
 *   5. Q/K/V in shared memory are split by sub-lane and padded to reduce
 *      segment-stride bank conflicts. The d=64 output path uses a 4x4 shuffle
 *      transpose so global stores better fill 32B sectors.
 */

// Read a non-negative integer environment variable for benchmarking/debugging.
// Invalid or missing values fall back to default_value.
static int get_env_int(const char* name, int default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    int parsed = std::atoi(value);
    return parsed >= 0 ? parsed : default_value;
}

// CUDA does not provide a convenient standard constructor from uint32_t to
// half2, so this union is used for bit reinterpretation.
union Half2Bits {
    unsigned int u;
    half2 h;
};

__device__ __forceinline__
void load_half4_as_float4(const half* ptr, float& f0, float& f1, float& f2, float& f3) {
    /*
     * Load four consecutive half values with one 64-bit transaction, then
     * convert them to float for FP32 accumulation.
     *
     * Compared with four scalar half loads, this reduces global load instruction
     * count and makes each thread's contiguous d-slice load pattern cleaner. The
     * caller must ensure ptr is aligned for four half values and does not cross
     * the row boundary.
     */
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
    // Pack four half values into one 64-bit word for a single 8B global store.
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

    // This block owns one batch/head plane. qkv_offset/lm_offset are the linear
    // starts of that plane for Q/K/V/O and l/m respectively.
    int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d);
    int lm_offset = (bx * gridDim.y * N) + (by * N);

    /*
     * Thread-to-data mapping:
     *   Br = Bc = 32 means each Q/K/V tile has 32 rows.
     *   blockDim = 128, so each row is handled by 4 threads. Each of those
     *   threads owns one quarter of the d dimension.
     *
     *   row      = tx / 4: token row owned by this thread group.
     *   sub_lane = tx % 4: d-dimension segment owned by this thread.
     *
     * One warp contains 8 independent row groups:
     *   threads  0.. 3 -> row 0
     *   threads  4.. 7 -> row 1
     *   ...
     *   threads 28..31 -> row 7
     *
     * The QK dot product first produces one partial sum per sub_lane, then uses
     * xor shuffles only inside the 4-thread row group. Rows do not interact.
     */
    const int THREADS_PER_ROW = 4;  // 4 threads cooperate on one d-dimensional dot product.
    const int N_SUB_D = d / THREADS_PER_ROW;  // d-slice length owned by each thread.
    const int row = tx / THREADS_PER_ROW;      // Q/K/V row owned by this thread group.
    const int sub_lane = tx % THREADS_PER_ROW; // d-slice id within the row group.

    /*
     * Shared memory layout:
     *
     *   Qi: Br x [4 x (N_SUB_D + 1)]
     *   Kj: Bc x [4 x (N_SUB_D + 1)]
     *   Vj: Bc x [4 x (N_SUB_D + 1)]
     *   S : Br x (Bc + 1)
     *
     * Q/K/V are split into 4 sub-lane segments, with one float of padding at the
     * end of each segment. This reduces repeated shared-memory bank conflicts
     * for Qi[row][sub_lane][x] and Kj[y][sub_lane][x] accesses. S also gets one
     * padded column to avoid a perfectly aligned row stride.
     */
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

    // Each thread stores only its N_SUB_D output columns; a full O row is spread
    // across the 4 sub_lanes.
    float O_reg[16];  // Only the first N_SUB_D entries are used.

    for (int i = 0; i < Tr; i++) {

        // Load the current Q tile. Each thread moves four consecutive half values
        // per loop iteration until its d/4 slice is covered.
        const int Qi_tile_offset = qkv_offset + (tile_size * i);
        for (int x = 0; x < N_SUB_D; x += 4) { // x = 0, 4, 8, 12
            /*
             * col is the HBM starting column of this thread's 4-half vector load.
             * For d=64, N_SUB_D=16:
             *   x=0: sub_lane 0/1/2/3 load col 0/4/8/12.
             *   x=4: sub_lane 0/1/2/3 load col 16/20/24/28.
             *   ...
             * Together, the four sub_lanes cover the whole 64-element row.
             */
            const int col = x * THREADS_PER_ROW + sub_lane * 4;
            const int q_idx = Qi_tile_offset + row * d + col;
            float q0, q1, q2, q3;
            load_half4_as_float4(Q + q_idx, q0, q1, q2, q3); // Replace four scalar loads with one packed load.
            const int q_seg = col / N_SUB_D;
            const int q_seg_col = col - q_seg * N_SUB_D;
            const int q_smem = row * Q_row_stride + q_seg * Q_sub_stride + q_seg_col;
            /*
             * Rotate q0..q3 into the 4 sub-lane segments of this row. This does
             * not change the math; it makes later Qi[row][sub_lane][x] reads
             * match the 4-thread row-group access pattern and works with the
             * padding above to reduce bank conflicts.
             */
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

        /*
         * Online softmax state:
         *   row_m: maximum score seen so far for this Q row.
         *   row_l: accumulated sum(exp(score - row_m)) under the row_m reference.
         *   O_reg: unnormalized numerator
         *          sum_j exp(score_j - row_m) * V_j, before division by row_l.
         *
         * For each K/V tile, compute the new maximum row_m_new, rescale the old
         * O_reg by exp(row_m - row_m_new), then add the current tile's
         * P_tilde * V contribution.
         */
        float row_m = -INFINITY;
        float row_l = 0.0f;
        for (int x = 0; x < N_SUB_D; x++) {
            O_reg[x] = 0.0f;  // Clear only this thread's d-slice.
        }

        // Inner loop over K/V tiles.
        for (int j = 0; j < Tc; j++) {

            // Load the current K/V tile. K and V use the same sub-lane segmented
            // and padded shared-memory layout as Q.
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
                /*
                 * As with Q, rotate the contiguous half4 load into four sub-lane
                 * segments. Later QK and PV stages can then read each thread's
                 * own contiguous N_SUB_D slice by sub_lane.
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
             * S = QK^T:
             *   For a fixed Q row and K row y, each sub_lane computes a partial
             *   dot product over d/4 dimensions.
             *   Two xor shuffles inside the 4-thread row group combine the four
             *   partial sums into the full score. Since THREADS_PER_ROW=4,
             *   xor 2 followed by xor 1 covers lanes 0..3.
             */
            for (int y = 0; y < Bc; y++) {
                float local_sum = 0;
                for (int x = 0; x < N_SUB_D; x++) {
                    local_sum += Qi[row * Q_row_stride + sub_lane * Q_sub_stride + x]
                               * Kj[y   * K_row_stride + sub_lane * K_sub_stride + x];
                }
                // Warp-shuffle reduction: four partial sums -> one full dot product.
                float sum = local_sum;
                sum += __shfl_xor_sync(0xffffffff, sum, 2);  // sub_lane 0<->2, 1<->3
                sum += __shfl_xor_sync(0xffffffff, sum, 1);  // sub_lane 0<->1, 2<->3
                // At this point all four threads in the row group hold the same sum.
                sum *= softmax_scale;
                // Only sub_lane 0 writes S to avoid four redundant stores.
                if (sub_lane == 0) {
                    S[row * S_stride + y] = sum;
                }
                if (sum > row_m_new)
                    row_m_new = sum;  // Same value in the 4-thread group.
            }

            /*
             * Rewrite S in-place as the current tile's unnormalized probability:
             *   P_tilde = exp(S - row_m_new)
             * and compute row_l_new = sum(P_tilde).
             *
             * Only sub_lane 0 performs exp and summation. row_l_new and
             * row_m_new are then broadcast to the other sub_lanes in the same
             * 4-thread row group.
             */
            float row_l_new = 0.0f;
            if (sub_lane == 0) {
                for (int y = 0; y < Bc; y++) {
                    S[row * S_stride + y] = __expf(S[row * S_stride + y] - row_m_new);
                    row_l_new += S[row * S_stride + y];
                }
            }
            const int lane = threadIdx.x & 31;      // Lane id within the warp.
            const int row_base = lane & ~3;         // First lane of this row group.
            row_l_new = __shfl_sync(0xffffffff, row_l_new, row_base);
            row_m_new = __shfl_sync(0xffffffff, row_m_new, row_base);
            // Convert old accumulated values from the row_m reference to row_m_new.
            float scale_old = __expf(row_m - row_m_new);
            for (int x = 0; x < N_SUB_D; x++) {
                O_reg[x] = scale_old * O_reg[x];
            }

            /*
             * Accumulate P_tilde * V into O:
             * each thread accumulates only its own d-slice (N_SUB_D columns).
             * O_reg is still the numerator under the row_m_new reference; the
             * final division by row_l is delayed until all K/V tiles are scanned.
             */
            for (int x = 0; x < N_SUB_D; x++) {  // Iterate over this thread's output columns.
                float pv = 0;
                for (int y = 0; y < Bc; y++) {
                    pv += S[row * S_stride + y]           // P[y], written by sub_lane 0 and read by all.
                        * Vj[y * V_row_stride + sub_lane * V_sub_stride + x];
                }
                O_reg[x] += pv;
            }

            // Update online softmax state. row_l/row_m stay identical across the
            // 4 threads in the same row group.
            row_l = (__expf(row_m - row_m_new) * row_l) + row_l_new;
            row_m = row_m_new;
            __syncthreads();
        }

        /*
         * Final normalization: divide O_reg by row_l, cast to half, and write
         * back to HBM. Each thread writes only its own d-slice of O.
         */
        const int O_tile_offset = qkv_offset + (tile_size * i);
        if (N_SUB_D == 16) {
            /*
             * d=64 writeback transpose:
             * Each sub_lane originally owns four packed chunks:
             *   packed0/1/2/3 = O_reg[0:4] / O_reg[4:8] / O_reg[8:12] / O_reg[12:16]
             *
             * The raw chunk layout is [sub_lane][sub_sub_lane]. If written
             * directly to HBM, sub_lane 0/1/2/3 write columns 0/16/32/48 and
             * use only 8B out of each 32B sector.
             *
             * This performs a 4x4 transpose:
             *   new_sub_lane     = old_sub_sub_lane
             *   new_sub_sub_lane = old_sub_lane
             * equivalent to sub_sub_lane_resort = 4 * old_sub_sub_lane + old_sub_lane.
             * After the transpose, the four sub_lanes write columns
             * 0..15, 16..31, 32..47, and 48..63 in coalesced 32B sectors.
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
            for (int x = 0; x < N_SUB_D; x += 4) {  // Pack four consecutive O_reg values per loop.
                const int o_idx = O_tile_offset + row * d + sub_lane * N_SUB_D + x;
                const half o0 = __float2half(O_reg[x + 0] / row_l);     // Four columns owned by this thread.
                const half o1 = __float2half(O_reg[x + 1] / row_l);
                const half o2 = __float2half(O_reg[x + 2] / row_l);
                const half o3 = __float2half(O_reg[x + 3] / row_l);
                const unsigned long long packed = pack_half4(o0, o1, o2, o3);
                *reinterpret_cast<unsigned long long*>(O + o_idx) = packed;
            }
        }
        /*
         * l/m are debug/stat tensors matching the FlashAttention paper notation:
         *   m stores the final max score for each row.
         *   l stores logsumexp = m + log(sum(exp(score - m))).
         * forward() currently returns only O, but keeping l/m in the kernel makes
         * future backward work or debug printouts easier.
         */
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
    /*
     * d=64 specialized version.
     *
     * forward_kernel_v2 supports d=16/32/48/64 and stores each thread's d/4
     * output accumulators in O_reg[x]. In profiling, the dynamic indexing in the
     * d=64 case can make the compiler spill O_reg to local memory. This version
     * explicitly expands the 16 accumulators as o0..o15 and uses fixed indices in
     * the PV loop, which helps keep them in registers.
     *
     * Apart from the accumulator expansion, the thread mapping, shared-memory
     * layout, online softmax, and d64 4x4 output transpose match the generic path.
     */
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

        // Each thread owns 16 output columns. Explicit scalar names avoid the
        // dynamic O_reg[x] indexing that can lead to local memory.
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
             * Keep PV accumulation fully expanded as well:
             *   generic form: for x: O_reg[x] += p * V[x].
             * Here the x dimension is manually expanded into o0..o15, reducing
             * dynamic addressing and reusing the same p across 16 consecutive FMAs.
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

/*
 * PyTorch extension entry point.
 *
 * Python passes tensors as [B, nh, N, d], i.e. batch, head, sequence, head_dim.
 * This function checks inputs, allocates output/stat tensors, computes dynamic
 * shared-memory size, and launches the CUDA kernel.
 */
torch::Tensor forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    // TODO: Br/Bc are fixed at 32 for now. A future version can select them
    // dynamically from N, d, shared-memory usage, and occupancy.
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

    /*
     * O is the final output. l/m store per-row online-softmax statistics.
     * The Python binding currently returns only O, but l/m are kept in the
     * kernel for future verification/debugging or backward extensions.
     */
    auto O = torch::zeros_like(Q);
    auto stats_options = Q.options().dtype(torch::kFloat32);
    auto l = torch::zeros({B, nh, N}, stats_options);
    auto m = torch::full({B, nh, N}, -INFINITY, stats_options);

    /*
     * Dynamic shared-memory size:
     *   Q tile: Br rows
     *   K tile: Bc rows
     *   V tile: Bc rows
     *   S tile: Br x Bc
     *
     * Each Q/K/V sub-lane segment has one padded float, and each S row has one
     * padded column.
     */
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

    /*
     * Optional C++/CUDA-side kernel timing.
     *
     * benchmark.py normally times with Python-side CUDA events, which include
     * extension call overhead, launch overhead, and kernel execution. When
     * MEASURE_KERNEL_TIME=1, forward() also records CUDA events immediately
     * around the kernel launch and prints an average after target_launches.
     *
     * Environment variables:
     *   MEASURE_KERNEL_SKIP   number of launches to skip, usually warmup.
     *   MEASURE_KERNEL_ITERS  number of launches included in the average.
     */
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
        // d=64 is the main optimized path and uses the fully expanded
        // register-accumulator kernel.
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
        // Other d values use the generic FP16 transport path with the same Br/Bc
        // and 4-thread-row mapping.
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
