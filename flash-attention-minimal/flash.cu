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
                        
    // Define SRAM for Q,K,V,S
    extern __shared__ float sram[];
    int tile_size = Bc * d;  // size of Qi, Kj, Vj => Bc = Br
    float* Qi = sram;
    float* Kj = &sram[tile_size];
    float* Vj = &sram[tile_size * 2];
    float* S = &sram[tile_size * 3];

    for (int j = 0; j < Tc; j++) {

        // Load Kj, Vj to SRAM 每个线程 tx 负责从 gmem 搬长度为 d 的元素到 smem
        for (int x = 0; x < d; x++) {
            Kj[(tx * d) + x] = K[qkv_offset + (tile_size * j) + (tx * d) + x]; // 当前 block 负责的(batch, head)起点 + 跳到第 j 个 K block + 跳到当前 thread 负责的那一行的第 x 列
            Vj[(tx * d) + x] = V[qkv_offset + (tile_size * j) + (tx * d) + x]; // 
        }
        __syncthreads();  // such that the inner loop can use the correct Kj, Vj

        for (int i = 0; i < Tr; i++)  {

            // Load Qi to SRAM, l and m to registers 每个线程负责搬长度为 d 的元素到 smem
            for (int x = 0; x < d; x++) {
                Qi[(tx * d) + x] = Q[qkv_offset + (tile_size * i) + (tx * d) + x];
            }
            float row_m_prev = m[lm_offset + (Br * i) + tx];    // 初始化为 -Inf，以便任何真实算出来的 score row—max 都大于 -Inf
            float row_l_prev = l[lm_offset + (Br * i) + tx];    // 初始化为 0 

            // S = QK^T, row_m = rowmax(S)
            float row_m = -INFINITY;
            for (int y = 0; y < Bc; y++) {                  // 外循环用来算一行 S 的点积
                float sum = 0;
                for (int x = 0; x < d; x++) {               // 内循环计算点积
                    sum += Qi[(tx * d) + x] * Kj[(y * d) + x];
                }
                sum *= softmax_scale; // softmax_scale = 1 / sqrt(d)，sum *= softmax_scale 就是 sum /= sqrt(d)
                S[(Bc * tx) + y] = sum;

                if (sum > row_m)
                    row_m = sum;
            }

            // P = exp(S - row_m), row_l = rowsum(P)
            float row_l = 0;
            for (int y = 0; y < Bc; y++) {
                S[(Bc * tx) + y] = __expf(S[(Bc * tx) + y] - row_m);  // 点积 - rowmax => 做指数
                row_l += S[(Bc * tx) + y];      // 当前线程这一行 d 个 exp(score - max) 之和
            }

            // Compute new m and l
            float row_m_new = max(row_m_prev, row_m);
            float row_l_new = (__expf(row_m_prev - row_m_new) * row_l_prev) + (__expf(row_m - row_m_new) * row_l);

            // Write O, l, m to HBM
            for (int x = 0; x < d; x++) {
                float pv = 0;  // Pij * Vj
                for (int y = 0; y < Bc; y++) {
                    pv += S[(Bc * tx) + y] * Vj[(y * d) + x];
                }
                O[qkv_offset + (tile_size * i) + (tx * d) + x] = (1 / row_l_new) \
                    * ((row_l_prev * __expf(row_m_prev - row_m_new) * O[qkv_offset + (tile_size * i) + (tx * d) + x]) \
                    + (__expf(row_m - row_m_new) * pv));
            }
            m[lm_offset + (Br * i) + tx] = row_m_new;
            l[lm_offset + (Br * i) + tx] = row_l_new;
        }
        __syncthreads();  // otherwise, thread can use the wrong Kj, Vj in inner loop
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

    // Calculate SRAM size needed per block
    const int sram_size = (3 * Bc * d * sizeof(float)) + (Bc * Br * sizeof(float));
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