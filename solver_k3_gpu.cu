// Excavadora GPU (NVIDIA Blackwell GB10 sm_121) for Regular K3-Irregular Graphs
// Evaluates every 2-switch in O(r) bit operations with exact incremental (t[], f0, f1, T).

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << ": " << cudaGetErrorString(err) << "\n";              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

constexpr int MAX_N = 64;
constexpr int MAX_T = 320;  // supports r up to 25 (25*24/2 = 300 < 320)

struct alignas(16) Walker {
    uint64_t adj[MAX_N];
    uint16_t t[MAX_N];
    uint8_t freq[MAX_T];
    int f0;
    int f1;
    int T;
    int best_f0;
    int best_valid_T;
    int best_score;
    uint64_t rng;
};

__device__ __host__ inline int popcnt64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}

__device__ __host__ inline int ctz64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __ffsll(static_cast<long long>(x)) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

__device__ __host__ inline int nth_set_bit(uint64_t mask, int idx) {
    for (int i = 0; i < idx; ++i) mask &= (mask - 1ULL);
    return ctz64(mask);
}

__device__ __host__ inline uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__device__ __host__ inline void freq_dec(uint8_t* freq, int x, int& f0, int& f1) {
    int c = --freq[x];
    f0 -= c;
    int adj_sum = (x > 0 ? freq[x - 1] : 0) + (x + 1 < MAX_T ? freq[x + 1] : 0);
    f1 -= adj_sum;
}

__device__ __host__ inline void freq_inc(uint8_t* freq, int x, int& f0, int& f1) {
    int c = freq[x];
    f0 += c;
    int adj_sum = (x > 0 ? freq[x - 1] : 0) + (x + 1 < MAX_T ? freq[x + 1] : 0);
    f1 += adj_sum;
    freq[x] = static_cast<uint8_t>(c + 1);
}

__device__ __host__ inline void edit_edge(uint64_t* adj, uint16_t* t, uint8_t* freq,
                                          int& f0, int& f1, int& T,
                                          int x, int y, bool add) {
    uint64_t W = adj[x] & adj[y];
    int c = popcnt64(W);
    adj[x] ^= (1ULL << y);
    adj[y] ^= (1ULL << x);

    if (c == 0) return;

    int d_xy = add ? c : -c;
    T += d_xy;

    int old_x = t[x];
    int new_x = old_x + d_xy;
    freq_dec(freq, old_x, f0, f1);
    t[x] = static_cast<uint16_t>(new_x);
    freq_inc(freq, new_x, f0, f1);

    int old_y = t[y];
    int new_y = old_y + d_xy;
    freq_dec(freq, old_y, f0, f1);
    t[y] = static_cast<uint16_t>(new_y);
    freq_inc(freq, new_y, f0, f1);

    int dw = add ? 1 : -1;
    uint64_t m = W;
    while (m) {
        int w = ctz64(m);
        m &= (m - 1ULL);
        int old_w = t[w];
        int new_w = old_w + dw;
        freq_dec(freq, old_w, f0, f1);
        t[w] = static_cast<uint16_t>(new_w);
        freq_inc(freq, new_w, f0, f1);
    }
}

__device__ __host__ inline int compute_score(int f0, int f1, int T, int tcap, int w1, int wT) {
    int excess = (T > tcap) ? (T - tcap) : 0;
    return 100 * f0 + w1 * f1 + wT * excess;
}

__device__ __host__ bool propose_2switch(const Walker& w, int n, uint64_t full_mask,
                                         int conflict_pct, uint64_t& rng,
                                         int& a, int& b, int& c, int& d) {
    if (w.f0 > 0 && static_cast<int>(xorshift64(rng) % 100ULL) < conflict_pct) {
        int start = static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(n));
        a = start;
        for (int i = 0; i < n; ++i) {
            int cand = (start + i) % n;
            if (w.freq[w.t[cand]] > 1) {
                a = cand;
                break;
            }
        }
    } else {
        a = static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(n));
    }

    uint64_t na = w.adj[a];
    int deg_a = popcnt64(na);
    if (deg_a == 0) return false;
    b = nth_set_bit(na, static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(deg_a)));

    uint64_t non_a = full_mask ^ na ^ (1ULL << a);
    int cnt_na = popcnt64(non_a);
    if (cnt_na == 0) return false;
    c = nth_set_bit(non_a, static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(cnt_na)));

    uint64_t non_b = full_mask ^ w.adj[b] ^ (1ULL << b) ^ (1ULL << a) ^ (1ULL << c);
    uint64_t cand_d = w.adj[c] & non_b;
    int cnt_d = popcnt64(cand_d);
    if (cnt_d == 0) return false;
    d = nth_set_bit(cand_d, static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(cnt_d)));
    return true;
}

__global__ void test_switches_kernel(Walker* walkers, int n, int switches, int num_walkers) {
    int wid = blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= num_walkers) return;

    Walker w = walkers[wid];
    uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    uint64_t rng = w.rng;

    for (int s = 0; s < switches; ++s) {
        int a, b, c, d;
        if (!propose_2switch(w, n, full_mask, 50, rng, a, b, c, d)) continue;

        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, b, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, c, d, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, c, true);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, b, d, true);

        // Exercise undo path on half the steps
        if ((s & 1) == 1) {
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, b, d, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, c, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, c, d, true);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, b, true);
        }
    }

    w.rng = rng;
    walkers[wid] = w;
}

__global__ void search_k3_kernel(Walker* walkers, int n, int tcap, int switches,
                                   int num_walkers, uint64_t* d_total_switches,
                                   uint64_t* d_walker_best_valid_adj,
                                   uint64_t* d_walker_best_f0_adj) {
    int wid = blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= num_walkers) return;

    Walker w = walkers[wid];
    uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    uint64_t rng = w.rng;

    // Parallel tempering temperature ladder within each 64-thread block
    int lane = threadIdx.x;  // 0..63
    float frac = static_cast<float>(lane) / static_cast<float>(max(1, blockDim.x - 1));
    float temp = 0.08f * powf(100.0f, frac);  // 0.08 .. 8.0
    float inv_temp = 1.0f / temp;

    int strat = blockIdx.x & 3;
    int w1 = (strat == 0) ? 0 : ((strat == 1) ? 2 : ((strat == 2) ? 5 : 1));
    int wT = (tcap >= 9000) ? 0 : ((strat & 1) ? 90 : 35);
    int conflict_pct = (strat == 0) ? 50 : ((strat == 1) ? 65 : ((strat == 2) ? 80 : 30));

    int cur_score = compute_score(w.f0, w.f1, w.T, tcap, w1, wT);
    uint64_t executed = 0;

    for (int s = 0; s < switches; ++s) {
        int a, b, c, d;
        if (!propose_2switch(w, n, full_mask, conflict_pct, rng, a, b, c, d)) continue;
        executed++;

        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, b, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, c, d, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, c, true);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, b, d, true);

        int new_score = compute_score(w.f0, w.f1, w.T, tcap, w1, wT);
        int delta = new_score - cur_score;

        bool accept = (delta <= 0);
        if (!accept) {
            float u = static_cast<float>(xorshift64(rng) & 0xFFFFFFULL) / 16777216.0f;
            if (u < expf(-static_cast<float>(delta) * inv_temp)) accept = true;
        }

        if (accept) {
            cur_score = new_score;
            if (w.f0 == 0 && w.T < w.best_valid_T) {
                w.best_valid_T = w.T;
                uint64_t* dst = d_walker_best_valid_adj + static_cast<size_t>(wid) * MAX_N;
                for (int i = 0; i < n; ++i) dst[i] = w.adj[i];
            }
            if (w.f0 < w.best_f0) {
                w.best_f0 = w.f0;
                uint64_t* dst = d_walker_best_f0_adj + static_cast<size_t>(wid) * MAX_N;
                for (int i = 0; i < n; ++i) dst[i] = w.adj[i];
            }
            if (cur_score < w.best_score) {
                w.best_score = cur_score;
            }
        } else {
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, b, d, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, c, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, c, d, true);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, b, true);
        }
    }

    w.rng = rng;
    walkers[wid] = w;

    atomicAdd(reinterpret_cast<unsigned long long*>(d_total_switches),
              static_cast<unsigned long long>(executed));
}

void recompute_stats_cpu(Walker& w, int n) {
    std::memset(w.t, 0, sizeof(w.t));
    std::memset(w.freq, 0, sizeof(w.freq));
    int sum_t = 0;
    for (int v = 0; v < n; ++v) {
        int s = 0;
        uint64_t m = w.adj[v];
        while (m) {
            int u = ctz64(m);
            m &= (m - 1ULL);
            s += popcnt64(w.adj[v] & w.adj[u]);
        }
        int tv = s / 2;
        w.t[v] = static_cast<uint16_t>(tv);
        w.freq[tv]++;
        sum_t += tv;
    }
    w.T = sum_t / 3;
    w.f0 = 0;
    w.f1 = 0;
    for (int k = 0; k < MAX_T; ++k) {
        int c = w.freq[k];
        w.f0 += c * (c - 1) / 2;
        if (k + 1 < MAX_T) w.f1 += c * w.freq[k + 1];
    }
}

bool verify_regular_and_stats_cpu(const Walker& w, int n, int r, const char* tag) {
    for (int v = 0; v < n; ++v) {
        if ((w.adj[v] >> v) & 1ULL) {
            std::cerr << tag << ": self-loop at " << v << "\n";
            return false;
        }
        int deg = popcnt64(w.adj[v]);
        if (deg != r) {
            std::cerr << tag << ": deg(" << v << ")=" << deg << " != " << r << "\n";
            return false;
        }
        for (int u = v + 1; u < n; ++u) {
            if (((w.adj[v] >> u) & 1ULL) != ((w.adj[u] >> v) & 1ULL)) {
                std::cerr << tag << ": asymmetric edge (" << v << "," << u << ")\n";
                return false;
            }
        }
    }
    Walker ref = w;
    recompute_stats_cpu(ref, n);
    for (int v = 0; v < n; ++v) {
        if (w.t[v] != ref.t[v]) {
            std::cerr << tag << ": t[" << v << "] mismatch gpu=" << w.t[v] << " ref=" << ref.t[v] << "\n";
            return false;
        }
    }
    if (w.T != ref.T || w.f0 != ref.f0 || w.f1 != ref.f1) {
        std::cerr << tag << ": summary mismatch gpu=(" << w.T << "," << w.f0 << "," << w.f1
                  << ") ref=(" << ref.T << "," << ref.f0 << "," << ref.f1 << ")\n";
        return false;
    }
    return true;
}

void init_bipartite_circulant(Walker& w, int n, int r) {
    std::memset(w.adj, 0, sizeof(w.adj));
    int half = n / 2;
    for (int i = 0; i < half; ++i) {
        for (int step = 0; step < r; ++step) {
            int j = half + ((i + step) % half);
            w.adj[i] |= (1ULL << j);
            w.adj[j] |= (1ULL << i);
        }
    }
}

void init_regular_circulant(Walker& w, int n, int r) {
    std::memset(w.adj, 0, sizeof(w.adj));
    int pairs = r / 2;
    for (int i = 0; i < n; ++i) {
        for (int s = 1; s <= pairs; ++s) {
            int j = (i + s) % n;
            w.adj[i] |= (1ULL << j);
            w.adj[j] |= (1ULL << i);
        }
        if (r % 2 == 1) {
            int j = (i + n / 2) % n;
            w.adj[i] |= (1ULL << j);
            w.adj[j] |= (1ULL << i);
        }
    }
}

void mix_walker_cpu(Walker& w, int n, int mix_steps, uint64_t& rng) {
    uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    for (int s = 0; s < mix_steps; ++s) {
        int a, b, c, d;
        if (!propose_2switch(w, n, full_mask, 0, rng, a, b, c, d)) continue;
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, b, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, c, d, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, a, c, true);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.T, b, d, true);
    }
}

void init_walker(Walker& w, int wid, int n, int r, int tcap) {
    std::memset(&w, 0, sizeof(Walker));
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(wid + 1) * 0xbf58476d1ce4e5b9ULL);
    if ((n % 2 == 0) && (n >= 2 * r) && (wid % 2 == 0)) {
        init_bipartite_circulant(w, n, r);
    } else {
        init_regular_circulant(w, n, r);
    }
    recompute_stats_cpu(w, n);
    int mix = 100 + static_cast<int>(xorshift64(rng) % 1500ULL);
    mix_walker_cpu(w, n, mix, rng);
    w.rng = rng;
    w.best_f0 = w.f0;
    w.best_valid_T = (w.f0 == 0) ? w.T : INT_MAX;
    w.best_score = compute_score(w.f0, w.f1, w.T, tcap, 2, 40);
}

int run_self_tests() {
    struct Case { int n; int r; };
    std::vector<Case> cases = {{20, 9}, {22, 9}, {38, 16}};
    const int walkers_per_case = 16;

    for (const auto& cs : cases) {
        std::vector<Walker> hw(walkers_per_case);
        for (int i = 0; i < walkers_per_case; ++i) {
            init_walker(hw[i], i, cs.n, cs.r, 9999);
            if (!verify_regular_and_stats_cpu(hw[i], cs.n, cs.r, "CPU-INIT")) return 1;
        }
        Walker* dw = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, walkers_per_case * sizeof(Walker)));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), walkers_per_case * sizeof(Walker), cudaMemcpyHostToDevice));
        test_switches_kernel<<<1, walkers_per_case>>>(dw, cs.n, 2000, walkers_per_case);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hw.data(), dw, walkers_per_case * sizeof(Walker), cudaMemcpyDeviceToHost));
        cudaFree(dw);

        for (int i = 0; i < walkers_per_case; ++i) {
            if (!verify_regular_and_stats_cpu(hw[i], cs.n, cs.r, "GPU-2000-SWITCHES")) return 1;
        }
    }
    std::cout << "ALL K3 GPU SELF-TESTS PASSED ((20,9), (22,9), (38,16) x 16 walkers x 2000 GPU 2-switches, 0 mismatches)\n";
    return 0;
}

void write_k3_json(const std::string& path, int n, int r, int T, int f0, const uint64_t* adj) {
    std::string tmp = path + ".tmp";
    std::ofstream out(tmp);
    if (!out) return;
    out << "{\n  \"n\": " << n << ",\n  \"r\": " << r << ",\n  \"T\": " << T
        << ",\n  \"f0\": " << f0 << ",\n  \"edges\": [";
    bool first = true;
    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
            if ((adj[u] >> v) & 1ULL) {
                if (!first) out << ", ";
                out << "[" << u << ", " << v << "]";
                first = false;
            }
        }
    }
    out << "]\n}\n";
    out.close();
    std::rename(tmp.c_str(), path.c_str());
}

int main(int argc, char** argv) {
    bool test_mode = false;
    int n = 22;
    int r = 9;
    int tcap = 98;
    int blocks = 128;
    int threads = 64;
    int time_sec = 45;
    std::string out_path = "best_k3.json";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--test") test_mode = true;
        else if (arg == "--n" && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (arg == "--r" && i + 1 < argc) r = std::atoi(argv[++i]);
        else if (arg == "--tcap" && i + 1 < argc) tcap = std::atoi(argv[++i]);
        else if (arg == "--blocks" && i + 1 < argc) blocks = std::atoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (arg == "--time" && i + 1 < argc) time_sec = std::atoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else { std::cerr << "Unknown arg: " << arg << "\n"; return 2; }
    }

    if (test_mode) return run_self_tests();

    if (n <= 4 || n > 63 || r < 5 || r >= n || (n * r) % 2 != 0 || blocks < 1 || threads < 1 || time_sec < 1) {
        std::cerr << "Invalid parameters\n";
        return 2;
    }

    int num_walkers = blocks * threads;
    std::cout << "Starting K3-Irregular GPU Solver (GB10 sm_121): (n=" << n << ", r=" << r
              << "), |E|=" << (n * r / 2) << ", tcap=" << tcap
              << ", walkers=" << num_walkers << " (" << blocks << "x" << threads
              << "), time=" << time_sec << "s, out=" << out_path << "\n";

    std::vector<Walker> hw(num_walkers);
    int best_f0 = INT_MAX;
    int best_f0_T = INT_MAX;
    int best_valid_T = INT_MAX;
    uint64_t best_f0_adj[MAX_N] = {0};
    uint64_t best_valid_adj[MAX_N] = {0};

    for (int i = 0; i < num_walkers; ++i) {
        init_walker(hw[i], i, n, r, tcap);
        if (hw[i].f0 < best_f0 || (hw[i].f0 == best_f0 && hw[i].T < best_f0_T)) {
            best_f0 = hw[i].f0;
            best_f0_T = hw[i].T;
            std::memcpy(best_f0_adj, hw[i].adj, sizeof(best_f0_adj));
        }
        if (hw[i].f0 == 0 && hw[i].T < best_valid_T) {
            best_valid_T = hw[i].T;
            std::memcpy(best_valid_adj, hw[i].adj, sizeof(best_valid_adj));
        }
    }
    if (best_valid_T < INT_MAX) {
        write_k3_json(out_path, n, r, best_valid_T, 0, best_valid_adj);
        if (tcap < 9000) tcap = std::min(tcap, best_valid_T - 1);
    } else {
        write_k3_json(out_path, n, r, best_f0_T, best_f0, best_f0_adj);
    }

    Walker* dw = nullptr;
    uint64_t* d_total_switches = nullptr;
    uint64_t* d_walker_best_valid_adj = nullptr;
    uint64_t* d_walker_best_f0_adj = nullptr;
    size_t adj_pool_bytes = static_cast<size_t>(num_walkers) * MAX_N * sizeof(uint64_t);

    std::vector<uint64_t> h_init_pool(static_cast<size_t>(num_walkers) * MAX_N);
    for (int i = 0; i < num_walkers; ++i) {
        std::memcpy(&h_init_pool[static_cast<size_t>(i) * MAX_N], hw[i].adj, MAX_N * sizeof(uint64_t));
    }

    CUDA_CHECK(cudaMalloc(&dw, num_walkers * sizeof(Walker)));
    CUDA_CHECK(cudaMalloc(&d_total_switches, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_walker_best_valid_adj, adj_pool_bytes));
    CUDA_CHECK(cudaMalloc(&d_walker_best_f0_adj, adj_pool_bytes));

    CUDA_CHECK(cudaMemcpy(dw, hw.data(), num_walkers * sizeof(Walker), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_total_switches, 0, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_walker_best_valid_adj, h_init_pool.data(), adj_pool_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_walker_best_f0_adj, h_init_pool.data(), adj_pool_bytes, cudaMemcpyHostToDevice));

    auto t_start = std::chrono::steady_clock::now();
    auto last_report = t_start;
    int switches_per_batch = 25000;
    int batch = 0;

    while (true) {
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (elapsed >= static_cast<double>(time_sec)) break;

        auto b0 = std::chrono::steady_clock::now();
        search_k3_kernel<<<blocks, threads>>>(dw, n, tcap, switches_per_batch, num_walkers,
                                              d_total_switches, d_walker_best_valid_adj,
                                              d_walker_best_f0_adj);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        double batch_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();

        // Adapt batch size so each launch stays ~0.2s - 0.8s
        if (batch == 0) {
            if (batch_dt < 0.12) switches_per_batch = std::min(150000, switches_per_batch * 3);
            else if (batch_dt > 1.2) switches_per_batch = std::max(5000, switches_per_batch / 2);
        }

        CUDA_CHECK(cudaMemcpy(hw.data(), dw, num_walkers * sizeof(Walker), cudaMemcpyDeviceToHost));

        bool updated = false;
        for (int i = 0; i < num_walkers; ++i) {
            if (hw[i].best_valid_T < best_valid_T) {
                Walker tmp;
                std::memset(&tmp, 0, sizeof(tmp));
                CUDA_CHECK(cudaMemcpy(tmp.adj,
                                      d_walker_best_valid_adj + static_cast<size_t>(i) * MAX_N,
                                      MAX_N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                recompute_stats_cpu(tmp, n);
                if (tmp.f0 == 0 && tmp.T < best_valid_T) {
                    best_valid_T = tmp.T;
                    std::memcpy(best_valid_adj, tmp.adj, sizeof(best_valid_adj));
                    best_f0 = 0;
                    updated = true;
                }
            }
            if (best_valid_T == INT_MAX && hw[i].best_f0 < best_f0) {
                Walker tmp;
                std::memset(&tmp, 0, sizeof(tmp));
                CUDA_CHECK(cudaMemcpy(tmp.adj,
                                      d_walker_best_f0_adj + static_cast<size_t>(i) * MAX_N,
                                      MAX_N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                recompute_stats_cpu(tmp, n);
                if (tmp.f0 < best_f0 || (tmp.f0 == best_f0 && tmp.T < best_f0_T)) {
                    best_f0 = tmp.f0;
                    best_f0_T = tmp.T;
                    std::memcpy(best_f0_adj, tmp.adj, sizeof(best_f0_adj));
                    updated = true;
                }
            }
        }
        if (updated) {
            if (best_valid_T < INT_MAX) {
                write_k3_json(out_path, n, r, best_valid_T, 0, best_valid_adj);
                if (tcap < 9000) tcap = std::min(tcap, best_valid_T - 1);
            } else {
                write_k3_json(out_path, n, r, best_f0_T, best_f0, best_f0_adj);
            }
        }

        // Pool injection every 4 batches into cold lanes (lane < 8)
        batch++;
        if (batch % 4 == 0) {
            const uint64_t* src_adj = (best_valid_T < INT_MAX) ? best_valid_adj : best_f0_adj;
            for (int blk = 0; blk < blocks; ++blk) {
                if ((blk & 1) == 0) {
                    int wid = blk * threads + (blk % 8);
                    std::memcpy(hw[wid].adj, src_adj, sizeof(hw[wid].adj));
                    recompute_stats_cpu(hw[wid], n);
                    uint64_t rstate = hw[wid].rng;
                    mix_walker_cpu(hw[wid], n, 2 + (blk % 5), rstate);
                    hw[wid].rng = rstate;
                }
            }
            CUDA_CHECK(cudaMemcpy(dw, hw.data(), num_walkers * sizeof(Walker), cudaMemcpyHostToDevice));
        }

        now = std::chrono::steady_clock::now();
        elapsed = std::chrono::duration<double>(now - t_start).count();
        if (std::chrono::duration<double>(now - last_report).count() >= 5.0 || updated) {
            last_report = now;
            uint64_t tot_sw = 0;
            CUDA_CHECK(cudaMemcpy(&tot_sw, d_total_switches, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            double mps = (tot_sw / 1e6) / std::max(elapsed, 1e-6);
            std::cout << std::fixed << std::setprecision(2)
                      << "[" << elapsed << "s] switches=" << tot_sw
                      << " (" << mps << " M/s)"
                      << " | best_f0=" << best_f0
                      << " | best_valid_T=" << (best_valid_T < INT_MAX ? std::to_string(best_valid_T) : "none")
                      << " | tcap=" << tcap << "\n" << std::flush;
        }
    }

    uint64_t tot_sw = 0;
    CUDA_CHECK(cudaMemcpy(&tot_sw, d_total_switches, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << std::fixed << std::setprecision(2)
              << "Finished in " << total_sec << "s | total_switches=" << tot_sw
              << " (" << (tot_sw / 1e6) / std::max(total_sec, 1e-6) << " M/s)"
              << " | best_f0=" << best_f0
              << " | best_valid_T=" << (best_valid_T < INT_MAX ? std::to_string(best_valid_T) : "none")
              << "\n";

    cudaFree(dw);
    cudaFree(d_total_switches);
    cudaFree(d_walker_best_valid_adj);
    cudaFree(d_walker_best_f0_adj);
    return 0;
}
