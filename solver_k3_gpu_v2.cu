// Excavadora GPU v2 (NVIDIA Blackwell GB10 sm_121) for Regular K3-Irregular Graphs
// Upgrades over v1:
//  - In-block Parallel Tempering (Replica Exchange across 64 temperature ranks: 0.5..250.0)
//  - O(1) incremental f0, f1, and f2 proximity tracking
//  - Smart low-T initializations (lightly-mixed bipartite, triangle-reduced circulant, --init)
//  - Staggered & adaptive T_cap ratcheting + Host Exact Elite Polish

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
#include <sstream>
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
constexpr int MAX_T = 320;
constexpr int BLOCK_THREADS = 64;

struct alignas(16) Walker {
    uint64_t adj[MAX_N];
    uint16_t t[MAX_N];
    uint8_t freq[MAX_T];
    int f0;
    int f1;
    int f2;
    int T;
    int best_f0;
    int best_valid_T;
    int best_f0_T;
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

__device__ __host__ inline void freq_dec(uint8_t* freq, int x, int& f0, int& f1, int& f2) {
    int c = --freq[x];
    f0 -= c;
    int s1 = (x > 0 ? freq[x - 1] : 0) + (x + 1 < MAX_T ? freq[x + 1] : 0);
    int s2 = (x > 1 ? freq[x - 2] : 0) + (x + 2 < MAX_T ? freq[x + 2] : 0);
    f1 -= s1;
    f2 -= s2;
}

__device__ __host__ inline void freq_inc(uint8_t* freq, int x, int& f0, int& f1, int& f2) {
    int c = freq[x];
    f0 += c;
    int s1 = (x > 0 ? freq[x - 1] : 0) + (x + 1 < MAX_T ? freq[x + 1] : 0);
    int s2 = (x > 1 ? freq[x - 2] : 0) + (x + 2 < MAX_T ? freq[x + 2] : 0);
    f1 += s1;
    f2 += s2;
    freq[x] = static_cast<uint8_t>(c + 1);
}

__device__ __host__ inline void edit_edge(uint64_t* adj, uint16_t* t, uint8_t* freq,
                                          int& f0, int& f1, int& f2, int& T,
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
    freq_dec(freq, old_x, f0, f1, f2);
    t[x] = static_cast<uint16_t>(new_x);
    freq_inc(freq, new_x, f0, f1, f2);

    int old_y = t[y];
    int new_y = old_y + d_xy;
    freq_dec(freq, old_y, f0, f1, f2);
    t[y] = static_cast<uint16_t>(new_y);
    freq_inc(freq, new_y, f0, f1, f2);

    int dw = add ? 1 : -1;
    uint64_t m = W;
    while (m) {
        int w = ctz64(m);
        m &= (m - 1ULL);
        int old_w = t[w];
        int new_w = old_w + dw;
        freq_dec(freq, old_w, f0, f1, f2);
        t[w] = static_cast<uint16_t>(new_w);
        freq_inc(freq, new_w, f0, f1, f2);
    }
}

__device__ __host__ inline int compute_score(int f0, int f1, int f2, int T,
                                             int block_tcap, int w1, int w2, int wT) {
    int excess = (T > block_tcap) ? (T - block_tcap) : 0;
    return 100 * f0 + w1 * f1 + w2 * f2 + wT * excess;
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

__global__ void test_switches_v2_kernel(Walker* walkers, int n, int switches, int num_walkers) {
    int wid = blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= num_walkers) return;

    Walker w = walkers[wid];
    uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    uint64_t rng = w.rng;

    for (int s = 0; s < switches; ++s) {
        int a, b, c, d;
        if (!propose_2switch(w, n, full_mask, 50, rng, a, b, c, d)) continue;
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, true);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, true);

        if ((s & 1) == 1) {
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, true);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, true);
        }
    }
    w.rng = rng;
    walkers[wid] = w;
}

__global__ void search_k3_pt_kernel(Walker* walkers, int n, int base_tcap,
                                      int outer_rounds, int inner_switches,
                                      int num_walkers, uint64_t* d_total_switches,
                                      uint64_t* d_walker_best_valid_adj,
                                      uint64_t* d_walker_best_f0_adj) {
    int wid = blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= num_walkers) return;

    int lane = threadIdx.x;  // 0..63

    __shared__ float s_inv_temp[BLOCK_THREADS];
    __shared__ int s_lane_of_rank[BLOCK_THREADS];
    __shared__ int s_rank_of_lane[BLOCK_THREADS];
    __shared__ int s_scores[BLOCK_THREADS];
    __shared__ uint64_t s_pt_rng;

    // Temperature ladder: 0.5 .. 250.0 matched to W0 = 100
    float temp = 0.5f * powf(500.0f, static_cast<float>(lane) / static_cast<float>(BLOCK_THREADS - 1));
    s_inv_temp[lane] = 1.0f / temp;
    s_lane_of_rank[lane] = lane;
    s_rank_of_lane[lane] = lane;
    if (lane == 0) {
        s_pt_rng = 0xD1B54A32D192ED03ULL ^ (static_cast<uint64_t>(blockIdx.x + 1) * 0x94D049BB133111EBULL);
    }
    __syncthreads();

    // Identical objective within each block for detailed-balance Replica Exchange
    const int tcap_offsets[6] = {0, 0, 1, 2, 4, 8};
    int block_tcap = (base_tcap >= 9000) ? 9999 : (base_tcap + tcap_offsets[blockIdx.x % 6]);
    int strat = blockIdx.x & 3;
    int w1 = (strat == 0) ? 0 : ((strat == 1) ? 2 : ((strat == 2) ? 4 : 6));
    int w2 = (strat == 0) ? 0 : ((strat == 1) ? 1 : ((strat == 2) ? 2 : 3));
    int wT = (base_tcap >= 9000) ? 0 : ((strat == 0) ? 25 : ((strat == 1) ? 45 : ((strat == 2) ? 70 : 110)));
    int conflict_pct = (strat == 0) ? 40 : ((strat == 1) ? 55 : ((strat == 2) ? 70 : 30));

    Walker w = walkers[wid];
    uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    uint64_t rng = w.rng;
    int cur_score = compute_score(w.f0, w.f1, w.f2, w.T, block_tcap, w1, w2, wT);
    uint64_t executed = 0;

    for (int rnd = 0; rnd < outer_rounds; ++rnd) {
        float inv_temp = s_inv_temp[s_rank_of_lane[lane]];

        for (int s = 0; s < inner_switches; ++s) {
            int a, b, c, d;
            if (!propose_2switch(w, n, full_mask, conflict_pct, rng, a, b, c, d)) continue;
            executed++;

            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, true);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, true);

            int new_score = compute_score(w.f0, w.f1, w.f2, w.T, block_tcap, w1, w2, wT);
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
                if (w.f0 < w.best_f0 || (w.f0 == w.best_f0 && w.T < w.best_f0_T)) {
                    w.best_f0 = w.f0;
                    w.best_f0_T = w.T;
                    uint64_t* dst = d_walker_best_f0_adj + static_cast<size_t>(wid) * MAX_N;
                    for (int i = 0; i < n; ++i) dst[i] = w.adj[i];
                }
            } else {
                edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, false);
                edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, false);
                edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, true);
                edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, true);
            }
        }

        // Replica Exchange (even-odd adjacent rank swaps)
        s_scores[lane] = cur_score;
        __syncthreads();

        if (lane == 0) {
            int start_r = rnd & 1;
            for (int r = start_r; r + 1 < BLOCK_THREADS; r += 2) {
                int li = s_lane_of_rank[r];
                int lj = s_lane_of_rank[r + 1];
                float log_acc = static_cast<float>(s_scores[li] - s_scores[lj]) *
                                (s_inv_temp[r] - s_inv_temp[r + 1]);
                bool do_swap = (log_acc >= 0.0f);
                if (!do_swap) {
                    float u = static_cast<float>(xorshift64(s_pt_rng) & 0xFFFFFFULL) / 16777216.0f;
                    if (u < expf(log_acc)) do_swap = true;
                }
                if (do_swap) {
                    s_lane_of_rank[r] = lj;
                    s_lane_of_rank[r + 1] = li;
                    s_rank_of_lane[li] = r + 1;
                    s_rank_of_lane[lj] = r;
                }
            }
        }
        __syncthreads();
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
    w.f2 = 0;
    for (int k = 0; k < MAX_T; ++k) {
        int c = w.freq[k];
        w.f0 += c * (c - 1) / 2;
        if (k + 1 < MAX_T) w.f1 += c * w.freq[k + 1];
        if (k + 2 < MAX_T) w.f2 += c * w.freq[k + 2];
    }
}

bool verify_regular_and_stats_cpu(const Walker& w, int n, int r, const char* tag) {
    for (int v = 0; v < n; ++v) {
        if ((w.adj[v] >> v) & 1ULL) {
            std::cerr << tag << ": self-loop at " << v << "\n";
            return false;
        }
        if (popcnt64(w.adj[v]) != r) {
            std::cerr << tag << ": deg(" << v << ") != " << r << "\n";
            return false;
        }
        for (int u = v + 1; u < n; ++u) {
            if (((w.adj[v] >> u) & 1ULL) != ((w.adj[u] >> v) & 1ULL)) {
                std::cerr << tag << ": asymmetric edge\n";
                return false;
            }
        }
    }
    Walker ref = w;
    recompute_stats_cpu(ref, n);
    for (int v = 0; v < n; ++v) {
        if (w.t[v] != ref.t[v]) {
            std::cerr << tag << ": t[" << v << "] mismatch\n";
            return false;
        }
    }
    if (w.T != ref.T || w.f0 != ref.f0 || w.f1 != ref.f1 || w.f2 != ref.f2) {
        std::cerr << tag << ": summary mismatch gpu=(" << w.T << "," << w.f0 << "," << w.f1 << "," << w.f2
                  << ") ref=(" << ref.T << "," << ref.f0 << "," << ref.f1 << "," << ref.f2 << ")\n";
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
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, true);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, true);
    }
}

void triangle_reduce_cpu(Walker& w, int n, int target_T, int max_steps, uint64_t& rng) {
    uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    for (int s = 0; s < max_steps && w.T > target_T; ++s) {
        int a, b, c, d;
        if (!propose_2switch(w, n, full_mask, 0, rng, a, b, c, d)) continue;
        int prev_T = w.T;
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, false);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, true);
        edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, true);
        if (w.T > prev_T) {
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, false);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, true);
            edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, true);
        }
    }
}

bool load_init_k3_json(const std::string& path, int expected_n, int expected_r, uint64_t* out_adj) {
    std::ifstream in(path);
    if (!in) return false;
    std::stringstream buf;
    buf << in.rdbuf();
    std::string s = buf.str();

    std::memset(out_adj, 0, sizeof(uint64_t) * MAX_N);
    auto pos_edges = s.find("\"edges\"");
    if (pos_edges == std::string::npos) return false;
    auto lb = s.find('[', pos_edges);
    if (lb == std::string::npos) return false;

    size_t i = lb + 1;
    int depth = 1;
    std::vector<int> nums;
    while (i < s.size() && depth > 0) {
        char c = s[i];
        if (c == '[') { depth++; i++; }
        else if (c == ']') {
            depth--;
            if (depth == 1 && nums.size() == 2) {
                int u = nums[0], v = nums[1];
                if (u >= 0 && v >= 0 && u < expected_n && v < expected_n && u != v) {
                    out_adj[u] |= (1ULL << v);
                    out_adj[v] |= (1ULL << u);
                }
                nums.clear();
            }
            i++;
        } else if (c >= '0' && c <= '9') {
            int val = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
                val = val * 10 + (s[i] - '0');
                i++;
            }
            nums.push_back(val);
        } else {
            i++;
        }
    }
    for (int v = 0; v < expected_n; ++v) {
        if (popcnt64(out_adj[v]) != expected_r) return false;
    }
    return true;
}

void init_walker_v2(Walker& w, int wid, int n, int r, int tcap,
                    bool has_init, const uint64_t* init_adj) {
    std::memset(&w, 0, sizeof(Walker));
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(wid + 1) * 0xbf58476d1ce4e5b9ULL);

    int bucket = wid % 20;
    if (has_init && bucket < 5) {
        std::memcpy(w.adj, init_adj, sizeof(w.adj));
        recompute_stats_cpu(w, n);
        if (wid > 0) {
            mix_walker_cpu(w, n, 2 + (wid % 9), rng);
        }
    } else if ((n % 2 == 0) && (n >= 2 * r) && (bucket < 14)) {
        // Lightly mixed bipartite circulant (stays in low-T regime!)
        init_bipartite_circulant(w, n, r);
        recompute_stats_cpu(w, n);
        int mix = 15 + static_cast<int>(xorshift64(rng) % 75ULL);
        mix_walker_cpu(w, n, mix, rng);
    } else if (bucket < 18) {
        init_regular_circulant(w, n, r);
        recompute_stats_cpu(w, n);
        mix_walker_cpu(w, n, 200 + static_cast<int>(xorshift64(rng) % 400ULL), rng);
        if (tcap < 9000) {
            triangle_reduce_cpu(w, n, tcap + 25, 1500, rng);
        }
    } else {
        init_regular_circulant(w, n, r);
        recompute_stats_cpu(w, n);
        mix_walker_cpu(w, n, 400 + static_cast<int>(xorshift64(rng) % 1000ULL), rng);
    }

    w.rng = rng;
    w.best_f0 = w.f0;
    w.best_f0_T = w.T;
    w.best_valid_T = (w.f0 == 0) ? w.T : INT_MAX;
}

// Exhaustive / capped 1-switch polish on host around colliding or valid elites
bool exact_polish_cpu(uint64_t* adj, int n, int target_T_limit, int& out_T, int& out_f0) {
    Walker w;
    std::memset(&w, 0, sizeof(w));
    std::memcpy(w.adj, adj, sizeof(w.adj));
    recompute_stats_cpu(w, n);

    uint64_t full_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    bool improved = false;
    int checks = 0;
    const int max_checks = 25000;

    std::vector<int> a_order;
    if (w.f0 > 0) {
        for (int v = 0; v < n; ++v) {
            if (w.freq[w.t[v]] > 1) a_order.push_back(v);
        }
    }
    for (int v = 0; v < n; ++v) {
        if (std::find(a_order.begin(), a_order.end(), v) == a_order.end()) {
            a_order.push_back(v);
        }
    }

    for (int a : a_order) {
        if (checks >= max_checks) break;
        uint64_t mb = w.adj[a];
        while (mb && checks < max_checks) {
            int b = ctz64(mb);
            mb &= (mb - 1ULL);
            uint64_t non_a = full_mask ^ w.adj[a] ^ (1ULL << a);
            uint64_t mc = non_a;
            while (mc && checks < max_checks) {
                int c = ctz64(mc);
                mc &= (mc - 1ULL);
                uint64_t cand_d = w.adj[c] & (full_mask ^ w.adj[b] ^ (1ULL << b) ^ (1ULL << a) ^ (1ULL << c));
                while (cand_d && checks < max_checks) {
                    int d = ctz64(cand_d);
                    cand_d &= (cand_d - 1ULL);
                    checks++;

                    int prev_f0 = w.f0;
                    int prev_T = w.T;
                    edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, false);
                    edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, false);
                    edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, true);
                    edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, true);

                    bool better = false;
                    if (w.f0 == 0 && w.T <= target_T_limit &&
                        (prev_f0 > 0 || w.T < prev_T)) {
                        better = true;
                    }
                    if (better) {
                        std::memcpy(adj, w.adj, sizeof(w.adj));
                        out_T = w.T;
                        out_f0 = w.f0;
                        return true;
                    }

                    edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, b, d, false);
                    edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, c, false);
                    edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, c, d, true);
                    edit_edge(w.adj, w.t, w.freq, w.f0, w.f1, w.f2, w.T, a, b, true);
                }
            }
        }
    }
    out_T = w.T;
    out_f0 = w.f0;
    return improved;
}

int run_self_tests() {
    struct Case { int n; int r; };
    std::vector<Case> cases = {{22, 9}, {24, 9}, {38, 16}};
    const int walkers_per_case = 16;

    for (const auto& cs : cases) {
        std::vector<Walker> hw(walkers_per_case);
        for (int i = 0; i < walkers_per_case; ++i) {
            init_walker_v2(hw[i], i, cs.n, cs.r, 9999, false, nullptr);
            if (!verify_regular_and_stats_cpu(hw[i], cs.n, cs.r, "CPU-INIT-V2")) return 1;
        }
        Walker* dw = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, walkers_per_case * sizeof(Walker)));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), walkers_per_case * sizeof(Walker), cudaMemcpyHostToDevice));
        test_switches_v2_kernel<<<1, walkers_per_case>>>(dw, cs.n, 2000, walkers_per_case);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hw.data(), dw, walkers_per_case * sizeof(Walker), cudaMemcpyDeviceToHost));
        cudaFree(dw);

        for (int i = 0; i < walkers_per_case; ++i) {
            if (!verify_regular_and_stats_cpu(hw[i], cs.n, cs.r, "GPU-2000-V2")) return 1;
        }
    }
    std::cout << "ALL K3 GPU v2 SELF-TESTS PASSED ((22,9), (24,9), (38,16) x 16 walkers x 2000 GPU 2-switches, 0 mismatches)\n";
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
    int n = 24;
    int r = 9;
    int tcap = 99;
    int blocks = 128;
    int threads = 64;
    int time_sec = 60;
    std::string out_path = "v2_k3.json";
    std::string init_path;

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
        else if (arg == "--init" && i + 1 < argc) init_path = argv[++i];
        else { std::cerr << "Unknown arg: " << arg << "\n"; return 2; }
    }

    if (test_mode) return run_self_tests();

    if (n <= 4 || n > 63 || r < 5 || r >= n || (n * r) % 2 != 0 || blocks < 1 || threads != BLOCK_THREADS || time_sec < 1) {
        std::cerr << "Invalid parameters (requires --threads 64)\n";
        return 2;
    }

    uint64_t init_adj[MAX_N] = {0};
    bool has_init = false;
    if (!init_path.empty()) {
        has_init = load_init_k3_json(init_path, n, r, init_adj);
        if (has_init) std::cout << "Loaded --init seed from " << init_path << "\n";
        else std::cerr << "Warning: failed to load --init " << init_path << "\n";
    }

    int num_walkers = blocks * threads;
    std::cout << "Starting K3-Irregular GPU v2 (Parallel Tempering + Polish): (n=" << n << ", r=" << r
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
        init_walker_v2(hw[i], i, n, r, tcap, has_init, init_adj);
        if (hw[i].f0 == 0 && hw[i].T < best_valid_T) {
            best_valid_T = hw[i].T;
            std::memcpy(best_valid_adj, hw[i].adj, sizeof(best_valid_adj));
            best_f0 = 0;
        }
        if (best_valid_T == INT_MAX &&
            (hw[i].f0 < best_f0 || (hw[i].f0 == best_f0 && hw[i].T < best_f0_T))) {
            best_f0 = hw[i].f0;
            best_f0_T = hw[i].T;
            std::memcpy(best_f0_adj, hw[i].adj, sizeof(best_f0_adj));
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
    int outer_rounds = 40;
    const int inner_switches = 500;
    int batch = 0;

    while (true) {
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (elapsed >= static_cast<double>(time_sec)) break;

        auto b0 = std::chrono::steady_clock::now();
        search_k3_pt_kernel<<<blocks, threads>>>(dw, n, tcap, outer_rounds, inner_switches,
                                                 num_walkers, d_total_switches,
                                                 d_walker_best_valid_adj, d_walker_best_f0_adj);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        double batch_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();

        if (batch == 0) {
            if (batch_dt < 0.15) outer_rounds = std::min(160, outer_rounds * 2);
            else if (batch_dt > 1.0) outer_rounds = std::max(10, outer_rounds / 2);
        }

        CUDA_CHECK(cudaMemcpy(hw.data(), dw, num_walkers * sizeof(Walker), cudaMemcpyDeviceToHost));

        bool updated = false;
        std::vector<int> f01_elites;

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
            if (hw[i].f0 == 1 && hw[i].T <= (tcap < 9000 ? tcap + 2 : 9999) && f01_elites.size() < 4) {
                f01_elites.push_back(i);
            }
            if (best_valid_T == INT_MAX &&
                (hw[i].best_f0 < best_f0 || (hw[i].best_f0 == best_f0 && hw[i].best_f0_T < best_f0_T))) {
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

        // Exact host polish on best valid graph and up to 4 f0==1 low-T elites
        if (best_valid_T < INT_MAX) {
            int pT = 0, pf0 = 0;
            while (exact_polish_cpu(best_valid_adj, n, best_valid_T - 1, pT, pf0)) {
                if (pf0 == 0 && pT < best_valid_T) {
                    best_valid_T = pT;
                    updated = true;
                } else break;
            }
        }
        int polish_target = (best_valid_T < INT_MAX) ? (best_valid_T - 1) : (tcap < 9000 ? tcap : 9999);
        for (int idx : f01_elites) {
            uint64_t cand[MAX_N];
            std::memcpy(cand, hw[idx].adj, sizeof(cand));
            int pT = 0, pf0 = 0;
            if (exact_polish_cpu(cand, n, polish_target, pT, pf0)) {
                if (pf0 == 0 && pT < best_valid_T) {
                    best_valid_T = pT;
                    std::memcpy(best_valid_adj, cand, sizeof(best_valid_adj));
                    best_f0 = 0;
                    updated = true;
                    polish_target = best_valid_T - 1;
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

        // Pool injection into selected blocks every 4 batches
        batch++;
        if (batch % 4 == 0) {
            const uint64_t* src_adj = (best_valid_T < INT_MAX) ? best_valid_adj : best_f0_adj;
            for (int blk = 0; blk < blocks; blk += 4) {
                int wid = blk * threads + (blk % 4);
                std::memcpy(hw[wid].adj, src_adj, sizeof(hw[wid].adj));
                recompute_stats_cpu(hw[wid], n);
                uint64_t rstate = hw[wid].rng;
                mix_walker_cpu(hw[wid], n, 2 + (blk % 6), rstate);
                hw[wid].rng = rstate;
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
