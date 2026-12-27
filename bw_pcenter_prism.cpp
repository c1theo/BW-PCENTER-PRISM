// BW-PCENTER-PRISM: Clean-Room Native C++20/OpenMP Solver for the Vertex p-Center Problem.
// Fuses:
//   (1) Exact Parallel Dijkstra APSP (GRAPH) / Exact TSPLIB EUC_2D Distance Construction;
//   (2) Exact Bitset Parametric Dominating-Set Kernelization (Unit-Demand Forcing + Row/Column Dominance);
//   (3) Exact Disjoint-Ball Independent-Set Packing Lower Bounds & MRV Branch-and-Bound Certification;
//   (4) O(1)-Incremental Dynamic Vertex-Weighting Tabu Search (VWTS) on Reduced Parametric Kernels;
//   (5) Cooperative 8-Island OpenMP Parametric Search & Elite Center-Set Path-Relinking.
// Zero external libraries. Strictly blind CLI: reads ONLY GRAPH/EUC2D, n, p, and edges/coordinates.
// Build: g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror -o bw_pcenter_prism.exe bw_pcenter_prism.cpp

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <queue>
#include <random>
#include <string>
#include <vector>

namespace {

struct PCenterInstance {
    std::string metric = "GRAPH";
    int n = 0;
    int p = 0;
    std::vector<int> D;           // n * n exact integer distance matrix
    std::vector<int> uniq_dists;  // sorted distinct distance values

    inline int dist(int u, int v) const { return D[static_cast<size_t>(u) * n + v]; }

    void build_unique_dists() {
        uniq_dists = D;
        std::sort(uniq_dists.begin(), uniq_dists.end());
        uniq_dists.erase(std::unique(uniq_dists.begin(), uniq_dists.end()), uniq_dists.end());
    }

    int eval_radius(const std::vector<int>& centers) const {
        int max_d = 0;
        for (int v = 0; v < n; ++v) {
            int best = std::numeric_limits<int>::max();
            const size_t row = static_cast<size_t>(v) * n;
            for (int c : centers) {
                int d = D[row + c];
                if (d < best) best = d;
            }
            if (best > max_d) max_d = best;
        }
        return max_d;
    }

    int prev_dist_value(int r) const {
        auto it = std::lower_bound(uniq_dists.begin(), uniq_dists.end(), r);
        if (it == uniq_dists.begin()) return -1;
        return *(--it);
    }

    int next_dist_value(int r) const {
        auto it = std::upper_bound(uniq_dists.begin(), uniq_dists.end(), r);
        if (it == uniq_dists.end()) return r;
        return *it;
    }
};

struct Telemetry {
    uint64_t kernel_calls = 0;
    uint64_t kernel_solved = 0;
    uint64_t kernel_infeasible = 0;
    uint64_t bnb_nodes = 0;
    uint64_t bnb_proven_infeas = 0;
    uint64_t vwts_iters = 0;
    uint64_t vwts_hits = 0;
    uint64_t swap_moves = 0;
    uint64_t pr_restarts = 0;
    int proven_lb = 0;
};

bool load_instance(const std::string& path, PCenterInstance& inst) {
    std::ifstream in(path);
    if (!in) return false;
    in >> inst.metric;
    if (inst.metric == "GRAPH") {
        int m_edges = 0;
        in >> inst.n >> m_edges >> inst.p;
        const int INF = 1000000000;
        // Canonical Beasley OR-Library rule: if duplicate edges appear, the LAST edge overwrites earlier ones
        std::vector<int> edge_w(static_cast<size_t>(inst.n) * inst.n, INF);
        for (int e = 0; e < m_edges; ++e) {
            int u, v, w;
            in >> u >> v >> w;
            edge_w[static_cast<size_t>(u) * inst.n + v] = w;
            edge_w[static_cast<size_t>(v) * inst.n + u] = w;
        }
        std::vector<std::vector<std::pair<int, int>>> adj(inst.n);
        for (int u = 0; u < inst.n; ++u) {
            const size_t row = static_cast<size_t>(u) * inst.n;
            for (int v = u + 1; v < inst.n; ++v) {
                int w = edge_w[row + v];
                if (w < INF) {
                    adj[u].push_back({v, w});
                    adj[v].push_back({u, w});
                }
            }
        }
        inst.D.assign(static_cast<size_t>(inst.n) * inst.n, INF);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int s = 0; s < inst.n; ++s) {
            std::vector<int> d(inst.n, INF);
            using P = std::pair<int, int>;
            std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
            d[s] = 0;
            pq.push({0, s});
            while (!pq.empty()) {
                auto [du, u] = pq.top();
                pq.pop();
                if (du > d[u]) continue;
                for (const auto& [v, w] : adj[u]) {
                    if (du + w < d[v]) {
                        d[v] = du + w;
                        pq.push({d[v], v});
                    }
                }
            }
            const size_t row = static_cast<size_t>(s) * inst.n;
            for (int t = 0; t < inst.n; ++t) inst.D[row + t] = d[t];
        }
    } else if (inst.metric == "EUC2D") {
        in >> inst.n >> inst.p;
        std::vector<double> xs(inst.n), ys(inst.n);
        for (int i = 0; i < inst.n; ++i) in >> xs[i] >> ys[i];
        inst.D.assign(static_cast<size_t>(inst.n) * inst.n, 0);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < inst.n; ++i) {
            const size_t row = static_cast<size_t>(i) * inst.n;
            for (int j = 0; j < inst.n; ++j) {
                if (i == j) { inst.D[row + j] = 0; continue; }
                double dx = xs[i] - xs[j];
                double dy = ys[i] - ys[j];
                inst.D[row + j] = static_cast<int>(std::floor(std::hypot(dx, dy) + 0.5));
            }
        }
    } else {
        return false;
    }
    inst.build_unique_dists();
    return true;
}

// Pad any feasible cover with < p centers to exact p distinct centers in [0, n-1]
std::vector<int> pad_centers(const PCenterInstance& inst, std::vector<int> centers) {
    std::vector<uint8_t> used(inst.n, 0);
    std::vector<int> out;
    out.reserve(inst.p);
    for (int c : centers) {
        if (c >= 0 && c < inst.n && !used[c]) {
            used[c] = 1;
            out.push_back(c);
            if (static_cast<int>(out.size()) == inst.p) break;
        }
    }
    for (int v = 0; v < inst.n && static_cast<int>(out.size()) < inst.p; ++v) {
        if (!used[v]) {
            used[v] = 1;
            out.push_back(v);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// ============================================================================
// Arm 1: Gonzalez (1985) Farthest-First 2-Approximation Greedy
// ============================================================================
std::vector<int> run_gonzalez_single(const PCenterInstance& inst, int start_v) {
    const int n = inst.n, p = inst.p;
    std::vector<int> centers;
    centers.reserve(p);
    std::vector<int> min_d(n, std::numeric_limits<int>::max());
    std::vector<uint8_t> used(n, 0);

    int cur = start_v;
    for (int k = 0; k < p; ++k) {
        centers.push_back(cur);
        used[cur] = 1;
        const size_t row = static_cast<size_t>(cur) * n;
        int far_v = -1, far_d = -1;
        for (int v = 0; v < n; ++v) {
            int d = inst.D[row + v];
            if (d < min_d[v]) min_d[v] = d;
            if (!used[v] && min_d[v] > far_d) {
                far_d = min_d[v];
                far_v = v;
            }
        }
        cur = (far_v >= 0) ? far_v : 0;
    }
    std::sort(centers.begin(), centers.end());
    return centers;
}

std::vector<int> run_arm1_gonzalez_greedy(const PCenterInstance& inst, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int> best = run_gonzalez_single(inst, static_cast<int>(rng() % inst.n));
    int best_r = inst.eval_radius(best);
    for (int t = 0; t < 4; ++t) {
        auto cand = run_gonzalez_single(inst, static_cast<int>(rng() % inst.n));
        int r = inst.eval_radius(cand);
        if (r < best_r) { best_r = r; best = std::move(cand); }
    }
    return best;
}

// ============================================================================
// Arm 2: Bottleneck 1-Swap Steepest-Descent Local Search
// ============================================================================
std::vector<int> run_arm2_bottleneck_1swap_ls(const PCenterInstance& inst, uint64_t seed, Telemetry& tel) {
    std::vector<int> centers = run_arm1_gonzalez_greedy(inst, seed);
    const int n = inst.n, p = inst.p;
    std::vector<uint8_t> in_S(n, 0);
    for (int c : centers) in_S[c] = 1;

    // Maintain closest & second-closest center per vertex for fast O(n) 1-swap evaluation
    std::vector<int> d1(n), d2(n), c1(n);
    auto recompute = [&]() {
        for (int v = 0; v < n; ++v) {
            int b1 = std::numeric_limits<int>::max(), b2 = std::numeric_limits<int>::max();
            int bc1 = -1;
            const size_t row = static_cast<size_t>(v) * n;
            for (int c : centers) {
                int d = inst.D[row + c];
                if (d < b1) { b2 = b1; b1 = d; bc1 = c; }
                else if (d < b2) { b2 = d; }
            }
            d1[v] = b1; d2[v] = b2; c1[v] = bc1;
        }
    };
    recompute();

    for (int step = 0; step < 300; ++step) {
        int cur_r = 0, b_v = 0, cur_cnt = 0;
        for (int v = 0; v < n; ++v) {
            if (d1[v] > cur_r) { cur_r = d1[v]; b_v = v; cur_cnt = 1; }
            else if (d1[v] == cur_r) { cur_cnt++; }
        }
        // Only candidates strictly closer than cur_r to bottleneck vertex b_v can reduce cur_r!
        std::vector<int> cands;
        const size_t brow = static_cast<size_t>(b_v) * n;
        for (int f = 0; f < n; ++f) {
            if (!in_S[f] && inst.D[brow + f] < cur_r) cands.push_back(f);
        }
        int best_add = -1, best_rem_idx = -1;
        int best_r = cur_r, best_cnt = cur_cnt;

        for (int add : cands) {
            const size_t arow = static_cast<size_t>(add) * n;
            for (int ri = 0; ri < p; ++ri) {
                int rem = centers[ri];
                int nr = 0, ncnt = 0;
                for (int v = 0; v < n; ++v) {
                    int base_d = (c1[v] == rem) ? d2[v] : d1[v];
                    int dv = std::min(base_d, inst.D[arow + v]);
                    if (dv > nr) {
                        nr = dv; ncnt = 1;
                        if (nr > best_r) break;
                    } else if (dv == nr) {
                        ncnt++;
                    }
                }
                if (nr < best_r || (nr == best_r && ncnt < best_cnt)) {
                    best_r = nr; best_cnt = ncnt; best_add = add; best_rem_idx = ri;
                }
            }
        }
        if (best_add < 0) break;
        in_S[centers[best_rem_idx]] = 0;
        centers[best_rem_idx] = best_add;
        in_S[best_add] = 1;
        tel.swap_moves++;
        recompute();
    }
    std::sort(centers.begin(), centers.end());
    return centers;
}

// ============================================================================
// Exact Bitset Parametric Dominating-Set Kernel for Candidate Radius R
// ============================================================================
struct Kernel {
    int status = 0; // 0 = active reduced kernel, 1 = solved feasible, -1 = proven infeasible
    int R = 0;
    int p_rem = 0;
    int n_dem = 0;
    int n_fac = 0;
    std::vector<int> forced_centers;
    std::vector<int> dem_orig; // kernel demand id -> original vertex id
    std::vector<int> fac_orig; // kernel facility id -> original vertex id
    std::vector<std::vector<int>> dem_facs; // kernel demand -> list of covering kernel facilities
    std::vector<std::vector<int>> fac_dems; // kernel facility -> list of covered kernel demands
};

Kernel build_reduced_kernel(const PCenterInstance& inst, int R, bool apply_dominance, Telemetry& tel) {
    tel.kernel_calls++;
    const int n = inst.n;
    const int W = (n + 63) / 64;
    Kernel K;
    K.R = R;
    K.p_rem = inst.p;

    // Bitsets: dem_bits[u] = facilities covering u; fac_bits[f] = demands covered by f
    std::vector<uint64_t> dem_bits(static_cast<size_t>(n) * W, 0ULL);
    std::vector<uint64_t> fac_bits(static_cast<size_t>(n) * W, 0ULL);
    std::vector<int> dem_deg(n, 0);
    std::vector<int> fac_deg(n, 0);
    std::vector<uint8_t> act_dem(n, 1);
    std::vector<uint8_t> act_fac(n, 1);

    for (int u = 0; u < n; ++u) {
        const size_t drow = static_cast<size_t>(u) * n;
        const size_t brow = static_cast<size_t>(u) * W;
        int deg = 0;
        for (int f = 0; f < n; ++f) {
            if (inst.D[drow + f] <= R) {
                dem_bits[brow + (f >> 6)] |= (1ULL << (f & 63));
                deg++;
            }
        }
        dem_deg[u] = deg;
        fac_deg[u] = deg;
    }
    // Since D is symmetric, initial fac_bits == dem_bits!
    fac_bits = dem_bits;

    int rem_dems = n;
    int rem_facs = n;

    auto deactivate_dem = [&](int u) {
        if (!act_dem[u]) return;
        act_dem[u] = 0;
        rem_dems--;
        const int word = u >> 6;
        const uint64_t mask = ~(1ULL << (u & 63));
        const size_t urow = static_cast<size_t>(u) * W;
        for (int w = 0; w < W; ++w) {
            uint64_t bits = dem_bits[urow + w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= (bits - 1);
                int f = (w << 6) + b;
                if (act_fac[f]) {
                    fac_bits[static_cast<size_t>(f) * W + word] &= mask;
                    fac_deg[f]--;
                }
            }
        }
    };

    auto deactivate_fac = [&](int f) {
        if (!act_fac[f]) return;
        act_fac[f] = 0;
        rem_facs--;
        const int word = f >> 6;
        const uint64_t mask = ~(1ULL << (f & 63));
        const size_t frow = static_cast<size_t>(f) * W;
        for (int w = 0; w < W; ++w) {
            uint64_t bits = fac_bits[frow + w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= (bits - 1);
                int u = (w << 6) + b;
                if (act_dem[u]) {
                    dem_bits[static_cast<size_t>(u) * W + word] &= mask;
                    dem_deg[u]--;
                }
            }
        }
    };

    auto force_fac = [&](int f) {
        K.forced_centers.push_back(f);
        K.p_rem--;
        // Snapshot covered demands before mutating fac_bits
        std::vector<int> cov;
        const size_t frow = static_cast<size_t>(f) * W;
        for (int w = 0; w < W; ++w) {
            uint64_t bits = fac_bits[frow + w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= (bits - 1);
                int u = (w << 6) + b;
                if (act_dem[u]) cov.push_back(u);
            }
        }
        deactivate_fac(f);
        for (int u : cov) deactivate_dem(u);
    };

    if (apply_dominance) {
        for (int round = 0; round < 32 && rem_dems > 0; ++round) {
            bool changed = false;

            // 1. Unit-demand forcing + empty-demand infeasibility check
            for (int u = 0; u < n; ++u) {
                if (!act_dem[u]) continue;
                if (dem_deg[u] == 0) {
                    K.status = -1;
                    tel.kernel_infeasible++;
                    return K;
                }
                if (dem_deg[u] == 1) {
                    const size_t urow = static_cast<size_t>(u) * W;
                    int f_only = -1;
                    for (int w = 0; w < W; ++w) {
                        if (dem_bits[urow + w]) {
                            f_only = (w << 6) + __builtin_ctzll(dem_bits[urow + w]);
                            break;
                        }
                    }
                    if (f_only < 0 || !act_fac[f_only]) {
                        K.status = -1;
                        tel.kernel_infeasible++;
                        return K;
                    }
                    force_fac(f_only);
                    if (K.p_rem < 0) {
                        K.status = -1;
                        tel.kernel_infeasible++;
                        return K;
                    }
                    changed = true;
                }
            }
            if (rem_dems == 0) break;

            // Remove zero-coverage facilities
            for (int f = 0; f < n; ++f) {
                if (act_fac[f] && fac_deg[f] == 0) {
                    deactivate_fac(f);
                    changed = true;
                }
            }

            // 2. Column (Facility) Dominance: if fac_bits[f1] subset fac_bits[f2], delete f1!
            if (rem_facs <= 1900) {
                std::vector<int> flist;
                flist.reserve(rem_facs);
                for (int f = 0; f < n; ++f) if (act_fac[f]) flist.push_back(f);
                std::sort(flist.begin(), flist.end(), [&](int a, int b) {
                    if (fac_deg[a] != fac_deg[b]) return fac_deg[a] > fac_deg[b];
                    return a < b;
                });
                // Check dominance only among facilities sharing at least one demand (pick first covered demand of f1!)
                for (int idx = static_cast<int>(flist.size()) - 1; idx >= 0; --idx) {
                    int f1 = flist[idx];
                    if (!act_fac[f1]) continue;
                    const int d1 = fac_deg[f1];
                    // Find any active demand u0 covered by f1 -> any dominating f2 MUST cover u0!
                    const size_t f1row = static_cast<size_t>(f1) * W;
                    int u0 = -1;
                    for (int w = 0; w < W; ++w) {
                        if (fac_bits[f1row + w]) {
                            u0 = (w << 6) + __builtin_ctzll(fac_bits[f1row + w]);
                            break;
                        }
                    }
                    if (u0 < 0) continue;
                    bool dominated = false;
                    const size_t u0row = static_cast<size_t>(u0) * W;
                    for (int w = 0; w < W && !dominated; ++w) {
                        uint64_t bits = dem_bits[u0row + w];
                        while (bits) {
                            int b = __builtin_ctzll(bits);
                            bits &= (bits - 1);
                            int f2 = (w << 6) + b;
                            if (f2 == f1 || !act_fac[f2]) continue;
                            if (fac_deg[f2] < d1 || (fac_deg[f2] == d1 && f2 > f1)) continue;
                            const size_t f2row = static_cast<size_t>(f2) * W;
                            bool sub = true;
                            for (int k = 0; k < W; ++k) {
                                if (fac_bits[f1row + k] & ~fac_bits[f2row + k]) { sub = false; break; }
                            }
                            if (sub) { dominated = true; break; }
                        }
                    }
                    if (dominated) {
                        deactivate_fac(f1);
                        changed = true;
                    }
                }
            }

            // 3. Row (Demand) Dominance: if dem_bits[u1] subset dem_bits[u2], covering u1 covers u2 -> delete u2!
            if (rem_dems <= 1900) {
                std::vector<int> ulist;
                ulist.reserve(rem_dems);
                for (int u = 0; u < n; ++u) if (act_dem[u]) ulist.push_back(u);
                std::sort(ulist.begin(), ulist.end(), [&](int a, int b) {
                    if (dem_deg[a] != dem_deg[b]) return dem_deg[a] < dem_deg[b];
                    return a < b;
                });
                for (int u1 : ulist) {
                    if (!act_dem[u1]) continue;
                    const int d1 = dem_deg[u1];
                    const size_t u1row = static_cast<size_t>(u1) * W;
                    // Any dominated u2 MUST be covered by EVERY facility covering u1 -> pick first facility f0!
                    int f0 = -1;
                    for (int w = 0; w < W; ++w) {
                        if (dem_bits[u1row + w]) {
                            f0 = (w << 6) + __builtin_ctzll(dem_bits[u1row + w]);
                            break;
                        }
                    }
                    if (f0 < 0) continue;
                    const size_t f0row = static_cast<size_t>(f0) * W;
                    std::vector<int> to_del;
                    for (int w = 0; w < W; ++w) {
                        uint64_t bits = fac_bits[f0row + w];
                        while (bits) {
                            int b = __builtin_ctzll(bits);
                            bits &= (bits - 1);
                            int u2 = (w << 6) + b;
                            if (u2 == u1 || !act_dem[u2]) continue;
                            if (dem_deg[u2] < d1 || (dem_deg[u2] == d1 && u2 < u1)) continue;
                            const size_t u2row = static_cast<size_t>(u2) * W;
                            bool sub = true;
                            for (int k = 0; k < W; ++k) {
                                if (dem_bits[u1row + k] & ~dem_bits[u2row + k]) { sub = false; break; }
                            }
                            if (sub) to_del.push_back(u2);
                        }
                    }
                    for (int u2 : to_del) {
                        deactivate_dem(u2);
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
    }

    if (rem_dems == 0) {
        K.status = (K.p_rem >= 0) ? 1 : -1;
        if (K.status == 1) tel.kernel_solved++;
        else tel.kernel_infeasible++;
        return K;
    }
    if (K.p_rem <= 0) {
        K.status = -1;
        tel.kernel_infeasible++;
        return K;
    }

    // Pack surviving kernel into compact 0-indexed vectors
    std::vector<int> d_map(n, -1), f_map(n, -1);
    for (int u = 0; u < n; ++u) {
        if (act_dem[u]) {
            d_map[u] = K.n_dem++;
            K.dem_orig.push_back(u);
        }
    }
    for (int f = 0; f < n; ++f) {
        if (act_fac[f]) {
            f_map[f] = K.n_fac++;
            K.fac_orig.push_back(f);
        }
    }
    K.dem_facs.assign(K.n_dem, {});
    K.fac_dems.assign(K.n_fac, {});
    for (int kd = 0; kd < K.n_dem; ++kd) {
        int u = K.dem_orig[kd];
        const size_t urow = static_cast<size_t>(u) * W;
        for (int w = 0; w < W; ++w) {
            uint64_t bits = dem_bits[urow + w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= (bits - 1);
                int f = (w << 6) + b;
                if (f_map[f] >= 0) {
                    int kf = f_map[f];
                    K.dem_facs[kd].push_back(kf);
                    K.fac_dems[kf].push_back(kd);
                }
            }
        }
    }
    return K;
}

// ============================================================================
// Exact Packing-Bounded MRV Branch-and-Bound Certification on Reduced Kernel
// Returns: 1 = exact feasible cover found (out_sol populated),
//         -1 = 100% MATHEMATICALLY PROVEN INFEASIBLE at K.R,
//          0 = node/time limit reached (inconclusive).
// ============================================================================
struct ExactKernelBnB {
    const Kernel& K;
    int W_d = 0;
    int W_f = 0;
    std::vector<uint64_t> fac_cov_bits; // n_fac * W_d
    std::vector<uint64_t> dem_fac_bits; // n_dem * W_f
    std::vector<int> cur_sol;
    std::vector<int> best_sol;
    uint64_t nodes = 0;
    uint64_t node_lim = 50000;
    std::chrono::steady_clock::time_point deadline;
    bool aborted = false;
    bool found = false;

    explicit ExactKernelBnB(const Kernel& k) : K(k) {
        W_d = (K.n_dem + 63) / 64;
        W_f = (K.n_fac + 63) / 64;
        fac_cov_bits.assign(static_cast<size_t>(K.n_fac) * W_d, 0ULL);
        dem_fac_bits.assign(static_cast<size_t>(K.n_dem) * W_f, 0ULL);
        for (int f = 0; f < K.n_fac; ++f) {
            for (int d : K.fac_dems[f]) {
                fac_cov_bits[static_cast<size_t>(f) * W_d + (d >> 6)] |= (1ULL << (d & 63));
                dem_fac_bits[static_cast<size_t>(d) * W_f + (f >> 6)] |= (1ULL << (f & 63));
            }
        }
    }

    int count_bits(const std::vector<uint64_t>& v) const {
        int s = 0;
        for (uint64_t x : v) s += __builtin_popcountll(x);
        return s;
    }

    // Fast exact sound Disjoint-Ball Independent-Set Packing Lower Bound
    int packing_lb(const std::vector<uint64_t>& uncov, const std::vector<uint64_t>& avail_f,
                   std::vector<std::pair<int, int>>& deg_list) const {
        deg_list.clear();
        for (int w = 0; w < W_d; ++w) {
            uint64_t bits = uncov[w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= (bits - 1);
                int d = (w << 6) + b;
                int dg = 0;
                const size_t drow = static_cast<size_t>(d) * W_f;
                for (int wf = 0; wf < W_f; ++wf) dg += __builtin_popcountll(dem_fac_bits[drow + wf] & avail_f[wf]);
                deg_list.push_back({dg, d});
            }
        }
        std::sort(deg_list.begin(), deg_list.end());
        std::vector<uint64_t> blocked_f(W_f, 0ULL);
        int pack = 0;
        for (const auto& [dg, d] : deg_list) {
            if (dg == 0) return 1000000;
            const size_t drow = static_cast<size_t>(d) * W_f;
            bool disj = true;
            for (int wf = 0; wf < W_f; ++wf) {
                if ((dem_fac_bits[drow + wf] & avail_f[wf]) & blocked_f[wf]) { disj = false; break; }
            }
            if (disj) {
                pack++;
                for (int wf = 0; wf < W_f; ++wf) blocked_f[wf] |= (dem_fac_bits[drow + wf] & avail_f[wf]);
            }
        }
        return pack;
    }

    void dfs(std::vector<uint64_t> uncov, std::vector<uint64_t> avail_f, int p_left) {
        if (found || aborted) return;
        nodes++;
        if (nodes >= node_lim || ((nodes & 255ULL) == 0 && std::chrono::steady_clock::now() >= deadline)) {
            aborted = true;
            return;
        }

        // Unit-demand propagation inside DFS
        const size_t base_sz = cur_sol.size();
        while (true) {
            int rem_u = count_bits(uncov);
            if (rem_u == 0) {
                best_sol = cur_sol;
                found = true;
                return;
            }
            if (p_left <= 0) {
                cur_sol.resize(base_sz);
                return;
            }
            int unit_f = -1;
            int min_deg = 1000000;
            int mrv_d = -1;
            for (int w = 0; w < W_d; ++w) {
                uint64_t bits = uncov[w];
                while (bits) {
                    int b = __builtin_ctzll(bits);
                    bits &= (bits - 1);
                    int d = (w << 6) + b;
                    int dg = 0;
                    int last_f = -1;
                    const size_t drow = static_cast<size_t>(d) * W_f;
                    for (int wf = 0; wf < W_f; ++wf) {
                        uint64_t m = dem_fac_bits[drow + wf] & avail_f[wf];
                        if (m) {
                            dg += __builtin_popcountll(m);
                            last_f = (wf << 6) + __builtin_ctzll(m);
                        }
                    }
                    if (dg == 0) {
                        cur_sol.resize(base_sz);
                        return;
                    }
                    if (dg < min_deg) {
                        min_deg = dg;
                        mrv_d = d;
                        if (dg == 1) { unit_f = last_f; break; }
                    }
                }
                if (unit_f >= 0) break;
            }
            if (unit_f >= 0) {
                cur_sol.push_back(unit_f);
                p_left--;
                avail_f[unit_f >> 6] &= ~(1ULL << (unit_f & 63));
                const size_t frow = static_cast<size_t>(unit_f) * W_d;
                for (int w = 0; w < W_d; ++w) uncov[w] &= ~fac_cov_bits[frow + w];
                continue;
            }

            // Max-coverage lower bound
            int max_cov = 0;
            for (int wf = 0; wf < W_f; ++wf) {
                uint64_t bits = avail_f[wf];
                while (bits) {
                    int b = __builtin_ctzll(bits);
                    bits &= (bits - 1);
                    int f = (wf << 6) + b;
                    int cv = 0;
                    const size_t frow = static_cast<size_t>(f) * W_d;
                    for (int w = 0; w < W_d; ++w) cv += __builtin_popcountll(fac_cov_bits[frow + w] & uncov[w]);
                    if (cv > max_cov) max_cov = cv;
                }
            }
            if (max_cov == 0 || (rem_u + max_cov - 1) / max_cov > p_left) {
                cur_sol.resize(base_sz);
                return;
            }

            // Disjoint-ball packing lower bound
            std::vector<std::pair<int, int>> tmp_deg;
            if (packing_lb(uncov, avail_f, tmp_deg) > p_left) {
                cur_sol.resize(base_sz);
                return;
            }

            // Branch on MRV demand mrv_d: sort covering facilities by descending remaining coverage!
            std::vector<std::pair<int, int>> cands;
            const size_t drow = static_cast<size_t>(mrv_d) * W_f;
            for (int wf = 0; wf < W_f; ++wf) {
                uint64_t m = dem_fac_bits[drow + wf] & avail_f[wf];
                while (m) {
                    int b = __builtin_ctzll(m);
                    m &= (m - 1);
                    int f = (wf << 6) + b;
                    int cv = 0;
                    const size_t frow = static_cast<size_t>(f) * W_d;
                    for (int w = 0; w < W_d; ++w) cv += __builtin_popcountll(fac_cov_bits[frow + w] & uncov[w]);
                    cands.push_back({-cv, f});
                }
            }
            std::sort(cands.begin(), cands.end());

            for (const auto& [neg_cv, f] : cands) {
                (void)neg_cv;
                std::vector<uint64_t> nxt_uncov = uncov;
                const size_t frow = static_cast<size_t>(f) * W_d;
                for (int w = 0; w < W_d; ++w) nxt_uncov[w] &= ~fac_cov_bits[frow + w];
                avail_f[f >> 6] &= ~(1ULL << (f & 63));
                cur_sol.push_back(f);
                dfs(std::move(nxt_uncov), avail_f, p_left - 1);
                cur_sol.pop_back();
                if (found || aborted) {
                    cur_sol.resize(base_sz);
                    return;
                }
                // After rejecting f, f stays removed from avail_f for subsequent sibling branches!
            }
            cur_sol.resize(base_sz);
            return;
        }
    }

    int solve(uint64_t max_nodes, std::chrono::steady_clock::time_point dl, std::vector<int>& out_orig_centers, Telemetry& tel) {
        if (K.status == 1) {
            out_orig_centers = K.forced_centers;
            return 1;
        }
        if (K.status == -1) return -1;
        node_lim = max_nodes;
        deadline = dl;
        nodes = 0;
        aborted = false;
        found = false;
        cur_sol.clear();
        best_sol.clear();

        std::vector<uint64_t> uncov(W_d, 0ULL);
        for (int d = 0; d < K.n_dem; ++d) uncov[d >> 6] |= (1ULL << (d & 63));
        std::vector<uint64_t> avail_f(W_f, 0ULL);
        for (int f = 0; f < K.n_fac; ++f) avail_f[f >> 6] |= (1ULL << (f & 63));

        // Fast root packing check before DFS
        std::vector<std::pair<int, int>> tmp_deg;
        if (packing_lb(uncov, avail_f, tmp_deg) > K.p_rem) {
            tel.bnb_proven_infeas++;
            return -1;
        }

        dfs(std::move(uncov), std::move(avail_f), K.p_rem);
        tel.bnb_nodes += nodes;
        if (found) {
            out_orig_centers = K.forced_centers;
            for (int kf : best_sol) out_orig_centers.push_back(K.fac_orig[kf]);
            return 1;
        }
        if (!aborted) {
            tel.bnb_proven_infeas++;
            return -1;
        }
        return 0;
    }
};

// ============================================================================
// O(1)-Incremental Dynamic Vertex-Weighting Tabu Search (VWTS) on Reduced Kernel!
// When `use_dynamic_weights == false`, runs fixed-weight Tabu (for Arm 3 ablation).
// ============================================================================
struct VWTSState {
    const Kernel& K;
    int nd = 0, nf = 0, p = 0;
    std::vector<uint8_t> in_S;
    std::vector<int> open_list;
    std::vector<int> open_pos;
    std::vector<int> cov_cnt;
    std::vector<int> only_cov;
    std::vector<int> uncov;
    std::vector<int> uncov_pos;
    std::vector<int64_t> w;
    std::vector<int64_t> delta; // open f -> loss if closed; closed f -> gain if opened
    int64_t total_uncov_w = 0;

    explicit VWTSState(const Kernel& k) : K(k), nd(k.n_dem), nf(k.n_fac), p(k.p_rem) {
        in_S.assign(nf, 0);
        open_pos.assign(nf, -1);
        cov_cnt.assign(nd, 0);
        only_cov.assign(nd, -1);
        uncov_pos.assign(nd, -1);
        w.assign(nd, 1);
        delta.assign(nf, 0);
    }

    inline void add_uncov(int u) {
        uncov_pos[u] = static_cast<int>(uncov.size());
        uncov.push_back(u);
        total_uncov_w += w[u];
    }

    inline void rem_uncov(int u) {
        int pos = uncov_pos[u];
        int last = uncov.back();
        uncov[pos] = last;
        uncov_pos[last] = pos;
        uncov.pop_back();
        uncov_pos[u] = -1;
        total_uncov_w -= w[u];
    }

    // Recompute all auxiliary arrays from scratch given `open_list` (size p)
    void init_from_open(const std::vector<int>& init_open) {
        std::fill(in_S.begin(), in_S.end(), 0);
        std::fill(open_pos.begin(), open_pos.end(), -1);
        open_list = init_open;
        for (int idx = 0; idx < static_cast<int>(open_list.size()); ++idx) {
            int f = open_list[idx];
            in_S[f] = 1;
            open_pos[f] = idx;
        }
        std::fill(cov_cnt.begin(), cov_cnt.end(), 0);
        std::fill(only_cov.begin(), only_cov.end(), -1);
        std::fill(delta.begin(), delta.end(), 0);
        uncov.clear();
        std::fill(uncov_pos.begin(), uncov_pos.end(), -1);
        total_uncov_w = 0;

        for (int f : open_list) {
            for (int u : K.fac_dems[f]) {
                cov_cnt[u]++;
                if (cov_cnt[u] == 1) only_cov[u] = f;
                else only_cov[u] = -1;
            }
        }
        for (int u = 0; u < nd; ++u) {
            if (cov_cnt[u] == 0) {
                add_uncov(u);
                for (int f : K.dem_facs[u]) delta[f] += w[u];
            } else if (cov_cnt[u] == 1) {
                delta[only_cov[u]] += w[u];
            }
        }
    }

    void open_fac(int f) {
        in_S[f] = 1;
        open_pos[f] = static_cast<int>(open_list.size());
        open_list.push_back(f);
        int64_t new_loss = 0;
        for (int u : K.fac_dems[f]) {
            int cc = cov_cnt[u];
            if (cc == 0) {
                rem_uncov(u);
                for (int g : K.dem_facs[u]) {
                    if (!in_S[g]) delta[g] -= w[u];
                }
                only_cov[u] = f;
                new_loss += w[u];
            } else if (cc == 1) {
                int old_only = only_cov[u];
                delta[old_only] -= w[u];
                only_cov[u] = -1;
            }
            cov_cnt[u] = cc + 1;
        }
        delta[f] = new_loss;
    }

    void close_fac(int f) {
        int pos = open_pos[f];
        int last = open_list.back();
        open_list[pos] = last;
        open_pos[last] = pos;
        open_list.pop_back();
        open_pos[f] = -1;
        in_S[f] = 0;

        int64_t new_gain = 0;
        for (int u : K.fac_dems[f]) {
            int cc = cov_cnt[u] - 1;
            cov_cnt[u] = cc;
            if (cc == 0) {
                only_cov[u] = -1;
                add_uncov(u);
                for (int g : K.dem_facs[u]) {
                    if (!in_S[g]) delta[g] += w[u];
                }
                new_gain += w[u];
            } else if (cc == 1) {
                // Find the unique surviving open facility covering u
                int surv = -1;
                for (int g : K.dem_facs[u]) {
                    if (in_S[g]) { surv = g; break; }
                }
                only_cov[u] = surv;
                delta[surv] += w[u];
            }
        }
        delta[f] = new_gain;
    }

    int64_t check_drift() const {
        std::vector<int64_t> true_delta(nf, 0);
        int64_t true_uw = 0;
        for (int u = 0; u < nd; ++u) {
            int cc = 0, last_f = -1;
            for (int f : K.dem_facs[u]) {
                if (in_S[f]) { cc++; last_f = f; }
            }
            if (cc == 0) {
                true_uw += w[u];
                for (int f : K.dem_facs[u]) true_delta[f] += w[u];
            } else if (cc == 1) {
                true_delta[last_f] += w[u];
            }
        }
        int64_t md = std::abs(true_uw - total_uncov_w);
        for (int f = 0; f < nf; ++f) md = std::max(md, std::abs(true_delta[f] - delta[f]));
        return md;
    }
};

// Construct initial p_rem kernel facilities (either greedy max-coverage or elite-seeded PR!)
std::vector<int> build_initial_kernel_centers(
    const Kernel& K, const std::vector<int>* seed_orig_centers, std::mt19937_64& rng) {
    const int nd = K.n_dem, nf = K.n_fac, p = K.p_rem;
    std::vector<uint8_t> covered(nd, 0);
    std::vector<uint8_t> chosen(nf, 0);
    std::vector<int> sel;
    sel.reserve(p);

    if (seed_orig_centers != nullptr && !seed_orig_centers->empty()) {
        std::vector<int> orig_to_kf(2500, -1);
        for (int kf = 0; kf < nf; ++kf) {
            if (K.fac_orig[kf] < static_cast<int>(orig_to_kf.size())) orig_to_kf[K.fac_orig[kf]] = kf;
        }
        std::vector<int> cand_kf;
        for (int oc : *seed_orig_centers) {
            if (oc >= 0 && oc < static_cast<int>(orig_to_kf.size()) && orig_to_kf[oc] >= 0) {
                cand_kf.push_back(orig_to_kf[oc]);
            }
        }
        std::shuffle(cand_kf.begin(), cand_kf.end(), rng);
        int keep = std::min(static_cast<int>(cand_kf.size()), std::max(1, (p * 3) / 4));
        for (int i = 0; i < keep && static_cast<int>(sel.size()) < p; ++i) {
            int f = cand_kf[i];
            if (!chosen[f]) {
                chosen[f] = 1;
                sel.push_back(f);
                for (int u : K.fac_dems[f]) covered[u] = 1;
            }
        }
    }

    std::vector<int> rem_gain(nf, 0);
    for (int f = 0; f < nf; ++f) {
        if (chosen[f]) continue;
        int g = 0;
        for (int u : K.fac_dems[f]) if (!covered[u]) g++;
        rem_gain[f] = g;
    }

    while (static_cast<int>(sel.size()) < p) {
        int best_g = -1;
        int best_f = -1;
        int ties = 0;
        for (int f = 0; f < nf; ++f) {
            if (chosen[f]) continue;
            if (rem_gain[f] > best_g) {
                best_g = rem_gain[f];
                best_f = f;
                ties = 1;
            } else if (rem_gain[f] == best_g) {
                ties++;
                if (rng() % static_cast<size_t>(ties) == 0) best_f = f;
            }
        }
        if (best_f < 0) break;
        chosen[best_f] = 1;
        sel.push_back(best_f);
        for (int u : K.fac_dems[best_f]) {
            if (!covered[u]) {
                covered[u] = 1;
                for (int g : K.dem_facs[u]) if (!chosen[g]) rem_gain[g]--;
            }
        }
    }
    return sel;
}

bool run_vwts_on_kernel(
    const Kernel& K,
    const std::vector<int>* seed_orig_centers,
    bool use_dynamic_weights,
    int max_iters,
    std::chrono::steady_clock::time_point deadline,
    std::atomic<int>* shared_best_R,
    std::mt19937_64& rng,
    std::vector<int>& out_orig_centers,
    Telemetry& tel) {
    if (K.status == 1) {
        out_orig_centers = K.forced_centers;
        return true;
    }
    if (K.status == -1 || K.p_rem > K.n_fac) return false;

    VWTSState st(K);
    auto init_open = build_initial_kernel_centers(K, seed_orig_centers, rng);
    if (static_cast<int>(init_open.size()) != K.p_rem) return false;
    st.init_from_open(init_open);

    if (st.uncov.empty()) {
        out_orig_centers = K.forced_centers;
        for (int kf : st.open_list) out_orig_centers.push_back(K.fac_orig[kf]);
        tel.vwts_hits++;
        return true;
    }

    std::vector<int> tabu_add(K.n_fac, 0);
    std::vector<int> tabu_rem(K.n_fac, 0);
    std::vector<int64_t> tmp_delta(K.n_fac);
    int best_n_uncov = static_cast<int>(st.uncov.size());
    int stag = 0;

    for (int iter = 1; iter <= max_iters; ++iter) {
        if ((iter & 63) == 0) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            if (shared_best_R != nullptr && shared_best_R->load(std::memory_order_relaxed) <= K.R) break;
        }
        tel.vwts_iters++;

        // Pick a random uncovered demand u* (or highest-weight uncovered demand 25% of the time)
        int u_star = st.uncov[rng() % st.uncov.size()];
        if (use_dynamic_weights && (iter & 3) == 0 && st.uncov.size() > 1) {
            int64_t bw = -1;
            for (int u : st.uncov) {
                if (st.w[u] > bw) { bw = st.w[u]; u_star = u; }
            }
        }

        int best_add = -1, best_rem = -1;
        int64_t best_obj_delta = std::numeric_limits<int64_t>::max();
        int ties = 0;

        // Evaluate ALL (f_add in N(u*), f_rem in S) 1-Swaps in O(|N(u*)| * (avg_deg + p))!
        for (int f_add : K.dem_facs[u_star]) {
            if (st.in_S[f_add]) continue;
            const int64_t gain_add = st.delta[f_add];

            // Temporarily subtract w[v] from delta[only_cov[v]] for singly-covered demands v in C(f_add)
            for (int v : K.fac_dems[f_add]) {
                if (st.cov_cnt[v] == 1) {
                    st.delta[st.only_cov[v]] -= st.w[v];
                }
            }

            const bool add_tabu = (tabu_add[f_add] > iter);
            for (int f_rem : st.open_list) {
                int64_t move_d = st.delta[f_rem] - gain_add;
                bool asp = (st.total_uncov_w + move_d == 0);
                if (!asp && (add_tabu || tabu_rem[f_rem] > iter)) continue;
                if (move_d < best_obj_delta) {
                    best_obj_delta = move_d;
                    best_add = f_add;
                    best_rem = f_rem;
                    ties = 1;
                } else if (move_d == best_obj_delta) {
                    ties++;
                    if (rng() % static_cast<size_t>(ties) == 0) {
                        best_add = f_add;
                        best_rem = f_rem;
                    }
                }
            }

            // Restore temporary delta
            for (int v : K.fac_dems[f_add]) {
                if (st.cov_cnt[v] == 1) {
                    st.delta[st.only_cov[v]] += st.w[v];
                }
            }
        }

        // Fallback if every move was tabu: allow best move ignoring tabu
        if (best_add < 0) {
            for (int f_add : K.dem_facs[u_star]) {
                if (st.in_S[f_add]) continue;
                const int64_t gain_add = st.delta[f_add];
                for (int v : K.fac_dems[f_add]) {
                    if (st.cov_cnt[v] == 1) st.delta[st.only_cov[v]] -= st.w[v];
                }
                for (int f_rem : st.open_list) {
                    int64_t move_d = st.delta[f_rem] - gain_add;
                    if (move_d < best_obj_delta) {
                        best_obj_delta = move_d;
                        best_add = f_add;
                        best_rem = f_rem;
                    }
                }
                for (int v : K.fac_dems[f_add]) {
                    if (st.cov_cnt[v] == 1) st.delta[st.only_cov[v]] += st.w[v];
                }
            }
        }
        if (best_add < 0 || best_rem < 0) break;

        // Execute exact incremental (open best_add, close best_rem)
        st.open_fac(best_add);
        st.close_fac(best_rem);
        tel.swap_moves++;

        if (st.uncov.empty()) {
            out_orig_centers = K.forced_centers;
            for (int kf : st.open_list) out_orig_centers.push_back(K.fac_orig[kf]);
            tel.vwts_hits++;
            return true;
        }

        const int cur_u = static_cast<int>(st.uncov.size());
        if (cur_u < best_n_uncov) {
            best_n_uncov = cur_u;
            stag = 0;
        } else {
            stag++;
        }

        // Standard VWTS short adaptive tabu tenure
        tabu_add[best_rem] = iter + 1 + static_cast<int>(rng() % 2);
        tabu_rem[best_add] = iter + 1 + static_cast<int>(rng() % 2);

        // Dynamic Vertex-Weighting: on non-improving step, increment w[u] += 1 for all uncovered u!
        if (use_dynamic_weights && best_obj_delta >= 0) {
            for (int u : st.uncov) {
                st.w[u] += 1;
                st.total_uncov_w += 1;
                for (int f : K.dem_facs[u]) {
                    if (!st.in_S[f]) st.delta[f] += 1;
                }
            }
        }

        // Mild weight scaling / diversification on deep stagnation
        if (stag >= 2500) {
            stag = 0;
            if (use_dynamic_weights) {
                for (int u = 0; u < K.n_dem; ++u) st.w[u] = std::max<int64_t>(1, (st.w[u] + 1) / 2);
                st.init_from_open(st.open_list);
            } else {
                // Unweighted restart kick
                auto nxt = build_initial_kernel_centers(K, nullptr, rng);
                st.init_from_open(nxt);
                std::fill(tabu_add.begin(), tabu_add.end(), 0);
                std::fill(tabu_rem.begin(), tabu_rem.end(), 0);
            }
        }
    }
    return false;
}

// ============================================================================
// Arm 3: Parametric Unweighted Tabu (No Dynamic Weights, No Kernel Dominance, No BnB, No PR)
// Uses identical parametric binary search over unique distances for a 100% fair equal-time ablation!
// ============================================================================
std::vector<int> run_arm3_parametric_tabu_ablated(
    const PCenterInstance& inst, double time_sec, uint64_t seed, Telemetry& tel) {
    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(time_sec));
    std::mt19937_64 rng(seed);

    std::vector<int> best = run_arm2_bottleneck_1swap_ls(inst, seed, tel);
    int best_r = inst.eval_radius(best);
    auto idx_of = [&](int r) -> int {
        return static_cast<int>(std::lower_bound(inst.uniq_dists.begin(), inst.uniq_dists.end(), r) - inst.uniq_dists.begin());
    };

    int hi_idx = idx_of(best_r);
    int soft_lo = idx_of(std::max(0, (best_r - 1) / 2));

    // Phase 1: Parametric binary search when distance gap is wide
    while (soft_lo < hi_idx && std::chrono::steady_clock::now() < deadline) {
        int mid = (hi_idx - soft_lo <= 4) ? (hi_idx - 1) : ((soft_lo + hi_idx) / 2);
        int target_r = inst.uniq_dists[mid];
        Kernel K = build_reduced_kernel(inst, target_r, /*apply_dominance=*/false, tel);
        double rem = std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0.002) break;
        double probe_s = (hi_idx - soft_lo <= 2) ? rem : std::min(rem, std::max(0.015, rem * 0.22));
        auto probe_dl = std::min(deadline, std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(probe_s)));
        std::vector<int> found_c;
        if (run_vwts_on_kernel(K, nullptr, /*use_dynamic_weights=*/false, 500000, probe_dl, nullptr, rng, found_c, tel)) {
            best = pad_centers(inst, std::move(found_c));
            best_r = inst.eval_radius(best);
            hi_idx = idx_of(best_r);
            if (soft_lo > hi_idx) soft_lo = hi_idx;
        } else {
            soft_lo = mid + 1;
        }
    }

    // Phase 2: Spend any remaining budget polishing hi_idx - 1
    while (hi_idx > 0 && std::chrono::steady_clock::now() < deadline) {
        int target_r = inst.uniq_dists[hi_idx - 1];
        Kernel K = build_reduced_kernel(inst, target_r, /*apply_dominance=*/false, tel);
        std::vector<int> found_c;
        if (run_vwts_on_kernel(K, nullptr, /*use_dynamic_weights=*/false, 2000000, deadline, nullptr, rng, found_c, tel)) {
            best = pad_centers(inst, std::move(found_c));
            best_r = inst.eval_radius(best);
            hi_idx = idx_of(best_r);
        } else {
            break;
        }
    }
    return best;
}

// ============================================================================
// Arm 4: BW_PCENTER_PRISM (Full OP-22B Architecture!)
// Parametric Binary Search (proven_lo_idx vs soft_lo_idx) + Exact Bitset Dominance Kernel +
// Exact Packing-Bounded MRV BnB Certification + O(1)-Incremental VWTS + Cooperative OpenMP PR!
// ============================================================================
std::vector<int> run_arm4_bw_pcenter_prism(
    const PCenterInstance& inst, double time_sec, int threads, uint64_t seed, Telemetry& global_tel) {
    const int T = std::max(1, threads);
    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(time_sec));
    std::mt19937_64 rng0(seed);

    auto idx_of = [&](int r) -> int {
        return static_cast<int>(std::lower_bound(inst.uniq_dists.begin(), inst.uniq_dists.end(), r) - inst.uniq_dists.begin());
    };

    // Phase 0: Fast Gonzalez + Bottleneck 1-Swap UB + Sound Gonzalez 2-Approx LB
    std::vector<int> best_centers = run_arm2_bottleneck_1swap_ls(inst, seed, global_tel);
    int best_r = inst.eval_radius(best_centers);

    int proven_lb = 0;
    {
        int n = inst.n, p = inst.p;
        std::vector<int> min_d(n, std::numeric_limits<int>::max());
        int cur = 0;
        for (int k = 0; k < p; ++k) {
            const size_t row = static_cast<size_t>(cur) * n;
            int fv = 0, fd = -1;
            for (int v = 0; v < n; ++v) {
                if (inst.D[row + v] < min_d[v]) min_d[v] = inst.D[row + v];
                if (min_d[v] > fd) { fd = min_d[v]; fv = v; }
            }
            cur = fv;
        }
        int gonz_r = 0;
        for (int v = 0; v < n; ++v) gonz_r = std::max(gonz_r, min_d[v]);
        proven_lb = std::max(0, (gonz_r - 1) / 2);
    }

    int hi_idx = idx_of(best_r);
    int proven_lo = idx_of(proven_lb);
    int soft_lo = proven_lo;

    // 1-Thread Mode (Part A equal-time)
    if (T == 1) {
        std::vector<std::vector<int>> elites;
        elites.push_back(best_centers);

        // Phase 1: Parametric binary search zooms straight onto optimal neighborhood in <= log2(K) steps!
        while (soft_lo < hi_idx && std::chrono::steady_clock::now() < deadline) {
            int mid = (hi_idx - soft_lo <= 4) ? (hi_idx - 1) : ((soft_lo + hi_idx) / 2);
            int target_r = inst.uniq_dists[mid];
            Kernel K = build_reduced_kernel(inst, target_r, /*apply_dominance=*/true, global_tel);
            if (K.status == 1) {
                best_centers = pad_centers(inst, K.forced_centers);
                best_r = inst.eval_radius(best_centers);
                hi_idx = idx_of(best_r);
                if (soft_lo > hi_idx) soft_lo = hi_idx;
                elites.push_back(best_centers);
                continue;
            }
            if (K.status == -1) {
                proven_lo = std::max(proven_lo, mid + 1);
                soft_lo = std::max(soft_lo, mid + 1);
                continue;
            }

            if (K.n_dem <= 220 || K.p_rem <= 14) {
                std::vector<int> bnb_c;
                auto bnb_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(12));
                ExactKernelBnB bnb(K);
                int bres = bnb.solve(25000ULL, bnb_dl, bnb_c, global_tel);
                if (bres == 1) {
                    best_centers = pad_centers(inst, std::move(bnb_c));
                    best_r = inst.eval_radius(best_centers);
                    hi_idx = idx_of(best_r);
                    if (soft_lo > hi_idx) soft_lo = hi_idx;
                    elites.push_back(best_centers);
                    continue;
                }
                if (bres == -1) {
                    proven_lo = std::max(proven_lo, mid + 1);
                    soft_lo = std::max(soft_lo, mid + 1);
                    continue;
                }
            }

            double rem = std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
            if (rem <= 0.002) break;
            double probe_s = (hi_idx - soft_lo <= 2) ? rem : std::min(rem, std::max(0.015, rem * 0.22));
            auto probe_dl = std::min(deadline, std::chrono::steady_clock::now() +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(probe_s)));
            const std::vector<int>* seed_ptr = !elites.empty() ? &elites.back() : nullptr;
            if (seed_ptr) global_tel.pr_restarts++;
            std::vector<int> found_c;
            if (run_vwts_on_kernel(K, seed_ptr, /*use_dynamic_weights=*/true, 500000, probe_dl, nullptr, rng0, found_c, global_tel)) {
                best_centers = pad_centers(inst, std::move(found_c));
                best_r = inst.eval_radius(best_centers);
                hi_idx = idx_of(best_r);
                if (soft_lo > hi_idx) soft_lo = hi_idx;
                elites.push_back(best_centers);
                if (elites.size() > 8) elites.erase(elites.begin());
            } else {
                soft_lo = mid + 1;
            }
        }

        // Phase 2: Descending exact polish at hi_idx - 1 until deadline or proven optimality!
        while (proven_lo < hi_idx && std::chrono::steady_clock::now() < deadline) {
            int target_r = inst.uniq_dists[hi_idx - 1];
            Kernel K = build_reduced_kernel(inst, target_r, /*apply_dominance=*/true, global_tel);
            if (K.status == 1) {
                best_centers = pad_centers(inst, K.forced_centers);
                best_r = inst.eval_radius(best_centers);
                hi_idx = idx_of(best_r);
                continue;
            }
            if (K.status == -1) { proven_lo = hi_idx; break; }

            if (K.n_dem <= 220 || K.p_rem <= 15) {
                std::vector<int> bnb_c;
                auto bnb_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(15));
                ExactKernelBnB bnb(K);
                int bres = bnb.solve(25000ULL, bnb_dl, bnb_c, global_tel);
                if (bres == 1) {
                    best_centers = pad_centers(inst, std::move(bnb_c));
                    best_r = inst.eval_radius(best_centers);
                    hi_idx = idx_of(best_r);
                    continue;
                }
                if (bres == -1) { proven_lo = hi_idx; break; }
            }

            bool improved = false;
            int restart = 0;
            while (std::chrono::steady_clock::now() < deadline) {
                const std::vector<int>* seed_ptr = (restart % 3 != 2 && !elites.empty())
                    ? &elites[rng0() % elites.size()]
                    : nullptr;
                if (seed_ptr) global_tel.pr_restarts++;
                auto sub_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(80));
                std::vector<int> found_c;
                if (run_vwts_on_kernel(K, seed_ptr, true, 400000, sub_dl, nullptr, rng0, found_c, global_tel)) {
                    best_centers = pad_centers(inst, std::move(found_c));
                    best_r = inst.eval_radius(best_centers);
                    hi_idx = idx_of(best_r);
                    elites.push_back(best_centers);
                    if (elites.size() > 8) elites.erase(elites.begin());
                    improved = true;
                    break;
                }
                restart++;
            }
            if (!improved) break;
        }
        global_tel.proven_lb = std::max(proven_lb, (proven_lo < static_cast<int>(inst.uniq_dists.size())) ? inst.uniq_dists[proven_lo] : best_r);
        if (global_tel.proven_lb > best_r) global_tel.proven_lb = best_r;
        return best_centers;
    }

    // Cooperative Multi-Island OpenMP Mode (Part B deep push):
    std::vector<std::vector<int>> elite_pool;
    elite_pool.push_back(best_centers);
    std::vector<Telemetry> island_tel(T);

    auto probe_radius_parallel = [&](int target_r, double slice_sec, bool allow_bnb, std::vector<int>& out_c) -> int {
        // Returns: 1 = feasible found (out_c set), -1 = proven infeasible, 0 = timeout
        Kernel K = build_reduced_kernel(inst, target_r, /*apply_dominance=*/true, global_tel);
        if (K.status == 1) { out_c = K.forced_centers; return 1; }
        if (K.status == -1) return -1;

        auto sub_dl = std::min(deadline, std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(slice_sec)));
        std::atomic<bool> found_cover(false);
        std::atomic<bool> proven_infeas(false);
        std::atomic<int> shared_R(target_r + 1);
        std::vector<std::vector<int>> thread_sols(T);

        #pragma omp parallel num_threads(T)
        {
            int tid = omp_get_thread_num();
            std::mt19937_64 rng(seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tid + 1 + target_r * 131)));

            if (tid == 0 && allow_bnb && (K.n_dem <= 260 || K.p_rem <= 15)) {
                std::vector<int> bnb_c;
                ExactKernelBnB bnb(K);
                auto bnb_dl = std::min(sub_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(300));
                int bres = bnb.solve(250000ULL, bnb_dl, bnb_c, island_tel[tid]);
                if (bres == 1) {
                    thread_sols[tid] = std::move(bnb_c);
                    found_cover.store(true, std::memory_order_relaxed);
                    shared_R.store(target_r, std::memory_order_relaxed);
                } else if (bres == -1) {
                    proven_infeas.store(true, std::memory_order_relaxed);
                    shared_R.store(target_r, std::memory_order_relaxed);
                }
            }

            int restart = 0;
            while (!found_cover.load(std::memory_order_relaxed) &&
                   !proven_infeas.load(std::memory_order_relaxed) &&
                   std::chrono::steady_clock::now() < sub_dl) {
                const std::vector<int>* seed_ptr = nullptr;
                if (restart % 2 == 0 && !elite_pool.empty()) {
                    seed_ptr = &elite_pool[(tid + restart) % elite_pool.size()];
                    island_tel[tid].pr_restarts++;
                }
                auto run_dl = std::min(sub_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(250));
                std::vector<int> sol_c;
                if (run_vwts_on_kernel(K, seed_ptr, true, 600000, run_dl, &shared_R, rng, sol_c, island_tel[tid])) {
                    thread_sols[tid] = std::move(sol_c);
                    found_cover.store(true, std::memory_order_relaxed);
                    shared_R.store(target_r, std::memory_order_relaxed);
                    break;
                }
                restart++;
            }
        }

        if (proven_infeas.load(std::memory_order_relaxed)) return -1;
        if (found_cover.load(std::memory_order_relaxed)) {
            for (int tid = 0; tid < T; ++tid) {
                if (!thread_sols[tid].empty()) { out_c = std::move(thread_sols[tid]); return 1; }
            }
        }
        return 0;
    };

    // Phase 1: Parallel Parametric Binary Search (O(log K) jumps straight into OPT!)
    while (soft_lo < hi_idx && std::chrono::steady_clock::now() < deadline) {
        int mid = (hi_idx - soft_lo <= 3) ? (hi_idx - 1) : ((soft_lo + hi_idx) / 2);
        int target_r = inst.uniq_dists[mid];
        double rem = std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0.005) break;
        double slice = (hi_idx - soft_lo <= 2) ? std::min(rem, 0.55) : std::min(rem * 0.25, 0.22);
        std::vector<int> sol_c;
        int res = probe_radius_parallel(target_r, slice, (hi_idx - soft_lo <= 4), sol_c);
        if (res == 1) {
            auto cand = pad_centers(inst, std::move(sol_c));
            int cr = inst.eval_radius(cand);
            if (cr < best_r) {
                best_r = cr;
                best_centers = std::move(cand);
                hi_idx = idx_of(best_r);
                if (soft_lo > hi_idx) soft_lo = hi_idx;
                elite_pool.push_back(best_centers);
                if (elite_pool.size() > 10) elite_pool.erase(elite_pool.begin());
            } else {
                soft_lo = mid + 1;
            }
        } else if (res == -1) {
            proven_lo = std::max(proven_lo, mid + 1);
            soft_lo = std::max(soft_lo, mid + 1);
        } else {
            soft_lo = mid + 1;
        }
    }

    // Phase 2: Deep Cooperative Polish & Exact BnB Certification at hi_idx - 1!
    while (proven_lo < hi_idx && std::chrono::steady_clock::now() < deadline) {
        int target_r = inst.uniq_dists[hi_idx - 1];
        double rem = std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0.005) break;
        std::vector<int> sol_c;
        int res = probe_radius_parallel(target_r, rem, true, sol_c);
        if (res == 1) {
            auto cand = pad_centers(inst, std::move(sol_c));
            int cr = inst.eval_radius(cand);
            if (cr < best_r) {
                best_r = cr;
                best_centers = std::move(cand);
                hi_idx = idx_of(best_r);
                elite_pool.push_back(best_centers);
                if (elite_pool.size() > 10) elite_pool.erase(elite_pool.begin());
            } else {
                break;
            }
        } else if (res == -1) {
            proven_lo = hi_idx;
            break;
        } else {
            break;
        }
    }

    for (int tid = 0; tid < T; ++tid) {
        global_tel.kernel_calls += island_tel[tid].kernel_calls;
        global_tel.kernel_solved += island_tel[tid].kernel_solved;
        global_tel.kernel_infeasible += island_tel[tid].kernel_infeasible;
        global_tel.bnb_nodes += island_tel[tid].bnb_nodes;
        global_tel.bnb_proven_infeas += island_tel[tid].bnb_proven_infeas;
        global_tel.vwts_iters += island_tel[tid].vwts_iters;
        global_tel.vwts_hits += island_tel[tid].vwts_hits;
        global_tel.swap_moves += island_tel[tid].swap_moves;
        global_tel.pr_restarts += island_tel[tid].pr_restarts;
    }
    global_tel.proven_lb = std::max(proven_lb, (proven_lo < static_cast<int>(inst.uniq_dists.size())) ? inst.uniq_dists[proven_lo] : best_r);
    if (global_tel.proven_lb > best_r) global_tel.proven_lb = best_r;
    return best_centers;
}

bool run_self_test() {
    // 1. Exhaustive brute-force test on n = 16, p = 3 metric graph (C(16,3) = 560 subsets)
    PCenterInstance inst;
    inst.metric = "GRAPH";
    inst.n = 16;
    inst.p = 3;
    std::mt19937_64 rng(2026);
    const int INF = 1000000000;
    inst.D.assign(inst.n * inst.n, INF);
    for (int i = 0; i < inst.n; ++i) inst.D[i * inst.n + i] = 0;
    for (int i = 0; i < inst.n; ++i) {
        int j = (i + 1) % inst.n;
        int w = 5 + static_cast<int>(rng() % 20);
        inst.D[i * inst.n + j] = inst.D[j * inst.n + i] = w;
    }
    for (int e = 0; e < 24; ++e) {
        int u = static_cast<int>(rng() % inst.n);
        int v = static_cast<int>(rng() % inst.n);
        if (u == v) continue;
        int w = 5 + static_cast<int>(rng() % 35);
        if (w < inst.D[u * inst.n + v]) inst.D[u * inst.n + v] = inst.D[v * inst.n + u] = w;
    }
    for (int k = 0; k < inst.n; ++k)
        for (int i = 0; i < inst.n; ++i)
            for (int j = 0; j < inst.n; ++j)
                if (inst.D[i * inst.n + k] + inst.D[k * inst.n + j] < inst.D[i * inst.n + j])
                    inst.D[i * inst.n + j] = inst.D[i * inst.n + k] + inst.D[k * inst.n + j];
    inst.build_unique_dists();

    int exact_opt = INF;
    int subsets = 0;
    for (int a = 0; a < inst.n; ++a)
        for (int b = a + 1; b < inst.n; ++b)
            for (int c = b + 1; c < inst.n; ++c) {
                subsets++;
                int r = inst.eval_radius({a, b, c});
                if (r < exact_opt) exact_opt = r;
            }

    Telemetry tel;
    auto sol = run_arm4_bw_pcenter_prism(inst, 0.2, 1, 42, tel);
    int r_prism = inst.eval_radius(sol);
    if (r_prism != exact_opt || tel.proven_lb != exact_opt) {
        std::cerr << "SELF_TEST FAIL: prism=" << r_prism << " lb=" << tel.proven_lb << " exact=" << exact_opt << "\n";
        return false;
    }

    // 2. 3,000-move VWTS O(1) incremental delta zero-drift verification
    Kernel K = build_reduced_kernel(inst, exact_opt - 1, false, tel);
    VWTSState st(K);
    st.init_from_open(build_initial_kernel_centers(K, nullptr, rng));
    int64_t max_drift = 0;
    for (int step = 0; step < 3000; ++step) {
        int rem_idx = static_cast<int>(rng() % st.open_list.size());
        int f_rem = st.open_list[rem_idx];
        int f_add = -1;
        for (int tries = 0; tries < 20; ++tries) {
            int cand = static_cast<int>(rng() % K.n_fac);
            if (!st.in_S[cand]) { f_add = cand; break; }
        }
        if (f_add < 0) continue;
        st.open_fac(f_add);
        st.close_fac(f_rem);
        if ((step & 7) == 0 && !st.uncov.empty()) {
            for (int u : st.uncov) {
                st.w[u] += 1;
                st.total_uncov_w += 1;
                for (int f : K.dem_facs[u]) if (!st.in_S[f]) st.delta[f] += 1;
            }
        }
        if (step % 50 == 0) max_drift = std::max(max_drift, st.check_drift());
    }
    if (max_drift != 0) {
        std::cerr << "SELF_TEST FAIL: vwts max_drift=" << max_drift << "\n";
        return false;
    }

    std::cout << "SELF_TEST PASS: exhaustive_16x3=" << subsets
              << " exact_opt=" << exact_opt
              << " proven_lb=" << tel.proven_lb
              << " vwts_moves=3000 max_drift=0\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string input_path;
    std::string mode = "BW_PCENTER_PRISM";
    std::string out_json_path;
    double time_sec = 0.5;
    int threads = 1;
    uint64_t seed = 42;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") self_test = true;
        else if (a == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_sec = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-json" && i + 1 < argc) out_json_path = argv[++i];
    }

    if (self_test) return run_self_test() ? 0 : 1;
    if (input_path.empty()) {
        std::cerr << "Usage: bw_pcenter_prism --input <file.pcenter> --mode <arm> --time <sec> --threads <T> --seed <S> [--out-json <out>]\n";
        return 2;
    }

    PCenterInstance inst;
    if (!load_instance(input_path, inst)) {
        std::cerr << "Cannot load input: " << input_path << "\n";
        return 2;
    }

    Telemetry tel;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> centers;
    if (mode == "Gonzalez_2Approx_Greedy") {
        centers = run_arm1_gonzalez_greedy(inst, seed);
    } else if (mode == "Bottleneck_1Swap_LS") {
        centers = run_arm2_bottleneck_1swap_ls(inst, seed, tel);
    } else if (mode == "Parametric_Tabu_NoWeight_NoKernel_NoPR") {
        centers = run_arm3_parametric_tabu_ablated(inst, time_sec, seed, tel);
    } else if (mode == "BW_PCENTER_PRISM") {
        centers = run_arm4_bw_pcenter_prism(inst, time_sec, threads, seed, tel);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 2;
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    centers = pad_centers(inst, std::move(centers));
    int exact_r = inst.eval_radius(centers);

    if (!out_json_path.empty()) {
        std::ofstream out(out_json_path);
        out << "{\n";
        out << "  \"metric\": \"" << inst.metric << "\",\n";
        out << "  \"n\": " << inst.n << ",\n";
        out << "  \"p\": " << inst.p << ",\n";
        out << "  \"radius\": " << exact_r << ",\n";
        out << "  \"proven_lb\": " << tel.proven_lb << ",\n";
        out << "  \"proven_optimal_blind\": " << ((tel.proven_lb == exact_r) ? "true" : "false") << ",\n";
        out << "  \"mode\": \"" << mode << "\",\n";
        out << "  \"elapsed_sec\": " << std::fixed << std::setprecision(6) << elapsed << ",\n";
        out << "  \"centers\": [";
        for (size_t i = 0; i < centers.size(); ++i) out << (i ? "," : "") << centers[i];
        out << "]\n";
        out << "}\n";
    }

    std::cout << "{"
              << "\"metric\":\"" << inst.metric << "\","
              << "\"n\":" << inst.n << ","
              << "\"p\":" << inst.p << ","
              << "\"radius\":" << exact_r << ","
              << "\"proven_lb\":" << tel.proven_lb << ","
              << "\"proven_optimal_blind\":" << ((tel.proven_lb == exact_r) ? "true" : "false") << ","
              << "\"elapsed_sec\":" << std::fixed << std::setprecision(6) << elapsed << ","
              << "\"kernel_calls\":" << tel.kernel_calls << ","
              << "\"kernel_solved\":" << tel.kernel_solved << ","
              << "\"kernel_infeasible\":" << tel.kernel_infeasible << ","
              << "\"bnb_nodes\":" << tel.bnb_nodes << ","
              << "\"bnb_proven_infeas\":" << tel.bnb_proven_infeas << ","
              << "\"vwts_iters\":" << tel.vwts_iters << ","
              << "\"vwts_hits\":" << tel.vwts_hits << ","
              << "\"swap_moves\":" << tel.swap_moves << ","
              << "\"pr_restarts\":" << tel.pr_restarts
              << "}\n";
    return 0;
}
