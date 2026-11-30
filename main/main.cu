#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <string>
#include <utility>
#include <vector>
#include <cuda_runtime.h>

#include "common/loader.h"
#include "common/batch_upload.h"
#include "graph/csr.cuh"
#include "graph/tree.cuh"
#include "graph/types.cuh"
#include "graph/checks.cuh"
#include "SSSP/sssp_update.cuh"
#include "SSSP/sssp_static.cuh"
#include "graph/slab.cuh"
#include "graph/cpu_csr.hpp"
#include "cpu/dijkstra.h"
#include "cpu/dynamic_sssp.h"

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
//  DijkstraResult — lightweight verification-only Dijkstra over a std::map
//  adjacency (used by run_slab_static_profile to build ground-truth refs).
// ---------------------------------------------------------------------------
struct DijkstraResult {
    std::vector<int> dist;
    std::vector<int> parent;
    double time_ms;
};

static DijkstraResult run_cpu_dijkstra(
    int max_n_v,
    int source,
    const std::map<std::pair<int, int>, int>& edges)
{
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<std::vector<std::pair<int, int>>> adj(max_n_v);
    for (const auto& [uv, w] : edges) {
        if (uv.first >= 0 && uv.first < max_n_v && uv.second >= 0 && uv.second < max_n_v) {
            adj[uv.first].emplace_back(uv.second, w);
        }
    }

    DijkstraResult res;
    res.dist.assign(max_n_v, INF_DIST);
    res.parent.assign(max_n_v, -1);

    using P = std::pair<int, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;

    if (source >= 0 && source < max_n_v) {
        res.dist[source] = 0;
        pq.emplace(0, source);
    }

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > res.dist[u]) continue;

        for (auto [v, w] : adj[u]) {
            if (res.dist[u] != INF_DIST && res.dist[u] + w < res.dist[v]) {
                res.dist[v] = res.dist[u] + w;
                res.parent[v] = u;
                pq.emplace(res.dist[v], v);
            }
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

// compare_sssp overloads — one for SSSPResultCPU (from cpu/dijkstra.h), one for DijkstraResult
static int compare_sssp(int max_n_v, Tree& tree, const SSSPResultCPU& cpu_res, const std::string& label) {
    tree.sync_to_host();
    int mismatches = 0;
    for (int v = 0; v < max_n_v; ++v) {
        int gpu_d = tree.dis(v);
        int cpu_d = cpu_res.dist[v];
        if (gpu_d != cpu_d) {
            if (mismatches < 10) {
                std::cerr << "[" << label << "] MISMATCH at vertex " << v
                          << ": GPU dist=" << gpu_d << " (parent=" << tree.get_parent(v) << ")"
                          << ", CPU dist=" << cpu_d << " (parent=" << cpu_res.parent[v] << ")\n";
            }
            mismatches++;
        }
    }
    return mismatches;
}

static int compare_sssp(int max_n_v, Tree& tree, const DijkstraResult& dij, const std::string& label) {
    tree.sync_to_host();
    int mismatches = 0;
    for (int v = 0; v < max_n_v; ++v) {
        int gpu_d = tree.dis(v);
        int cpu_d = dij.dist[v];
        if (gpu_d != cpu_d) {
            if (mismatches < 10) {
                std::cerr << "[" << label << "] MISMATCH at vertex " << v
                          << ": GPU dist=" << gpu_d << " (parent=" << tree.get_parent(v) << ")"
                          << ", CPU dist=" << cpu_d << " (parent=" << dij.parent[v] << ")\n";
            }
            mismatches++;
        }
    }
    return mismatches;
}

static std::string resolve_data_path(const std::string& arg) {
    if (fs::exists(arg)) return arg;
    fs::path in_data = fs::path("data") / arg;
    if (fs::exists(in_data)) return in_data.string();
    return arg;
}

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " <graph_file_in_data> <batch_file_in_data> [--source <id>] [--one-indexed] [--max-vertices <N>] [--out-prefix <name>]\n";
}

struct GpuTimer {
    cudaEvent_t a, b;
    GpuTimer()  { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
    ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { CUDA_CHECK(cudaEventRecord(a)); }
    double stop() {
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

struct ProfileTotals {
    std::string label;
    double build_ms = 0, remove_ms = 0, apply_ms = 0, sssp_ms = 0, total_ms = 0;
    bool has_apply = true;      // false for dynamic mode (apply is inside update_sssp)
    int mismatches = 0;
};

// same order as main(): remove vertices, then deletions, then insertions
static void apply_batch_to_ref(std::map<std::pair<int, int>, int>& ref,
                               const HostBatch& hb, int max_n_v) {
    for (int rem_v : hb.rem) {
        for (auto it = ref.begin(); it != ref.end(); ) {
            if (it->first.first == rem_v || it->first.second == rem_v) it = ref.erase(it);
            else ++it;
        }
    }
    for (const auto& e : hb.del) ref.erase({e.u, e.v});
    for (const auto& e : hb.ins) {
        if (e.u >= 0 && e.u < max_n_v && e.v >= 0 && e.v < max_n_v) ref[{e.u, e.v}] = e.weight;
    }
}

// graph must already contain the initial edges
template<typename GraphImpl>
static ProfileTotals profile_variant(const std::string& label, bool dynamic_mode,
                                     GraphImpl& graph, double build_ms, size_t n_init_edges,
                                     int max_n_v, int source,
                                     const std::vector<HostBatch>& host_batches,
                                     const std::vector<DijkstraResult>& refs,
                                     std::ofstream& csv) {
    ProfileTotals tot;
    tot.label = label;
    tot.build_ms = build_ms;
    tot.has_apply = !dynamic_mode;

    Tree tree(max_n_v, source);
    tree.to_gpu();
    GpuTimer timer;

    // initial tree T_0 (static SSSP in both modes)
    timer.start();
    static_sssp(graph, tree);
    double init_ms = timer.stop();
    int mm = compare_sssp(max_n_v, tree, refs[0], label + " init");
    tot.mismatches += mm;
    csv << label << ",init," << n_init_edges << ",0,0,0," << build_ms << ","
        << init_ms << "," << (build_ms + init_ms) << "," << mm << "\n";

    for (size_t b = 0; b < host_batches.size(); ++b) {
        Batch d = upload_batch(host_batches[b]);

        timer.start();
        for (int r = 0; r < d.n_rem; ++r) graph.remove_vertex(host_batches[b].rem[r]);
        double remove_ms = timer.stop();

        double apply_ms = 0.0, sssp_ms = 0.0, total_ms = 0.0;
        if (dynamic_mode) {
            timer.start();
            update_sssp(graph, tree, d.ins, d.n_ins, d.del, d.n_del);
            total_ms = sssp_ms = timer.stop();
        } else {
            timer.start();
            graph.apply(d.ins, d.n_ins, d.del, d.n_del);
            apply_ms = timer.stop();
            timer.start();
            static_sssp(graph, tree);
            sssp_ms = timer.stop();
            total_ms = apply_ms + sssp_ms;
        }

        mm = compare_sssp(max_n_v, tree, refs[b + 1], label + " batch " + std::to_string(b));
        tot.mismatches += mm;
        tot.remove_ms += remove_ms;
        tot.apply_ms  += apply_ms;
        tot.sssp_ms   += sssp_ms;
        tot.total_ms  += total_ms;

        csv << label << "," << b << "," << d.n_ins << "," << d.n_del << "," << d.n_rem << ","
            << remove_ms << ",";
        if (dynamic_mode) csv << "NA"; else csv << apply_ms;
        csv << "," << sssp_ms << "," << total_ms << "," << mm << "\n";

        free_batch(d);
    }
    return tot;
}

// ============================================================================
//  Pretty-printing helpers for the final profiling report
// ============================================================================

static void print_separator(int width = 100) {
    for (int i = 0; i < width; ++i) std::putchar('=');
    std::putchar('\n');
}

static void print_thin_separator(int width = 100) {
    for (int i = 0; i < width; ++i) std::putchar('-');
    std::putchar('\n');
}

static void print_centered(const char* text, int width = 100) {
    int len = (int)std::strlen(text);
    int pad = (width - len) / 2;
    if (pad < 0) pad = 0;
    for (int i = 0; i < pad; ++i) std::putchar(' ');
    std::printf("%s\n", text);
}

static void print_profile_row(const ProfileTotals& t) {
    char apply_buf[32];
    if (t.has_apply) std::snprintf(apply_buf, sizeof(apply_buf), "%10.3f", t.apply_ms);
    else             std::snprintf(apply_buf, sizeof(apply_buf), "    -     ");
    std::printf("  %-18s %10.3f %12.3f %10s %12.3f %12.3f   %s\n",
                t.label.c_str(), t.build_ms, t.remove_ms, apply_buf, t.sssp_ms, t.total_ms,
                t.mismatches == 0 ? "PASS" : ("FAIL(" + std::to_string(t.mismatches) + ")").c_str());
}

static void print_full_profiling_report(
    // Graph metadata
    int n_v, int max_n_v, int source, size_t init_n_e, int n_batches, int reachable,
    // CSR + dynamic update (GPU) totals from main loop
    double csr_dyn_init_ms, double csr_dyn_batch_ms, double csr_dyn_total_ms, int csr_dyn_mismatches,
    // CPU static Dijkstra totals
    double cpu_dijkstra_total_ms,
    // CPU dynamic update totals
    double cpu_dynamic_total_ms,
    // GPU variant profiles from run_slab_static_profile
    const std::vector<ProfileTotals>& gpu_variants,
    // Output file prefix
    const std::string& out_prefix)
{
    std::putchar('\n');
    print_separator();
    print_centered("PROFILING RESULTS SUMMARY");
    print_separator();

    // ---- Section 1: Graph Info ----
    std::printf("\n");
    print_centered("[ Graph Information ]");
    print_thin_separator();
    std::printf("  %-40s : %d\n",    "Active vertices (n_v)", n_v);
    std::printf("  %-40s : %d\n",    "Max vertex id space (max_n_v)", max_n_v);
    std::printf("  %-40s : %zu\n",   "Initial edges", init_n_e);
    std::printf("  %-40s : %d\n",    "Source vertex", source);
    std::printf("  %-40s : %d\n",    "Number of batches processed", n_batches);
    std::printf("  %-40s : %d / %d\n","Reachable vertices (final)", reachable, max_n_v);
    std::printf("\n");

    // ---- Section 2: GPU Profiling — All Variants ----
    print_separator();
    print_centered("[ GPU Profiling — Graph Structure x SSSP Strategy ]");
    print_separator();

    std::printf("  %-18s %10s %12s %10s %12s %12s   %s\n",
                "Variant", "Build(ms)", "Remove(ms)", "Apply(ms)", "SSSP(ms)", "Total(ms)", "Status");
    print_thin_separator();

    // CSR + dynamic row
    std::printf("  %-18s %10.3f %12s %10s %12.3f %12.3f   %s\n",
                "CSR+dynamic", csr_dyn_init_ms, "-", "-",
                csr_dyn_batch_ms, csr_dyn_total_ms,
                csr_dyn_mismatches == 0 ? "PASS" : ("FAIL(" + std::to_string(csr_dyn_mismatches) + ")").c_str());

    // CSR+static, Slab+static, Slab+dynamic rows
    for (const auto& r : gpu_variants) print_profile_row(r);

    std::printf("\n");
    std::printf("  Notes:\n");
    std::printf("    - Build(ms)   = time to construct the graph structure on GPU\n");
    std::printf("    - Remove(ms)  = cumulative vertex-removal time across all batches\n");
    std::printf("    - Apply(ms)   = cumulative edge insert/delete application (static modes)\n");
    std::printf("    - SSSP(ms)    = cumulative SSSP computation (static recompute or dynamic update)\n");
    std::printf("    - Total(ms)   = Apply + SSSP (batch processing only, excludes build)\n");
    std::printf("    - CSR+dynamic uses update_sssp which applies edges & updates tree in one step\n");
    std::printf("\n");

    // ---- Section 3: CPU Baselines ----
    print_separator();
    print_centered("[ CPU Baselines ]");
    print_separator();

    std::printf("  %-18s %12s   %s\n", "Method", "Total(ms)", "Description");
    print_thin_separator();
    std::printf("  %-18s %12.3f   %s\n", "Djikstra(static)",
                cpu_dijkstra_total_ms, "Full recompute from scratch per batch");
    std::printf("  %-18s %12.3f   %s\n", "Dynamic update",
                cpu_dynamic_total_ms, "Incremental Khanda et al. algorithm");
    std::printf("\n");

    // ---- Section 4: Speedup Comparison ----
    print_separator();
    print_centered("[ Speedup Analysis — GPU vs CPU ]");
    print_separator();

    std::printf("  %-40s %10s %10s %10s\n", "Comparison", "GPU(ms)", "CPU(ms)", "Speedup");
    print_thin_separator();

    auto print_speedup = [](const char* label, double gpu_ms, double cpu_ms) {
        if (gpu_ms > 0.0 && cpu_ms > 0.0) {
            std::printf("  %-40s %10.3f %10.3f %9.2fx\n", label, gpu_ms, cpu_ms, cpu_ms / gpu_ms);
        } else {
            std::printf("  %-40s %10.3f %10.3f %10s\n", label, gpu_ms, cpu_ms, "N/A");
        }
    };

    // CSR+dynamic vs CPU Dijkstra (static)
    print_speedup("CSR+dynamic vs CPU Djikstra", csr_dyn_batch_ms, cpu_dijkstra_total_ms);
    // CSR+dynamic vs CPU dynamic
    print_speedup("CSR+dynamic vs CPU Dynamic", csr_dyn_batch_ms, cpu_dynamic_total_ms);

    // Other GPU variants vs CPU Dijkstra
    for (const auto& r : gpu_variants) {
        std::string vs_dij = r.label + " vs CPU Djikstra";
        std::string vs_dyn = r.label + " vs CPU Dynamic";
        print_speedup(vs_dij.c_str(), r.total_ms, cpu_dijkstra_total_ms);
        print_speedup(vs_dyn.c_str(), r.total_ms, cpu_dynamic_total_ms);
    }

    std::printf("\n");

    // ---- Section 5: GPU Variant Head-to-Head ----
    print_separator();
    print_centered("[ GPU Head-to-Head — Batch Processing Time ]");
    print_separator();

    // Find the fastest GPU variant
    double fastest = csr_dyn_batch_ms;
    std::string fastest_name = "CSR+dynamic";
    for (const auto& r : gpu_variants) {
        if (r.total_ms < fastest) { fastest = r.total_ms; fastest_name = r.label; }
    }

    std::printf("  %-18s %12s %12s\n", "Variant", "Total(ms)", "vs Fastest");
    print_thin_separator();

    auto print_vs_fastest = [&](const char* name, double ms) {
        if (name == fastest_name) {
            std::printf("  %-18s %12.3f %10s   << fastest\n", name, ms, "1.00x");
        } else if (fastest > 0.0) {
            std::printf("  %-18s %12.3f %9.2fx\n", name, ms, ms / fastest);
        }
    };

    print_vs_fastest("CSR+dynamic", csr_dyn_batch_ms);
    for (const auto& r : gpu_variants) print_vs_fastest(r.label.c_str(), r.total_ms);

    std::printf("\n");

    // ---- Section 6: Verification Summary ----
    print_separator();
    print_centered("[ Verification Summary ]");
    print_separator();

    int total_mm = csr_dyn_mismatches;
    for (const auto& r : gpu_variants) total_mm += r.mismatches;

    std::printf("  %-18s %10s\n", "Variant", "Status");
    print_thin_separator();
    std::printf("  %-18s %10s\n", "CSR+dynamic",
                csr_dyn_mismatches == 0 ? "PASS" : ("FAIL(" + std::to_string(csr_dyn_mismatches) + ")").c_str());
    for (const auto& r : gpu_variants) {
        std::printf("  %-18s %10s\n", r.label.c_str(),
                    r.mismatches == 0 ? "PASS" : ("FAIL(" + std::to_string(r.mismatches) + ")").c_str());
    }
    print_thin_separator();
    std::printf("  %-18s %10s\n", "Overall",
                total_mm == 0 ? "ALL PASS" : ("FAIL(" + std::to_string(total_mm) + " total)").c_str());
    std::printf("\n");

    // ---- Section 7: Output Files ----
    print_separator();
    print_centered("[ Output Files ]");
    print_separator();
    std::printf("  result/%s_timings.csv      — per-batch GPU/CPU timing breakdown\n", out_prefix.c_str());
    std::printf("  result/%s_profile.csv      — per-batch profiling for all GPU variants\n", out_prefix.c_str());
    std::printf("  result/%s_output.txt       — final GPU SSSP tree\n", out_prefix.c_str());
    std::printf("  result/%s_dijkstra.txt     — final CPU Djikstra SSSP tree\n", out_prefix.c_str());
    print_separator();
    std::printf("\n");
}


static void run_slab_static_profile(int n_v, int max_n_v, int source,
                                    HostBatch& init_host_batch,
                                    const std::vector<HostBatch>& host_batches,
                                    const std::string& out_prefix,
                                    double csr_dyn_init_ms,
                                    double csr_dyn_batch_ms,
                                    double csr_dyn_total_ms,
                                    int csr_dyn_mismatches,
                                    double cpu_dijkstra_total_ms,
                                    double cpu_dynamic_total_ms,
                                    size_t init_n_e,
                                    int reachable) {
    // 1. CPU Dijkstra ground truth for the initial graph and after every batch (computed once)
    std::map<std::pair<int, int>, int> ref;
    for (const auto& e : init_host_batch.ins) {
        if (e.u >= 0 && e.u < max_n_v && e.v >= 0 && e.v < max_n_v) ref[{e.u, e.v}] = e.weight;
    }
    std::vector<DijkstraResult> refs;
    refs.push_back(run_cpu_dijkstra(max_n_v, source, ref));
    for (const auto& hb : host_batches) {
        apply_batch_to_ref(ref, hb, max_n_v);
        refs.push_back(run_cpu_dijkstra(max_n_v, source, ref));
    }

    fs::create_directories("result");
    std::ofstream csv(fs::path("result") / (out_prefix + "_profile.csv"));
    csv << "variant,batch,n_ins,n_del,n_rem,remove_ms,apply_ms,sssp_ms,total_ms,mismatches\n";

    size_t n_init = init_host_batch.ins.size();
    std::vector<ProfileTotals> results;
    GpuTimer timer;

    // 2. CSR + static recompute
    {
        CSR g(n_v, max_n_v);
        if (g.to_gpu() == nullptr) { std::cerr << "profile: CSR upload failed\n"; return; }
        Batch init = upload_batch(init_host_batch);
        timer.start();
        g.apply(init.ins, init.n_ins, nullptr, 0);
        double build_ms = timer.stop();
        free_batch(init);
        results.push_back(profile_variant("CSR+static", false, g, build_ms, n_init,
                                          max_n_v, source, host_batches, refs, csv));
    }

    // 3. Slab + static recompute
    {
        SlabGraph g(n_v, max_n_v, init_host_batch.ins.data(), (int)n_init);
        timer.start();
        if (g.to_gpu() == nullptr) { std::cerr << "profile: SlabGraph upload failed\n"; return; }
        double build_ms = timer.stop();
        results.push_back(profile_variant("Slab+static", false, g, build_ms, n_init,
                                          max_n_v, source, host_batches, refs, csv));
    }

    // 4. Slab + dynamic update
    {
        SlabGraph g(n_v, max_n_v, init_host_batch.ins.data(), (int)n_init);
        timer.start();
        if (g.to_gpu() == nullptr) { std::cerr << "profile: SlabGraph upload failed\n"; return; }
        double build_ms = timer.stop();
        results.push_back(profile_variant("Slab+dynamic", true, g, build_ms, n_init,
                                          max_n_v, source, host_batches, refs, csv));
    }
    csv.close();

    // 5. Print the full unified profiling report
    print_full_profiling_report(
        n_v, max_n_v, source, init_n_e, (int)host_batches.size(), reachable,
        csr_dyn_init_ms, csr_dyn_batch_ms, csr_dyn_total_ms, csr_dyn_mismatches,
        cpu_dijkstra_total_ms, cpu_dynamic_total_ms,
        results, out_prefix);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    std::string graph_file = resolve_data_path(argv[1]);
    std::string batch_file = resolve_data_path(argv[2]);
    std::string out_prefix = "sssp";
    int source = 0;
    LoadOptions opt;

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--source") == 0 && i + 1 < argc) {
            source = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--one-indexed") == 0) {
            opt.one_indexed = true;
        } else if (std::strcmp(argv[i], "--max-vertices") == 0 && i + 1 < argc) {
            opt.max_vertices = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--out-prefix") == 0 && i + 1 < argc) {
            out_prefix = argv[++i];
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    try {
        // 1. Load initial graph and batches from data/
        GraphData g_data = load_graph(graph_file, opt);
        if (opt.one_indexed) source -= 1;

        if (source < 0 || source >= g_data.max_n_v) {
            std::cerr << "Error: invalid source vertex " << source << "\n";
            return 1;
        }

        std::vector<HostBatch> host_batches;
        load_batch(batch_file, host_batches, opt);

        // CPU dynamic graph & static graph for verification
        CpuCSR cpu_graph(g_data.n_v, g_data.max_n_v, g_data.edges.data(), (int)g_data.edges.size());

        size_t init_n_e = g_data.edges.size();
        std::cout << "Loaded graph: n_v=" << g_data.n_v
                  << ", max_n_v=" << g_data.max_n_v
                  << ", n_e=" << init_n_e
                  << ", batches=" << host_batches.size() << "\n";

        // 2. Initialize empty CSR and Tree on GPU
        CSR graph(g_data.n_v, g_data.max_n_v);
        if (graph.to_gpu() == nullptr) {
            std::cerr << "Error: failed to upload CSR to GPU\n";
            return 1;
        }

        Tree tree(g_data.max_n_v, source);
        tree.to_gpu();

        // 3. Build initial graph G_0 and initial SSSP tree T_0 via update_sssp
        HostBatch init_host_batch;
        init_host_batch.ins = std::move(g_data.edges);
        Batch init_batch = upload_batch(init_host_batch);

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        update_sssp(graph, tree, init_batch.ins, init_batch.n_ins, nullptr, 0);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float init_gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&init_gpu_ms, start, stop));
        free_batch(init_batch);

        // Verify initial T_0 against CPU Dijkstra
        SSSPResultCPU dij = run_dijkstra(cpu_graph, source);
        SSSPResultCPU cpu_dyn = dij; // Initialize CPU dynamic state with T_0
        int init_mismatches = compare_sssp(g_data.max_n_v, tree, dij, "init");
        std::cout << "Init T_0: GPU=" << init_gpu_ms << " ms | CPU-Djikstra=" << dij.time_ms
                << " ms | Mismatches=" << init_mismatches << "\n";

        fs::create_directories("result");
        std::ofstream timing_out(fs::path("result") / (out_prefix + "_timings.csv"));
        timing_out << "batch,n_ins,n_del,n_rem,gpu_ms,cpu_dyn_ms,dijkstra_ms,mismatches\n";
        timing_out << "init," << init_n_e << ",0,0," << init_gpu_ms << ",0.0,"
                << dij.time_ms << "," << init_mismatches << "\n";

        // 5. Process each dynamic batch on GPU, run Dijkstra on CPU, and verify
        double total_gpu_ms = 0.0;
        double total_cpu_ms = 0.0;
        double total_cpu_dyn_ms = 0.0;
        int total_mismatches = init_mismatches;

        for (size_t b_idx = 0; b_idx < host_batches.size(); ++b_idx) {
            Batch d_batch = upload_batch(host_batches[b_idx]);

            for (int r = 0; r < d_batch.n_rem; ++r) {
                int rem_v = host_batches[b_idx].rem[r];
                graph.remove_vertex(rem_v);
            }

            CUDA_CHECK(cudaEventRecord(start));
            update_sssp(graph, tree, d_batch.ins, d_batch.n_ins, d_batch.del, d_batch.n_del);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float gpu_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));
            total_gpu_ms += gpu_ms;

            DynamicSSSPStats cpu_stats = update_dynamic_sssp(
                cpu_graph,
                cpu_dyn,
                host_batches[b_idx].ins.data(), (int)host_batches[b_idx].ins.size(),
                host_batches[b_idx].del.data(), (int)host_batches[b_idx].del.size(),
                source
            );
            total_cpu_dyn_ms +=  cpu_stats.time_ms;


            dij = run_dijkstra(cpu_graph, source);
            total_cpu_ms += dij.time_ms;

            int mismatches = compare_sssp(g_data.max_n_v, tree, dij, "Batch " + std::to_string(b_idx));
            total_mismatches += mismatches;
            
            std::cout << "Batch " << b_idx
                      << " (ins=" << d_batch.n_ins
                      << ", del=" << d_batch.n_del << ")"
                      << ": GPU=" << gpu_ms << " ms"
                      << " | CPU-Dynamic-Update=" << cpu_stats.time_ms << " ms"
                      << " | CPU-Static-Djikstra=" << dij.time_ms << " ms"
                      << " | Mismatches=" << mismatches << "\n";

            timing_out << b_idx << ","
                      << d_batch.n_ins << ","
                      << d_batch.n_del << ","
                      << d_batch.n_rem << ","
                      << gpu_ms << ","
                      << cpu_stats.time_ms << ","
                      << dij.time_ms << ","
                      << mismatches << "\n";

            free_batch(d_batch);
        }
        timing_out.close();

        // 6. Write final GPU and Dijkstra SSSP outputs to result/
        tree.sync_to_host();
        std::ofstream gpu_out(fs::path("result") / (out_prefix + "_output.txt"));
        std::ofstream dij_out(fs::path("result") / (out_prefix + "_dijkstra.txt"));
        gpu_out << "# vertex parent distance\n";
        dij_out << "# vertex parent distance\n";

        int reachable = 0;
        for (int v = 0; v < g_data.max_n_v; ++v) {
            int gd = tree.dis(v);
            int gp = tree.get_parent(v);
            if (gd != INF_DIST) {
                reachable++;
                gpu_out << v << " " << gp << " " << gd << "\n";
            } else {
                gpu_out << v << " -1 INF\n";
            }

            int cd = dij.dist[v];
            int cp = dij.parent[v];
            if (cd != INF_DIST) {
                dij_out << v << " " << cp << " " << cd << "\n";
            } else {
                dij_out << v << " -1 INF\n";
            }
        }
        gpu_out.close();
        dij_out.close();

        // The old plain-text summary is replaced by the unified profiling report
        // printed inside run_slab_static_profile → print_full_profiling_report.

        if (!std::getenv("SKIP_SLAB_PROFILE")) {
            run_slab_static_profile(g_data.n_v, g_data.max_n_v, source, init_host_batch,
                                    host_batches, out_prefix,
                                    (double)init_gpu_ms, total_gpu_ms,
                                    (double)init_gpu_ms + total_gpu_ms,
                                    total_mismatches,
                                    total_cpu_ms, total_cpu_dyn_ms,
                                    init_n_e, reachable);
        } else {
            // If slab profile is skipped, still print a minimal summary
            std::printf("\nSummary across %zu batches:\n", host_batches.size());
            std::printf("  Total GPU update_sssp time  : %.3f ms\n", total_gpu_ms);
            std::printf("  Total CPU Djikstra time     : %.3f ms\n", total_cpu_ms);
            std::printf("  Total CPU Dynamic time      : %.3f ms\n", total_cpu_dyn_ms);
            std::printf("  Reachable vertices          : %d / %d\n", reachable, g_data.max_n_v);
            std::printf("  Verification                : %s\n",
                        total_mismatches == 0 ? "PASS" : "FAIL");
        }
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    } catch (const std::exception& ex) {
        std::cerr << "Fatal: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
