#include "cpu/dynamic_sssp.h"
#include <chrono>
#include <climits>
#include <functional>
#include <queue>
#include <unordered_set>
#include <vector>

static constexpr int INF_DIST = INT_MAX;

DynamicSSSPStats update_dynamic_sssp(
    CpuCSR& graph,
    SSSPResultCPU& sssp,
    const Edge* ins, int n_ins,
    const Edge* del, int n_del,
    int source
) {
    auto t0 = std::chrono::high_resolution_clock::now();
    DynamicSSSPStats stats;

    // S1) Apply batch updates to the underlying graph storage
    graph.apply(const_cast<Edge*>(ins), n_ins, const_cast<Edge*>(del), n_del);

    const int n = graph.get_max_n_v();

    if (sssp.dist.size() < static_cast<size_t>(n)) {
        sssp.dist.resize(n, INF_DIST);
        sssp.parent.resize(n, -1);
    }

    // Track affected vertices
    std::unordered_set<int> aff_del_set;
    std::unordered_set<int> aff_all_set;
    std::queue<int> del_queue;


    // Phase 1) Process Deletions & Invalidate Subtrees
    // 1a) Identify 1st-level affected vertices (deleted edge was a tree edge)
    if (del != nullptr && n_del > 0) {
        for (int i = 0; i < n_del; ++i) {
            int u = del[i].u;
            int v = del[i].v;

            if (v < 0 || v >= n || v == source) continue;

            if (sssp.parent[v] == u) {
                sssp.dist[v] = INF_DIST;
                sssp.parent[v] = -1;
                if (aff_del_set.insert(v).second) {
                    del_queue.push(v);
                }
            }
        }
    }

    // A weight INCREASE on an existing tree edge (re-inserted with a larger
    // weight) invalidates v just like a deletion. dist[v] == dist[u] + old_w here,
    // so dist[u] + w > dist[v] holds when the weight went up
    if (ins != nullptr && n_ins > 0) {
        for (int i = 0; i < n_ins; ++i) {
            int u = ins[i].u;
            int v = ins[i].v;
            int w = ins[i].weight;

            if (u < 0 || u >= n || v < 0 || v >= n || v == source) continue;

            if (sssp.parent[v] == u && sssp.dist[u] != INF_DIST &&
                sssp.dist[u] + w > sssp.dist[v]) {
                sssp.dist[v] = INF_DIST;
                sssp.parent[v] = -1;
                if (aff_del_set.insert(v).second) {
                    del_queue.push(v);
                }
            }
        }
    }

    // 1b) Iteratively propagate invalidation down the SSSP tree (subtree invalidation)
    while (!del_queue.empty()) {
        int u = del_queue.front();
        del_queue.pop();

        int out_start = graph.get_out_start(u);
        int out_count = graph.get_out_count(u);

        for (int k = 0; k < out_count; ++k) {
            int v = graph.get_out_edge(out_start + k);
            if (v < 0 || v >= n || v == source) continue;

            // If v's parent is u, v belongs to the invalidated subtree
            if (sssp.parent[v] == u) {
                sssp.dist[v] = INF_DIST;
                sssp.parent[v] = -1;
                if (aff_del_set.insert(v).second) {
                    del_queue.push(v);
                }
            }
        }
    }
    stats.affected_del = static_cast<int>(aff_del_set.size());

    // Phase 2) Process Insertions
    std::unordered_set<int> aff_ins_set;
    if (ins != nullptr && n_ins > 0) {
        for (int i = 0; i < n_ins; ++i) {
            int u = ins[i].u;
            int v = ins[i].v;
            int w = ins[i].weight;

            if (u < 0 || u >= n || v < 0 || v >= n || v == source) continue;

            int du = sssp.dist[u];
            if (du != INF_DIST && du + w < sssp.dist[v]) {
                sssp.dist[v] = du + w;
                sssp.parent[v] = u;
                aff_ins_set.insert(v);
            }
        }
    }
    stats.affected_ins = static_cast<int>(aff_ins_set.size());

    // Combine all affected vertices
    aff_all_set.insert(aff_del_set.begin(), aff_del_set.end());
    aff_all_set.insert(aff_ins_set.begin(), aff_ins_set.end());
    stats.total_affected = static_cast<int>(aff_all_set.size());


    // Phase 3) Repair Phase
    // 3a) Disconnected vertices (dist == INF) pull from valid incoming neighbors
    for (int x : aff_del_set) {
        if (x == source) continue;

        int in_start = graph.get_in_start(x);
        int in_count = graph.get_in_count(x);

        for (int k = 0; k < in_count; ++k) {
            int u = graph.get_in_edge(in_start + k);
            int w = graph.get_in_weight(in_start + k);

            if (u < 0 || u >= n) continue;

            int du = sssp.dist[u];
            if (du != INF_DIST && du + w < sssp.dist[x]) {
                sssp.dist[x] = du + w;
                sssp.parent[x] = u;
            }
        }
    }

    // 3b) Priority queue forward relaxation outward from all valid affected vertices
    using P = std::pair<int, int>; // (dist, vertex)
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;

    for (int x : aff_all_set) {
        if (sssp.dist[x] != INF_DIST) {
            pq.emplace(sssp.dist[x], x);
        }
    }

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();

        if (d > sssp.dist[u]) continue;

        int out_start = graph.get_out_start(u);
        int out_count = graph.get_out_count(u);

        for (int k = 0; k < out_count; ++k) {
            int v = graph.get_out_edge(out_start + k);
            int w = graph.get_out_weight(out_start + k);

            if (v < 0 || v >= n || v == source) continue;

            // d is finite (only finite distances are pushed)
            if (d + w < sssp.dist[v]) {
                sssp.dist[v] = d + w;
                sssp.parent[v] = u;
                pq.emplace(sssp.dist[v], v);
            }
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    stats.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    sssp.time_ms = stats.time_ms;
    return stats;
}