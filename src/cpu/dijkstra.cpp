#include "cpu/dijkstra.h"
#include <chrono>
#include <climits>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

static constexpr int INF_DIST = INT_MAX;

SSSPResultCPU run_dijkstra(const CpuCSR& graph, int source) {
    
    auto t0 = std::chrono::high_resolution_clock::now();

    // Vertex ids live in [0, max_n_v), which can be larger than num_vertices()
    // (gaps after remove_vertex, or ids activated beyond the initial n_v).
    const int n = graph.get_max_n_v();

    SSSPResultCPU res;
    res.dist.assign(n, INF_DIST);
    res.parent.assign(n, -1);

    if (source >= 0 && source < n) {
        // Min-heap storing pairs of (distance, vertex_id)
        using P = std::pair<int, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;

        res.dist[source] = 0;
        pq.emplace(0, source);

        while (!pq.empty()) {
            auto [d, u] = pq.top();
            pq.pop();

            if (d > res.dist[u]) continue;

            // Only live slots [start, start + count) are visited
            int start = graph.get_out_start(u);
            int count = graph.get_out_count(u);

            for (int i = 0; i < count; ++i) {
                int v = graph.get_out_edge(start + i);
                int w = graph.get_out_weight(start + i);

                // Relaxation (d is finite - INF entries are never pushed)
                if (d + w < res.dist[v]) {
                    res.dist[v] = d + w;
                    res.parent[v] = u;
                    pq.emplace(res.dist[v], v);
                }
            }
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}