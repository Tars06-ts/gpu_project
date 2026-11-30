#ifndef CPU_CSR_HPP
#define CPU_CSR_HPP

#include <vector>
#include <algorithm>
#include "graph/igraph.h"

// CpuCSR (CPU Dynamic Graph with Slack Space)

// Layout per vertex u:
//   Total allocated capacity = offset[u + 1] - offset[u]
//   Active (live) edges      = used[u]
//   Live edges reside in:      edges[offset[u] ... offset[u] + used[u] - 1]
//   Spare slots reside in:     edges[offset[u] + used[u] ... offset[u + 1] - 1]

class CpuCSR : public IGraph {
private:
    int max_n_v;
    int n_v, n_e;
    int max_v, min_v;

    std::vector<bool> valid;

    std::vector<int> in_offset, in_edges, in_weights, in_used;
    std::vector<int> out_offset, out_edges, out_weights, out_used;

    static constexpr int MIN_SLACK = 20;

    void rebuild_with_slack(int target_max_v,
                            const std::vector<int>* out_extra = nullptr,
                            const std::vector<int>* in_extra  = nullptr);

public:
    CpuCSR(int n_v);
    CpuCSR(int n_v, int max_n_v);
    CpuCSR(int n_v, Edge* edge_list, int n_e);
    CpuCSR(int n_v, int max_n_v, Edge* edge_list, int n_e);
    ~CpuCSR() override = default;

    int num_vertices() override;
    int num_edges() override;
    int get_in_deg(int v) override;
    int get_out_deg(int v) override;
    bool has_edge(int u, int v) override;
    int is_valid(int u) override;
    int get_weight(int u, int v) override;
    int get_in_neighbors(int u, Neighbor* buf, int n) override;
    int get_out_neighbors(int u, Neighbor* buf, int n) override;
    int edge_list(Edge* buf, int n) override;
    void remove_vertex(int u) override;
    void apply(Edge* ins, int n_ins, Edge* del, int n_del) override;

    // Fast traversal helpers for CPU Djikstra & CPU Dynamic SSSP
    inline int get_out_start(int u) const  { return out_offset[u]; }
    inline int get_out_count(int u) const  { return out_used[u]; }
    inline int get_out_edge(int idx) const { return out_edges[idx]; }
    inline int get_out_weight(int idx) const { return out_weights[idx]; }

    inline int get_in_start(int v) const   { return in_offset[v]; }
    inline int get_in_count(int v) const   { return in_used[v]; }
    inline int get_in_edge(int idx) const  { return in_edges[idx]; }
    inline int get_in_weight(int idx) const  { return in_weights[idx]; }

    inline int get_max_n_v() const { return max_n_v; }
};





#endif // CPU_CSR_HPP
