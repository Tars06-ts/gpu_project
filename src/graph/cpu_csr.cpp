#include "graph/cpu_csr.hpp"
#include <algorithm>
#include <vector>
#include <cstring>


// Rebuild arrays with Slack Space
// Called either during initial construction, or when a vertex exhausts its slack
// capacity during dynamic batch insertions
// out_extra / in_extra: per-vertex number of edges the caller is about to insert
// right after this rebuild (reserved here so the insertion can't overflow a vertex's region)

void CpuCSR::rebuild_with_slack(int target_max_v,
                             const std::vector<int>* out_extra,
                             const std::vector<int>* in_extra) {
    int old_max_v = max_n_v;
    target_max_v = std::max(target_max_v, old_max_v);

    // Gather all currently active edges
    struct LiveEdge { int u, v, w; };
    std::vector<LiveEdge> live_edges;
    live_edges.reserve(n_e);

    for (int u = 0; u < old_max_v; ++u) {
        if (!valid[u]) continue;
        int start = out_offset[u];
        int count = out_used[u];
        for (int k = 0; k < count; ++k) {
            live_edges.push_back({u, out_edges[start + k], out_weights[start + k]});
        }
    }

    // Resize validity array
    valid.resize(target_max_v, false);

    // Compute new per-vertex capacity with slack
    // capacity = live_degree + max(MIN_SLACK, live_degree / 2)
    std::vector<int> new_out_cap(target_max_v, MIN_SLACK);
    std::vector<int> new_in_cap(target_max_v, MIN_SLACK);

    std::vector<int> live_out_deg(target_max_v, 0);
    std::vector<int> live_in_deg(target_max_v, 0);

    for (const auto& e : live_edges) {
        live_out_deg[e.u]++;
        live_in_deg[e.v]++;
    }

    // Also count the pending batch's new edges, so capacity covers them
    // (out_used / in_used are still built from the real live edges only, below)

    if (out_extra) {
        for (size_t i = 0; i < out_extra->size() && i < (size_t)target_max_v; ++i) {
            live_out_deg[i] += (*out_extra)[i];
        }
    }
    if (in_extra) {
        for (size_t i = 0; i < in_extra->size() && i < (size_t)target_max_v; ++i) {
            live_in_deg[i] += (*in_extra)[i];
        }
    }

    for (int i = 0; i < target_max_v; ++i) {
        new_out_cap[i] = live_out_deg[i] + std::max(MIN_SLACK, live_out_deg[i] / 2);
        new_in_cap[i]  = live_in_deg[i]  + std::max(MIN_SLACK, live_in_deg[i]  / 2);
    }

    // Compute prefix sums for new offsets
    out_offset.assign(target_max_v + 1, 0);
    in_offset.assign(target_max_v + 1, 0);

    for (int i = 0; i < target_max_v; ++i) {
        out_offset[i + 1] = out_offset[i] + new_out_cap[i];
        in_offset[i + 1]  = in_offset[i]  + new_in_cap[i];
    }

    int total_out_alloc = out_offset[target_max_v];
    int total_in_alloc  = in_offset[target_max_v];

    out_edges.assign(total_out_alloc, -1);
    out_weights.assign(total_out_alloc, -1);
    in_edges.assign(total_in_alloc, -1);
    in_weights.assign(total_in_alloc, -1);

    out_used.assign(target_max_v, 0);
    in_used.assign(target_max_v, 0);

    // Restore live edges into their new slots
    for (const auto& e : live_edges) {
        int out_pos = out_offset[e.u] + out_used[e.u]++;
        out_edges[out_pos]   = e.v;
        out_weights[out_pos] = e.w;

        int in_pos = in_offset[e.v] + in_used[e.v]++;
        in_edges[in_pos]   = e.u;
        in_weights[in_pos] = e.w;
    }

    max_n_v = target_max_v;
}

// Constructors

CpuCSR::CpuCSR(int n_v) : CpuCSR(n_v, std::max(n_v, 1)) {}

CpuCSR::CpuCSR(int n_v, int max_n_v) {
    this->n_v = n_v;
    this->max_n_v = std::max(n_v, max_n_v);
    this->n_e = 0;
    this->min_v = (n_v > 0) ? 0 : -1;
    this->max_v = (n_v > 0) ? n_v - 1 : -1;

    valid.assign(this->max_n_v, false);
    for (int i = 0; i < n_v; ++i) valid[i] = true;

    out_offset.assign(this->max_n_v + 1, 0);
    in_offset.assign(this->max_n_v + 1, 0);
    for (int i = 0; i < this->max_n_v; ++i) {
        out_offset[i + 1] = out_offset[i] + MIN_SLACK;
        in_offset[i + 1]  = in_offset[i]  + MIN_SLACK;
    }

    out_edges.assign(out_offset[this->max_n_v], -1);
    out_weights.assign(out_offset[this->max_n_v], -1);
    in_edges.assign(in_offset[this->max_n_v], -1);
    in_weights.assign(in_offset[this->max_n_v], -1);

    out_used.assign(this->max_n_v, 0);
    in_used.assign(this->max_n_v, 0);
}

CpuCSR::CpuCSR(int n_v, Edge* edge_list, int n_e)
    : CpuCSR(n_v, std::max(n_v, 1), edge_list, n_e) {}

CpuCSR::CpuCSR(int n_v, int max_n_v, Edge* edge_list, int n_e) {
    this->n_v = n_v;
    this->max_n_v = std::max(n_v, max_n_v);
    this->n_e = 0;
    this->min_v = (n_v > 0) ? 0 : -1;
    this->max_v = (n_v > 0) ? n_v - 1 : -1;

    valid.assign(this->max_n_v, false);
    for (int i = 0; i < n_v; ++i) valid[i] = true;

    out_offset.assign(this->max_n_v + 1, 0);
    in_offset.assign(this->max_n_v + 1, 0);
    out_used.assign(this->max_n_v, 0);
    in_used.assign(this->max_n_v, 0);

    // Apply the initial edge list as our first batch
    if (edge_list != nullptr && n_e > 0) {
        apply(edge_list, n_e, nullptr, 0);
    } else {
        rebuild_with_slack(this->max_n_v);
    }
}


// Query Methods
// -------------

int CpuCSR::num_vertices() {
    return n_v;
}

int CpuCSR::num_edges() {
    return n_e;
}

int CpuCSR::get_in_deg(int v) {
    if (v < 0 || v >= max_n_v || !valid[v]) return -1;
    return in_used[v];
}

int CpuCSR::get_out_deg(int v) {
    if (v < 0 || v >= max_n_v || !valid[v]) return -1;
    return out_used[v];
}

bool CpuCSR::has_edge(int u, int v) {
    return get_weight(u, v) != -1;
}

int CpuCSR::is_valid(int u) {
    if (u < 0 || u >= max_n_v) return 0;
    return valid[u] ? 1 : 0;
}

int CpuCSR::get_weight(int u, int v) {
    if (u < 0 || u >= max_n_v || !valid[u]) return -1;
    if (v < 0 || v >= max_n_v || !valid[v]) return -1;

    int start = out_offset[u];
    int count = out_used[u];

    for (int k = 0; k < count; ++k) {
        if (out_edges[start + k] == v) {
            return out_weights[start + k];
        }
    }
    return -1;
}

int CpuCSR::get_in_neighbors(int u, Neighbor* buf, int n) {
    if (u < 0 || u >= max_n_v || !valid[u] || buf == nullptr || n <= 0) return 0;

    int start = in_offset[u];
    int count = std::min(in_used[u], n);    // at most n neighbors filled in buffer

    for (int k = 0; k < count; ++k) {
        buf[k] = {in_edges[start + k], in_weights[start + k]};
    }

    return count;
}

int CpuCSR::get_out_neighbors(int u, Neighbor* buf, int n) {
    if (u < 0 || u >= max_n_v || !valid[u] || buf == nullptr || n <= 0) return 0;

    int start = out_offset[u];
    int count = std::min(out_used[u], n);   // at most n neighbors filled in buffer

    for (int k = 0; k < count; ++k) {
        buf[k] = {out_edges[start + k], out_weights[start + k]};
    }

    return count;
}

int CpuCSR::edge_list(Edge* buf, int n) {  // fill buffer with at most n edges
    if (buf == nullptr || n <= 0) return 0;

    int copied = 0;

    for (int u = 0; u < max_n_v && copied < n; ++u) {   // at most n edges copied into buffer
        if (!valid[u]) continue;
        int start = out_offset[u];
        int count = out_used[u];
        for (int k = 0; k < count && copied < n; ++k) {
            buf[copied++] = {u, out_edges[start + k], out_weights[start + k]};
        }
    }

    return copied;
}

// Remove Vertex (In-place)

void CpuCSR::remove_vertex(int del_v) {
    if (del_v < 0 || del_v >= max_n_v || !valid[del_v]) return;

    // S1) Remove all outgoing edges from del_v in its targets' in_edges
    int out_start = out_offset[del_v];
    int out_cnt   = out_used[del_v];
    for (int k = 0; k < out_cnt; ++k) {
        int v = out_edges[out_start + k];
        if (v >= 0 && v < max_n_v && valid[v]) {
            // Find and swap-and-pop del_v from v's in_edges
            int in_start = in_offset[v];
            int in_cnt   = in_used[v];
            for (int j = 0; j < in_cnt; ++j) {
                if (in_edges[in_start + j] == del_v) {
                    int last = in_start + in_cnt - 1;
                    in_edges[in_start + j]   = in_edges[last];
                    in_weights[in_start + j] = in_weights[last];
                    in_edges[last] = -1; in_weights[last] = -1;
                    in_used[v]--;
                    break;
                }
            }
        }
    }

    // S2) Remove all incoming edges into del_v in its sources' out_edges
    int in_start = in_offset[del_v];
    int in_cnt   = in_used[del_v];
    for (int k = 0; k < in_cnt; ++k) {
        int u = in_edges[in_start + k];
        if (u >= 0 && u < max_n_v && valid[u]) {
            int u_out_start = out_offset[u];
            int u_out_cnt   = out_used[u];
            for (int j = 0; j < u_out_cnt; ++j) {
                if (out_edges[u_out_start + j] == del_v) {
                    int last = u_out_start + u_out_cnt - 1;
                    out_edges[u_out_start + j]   = out_edges[last];
                    out_weights[u_out_start + j] = out_weights[last];
                    out_edges[last] = -1; out_weights[last] = -1;
                    out_used[u]--;
                    n_e--;
                    break;
                }
            }
        }
    }

    // S3) Mark del_v invalid and zero its counts
    n_e -= out_used[del_v];
    out_used[del_v] = 0;
    in_used[del_v] = 0;
    valid[del_v] = false;
    n_v--;

    // Update min_v and max_v boundaries
    if (del_v == min_v || del_v == max_v) {
        min_v = -1; max_v = -1;
        for (int i = 0; i < max_n_v; ++i) {
            if (valid[i]) {
                if (min_v == -1) min_v = i;
                max_v = i;
            }
        }
    }
}



// Batch Apply (In-place with Slack Space)
// ---------------------------------------

void CpuCSR::apply(Edge* ins, int n_ins, Edge* del, int n_del) {

    // Deletions (In-place swap and pop)
    if (del != nullptr && n_del > 0) {
        for (int i = 0; i < n_del; ++i) {
            int u = del[i].u;
            int v = del[i].v;
            if (u < 0 || u >= max_n_v || v < 0 || v >= max_n_v) continue;
            if (!valid[u] || !valid[v]) continue;

            // Remove from out_edges of u
            int out_start = out_offset[u];
            int out_cnt   = out_used[u];
            for (int k = 0; k < out_cnt; ++k) {
                if (out_edges[out_start + k] == v) {
                    int last = out_start + out_cnt - 1;
                    out_edges[out_start + k]   = out_edges[last];
                    out_weights[out_start + k] = out_weights[last];
                    out_edges[last] = -1; out_weights[last] = -1;
                    out_used[u]--;
                    n_e--;
                    break;
                }
            }

            // Remove from in_edges of v
            int in_start = in_offset[v];
            int in_cnt   = in_used[v];
            for (int k = 0; k < in_cnt; ++k) {
                if (in_edges[in_start + k] == u) {
                    int last = in_start + in_cnt - 1;
                    in_edges[in_start + k]   = in_edges[last];
                    in_weights[in_start + k] = in_weights[last];
                    in_edges[last] = -1; in_weights[last] = -1;
                    in_used[v]--;
                    break;
                }
            }
        }
    }

    if (ins == nullptr || n_ins <= 0) return;

    // Capacity check & dynamic reallocation if slack is exhausted
    int highest_vertex = max_n_v - 1;
    for (int i = 0; i < n_ins; ++i) {
        highest_vertex = std::max({highest_vertex, ins[i].u, ins[i].v});
    }

    bool need_rebuild = (highest_vertex >= max_n_v);

    // Per-vertex demand of this batch. Computed unconditionally (and sized to cover
    // vertices beyond max_n_v) so a rebuild can reserve room for the pending inserts

    std::vector<int> out_demand(highest_vertex + 1, 0);
    std::vector<int> in_demand(highest_vertex + 1, 0);

    for (int i = 0; i < n_ins; ++i) {
        int u = ins[i].u;
        int v = ins[i].v;
        if (u >= 0 && v >= 0) {
            // If it's already an existing edge, it's just a weight update (0 new space needed)
            if (!has_edge(u, v)) {
                out_demand[u]++;
                in_demand[v]++;
            }
        }
    }

    if (!need_rebuild) {
        // Check if any existing vertex exceeds its available slack space
        for (int i = 0; i < max_n_v; ++i) {
            int out_cap = out_offset[i + 1] - out_offset[i];
            int in_cap  = in_offset[i + 1]  - in_offset[i];
            if (out_used[i] + out_demand[i] > out_cap ||
                in_used[i]  + in_demand[i]  > in_cap) {
                need_rebuild = true;
                break;
            }
        }
    }

    if (need_rebuild) {
        // Expand capacity geometrically (1.5 times or enough for the highest vertex)
        int new_max = std::max(highest_vertex + 1, max_n_v + std::max(MIN_SLACK, max_n_v / 2));
        rebuild_with_slack(new_max, &out_demand, &in_demand);
    }


    // Insertions (In-place slot assignment)
    for (int i = 0; i < n_ins; ++i) {
        int u = ins[i].u;
        int v = ins[i].v;
        int w = ins[i].weight;
        if (u < 0 || v < 0) continue;

        // Activate vertices
        if (!valid[u]) { valid[u] = true; n_v++; }
        if (!valid[v]) { valid[v] = true; n_v++; }

        min_v = (min_v == -1) ? std::min(u, v) : std::min({min_v, u, v});
        max_v = std::max({max_v, u, v});

        // Case A: Existing edge -> In-place weight update
        int out_start = out_offset[u];
        int out_cnt   = out_used[u];
        bool found = false;

        for (int k = 0; k < out_cnt; ++k) {
            if (out_edges[out_start + k] == v) {
                out_weights[out_start + k] = w;

                // Also update in reverse edge
                int in_start = in_offset[v];
                int in_cnt   = in_used[v];
                for (int j = 0; j < in_cnt; ++j) {
                    if (in_edges[in_start + j] == u) {
                        in_weights[in_start + j] = w;
                        break;
                    }
                }
                found = true;
                break;
            }
        }

        // Case B: Brand new edge -> In-place write into spare slack slot
        if (!found) {
            int out_slot = out_offset[u] + out_used[u]++;
            out_edges[out_slot]   = v;
            out_weights[out_slot] = w;

            int in_slot = in_offset[v] + in_used[v]++;
            in_edges[in_slot]   = u;
            in_weights[in_slot] = w;

            n_e++;
        }
    }
}