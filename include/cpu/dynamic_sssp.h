#ifndef CPU_DYNAMIC_SSSP_H
#define CPU_DYNAMIC_SSSP_H

#include <vector>
#include "graph/cpu_csr.hpp"
#include "graph/types.h"
#include "cpu/dijkstra.h"

struct DynamicSSSPStats {
    double time_ms = 0.0;
    int affected_del = 0;       // Count of vertices in invalidated subtrees
    int affected_ins = 0;       // Count of vertices directly relaxed by insertions
    int total_affected = 0;     // Total unique vertices re-evaluated
};

// Incrementally updates SSSPResultCPU (dist and parent) after edge insertions and deletions.
// Follows Khanda et al. algorithm

DynamicSSSPStats update_dynamic_sssp(
    CpuCSR& graph,
    SSSPResultCPU& sssp,
    const Edge* ins, int n_ins,
    const Edge* del, int n_del,
    int source
);

#endif // CPU_DYNAMIC_SSSP_H