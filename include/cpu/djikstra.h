#ifndef CPU_DIJKSTRA_H
#define CPU_DIJKSTRA_H

#include <vector>
#include "graph/cpu_csr.hpp"

struct SSSPResultCPU {
    std::vector<int> dist;
    std::vector<int> parent;
    double time_ms;
};

// Standard binary-heap Djikstra over CpuCSR
SSSPResultCPU run_djikstra(const CpuCSR& graph, int source);

#endif