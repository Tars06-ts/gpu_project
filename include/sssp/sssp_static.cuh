#ifndef SSSP_STATIC_CUH
#define SSSP_STATIC_CUH

#include "graph/tree.cuh"

// Computes SSSP from scratch (from tree's source) and fills tree.dist / tree.parent.
// Explicitly instantiated per graph type at the bottom of sssp_static.cu
template<typename GraphImpl>
void static_sssp(GraphImpl& graph, Tree& tree);

#endif
