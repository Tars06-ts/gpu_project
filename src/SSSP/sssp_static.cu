#include <climits>
#include <cuda_runtime.h>
#include <driver_types.h>
#include "graph/csr.cuh"
#include "graph/tree.cuh"
#include "graph/types.cuh"
#include "graph/checks.cuh"
#include "SSSP/sssp_static.cuh"
#include <graph/slab.cuh>
// TODO: #include "graph/slab.cuh"  once SlabGraph supports vmfb + for_each_*_neighbor

/* ---------------------------------------------------------------------
 * Static SSSP = the "ChkNbr" loop of the dynamic update, started from scratch:
 *   init every vertex to INF, source to 0, frontier = {source},
 *   then repeat: relax out-edges of the frontier -> flagged vertices become the next frontier
 *   until the frontier is empty.
 * ------------------------------------------------------------------- */

// reset the whole tree: everything unreachable, then the source at distance 0
__global__ void d_init_tree(TreeView T, int n) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= n) return;

    T.dist[tid] = INF_DIST;
    T.parent[tid] = -1;
    T.exist[tid] = false;
    if (tid == T.source){
        T.dist[tid] = 0;
        T.exist[tid] = true;
    }

    // DONE: T.dist[tid] = INF_DIST;  T.parent[tid] = -1;  T.exist[tid] = false;
    // DONE if (tid == T.source) -> dist = 0, exist = true   (parent stays -1)
}

// Operate on one frontier vertex x: relax all of its out-edges (x -> v)
template<typename GraphViewPtr>
struct RelaxOp {
    GraphViewPtr G;
    TreeView T;

    __device__ void operator()(int* op, int n_op, bool* flags, int n_f, int tid) const {
        if (tid >=n_op) return;
        int x = op[tid];
        if (x<0 || x>= n_f) return;
        // DONE: bounds check on x (0 <= x < n_f)

        int dx = T.dist[x];
        if (dx == INF_DIST) return;
        // DONE: if dx == INF_DIST, nothing to relax from here -> return

        G->for_each_out_neighbor(x, [&] __device__ (int v, int w) {
            if (v<0 || v>= n_f || v == T.source) return;
            int cand = dx+w;
            if (cand < T.dist[v]){
                atomicMin(&T.dist[v], cand); 
                if (T.dist[v]==cand){
                    T.parent[v] = x;
                    T.exist[v] = true;
                }
                flags[v] = true;
            } 

            // DONE: skip invalid v (out of [0, n_f)) and v == T.source
            // DONE: cand = dx + w;  if (cand < T.dist[v]) -> atomicMin(&T.dist[v], cand),
            //       set parent[v] = x, exist[v] = true, flags[v] = true
            //       (same as the push half of ChkNbrOp)
            //
            // DONE (race): still open -> see d_fix_parents below. "atomicMin, then if (dist[v] == cand) parent[v] = x" can leave
            //       parent[v] inconsistent with dist[v] when two threads race.
            //       The dynamic update trusts parent[], so fix it: e.g. pack (dist, parent)
            //       into one 64-bit value and atomicMin that, or run a parent fix-up pass at the end.
        });
    }
};

// After the relaxation has converged dist[] is correct, but parent[] may be inconsistent
// (race in RelaxOp). Re-pick a parent for every reachable vertex v from its in-neighbours.
template<typename GraphViewPtr>
__global__ void d_fix_parents(GraphViewPtr G, TreeView T, int n) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= n || v == T.source) return;
    if (T.dist[v] == INF_DIST) return;

    bool found = false;
     G->for_each_in_neighbor(v, [&] __device__ (int u, int w){
        if (found || (u<0 || u>=n)) return;
        if ( T.dist[u] != INF_DIST && T.dist[u] + w == T.dist[v]){
             T.parent[v] = u; 
             T.exist[v] = true; 
             found = true; 
        }
    });
    //       });
    // DONE: if (T.dist[v] == INF_DIST) return;   (unreachable: nothing to fix)
    // DONE: bool found = false;
    //       G->for_each_in_neighbor(v, [&] __device__ (int u, int w) {
    //           // TODO: if (!found && u in [0, n) && T.dist[u] != INF_DIST && T.dist[u] + w == T.dist[v])
    //           //           { T.parent[v] = u; T.exist[v] = true; found = true; }
    //       });
}

template<typename GraphImpl>
void static_sssp(GraphImpl& graph, Tree& tree) {
    auto* d_G = graph.view();
    if (d_G == nullptr) d_G = graph.to_gpu();

    TreeView d_T = tree.view();
    if (d_T.dist == nullptr) d_T = tree.to_gpu();

    int n_v = tree.size();
    if (n_v <= 0 || d_T.source < 0 || d_T.source >= d_T.max_n_v || d_T.source >= n_v) return;
    auto pred = [] __device__ (const bool& flag) { return flag; };

    bool* d_flags = nullptr;
    int* d_frontier = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flags, sizeof(bool) * n_v));
    CUDA_CHECK(cudaMalloc(&d_frontier, sizeof(int) * n_v));

    // 1. initialise the tree
    d_init_tree<<<(n_v + 255) / 256, 256>>>(d_T, n_v);
    CUDA_CHECK(cudaGetLastError());

    // 2. frontier = {source}
    int n_front = 1;
    CUDA_CHECK(cudaMemcpy(d_frontier, &d_T.source, sizeof(int), cudaMemcpyHostToDevice));
    // DONE: copy the source vertex id into d_frontier[0] (cudaMemcpy host -> device).
    //       Assumes d_T.source is a plain int readable on the host - check TreeView.
    // DONE: what if the source is not a valid vertex of the graph? bail out early

    // 3. relax until the frontier is empty
    int iter = 0;
    while (n_front > 0 && iter++ < n_v) {
        CUDA_CHECK(cudaMemset(d_flags, 0, sizeof(bool) * n_v));
        n_front = graph.vmfb(d_frontier, n_front, RelaxOp<decltype(d_G)>{d_G, d_T},
                             d_flags, n_v, pred, d_frontier, n_v);
        // TODO (optional): safety cap on iterations (a frontier can't need more than n_v rounds)
    }
    if (n_front > 0) {
        fprintf(stderr, "static_sssp: no convergence after %d rounds (negative cycle or a bug)\n", n_v);
    } else {
        d_fix_parents<<<(n_v + 255) / 256, 256>>>(d_G, d_T, n_v);
        CUDA_CHECK(cudaGetLastError());
    }

    // DONE: if the loop stopped because of the iteration cap (n_front > 0 still), something is wrong
    //       (negative cycle or a bug) -> report it instead of silently returning
    // DONE: run the parent fix-up once relaxation has converged:
    //       d_fix_parents<<<(n_v + 255) / 256, 256>>>(d_G, d_T, n_v);
    //       CUDA_CHECK(cudaGetLastError());

    tree.mark_dirty();
    CUDA_CHECK(cudaFree(d_flags));
    CUDA_CHECK(cudaFree(d_frontier));
}

template void static_sssp<CSR>(CSR& graph, Tree& tree);
template void static_sssp<SlabGraph>(SlabGraph& graph, Tree& tree);

