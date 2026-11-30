#include <cuda_runtime.h>
#include "graph/checks.cuh"
#include "graph/tree.cuh"

Tree::Tree(int max_size, int src)
    : max_n_v(max_size), source(src),
      distance(max_size, INF_DIST),
      parent(max_size, -1),
      exist(max_size, false),
      d_dist(nullptr), d_parent(nullptr), d_exist(nullptr),
      gpu_dirty(false) {
    if (src >= 0 && src < max_size) {
        distance[src] = 0;
        parent[src] = -1;
        exist[src] = true;
    }
}

Tree::~Tree() {
    free_gpu();
}

void Tree::modify(int vertex, int new_parent, int new_distance) {
    if (vertex < 0 || vertex >= max_n_v) return;
    exist[vertex] = (new_distance != INF_DIST);
    parent[vertex] = new_parent;
    distance[vertex] = new_distance;
}

int Tree::dis(int u) {
    if (gpu_dirty) sync_to_host();
    return distance[u];
}

int Tree::get_parent(int u) {
    if (gpu_dirty) sync_to_host();
    return parent[u];
}

bool Tree::edge_exist(int u, int v) {
    if (gpu_dirty) sync_to_host();
    return (v >= 0 && v < max_n_v) && (parent[v] == u);
}

TreeView Tree::to_gpu() {
    if (d_dist == nullptr) {
        CUDA_CHECK(cudaMalloc(&d_dist, sizeof(int) * max_n_v));
        CUDA_CHECK(cudaMalloc(&d_parent, sizeof(int) * max_n_v));
        CUDA_CHECK(cudaMalloc(&d_exist, sizeof(bool) * max_n_v));
    }
    CUDA_CHECK(cudaMemcpy(d_dist, distance.data(), sizeof(int) * max_n_v, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_parent, parent.data(), sizeof(int) * max_n_v, cudaMemcpyHostToDevice));

    std::vector<char> h_exist(exist.begin(), exist.end());
    CUDA_CHECK(cudaMemcpy(d_exist, h_exist.data(), sizeof(bool) * max_n_v, cudaMemcpyHostToDevice));

    gpu_dirty = false;
    return view();
}

TreeView Tree::view() const {
    return TreeView{max_n_v, source, d_dist, d_parent, d_exist};
}

void Tree::sync_to_host() {
    if (d_dist == nullptr) return;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(distance.data(), d_dist, sizeof(int) * max_n_v, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(parent.data(), d_parent, sizeof(int) * max_n_v, cudaMemcpyDeviceToHost));

    std::vector<char> h_exist(max_n_v);
    CUDA_CHECK(cudaMemcpy(h_exist.data(), d_exist, sizeof(bool) * max_n_v, cudaMemcpyDeviceToHost));
    exist.assign(h_exist.begin(), h_exist.end());

    gpu_dirty = false;
}

void Tree::free_gpu() {
    if (d_dist != nullptr) { cudaFree(d_dist); d_dist = nullptr; }
    if (d_parent != nullptr) { cudaFree(d_parent); d_parent = nullptr; }
    if (d_exist != nullptr) { cudaFree(d_exist); d_exist = nullptr; }
    gpu_dirty = false;
}
