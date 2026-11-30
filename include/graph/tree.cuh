#ifndef TREE_CUH
#define TREE_CUH

#include <climits>
#include <vector>

static constexpr int INF_DIST = INT_MAX;

struct TreeView {
    int max_n_v;
    int source;
    int* dist;
    int* parent;
    bool* exist;
};

class Tree {
private:
    int max_n_v;
    int source;
    std::vector<int> distance;
    std::vector<int> parent;
    std::vector<bool> exist;

    // Device pointers
    int* d_dist;
    int* d_parent;
    bool* d_exist;
    bool gpu_dirty;

public:
    Tree(int max_size, int src = 0);
    ~Tree();

    // Prevent accidental double-free on copy
    Tree(const Tree&) = delete;
    Tree& operator=(const Tree&) = delete;

    void modify(int vertex, int new_parent, int new_distance);
    int dis(int u);
    int get_parent(int u);
    bool edge_exist(int u, int v);

    int size() const { return max_n_v; }
    int get_source() const { return source; }

    TreeView to_gpu();
    TreeView view() const;

    void mark_dirty() { gpu_dirty = true; }
    void sync_to_host();
    void free_gpu();
};

#endif // TREE_CUH
