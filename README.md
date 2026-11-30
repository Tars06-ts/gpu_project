# Dynamic SSSP on GPU

Single-source shortest paths on dynamic directed, weighted graphs with non-negative edges
(batches of edge insertions, deletions and vertex removals) in CUDA, using two GPU graph data structures, 
CSR with slack space and slab lists, and comparing static recomputation against incremental updates. 
CPU Dijkstra is used for verification and as a baseline.

## Topics

- Dynamic graph data structures: CSR, slab lists
- Static SSSP: frontier-based relaxation
- Dynamic SSSP: incremental tree update (Khanda et al.)
- CPU baselines: Dijkstra, CPU dynamic update

## Repository Structure

```
.
├── Makefile
├── main/                main.cu (runner)
├── include/
│   ├── graph/           igraph.h, csr.cuh, slab.cuh, cpu_csr.hpp, tree.cuh, primitives.cuh, ...
│   ├── sssp/            sssp_static.cuh, sssp_update.cuh
│   ├── cpu/             djikstra.h, dynamic_sssp.h
│   └── common/          loader.h, types.h, batch_upload.h
├── src/
│   ├── graph/           csr.cu, slab.cu, cpu_csr.cpp, tree.cu, primitives.cu
│   ├── SSSP/            sssp_static.cu, sssp_update.cu
│   ├── cpu/             djikstra.cpp, dynamic_sssp.cpp
│   └── common/          loader.cpp, batch_upload.cu
├── data/                input graphs and update batches
└── result/              reports written by the runner
```

## Requirements

- NVIDIA GPU
- CUDA Toolkit (`nvcc`, Thrust included)
- C++17 compiler
- Nsight Compute (`ncu`), optional, for kernel timings

## Build

```bash
git clone https://github.com/Tars06-ts/gpu_project.git
cd gpu_project
make                   # builds ./sssp_runner (default ARCH=sm_86)
make ARCH=sm_75        # set to your GPU's architecture
make clean
```

## Usage

```bash
./sssp_runner <graph_file> <batch_file> [options]
```

| Option | Description |
|--------|-------------|
| `--source <id>` | source vertex (default 0) |
| `--one-indexed` | vertex ids in the files start at 1 |
| `--max-vertices <N>` | reserve room for N vertices |
| `--out-prefix <name>` | prefix of the output files in `result/` |

```bash
make run     # run with the dataset set in the Makefile
make nsys    # same run under Nsight Compute, output in result/kernel_timings.csv
```

Files are looked up as given, then in `data/`.

## Input Format

**Graph file:** one edge per line, `u v [weight]` (weight defaults to 1). Lines starting with `#`, `%` or `c` are comments.
Optional header `p <n_v> [max_vertices]`.

**Batch file:** one operation per line, batches separated by a blank line or `---`.

```
I u v w     insert edge (or update its weight)
D u v       delete edge
R u         remove vertex
```

## Output

Printed report (timings, speedups, verification) and, in `result/`, the following files. `<prefix>` is the value of `--out-prefix` (default `sssp`):

- `<prefix>_timings.csv`: per-batch timings and mismatch counts
- `<prefix>_profile.csv`: per-batch timings of each GPU variant
- `<prefix>_output.txt`: final GPU shortest-path tree (`vertex parent distance`)
- `<prefix>_djikstra.txt`: final CPU Dijkstra tree
