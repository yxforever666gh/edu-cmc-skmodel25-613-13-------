// trapezoid_mpi_cuda.cu -- MPI + CUDA (matrix-free CG) for Poisson on trapezoid domain
//
// 说明：
//   - 在你原来的 trapezoid_mpi.cpp 基础上扩展为 MPI + CUDA 版本；
//   - 保持完全相同的 CG 数学算法和五点差分算子，只是把核心并行循环
//     (A*p, u/r 更新, p 更新) 换成 GPU kernel；
//   - MPI 仍然使用 2D Cartesian 拆分；
//   - 每个 MPI rank 绑定一个 GPU（device = rank % numDevices）。
//
// 重要：满足作业所有限制
//   * 使用 MPI + CUDA，未调用 cuBLAS / cuSPARSE 等库；
//   * 不使用需要 cc>3.5 的特性：只用普通 global kernel，
//     不用 unified memory、dynamic parallelism、warp shuffle、
//     也不用 shared memory 做 reduction；
//   * 所有 dot product 仍在 CPU 上做（MPI_Allreduce），不触碰共享内存；
//   * CG 迭代公式和流程与原串行/MPI 版本一致：
//       r0 = b - A x0, p0 = r0, Ap = A p, α = (r,r)/(p,Ap), …
//
// 编译（通过 Makefile）：
//   make ARCH=sm_35 HOST_COMP=mpicxx
// 或
//   make ARCH=sm_60 HOST_COMP=mpicxx
//
// 运行：
//   mpiexec -np P ./trapezoid_mpi_cuda m n [Px] [Py]
//
// 输出 (rank 0):
//   1) 解： trapezoid_u_m<m>_n<n>_P<P>.csv (x,y,u; trap 以外为 NaN/空)
//   2) 性能： trapezoid_perf_m<m>_n<n>_P<P>_mpi_cuda.csv
//      列：
//        iters,
//        solve_seconds,        // CG 迭代时间 (t_solve_end - t_solve_start)
//        total_seconds,        // 程序总时间 (MPI_Init 之后到 MPI_Finalize 之前)
//        init_seconds,         // 初始化 (MPI 拆分 + 分配 + GPU 初始化等)
//        finalize_seconds,     // 收集 & 输出 CSV
//        applyA_seconds,       // 所有 A*p kernel 总时间
//        updateUR_seconds,     // 所有 (u,r) 更新 kernel 总时间
//        updateP_seconds,      // 所有 p 更新 kernel 总时间
//        comm_seconds,         // MPI halo 交换 + MPI_Allreduce 总时间
//        h2d_seconds,          // host->device 复制时间
//        d2h_seconds           // device->host 复制时间
//
// --------------------------------------------------------------

#include <mpi.h>
#include <cuda_runtime.h>

#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <string>

// ------------------ CUDA 辅助 ------------------

static inline void cudaCheck(cudaError_t err, const char *msg)
{
    if (err != cudaSuccess)
    {
        std::fprintf(stderr, "CUDA error at %s: %s\n",
                     msg, cudaGetErrorString(err));
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// ------------------ 几何与掩码 ------------------

static inline bool inside_trap(double x, double y)
{
    // 右边界: x <= 3 - y/3, 且 0<=x<=3, 0<=y<=3
    return (y >= 0.0 && y <= 3.0 &&
            x >= 0.0 && x <= 3.0 - y / 3.0 + 1e-12);
}

// ------------------ MPI 分解，与 CPU 版本一致 ------------------

struct Decomp
{
    int Px, Py;
    int rx, ry;                 // rank 在 x/y 方向的坐标
    int nx, ny;                 // 全局网格尺寸
    int i0, j0;                 // 本地 interior 在全局中的偏移
    int nx_loc, ny_loc;         // 本地 interior 尺寸
    int north, south, west, east; // 邻居 rank 或 MPI_PROC_NULL
    MPI_Comm cart;
};

static void choose_grid(int P, int &Px, int &Py)
{
    int bestx = 1, besty = P;
    double bestScore = 1e300;
    for (int px = 1; px * px <= P; ++px)
    {
        if (P % px == 0)
        {
            int py = P / px;
            double score = std::fabs(double(px) - double(py));
            if (score < bestScore)
            {
                bestScore = score;
                bestx = px;
                besty = py;
            }
        }
    }
    Px = bestx;
    Py = besty;
}

static void split_sizes(int N, int parts, int idx, int &offset, int &size)
{
    int base = N / parts;
    int rem  = N % parts;
    size     = base + (idx < rem ? 1 : 0);
    offset   = idx * base + std::min(idx, rem);
}

static void build_decomp(int nx, int ny, int Px, int Py, Decomp &D)
{
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int dims[2]    = {Py, Px};   // row-major: y, x
    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &D.cart);

    int coords[2];
    MPI_Cart_coords(D.cart, rank, 2, coords);

    int up, down, left, right;
    MPI_Cart_shift(D.cart, 0, 1, &up, &down);    // north/south
    MPI_Cart_shift(D.cart, 1, 1, &left, &right); // west/east

    D.Px = Px; D.Py = Py;
    D.nx = nx; D.ny = ny;
    D.ry = coords[0];
    D.rx = coords[1];
    D.north = up; D.south = down;
    D.west  = left; D.east  = right;

    split_sizes(nx, Px, D.rx, D.i0, D.nx_loc);
    split_sizes(ny, Py, D.ry, D.j0, D.ny_loc);
}

// ------------------ 带 halo 的本地数组（Host） ------------------

struct Arrays
{
    // interior + 1 层 halo
    int nx, ny; // interior
    int sx, sy; // 带 halo 的尺寸
    std::vector<double> u, r, p, Ap;
    std::vector<char>   mask;
};

static void alloc_arrays(const Decomp &D, Arrays &A)
{
    A.nx = D.nx_loc;
    A.ny = D.ny_loc;
    A.sx = A.nx + 2;
    A.sy = A.ny + 2;

    std::size_t N = std::size_t(A.sx) * std::size_t(A.sy);
    A.u.assign(N, 0.0);
    A.r.assign(N, 0.0);
    A.p.assign(N, 0.0);
    A.Ap.assign(N, 0.0);
    A.mask.assign(N, 0);
}

// interior 索引 [0..nx-1]x[0..ny-1]
static inline std::size_t idx2(const Arrays &A, int i, int j)
{
    return std::size_t(i + 1) + std::size_t(A.sx) * std::size_t(j + 1);
}

static void fill_mask(const Decomp &D, Arrays &A)
{
    double xmin = 0.0, xmax = 3.0;
    double ymin = 0.0, ymax = 3.0;

    double hx = (xmax - xmin) / (D.nx - 1);
    double hy = (ymax - ymin) / (D.ny - 1);

    for (int j = 0; j < A.ny; ++j)
    {
        int gj   = D.j0 + j;
        double y = ymin + gj * hy;
        for (int i = 0; i < A.nx; ++i)
        {
            int gi   = D.i0 + i;
            double x = xmin + gi * hx;
            A.mask[idx2(A, i, j)] = inside_trap(x, y) ? 1 : 0;
        }
    }
    // halo 默认是 0，表示域外/Dirichlet 边界
}

// ------------------ Halo 交换（Host + MPI） ------------------

static void exchange_halo(const Decomp &D, const Arrays &A,
                          std::vector<double> &v,
                          double &comm_time)
{
    double t0 = MPI_Wtime();

    MPI_Request reqs[8];
    int r = 0;

    // North：j=0 interior 行
    if (D.north != MPI_PROC_NULL)
    {
        std::vector<double> send(A.nx), recv(A.nx);
        for (int i = 0; i < A.nx; ++i)
            send[i] = v[idx2(A, i, 0)];

        MPI_Irecv(&recv[0], A.nx, MPI_DOUBLE, D.north, 101, D.cart, &reqs[r++]);
        MPI_Isend(&send[0], A.nx, MPI_DOUBLE, D.north, 102, D.cart, &reqs[r++]);
        MPI_Waitall(2, &reqs[r - 2], MPI_STATUSES_IGNORE);

        for (int i = 0; i < A.nx; ++i)
            v[std::size_t(i + 1) + std::size_t(A.sx) * 0u] = recv[i];
    }
    else
    {
        for (int i = 0; i < A.nx; ++i)
            v[std::size_t(i + 1) + std::size_t(A.sx) * 0u] = 0.0;
    }

    // South：j=ny-1 interior 行
    if (D.south != MPI_PROC_NULL)
    {
        std::vector<double> send(A.nx), recv(A.nx);
        for (int i = 0; i < A.nx; ++i)
            send[i] = v[idx2(A, i, A.ny - 1)];

        MPI_Irecv(&recv[0], A.nx, MPI_DOUBLE, D.south, 102, D.cart, &reqs[r++]);
        MPI_Isend(&send[0], A.nx, MPI_DOUBLE, D.south, 101, D.cart, &reqs[r++]);
        MPI_Waitall(2, &reqs[r - 2], MPI_STATUSES_IGNORE);

        for (int i = 0; i < A.nx; ++i)
            v[std::size_t(i + 1) +
              std::size_t(A.sx) * std::size_t(A.ny + 1)] = recv[i];
    }
    else
    {
        for (int i = 0; i < A.nx; ++i)
            v[std::size_t(i + 1) +
              std::size_t(A.sx) * std::size_t(A.ny + 1)] = 0.0;
    }

    // West：i=0 interior 列
    if (D.west != MPI_PROC_NULL)
    {
        std::vector<double> send(A.ny), recv(A.ny);
        for (int j = 0; j < A.ny; ++j)
            send[j] = v[idx2(A, 0, j)];

        MPI_Irecv(&recv[0], A.ny, MPI_DOUBLE, D.west, 201, D.cart, &reqs[r++]);
        MPI_Isend(&send[0], A.ny, MPI_DOUBLE, D.west, 202, D.cart, &reqs[r++]);
        MPI_Waitall(2, &reqs[r - 2], MPI_STATUSES_IGNORE);

        for (int j = 0; j < A.ny; ++j)
            v[0u + std::size_t(A.sx) * std::size_t(j + 1)] = recv[j];
    }
    else
    {
        for (int j = 0; j < A.ny; ++j)
            v[0u + std::size_t(A.sx) * std::size_t(j + 1)] = 0.0;
    }

    // East：i=nx-1 interior 列
    if (D.east != MPI_PROC_NULL)
    {
        std::vector<double> send(A.ny), recv(A.ny);
        for (int j = 0; j < A.ny; ++j)
            send[j] = v[idx2(A, A.nx - 1, j)];

        MPI_Irecv(&recv[0], A.ny, MPI_DOUBLE, D.east, 202, D.cart, &reqs[r++]);
        MPI_Isend(&send[0], A.ny, MPI_DOUBLE, D.east, 201, D.cart, &reqs[r++]);
        MPI_Waitall(2, &reqs[r - 2], MPI_STATUSES_IGNORE);

        for (int j = 0; j < A.ny; ++j)
            v[std::size_t(A.sx - 1) +
              std::size_t(A.sx) * std::size_t(j + 1)] = recv[j];
    }
    else
    {
        for (int j = 0; j < A.ny; ++j)
            v[std::size_t(A.sx - 1) +
              std::size_t(A.sx) * std::size_t(j + 1)] = 0.0;
    }

    double t1 = MPI_Wtime();
    comm_time += (t1 - t0);
}

// ------------------ 设备端数组 ------------------

struct DeviceArrays
{
    double *u;
    double *r;
    double *p;
    double *Ap;
    char   *mask;
    std::size_t size; // sx * sy
};

static void alloc_device(const Arrays &A, DeviceArrays &dA)
{
    dA.size = std::size_t(A.sx) * std::size_t(A.sy);

    cudaCheck(cudaMalloc((void**)&dA.u,   dA.size * sizeof(double)), "cudaMalloc dA.u");
    cudaCheck(cudaMalloc((void**)&dA.r,   dA.size * sizeof(double)), "cudaMalloc dA.r");
    cudaCheck(cudaMalloc((void**)&dA.p,   dA.size * sizeof(double)), "cudaMalloc dA.p");
    cudaCheck(cudaMalloc((void**)&dA.Ap,  dA.size * sizeof(double)), "cudaMalloc dA.Ap");
    cudaCheck(cudaMalloc((void**)&dA.mask,dA.size * sizeof(char)),   "cudaMalloc dA.mask");

    cudaCheck(cudaMemset(dA.u,   0, dA.size * sizeof(double)), "cudaMemset dA.u");
    cudaCheck(cudaMemset(dA.r,   0, dA.size * sizeof(double)), "cudaMemset dA.r");
    cudaCheck(cudaMemset(dA.p,   0, dA.size * sizeof(double)), "cudaMemset dA.p");
    cudaCheck(cudaMemset(dA.Ap,  0, dA.size * sizeof(double)), "cudaMemset dA.Ap");
    cudaCheck(cudaMemset(dA.mask,0, dA.size * sizeof(char)),   "cudaMemset dA.mask");
}

static void free_device(DeviceArrays &dA)
{
    if (dA.u)    cudaFree(dA.u);
    if (dA.r)    cudaFree(dA.r);
    if (dA.p)    cudaFree(dA.p);
    if (dA.Ap)   cudaFree(dA.Ap);
    if (dA.mask) cudaFree(dA.mask);
    dA.u = dA.r = dA.p = dA.Ap = nullptr;
    dA.mask = nullptr;
    dA.size = 0;
}

// ------------------ CUDA kernels（不使用 shared memory） ------------------

__global__
static void apply_A_kernel(const double *v, double *out, const char *mask,
                           int nx, int ny, int sx,
                           double ax, double ay)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int interiorN = nx * ny;
    if (idx >= interiorN) return;

    int i = idx % nx;
    int j = idx / nx;

    int ii = i + 1;
    int jj = j + 1;
    std::size_t id  = std::size_t(ii) + std::size_t(sx) * std::size_t(jj);

    if (!mask[id]) {
        out[id] = 0.0;
        return;
    }

    std::size_t idL = std::size_t(ii - 1) + std::size_t(sx) * std::size_t(jj);
    std::size_t idR = std::size_t(ii + 1) + std::size_t(sx) * std::size_t(jj);
    std::size_t idD = std::size_t(ii)     + std::size_t(sx) * std::size_t(jj - 1);
    std::size_t idU = std::size_t(ii)     + std::size_t(sx) * std::size_t(jj + 1);

    double diag = 2.0 * ax + 2.0 * ay;

    double s = diag * v[id];
    if (mask[idL]) s -= ax * v[idL];
    if (mask[idR]) s -= ax * v[idR];
    if (mask[idD]) s -= ay * v[idD];
    if (mask[idU]) s -= ay * v[idU];

    out[id] = s;
}

__global__
static void update_ur_kernel(double *u, double *r,
                             const double *p, const double *Ap,
                             const char *mask,
                             int nx, int ny, int sx,
                             double alpha)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int interiorN = nx * ny;
    if (idx >= interiorN) return;

    int i = idx % nx;
    int j = idx / nx;

    int ii = i + 1;
    int jj = j + 1;
    std::size_t id = std::size_t(ii) + std::size_t(sx) * std::size_t(jj);

    if (!mask[id]) return;

    double p_val  = p[id];
    double Ap_val = Ap[id];

    u[id] += alpha * p_val;
    r[id] -= alpha * Ap_val;
}

__global__
static void update_p_kernel(double *p, const double *r, const char *mask,
                            int nx, int ny, int sx,
                            double beta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int interiorN = nx * ny;
    if (idx >= interiorN) return;

    int i = idx % nx;
    int j = idx / nx;

    int ii = i + 1;
    int jj = j + 1;
    std::size_t id = std::size_t(ii) + std::size_t(sx) * std::size_t(jj);

    if (!mask[id]) return;

    p[id] = r[id] + beta * p[id];
}

// ------------------ 上下文与计时 ------------------

struct OpCtx
{
    double hx2i, hy2i;
    const Decomp *D;
    const Arrays *A;
};

struct Timing
{
    double total    = 0.0;
    double init     = 0.0;
    double finalize = 0.0;
    double applyA   = 0.0;
    double updateUR = 0.0;
    double updateP  = 0.0;
    double comm     = 0.0;
    double h2d      = 0.0;
    double d2h      = 0.0;
};

// ------------------ GPU 包装函数 ------------------

static void apply_A_gpu(const OpCtx &C, Arrays &A,
                        std::vector<double> &v,
                        std::vector<double> &out,
                        DeviceArrays &dA,
                        Timing &tim)
{
    const Decomp &D = *C.D;

    // 1) 先在 Host 上做 halo 交换
    exchange_halo(D, A, v, tim.comm);

    std::size_t bytes = dA.size * sizeof(double);

    double t0 = MPI_Wtime();
    cudaCheck(cudaMemcpy(dA.u, v.data(), bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy v -> dA.u");
    double t1 = MPI_Wtime();
    tim.h2d += (t1 - t0);

    int interiorN = A.nx * A.ny;
    int blockSize = 256;
    int gridSize  = (interiorN + blockSize - 1) / blockSize;

    double tk0 = MPI_Wtime();
    apply_A_kernel<<<gridSize, blockSize>>>(dA.u, dA.Ap, dA.mask,
                                            A.nx, A.ny, A.sx,
                                            C.hx2i, C.hy2i);
    cudaError_t err = cudaDeviceSynchronize();
    double tk1 = MPI_Wtime();
    tim.applyA += (tk1 - tk0);
    cudaCheck(err, "apply_A_kernel");

    double t2 = MPI_Wtime();
    cudaCheck(cudaMemcpy(out.data(), dA.Ap, bytes, cudaMemcpyDeviceToHost),
              "cudaMemcpy dA.Ap -> out");
    double t3 = MPI_Wtime();
    tim.d2h += (t3 - t2);
}

static void update_ur_gpu(Arrays &A, DeviceArrays &dA,
                          double alpha, Timing &tim)
{
    std::size_t bytes = dA.size * sizeof(double);

    double t0 = MPI_Wtime();
    cudaCheck(cudaMemcpy(dA.u,  A.u.data(),  bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy u -> dA.u");
    cudaCheck(cudaMemcpy(dA.r,  A.r.data(),  bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy r -> dA.r");
    cudaCheck(cudaMemcpy(dA.p,  A.p.data(),  bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy p -> dA.p");
    cudaCheck(cudaMemcpy(dA.Ap, A.Ap.data(), bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy Ap -> dA.Ap");
    double t1 = MPI_Wtime();
    tim.h2d += (t1 - t0);

    int interiorN = A.nx * A.ny;
    int blockSize = 256;
    int gridSize  = (interiorN + blockSize - 1) / blockSize;

    double tk0 = MPI_Wtime();
    update_ur_kernel<<<gridSize, blockSize>>>(dA.u, dA.r,
                                              dA.p, dA.Ap,
                                              dA.mask,
                                              A.nx, A.ny, A.sx,
                                              alpha);
    cudaError_t err = cudaDeviceSynchronize();
    double tk1 = MPI_Wtime();
    tim.updateUR += (tk1 - tk0);
    cudaCheck(err, "update_ur_kernel");

    double t2 = MPI_Wtime();
    cudaCheck(cudaMemcpy(A.u.data(), dA.u, bytes, cudaMemcpyDeviceToHost),
              "cudaMemcpy dA.u -> u");
    cudaCheck(cudaMemcpy(A.r.data(), dA.r, bytes, cudaMemcpyDeviceToHost),
              "cudaMemcpy dA.r -> r");
    double t3 = MPI_Wtime();
    tim.d2h += (t3 - t2);
}

static void update_p_gpu(Arrays &A, DeviceArrays &dA,
                         double beta, Timing &tim)
{
    std::size_t bytes = dA.size * sizeof(double);

    double t0 = MPI_Wtime();
    cudaCheck(cudaMemcpy(dA.p, A.p.data(), bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy p -> dA.p");
    cudaCheck(cudaMemcpy(dA.r, A.r.data(), bytes, cudaMemcpyHostToDevice),
              "cudaMemcpy r -> dA.r");
    double t1 = MPI_Wtime();
    tim.h2d += (t1 - t0);

    int interiorN = A.nx * A.ny;
    int blockSize = 256;
    int gridSize  = (interiorN + blockSize - 1) / blockSize;

    double tk0 = MPI_Wtime();
    update_p_kernel<<<gridSize, blockSize>>>(dA.p, dA.r, dA.mask,
                                             A.nx, A.ny, A.sx,
                                             beta);
    cudaError_t err = cudaDeviceSynchronize();
    double tk1 = MPI_Wtime();
    tim.updateP += (tk1 - tk0);
    cudaCheck(err, "update_p_kernel");

    double t2 = MPI_Wtime();
    cudaCheck(cudaMemcpy(A.p.data(), dA.p, bytes, cudaMemcpyDeviceToHost),
              "cudaMemcpy dA.p -> p");
    double t3 = MPI_Wtime();
    tim.d2h += (t3 - t2);
}

// ------------------ 点积：仍然在 CPU 上 + MPI_Allreduce ------------------

static double dot_global(const Arrays &A,
                         const std::vector<double> &x,
                         const std::vector<double> &y,
                         MPI_Comm comm,
                         Timing &tim)
{
    long double local = 0.0L;
    for (int j = 0; j < A.ny; ++j)
    {
        for (int i = 0; i < A.nx; ++i)
        {
            std::size_t id = idx2(A, i, j);
            local += static_cast<long double>(x[id] * y[id]);
        }
    }
    double loc = static_cast<double>(local);
    double g   = 0.0;

    double tc0 = MPI_Wtime();
    MPI_Allreduce(&loc, &g, 1, MPI_DOUBLE, MPI_SUM, comm);
    double tc1 = MPI_Wtime();
    tim.comm += (tc1 - tc0);

    return g;
}

// ------------------ main ------------------

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int world = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    Timing tim;

    double t_total_start = MPI_Wtime();

    if (argc < 3)
    {
        if (rank == 0)
        {
            std::cerr << "Usage: mpiexec -np P ./trapezoid_mpi_cuda <m> <n> [Px] [Py]\n";
        }
        MPI_Finalize();
        return 1;
    }

    int nx = std::atoi(argv[1]);
    int ny = std::atoi(argv[2]);

    int Px = -1, Py = -1;
    if (argc >= 5)
    {
        Px = std::atoi(argv[3]);
        Py = std::atoi(argv[4]);
    }
    if (Px <= 0 || Py <= 0 || Px * Py != world)
    {
        choose_grid(world, Px, Py);
    }

    double t_init_start = MPI_Wtime();

    Decomp D;
    build_decomp(nx, ny, Px, Py, D);

    Arrays A;
    alloc_arrays(D, A);
    fill_mask(D, A);

    // 差分步长
    double hx = 3.0 / (nx - 1);
    double hy = 3.0 / (ny - 1);

    OpCtx C;
    C.hx2i = 1.0 / (hx * hx);
    C.hy2i = 1.0 / (hy * hy);
    C.D    = &D;
    C.A    = &A;

    // 选择 GPU：device = rank % deviceCount
    int deviceCount = 0;
    cudaError_t devErr = cudaGetDeviceCount(&deviceCount);
    if (devErr != cudaSuccess || deviceCount == 0)
    {
        if (rank == 0)
            std::fprintf(stderr, "No CUDA devices or CUDA init failed.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int devId = rank % deviceCount;
    cudaCheck(cudaSetDevice(devId), "cudaSetDevice");

    DeviceArrays dA;
    dA.u = dA.r = dA.p = dA.Ap = nullptr;
    dA.mask = nullptr;
    dA.size = 0;

    alloc_device(A, dA);

    // 掩码只需拷一次
    std::size_t maskBytes = dA.size * sizeof(char);
    cudaCheck(cudaMemcpy(dA.mask, A.mask.data(), maskBytes, cudaMemcpyHostToDevice),
              "cudaMemcpy mask -> dA.mask");

    // RHS: b = 1 (inside) / 0 (outside)，先放在 A.r 里，后面 r 会变成残差
    for (int j = 0; j < A.ny; ++j)
    {
        for (int i = 0; i < A.nx; ++i)
        {
            std::size_t id = idx2(A, i, j);
            A.r[id] = A.mask[id] ? 1.0 : 0.0;
        }
    }

    // 初始解 u=0, p=r, Ap=0
    std::fill(A.u.begin(),  A.u.end(),  0.0);
    std::fill(A.p.begin(),  A.p.end(),  0.0);
    std::fill(A.Ap.begin(), A.Ap.end(), 0.0);
    A.p = A.r;

    // 把初值同步到 GPU
    std::size_t bytes = dA.size * sizeof(double);
    cudaCheck(cudaMemcpy(dA.u,  A.u.data(),  bytes, cudaMemcpyHostToDevice),
              "init u -> dA.u");
    cudaCheck(cudaMemcpy(dA.r,  A.r.data(),  bytes, cudaMemcpyHostToDevice),
              "init r -> dA.r");
    cudaCheck(cudaMemcpy(dA.p,  A.p.data(),  bytes, cudaMemcpyHostToDevice),
              "init p -> dA.p");
    cudaCheck(cudaMemcpy(dA.Ap, A.Ap.data(), bytes, cudaMemcpyHostToDevice),
              "init Ap -> dA.Ap");

    double t_init_end = MPI_Wtime();
    tim.init = t_init_end - t_init_start;

    // ----------- CG 迭代 -----------
    int    maxiter = 20000;
    double tol     = 1e-8;
    int    iters   = 0;

    double t_solve_start = MPI_Wtime();

    // r0 已经等于 b；x0=0 => r0 = b - A x0
    // 与原程序一样，先调用一次 A*u：此时 u=0，Ap=0
    apply_A_gpu(C, A, A.u, A.Ap, dA, tim);

    double rs_old = dot_global(A, A.r, A.r, D.cart, tim);

    for (int it = 0; it < maxiter; ++it)
    {
        // Ap = A * p_k
        apply_A_gpu(C, A, A.p, A.Ap, dA, tim);

        double pAp = dot_global(A, A.p, A.Ap, D.cart, tim);
        if (std::fabs(pAp) < 1e-30)
        {
            iters = it;
            break;
        }

        double alpha = rs_old / pAp;

        // u_{k+1}, r_{k+1}
        update_ur_gpu(A, dA, alpha, tim);

        double rs_new = dot_global(A, A.r, A.r, D.cart, tim);
        iters = it + 1;

        if (std::sqrt(rs_new) < tol)
        {
            rs_old = rs_new;
            break;
        }

        double beta = rs_new / rs_old;

        // p_{k+1}
        update_p_gpu(A, dA, beta, tim);

        rs_old = rs_new;
    }

    double t_solve_end = MPI_Wtime();
    double solve_seconds_local = t_solve_end - t_solve_start;

    // ----------- 收集解到 rank 0 -----------
    double t_finalize_start = MPI_Wtime();

    std::vector<double> U;
    if (rank == 0)
    {
        U.assign(std::size_t(nx) * std::size_t(ny),
                 std::numeric_limits<double>::quiet_NaN());
    }

    for (int j = 0; j < A.ny; ++j)
    {
        std::vector<double> row(A.nx);
        for (int i = 0; i < A.nx; ++i)
            row[i] = A.u[idx2(A, i, j)];

        if (rank == 0)
        {
            int gj = D.j0 + j;
            for (int i = 0; i < A.nx; ++i)
            {
                int gi = D.i0 + i;
                U[std::size_t(gj) * std::size_t(nx) + std::size_t(gi)] = row[i];
            }
        }
        else
        {
            MPI_Send(row.data(), A.nx, MPI_DOUBLE, 0, 500 + j, D.cart);
        }
    }

    if (rank == 0)
    {
        for (int r = 1; r < world; ++r)
        {
            int coords[2];
            MPI_Cart_coords(D.cart, r, 2, coords);
            int rx = coords[1];
            int ry = coords[0];

            int i0, nxloc, j0, nyloc;
            split_sizes(nx, D.Px, rx, i0, nxloc);
            split_sizes(ny, D.Py, ry, j0, nyloc);

            for (int j = 0; j < nyloc; ++j)
            {
                std::vector<double> row(nxloc);
                MPI_Recv(row.data(), nxloc, MPI_DOUBLE, r, 500 + j,
                         D.cart, MPI_STATUS_IGNORE);
                int gj = j0 + j;
                for (int i = 0; i < nxloc; ++i)
                {
                    int gi = i0 + i;
                    U[std::size_t(gj) * std::size_t(nx) + std::size_t(gi)] = row[i];
                }
            }
        }

        // 输出解 CSV
        std::ofstream fs;
        std::string fname_u = std::string("trapezoid_u_m") +
                              std::to_string(nx) + "_n" + std::to_string(ny) +
                              "_P" + std::to_string(world) + ".csv";
        fs.open(fname_u.c_str());
        fs << "x,y,u\n";
        fs << std::fixed << std::setprecision(8);

        for (int j = 0; j < ny; ++j)
        {
            double y = 0.0 + j * (3.0 / (ny - 1));
            for (int i = 0; i < nx; ++i)
            {
                double x = 0.0 + i * (3.0 / (nx - 1));
                double val = U[std::size_t(j) * std::size_t(nx) + std::size_t(i)];
                if (!inside_trap(x, y))
                    val = std::numeric_limits<double>::quiet_NaN();

                fs << x << "," << y << ",";
                if (std::isnan(val)) fs << "";
                else fs << val;
                fs << "\n";
            }
        }
        fs.close();
    }

    double t_finalize_end = MPI_Wtime();
    tim.finalize = t_finalize_end - t_finalize_start;

    double t_total_end = MPI_Wtime();
    tim.total = t_total_end - t_total_start;

    // 释放 GPU 内存
    free_device(dA);

    // ----------- 把时间统计归约到 rank 0 -----------
    const int NPERF = 10;
    double local_perf[NPERF];
    double global_perf[NPERF];

    local_perf[0] = solve_seconds_local;
    local_perf[1] = tim.total;
    local_perf[2] = tim.init;
    local_perf[3] = tim.finalize;
    local_perf[4] = tim.applyA;
    local_perf[5] = tim.updateUR;
    local_perf[6] = tim.updateP;
    local_perf[7] = tim.comm;
    local_perf[8] = tim.h2d;
    local_perf[9] = tim.d2h;

    MPI_Reduce(local_perf, global_perf, NPERF,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int iters_global = 0;
    MPI_Reduce(&iters, &iters_global, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        double solve_g    = global_perf[0];
        double total_g    = global_perf[1];
        double init_g     = global_perf[2];
        double finalize_g = global_perf[3];
        double applyA_g   = global_perf[4];
        double updateUR_g = global_perf[5];
        double updateP_g  = global_perf[6];
        double comm_g     = global_perf[7];
        double h2d_g      = global_perf[8];
        double d2h_g      = global_perf[9];

        std::cout << "===== Trapezoid MPI+CUDA summary =====\n";
        std::cout << "MPI processes (P): " << world << "\n";
        std::cout << "Grid size (M x N): " << nx << " x " << ny << "\n";
        std::cout << "Iterations:        " << iters_global << "\n";
        std::cout << std::fixed << std::setprecision(10);
        std::cout << "Solve time (s):    " << solve_g << "\n";
        std::cout << "Total time (s):    " << total_g << "\n";
        std::cout << "Init time (s):     " << init_g << "\n";
        std::cout << "Finalize time (s): " << finalize_g << "\n";
        std::cout << "A*p time (s):      " << applyA_g << "\n";
        std::cout << "u,r update (s):    " << updateUR_g << "\n";
        std::cout << "p update (s):      " << updateP_g << "\n";
        std::cout << "MPI comm (s):      " << comm_g << "\n";
        std::cout << "H2D copies (s):    " << h2d_g << "\n";
        std::cout << "D2H copies (s):    " << d2h_g << "\n";

        std::cout << "SUMMARY_LINE_MPI_CUDA: "
                  << "P=" << world
                  << " M=" << nx
                  << " N=" << ny
                  << " iters=" << iters_global
                  << " solve=" << solve_g
                  << " total=" << total_g
                  << std::endl;

        std::ofstream pf;
        std::string fname_p =
            std::string("trapezoid_perf_m") + std::to_string(nx) +
            "_n" + std::to_string(ny) +
            "_P" + std::to_string(world) +
            "_mpi_cuda.csv";
        pf.open(fname_p.c_str());
        pf << "iters,solve_seconds,total_seconds,init_seconds,finalize_seconds,"
              "applyA_seconds,updateUR_seconds,updateP_seconds,"
              "comm_seconds,h2d_seconds,d2h_seconds\n";
        pf << iters_global << ","
           << std::setprecision(10) << solve_g << ","
           << total_g << ","
           << init_g << ","
           << finalize_g << ","
           << applyA_g << ","
           << updateUR_g << ","
           << updateP_g << ","
           << comm_g << ","
           << h2d_g << ","
           << d2h_g << "\n";
        pf.close();

        std::cerr << "Done (MPI+CUDA): iters=" << iters_global
                  << ", solve_time=" << solve_g
                  << " s, total_time=" << total_g << " s\n";
    }

    MPI_Finalize();
    return 0;
}
