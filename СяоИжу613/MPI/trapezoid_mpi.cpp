
// trapezoid_mpi.cpp -- C++11 + MPI (matrix-free CG) for Poisson on trapezoid domain
// Domain: A(0,0), B(3,0), C(2,3), D(0,3). -u=1, u=0 on boundary (outside mask).
// Decomposition: Px x Py Cartesian grid (Px*Py = #ranks). If Px,Py not provided, choose square-ish.
// Inputs:
//   mpirun -np P ./trapezoid_mpi <m> <n> [Px] [Py]
// Outputs:
//   - Global solution CSV (rank 0): trapezoid_u_m<m>_n<n>_P<P>.csv  (x,y,u; NaN outside domain)
//   - Perf CSV (rank 0):           trapezoid_perf_m<m>_n<n>_P<P>.csv (iters,solve_seconds)
//
// Build: mpic++ -std=c++11 -O3 trapezoid_mpi.cpp -o trapezoid_mpi
#include <mpi.h>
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

static inline bool inside_trap(double x, double y) {
    // right boundary: x <= 3 - y/3, with x>=0, y in [0,3]
    return (y >= 0.0 && y <= 3.0 && x >= 0.0 && x <= 3.0 - y / 3.0 + 1e-12);
}

struct Decomp {
    int Px, Py;
    int rx, ry;           // rank coords
    int nx, ny;           // global nodes
    int i0, j0;           // global offsets of local interior
    int nx_loc, ny_loc;   // local interior sizes
    int north, south, west, east; // neighbor ranks or MPI_PROC_NULL
    MPI_Comm cart;
};

static void choose_grid(int P, int& Px, int& Py) {
    // square-ish
    int bestx = 1, besty = P; double bestScore = 1e300;
    for (int px = 1; px * px <= P; ++px) {
        if (P % px == 0) {
            int py = P / px;
            double score = std::fabs((double)px - (double)py);
            if (score < bestScore) {
                bestScore = score; bestx = px; besty = py;
            }
        }
    }
    Px = bestx; Py = besty;
}

static void split_sizes(int N, int parts, int idx, int& offset, int& size) {
    int base = N / parts; int rem = N % parts;
    size = base + (idx < rem ? 1 : 0);
    offset = idx * base + std::min(idx, rem);
}

static void build_decomp(int nx, int ny, int Px, int Py, Decomp& D) {
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int dims[2] = { Py, Px }; // row-major: y first then x
    int periods[2] = { 0,0 };
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &D.cart);
    int coords[2]; MPI_Cart_coords(D.cart, rank, 2, coords);
    int up, down, left, right;
    MPI_Cart_shift(D.cart, 0, 1, &up, &down);     // shift in y (north/south)
    MPI_Cart_shift(D.cart, 1, 1, &left, &right);  // shift in x (west/east)

    D.Px = Px; D.Py = Py; D.nx = nx; D.ny = ny;
    D.ry = coords[0]; D.rx = coords[1];
    D.north = up; D.south = down; D.west = left; D.east = right;

    split_sizes(nx, Px, D.rx, D.i0, D.nx_loc);
    split_sizes(ny, Py, D.ry, D.j0, D.ny_loc);
}

struct Arrays {
    // interior + 1-cell halo on each side
    int nx, ny;          // interior
    int sx, sy;          // with halos
    std::vector<double> u, r, p, Ap, tmp;
    std::vector<char> mask; // interior mask
};

static void alloc_arrays(const Decomp& D, Arrays& A) {
    A.nx = D.nx_loc; A.ny = D.ny_loc;
    A.sx = A.nx + 2; A.sy = A.ny + 2;
    size_t N = (size_t)A.sx * (size_t)A.sy;
    A.u.assign(N, 0.0);
    A.r.assign(N, 0.0);
    A.p.assign(N, 0.0);
    A.Ap.assign(N, 0.0);
    A.tmp.assign(N, 0.0);
    A.mask.assign(N, 0);
}

static inline size_t idx2(const Arrays& A, int i, int j) { // interior indices [0..nx-1],[0..ny-1]
    return (size_t)(i + 1) + (size_t)(A.sx) * (size_t)(j + 1);
}

static void fill_mask(const Decomp& D, Arrays& A) {
    double xmin = 0, xmax = 3, ymin = 0, ymax = 3;
    double hx = (xmax - xmin) / (D.nx - 1);
    double hy = (ymax - ymin) / (D.ny - 1);
    for (int j = 0; j < A.ny; ++j) {
        int gj = D.j0 + j;
        double y = ymin + gj * hy;
        for (int i = 0; i < A.nx; ++i) {
            int gi = D.i0 + i;
            double x = xmin + gi * hx;
            A.mask[idx2(A, i, j)] = inside_trap(x, y) ? 1 : 0;
        }
    }
}

// exchange halos for a given field 'v' with neighbors (1-cell width)
static void exchange_halo(const Decomp& D, const Arrays& A, std::vector<double>& v) {
    MPI_Request reqs[8]; int r = 0;
    auto at = [&](int i, int j) { return v[(size_t)i + (size_t)A.sx * (size_t)j]; };

    // pack/send North (j=1 row) -> neighbor's south halo
    if (D.north != MPI_PROC_NULL) {
        std::vector<double> send(A.nx), recv(A.nx);
        for (int i = 0; i < A.nx; i++) send[i] = v[idx2(A, i, 0)];
        MPI_Irecv(&recv[0], A.nx, MPI_DOUBLE, D.north, 101, D.cart, &reqs[r++]);
        MPI_Isend(&send[0], A.nx, MPI_DOUBLE, D.north, 102, D.cart, &reqs[r++]);
        MPI_Waitall(2, &reqs[r - 2], MPI_STATUSES_IGNORE);
        for (int i = 0; i < A.nx; i++) v[(size_t)(i + 1) + (size_t)A.sx * 0] = recv[i];
    }
    else {
        for (int i = 0; i < A.nx; i++) v[(size_t)(i + 1) + (size_t)A.sx * 0] = 0.0;
    }
    // South (last interior row)
    if (D.south != MPI_PROC_NULL) {
        std::vector<double> send(A.nx), recv(A.nx);
        for (int i = 0; i < A.nx; i++) send[i] = v[idx2(A, i, A.ny - 1)];
        MPI_Irecv(&recv[0], A.nx, MPI_DOUBLE, D.south, 102, D.cart, &reqs[r++]);
        MPI_Isend(&send[0], A.nx, MPI_DOUBLE, D.south, 101, D.cart, &reqs[r++]);
        MPI_Waitall(2, &reqs[r - 2], MPI_STATUSES_IGNORE);
        for (int i = 0; i < A.nx; i++) v[(size_t)(i + 1) + (size_t)A.sx * (A.ny + 1)] = recv[i];
    }
    else {
        for (int i = 0; i < A.nx; i++) v[(size_t)(i + 1) + (size_t)A.sx * (A.ny + 1)] = 0.0;
    }
    // West (first interior col)
    if (D.west != MPI_PROC_NULL) {
        std::vector<double> send(A.ny), recv(A.ny);
        for (int j = 0; j < A.ny; j++) send[j] = v[idx2(A, 0, j)];
        MPI_Irecv(&recv[0], A.ny, MPI_DOUBLE, D.west, 201, D.cart, &reqs[r++]);
        MPI_Isend(&send[0], A.ny, MPI_DOUBLE, D.west, 202, D.cart, &reqs[r++]);
        MPI_Waitall(2, &reqs[r - 2], MPI_STATUSES_IGNORE);
        for (int j = 0; j < A.ny; j++) v[(size_t)0 + (size_t)A.sx * (size_t)(j + 1)] = recv[j];
    }
    else {
        for (int j = 0; j < A.ny; j++) v[(size_t)0 + (size_t)A.sx * (size_t)(j + 1)] = 0.0;
    }
    // East (last interior col)
    if (D.east != MPI_PROC_NULL) {
        std::vector<double> send(A.ny), recv(A.ny);
        for (int j = 0; j < A.ny; j++) send[j] = v[idx2(A, A.nx - 1, j)];
        MPI_Irecv(&recv[0], A.ny, MPI_DOUBLE, D.east, 202, D.cart, &reqs[r++]);
        MPI_Isend(&send[0], A.ny, MPI_DOUBLE, D.east, 201, D.cart, &reqs[r++]);
        MPI_Waitall(2, &reqs[r - 2], MPI_STATUSES_IGNORE);
        for (int j = 0; j < A.ny; j++) v[(size_t)(A.sx - 1) + (size_t)A.sx * (size_t)(j + 1)] = recv[j];
    }
    else {
        for (int j = 0; j < A.ny; j++) v[(size_t)(A.sx - 1) + (size_t)A.sx * (size_t)(j + 1)] = 0.0;
    }
}

struct OpCtx {
    double hx2i, hy2i;
    const Decomp* D;
    const Arrays* A;
};

static void apply_A(const OpCtx& C, const std::vector<double>& v, std::vector<double>& out) {
    // exchange halos of v
    std::vector<double> tmp = v;
    exchange_halo(*C.D, *C.A, tmp);

    const Arrays& A = *C.A;
    const double ax = C.hx2i, ay = C.hy2i;
    const double diag = 2.0 * ax + 2.0 * ay;
    for (int j = 0; j < A.ny; j++) {
        for (int i = 0; i < A.nx; i++) {
            size_t id = idx2(A, i, j);
            if (!A.mask[id]) { out[id] = 0.0; continue; }
            double s = diag * tmp[id];
            // left
            s -= ax * (A.mask[idx2(A, i - 1, j)] ? tmp[idx2(A, i - 1, j)] : 0.0);
            // right
            s -= ax * (A.mask[idx2(A, i + 1, j)] ? tmp[idx2(A, i + 1, j)] : 0.0);
            // down
            s -= ay * (A.mask[idx2(A, i, j - 1)] ? tmp[idx2(A, i, j - 1)] : 0.0);
            // up
            s -= ay * (A.mask[idx2(A, i, j + 1)] ? tmp[idx2(A, i, j + 1)] : 0.0);
            out[id] = s;
        }
    }
}

static double dot_global(const Arrays& A, const std::vector<double>& x, const std::vector<double>& y, MPI_Comm comm) {
    long double local = 0.0L;
    for (int j = 0; j < A.ny; j++)
        for (int i = 0; i < A.nx; i++) {
            size_t id = idx2(A, i, j);
            local += (long double)x[id] * y[id];
        }
    double loc = (double)local, g;
    MPI_Allreduce(&loc, &g, 1, MPI_DOUBLE, MPI_SUM, comm);
    return g;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world, rank; MPI_Comm_size(MPI_COMM_WORLD, &world); MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc < 3) {
        if (rank == 0) std::cerr << "Usage: mpirun -np P ./trapezoid_mpi <m> <n> [Px] [Py]\n";
        MPI_Finalize(); return 1;
    }
    int nx = std::atoi(argv[1]);
    int ny = std::atoi(argv[2]);
    int Px = -1, Py = -1;
    if (argc >= 5) { Px = std::atoi(argv[3]); Py = std::atoi(argv[4]); }
    if (Px <= 0 || Py <= 0 || Px * Py != world) choose_grid(world, Px, Py);

    Decomp D; build_decomp(nx, ny, Px, Py, D);
    Arrays A; alloc_arrays(D, A);
    fill_mask(D, A);

    double hx = 3.0 / (nx - 1), hy = 3.0 / (ny - 1);
    OpCtx C{ 1.0 / (hx * hx), 1.0 / (hy * hy), &D, &A };

    // RHS b=1 on mask interior
    for (int j = 0; j < A.ny; j++)
        for (int i = 0; i < A.nx; i++) {
            size_t id = idx2(A, i, j);
            A.r[id] = A.mask[id] ? 1.0 : 0.0; // r will hold b initially
        }

    // CG solve A u = b
    // x = 0
    std::fill(A.u.begin(), A.u.end(), 0.0);
    // r = b - A*x = b
    apply_A(C, A.u, A.Ap); // Ap = A*x = 0
    // p = r
    A.p = A.r;
    double rs_old = dot_global(A, A.r, A.r, D.cart);

    int maxiter = 20000; double tol = 1e-8;
    int iters = 0;
    double t0 = MPI_Wtime();
    for (int it = 0; it < maxiter; ++it) {
        apply_A(C, A.p, A.Ap);                  // Ap = A*p
        double pAp = dot_global(A, A.p, A.Ap, D.cart);
        if (std::fabs(pAp) < 1e-30) { iters = it; break; }
        double alpha = rs_old / pAp;
        for (int j = 0; j < A.ny; j++)
            for (int i = 0; i < A.nx; i++) {
                size_t id = idx2(A, i, j);
                A.u[id] += alpha * A.p[id];
                A.r[id] -= alpha * A.Ap[id];
            }
        double rs_new = dot_global(A, A.r, A.r, D.cart);
        iters = it + 1;
        if (std::sqrt(rs_new) < tol) break;
        double beta = rs_new / rs_old;
        for (int j = 0; j < A.ny; j++)
            for (int i = 0; i < A.nx; i++) {
                size_t id = idx2(A, i, j);
                A.p[id] = A.r[id] + beta * A.p[id];
            }
        rs_old = rs_new;
    }
    double t1 = MPI_Wtime();
    double solve_seconds = t1 - t0;

    // Gather to rank 0 and write CSV
    // Root builds global U initialized NaN
    std::vector<double> U;
    if (rank == 0) U.assign((size_t)nx * (size_t)ny, std::numeric_limits<double>::quiet_NaN());

    // send local interior to root
    for (int j = 0; j < A.ny; j++) {
        std::vector<double> row(A.nx);
        for (int i = 0; i < A.nx; i++) row[i] = A.u[idx2(A, i, j)];
        if (rank == 0) {
            // place own rows
            int gj = D.j0 + j;
            for (int i = 0; i < A.nx; i++) {
                int gi = D.i0 + i;
                U[(size_t)gj * (size_t)nx + (size_t)gi] = row[i];
            }
        }
        else {
            MPI_Send(&row[0], A.nx, MPI_DOUBLE, 0, 500 + j, D.cart);
        }
    }
    if (rank == 0) {
        // receive from others
        for (int r = 1; r < world; r++) {
            int coords[2]; MPI_Cart_coords(D.cart, r, 2, coords);
            int rx = coords[1], ry = coords[0];
            int i0, nxloc, j0, nyloc;
            split_sizes(nx, D.Px, rx, i0, nxloc);
            split_sizes(ny, D.Py, ry, j0, nyloc);
            for (int j = 0; j < nyloc; j++) {
                std::vector<double> row(nxloc);
                MPI_Recv(&row[0], nxloc, MPI_DOUBLE, r, 500 + j, D.cart, MPI_STATUS_IGNORE);
                int gj = j0 + j;
                for (int i = 0; i < nxloc; i++) {
                    int gi = i0 + i;
                    U[(size_t)gj * (size_t)nx + (size_t)gi] = row[i];
                }
            }
        }
        // Write solution CSV with NaN outside trapezoid
        std::ofstream fs;
        fs.open((std::string("trapezoid_u_m") + std::to_string(nx) + "_n" + std::to_string(ny) + "_P" + std::to_string(world) + ".csv").c_str());
        fs << "x,y,u\n";
        fs << std::fixed << std::setprecision(8);
        for (int j = 0; j < ny; j++) {
            double y = 0.0 + j * (3.0 / (ny - 1));
            for (int i = 0; i < nx; i++) {
                double x = 0.0 + i * (3.0 / (nx - 1));
                double val = U[(size_t)j * (size_t)nx + (size_t)i];
                if (!inside_trap(x, y)) val = std::numeric_limits<double>::quiet_NaN();
                fs << x << "," << y << ",";
                if (std::isnan(val)) fs << ""; else fs << val;
                fs << "\n";
            }
        }
        fs.close();
        // perf CSV
        std::ofstream pf;
        pf.open((std::string("trapezoid_perf_m") + std::to_string(nx) + "_n" + std::to_string(ny) + "_P" + std::to_string(world) + ".csv").c_str());
        pf << "iters,solve_seconds\n";
        pf << iters << "," << std::setprecision(10) << solve_seconds << "\n";
        pf.close();

        // ===== Print performance summary to screen (no speedup) =====
        std::cout << "===== Trapezoid MPI summary =====\n";
        std::cout << "MPI processes (P): " << world << "\n";
        std::cout << "Grid size (M x N): " << nx << " x " << ny << "\n";
        std::cout << "Iterations:        " << iters << "\n";
        std::cout << std::fixed << std::setprecision(10);
        std::cout << "Solve time (s):    " << solve_seconds << "\n";

        // single-line summary (easy to parse)
        std::cout << "SUMMARY_LINE: P=" << world
                  << " M=" << nx
                  << " N=" << ny
                  << " iters=" << iters
                  << " time=" << std::setprecision(10) << solve_seconds
                  << std::endl;

        std::cerr << "Done: iters=" << iters << ", time=" << solve_seconds << " s\n";
    }

    MPI_Finalize();
    return 0;
}
