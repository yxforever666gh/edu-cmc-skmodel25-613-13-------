
// No2.cpp -- C++11 + OpenMP Poisson solver with performance CSV (GCC 4.8.x friendly)
// Fixes: use std::isnan and std::strlen explicitly to avoid ambiguity.
#include <vector>
#include <utility>
#include <limits>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <cstdlib>
#include <cstring>   // std::strlen
#include <cstdio>
#include <cmath>     // std::isnan
#include <sys/stat.h>
#ifdef _OPENMP
  #include <omp.h>
#else
  inline void omp_set_num_threads(int) {}
  inline double omp_get_wtime(){ return 0.0; }
#endif

struct Grid {
    int nx, ny;
    double xmin, xmax, ymin, ymax, hx, hy;
    std::vector<double> xs, ys;
    std::vector<char> mask;
    std::vector<int> idx;
    std::vector<std::pair<int,int>> unknowns;
};

static inline bool inside_trapezoid(double x, double y){
    if(y < 0.0 || y > 3.0 || x < 0.0) return false;
    double x_right = 3.0 - y/3.0;
    return x <= x_right + 1e-12;
}
Grid make_grid(int nx, int ny, double xmin=0, double xmax=3, double ymin=0, double ymax=3){
    Grid g;
    g.nx = nx; g.ny = ny;
    g.xmin=xmin; g.xmax=xmax; g.ymin=ymin; g.ymax=ymax;
    g.hx = (xmax - xmin) / (nx - 1);
    g.hy = (ymax - ymin) / (ny - 1);
    g.xs.resize(nx); g.ys.resize(ny);
    for(int i=0;i<nx;i++) g.xs[i] = xmin + i*g.hx;
    for(int j=0;j<ny;j++) g.ys[j] = ymin + j*g.hy;

    g.mask.assign(nx*ny, 0);
    for(int j=0;j<ny;j++){
        double y = g.ys[j];
        for(int i=0;i<nx;i++){
            double x = g.xs[i];
            g.mask[j*nx+i] = inside_trapezoid(x,y) ? 1 : 0;
        }
    }
    g.idx.assign(nx*ny, -1);
    for(int j=0, k=0; j<ny; ++j)
        for(int i=0;i<nx;i++)
            if(g.mask[j*nx+i]) { g.idx[j*nx+i] = k++; g.unknowns.emplace_back(i,j); }
    return g;
}

struct MatVec {
    const Grid& g;
    double invhx2, invhy2;
    MatVec(const Grid& gg): g(gg){
        invhx2 = 1.0/(g.hx*g.hx);
        invhy2 = 1.0/(g.hy*g.hy);
    }
    void apply(const std::vector<double>& v, std::vector<double>& out) const {
        out.assign(out.size(), 0.0);
        const int nx = g.nx, ny = g.ny;
        #pragma omp parallel for
        for(int kk=0; kk<(int)g.unknowns.size(); ++kk){
            int i = g.unknowns[kk].first;
            int j = g.unknowns[kk].second;
            double center = (2.0*invhx2 + 2.0*invhy2) * v[kk];
            if(i+1<nx && g.mask[j*nx + (i+1)]) center -= invhx2 * v[g.idx[j*nx + (i+1)]];
            if(i-1>=0 && g.mask[j*nx + (i-1)]) center -= invhx2 * v[g.idx[j*nx + (i-1)]];
            if(j+1<ny && g.mask[(j+1)*nx + i]) center -= invhy2 * v[g.idx[(j+1)*nx + i]];
            if(j-1>=0 && g.mask[(j-1)*nx + i]) center -= invhy2 * v[g.idx[(j-1)*nx + i]];
            out[kk] = center;
        }
    }
};

static inline double dot(const std::vector<double>& a, const std::vector<double>& b){
    long double s = 0.0L;
    #pragma omp parallel for reduction(+:s)
    for(int i=0;i<(int)a.size();++i) s += (long double)a[i]*b[i];
    return (double)s;
}

static bool file_exists(const char* p){
    struct stat st; return ::stat(p, &st) == 0;
}

int main(){
    int m, n, t;
    if(!(std::cin >> m >> n >> t)){
        std::cerr << "Usage: provide m n t on stdin (e.g., 400 600 8)\n";
        return 1;
    }
    if(m < 3 || n < 3) { std::cerr << "m,n must be >= 3\n"; return 1; }
    if(t < 1) t = 1;
    omp_set_num_threads(t);

    Grid g = make_grid(m, n);
    const int N = (int)g.unknowns.size();
    std::vector<double> b(N, 1.0), x(N, 0.0), r=b, p=b, Ap(N, 0.0);
    MatVec Aop(g);

    double rs_old = dot(r,r);
    const int maxiter = 10000;
    const double tol = 1e-8;
    int iters = 0;

    double t0 = omp_get_wtime();
    for(int it=0; it<maxiter; ++it){
        Aop.apply(p, Ap);
        double denom = dot(p, Ap);
        if(std::abs(denom) < 1e-30) { iters = it; break; }
        double alpha = rs_old / denom;
        #pragma omp parallel for
        for(int i=0;i<N;i++) x[i] += alpha * p[i];
        #pragma omp parallel for
        for(int i=0;i<N;i++) r[i] -= alpha * Ap[i];
        double rs_new = dot(r,r);
        if(std::sqrt(rs_new) < tol) { iters = it+1; break; }
        double beta = rs_new / rs_old;
        #pragma omp parallel for
        for(int i=0;i<N;i++) p[i] = r[i] + beta * p[i];
        rs_old = rs_new;
        iters = it+1;
    }
    double t1 = omp_get_wtime();
    double solve_seconds = t1 - t0;

    std::vector<double> U(g.nx*g.ny, std::numeric_limits<double>::quiet_NaN());
    for(size_t kk=0; kk<g.unknowns.size(); ++kk){
        int i = g.unknowns[kk].first;
        int j = g.unknowns[kk].second;
        U[j*g.nx + i] = x[kk];
    }

    // solution CSV
    std::string sname = std::string("poisson_trapezoid_m") + std::to_string(m) + "_n" + std::to_string(n) + ".csv";
    std::ofstream sout(sname.c_str());
    sout << "x,y,u\n";
    sout << std::fixed << std::setprecision(8);
    for(int j=0;j<g.ny;j++){
        for(int i=0;i<g.nx;i++){
            sout << g.xs[i] << "," << g.ys[j] << ",";
            double val = U[j*g.nx + i];
            if(std::isnan(val)) sout << ""; else sout << val;
            sout << "\n";
        }
    }

    // speedup
    double speedup = std::numeric_limits<double>::quiet_NaN();
    const char* btime_env = std::getenv("BASELINE_TIME");
    if(btime_env && std::strlen(btime_env) > 0){
        double b = atof(btime_env);
        if(b > 0) speedup = b / solve_seconds;
    } else if(file_exists("baseline_time.txt")){
        std::ifstream bin("baseline_time.txt");
        double b=0; if(bin>>b && b>0) speedup = b / solve_seconds;
    }

    // perf CSV
    std::string pname = std::string("perf_m") + std::to_string(m) + "_n" + std::to_string(n) + "_t" + std::to_string(t) + ".csv";
    std::ofstream pout(pname.c_str());
    pout << "t,iters,solve_seconds,speedup\n";
    pout << t << "," << iters << "," << std::setprecision(10) << solve_seconds << ",";
    if(std::isnan(speedup)) pout << ""; else pout << std::setprecision(10) << speedup;
    pout << "\n";

    // allow writing baseline file when T=2
    const char* wb = std::getenv("WRITE_BASELINE");
    if(wb && std::string(wb)=="1" && t==2){
        std::ofstream bout("baseline_time.txt");
        bout << std::setprecision(10) << solve_seconds << "\n";
    }

    std::cerr << "Solved with t=" << t << " in " << solve_seconds << " s, iters=" << iters << "\n";
    return 0;
}
