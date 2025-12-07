#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <chrono>

struct NodeInfo {
    int i;
    int j;
    int linearIndex;
    double x;
    double y;
};

struct Problem {
    int M;
    int N;
    int width;
    int height;
    double hx;
    double hy;
    double invHx2;
    double invHy2;
    std::vector<int> toInterior;
    std::vector<bool> inside;
    std::vector<bool> boundary;
    std::vector<NodeInfo> interiorNodes;
    std::vector<double> rhs;
};

static double xRight(double y) {
    return 3.0 - y / 3.0;
}

static Problem buildProblem(int M, int N) {
    Problem prob;
    prob.M = M;
    prob.N = N;
    prob.width = M + 1;
    prob.height = N + 1;
    prob.hx = 3.0 / static_cast<double>(M);
    prob.hy = 3.0 / static_cast<double>(N);
    prob.invHx2 = 1.0 / (prob.hx * prob.hx);
    prob.invHy2 = 1.0 / (prob.hy * prob.hy);

    const std::size_t totalNodes = static_cast<std::size_t>(prob.width) * prob.height;
    prob.toInterior.assign(totalNodes, -1);
    prob.inside.assign(totalNodes, false);
    prob.boundary.assign(totalNodes, false);

    const double tol = 1e-12;

    for (int j = 0; j < prob.height; ++j) {
        double y = j * prob.hy;
        double xr = xRight(y);
        for (int i = 0; i < prob.width; ++i) {
            double x = i * prob.hx;
            std::size_t idx = static_cast<std::size_t>(j) * prob.width + i;
            bool inside = (x <= xr + tol) && (x >= -tol) && (y >= -tol) && (y <= 3.0 + tol);
            prob.inside[idx] = inside;

            bool onBoundary = false;
            if (inside) {
                if (i == 0 || j == 0 || j == prob.N) {
                    onBoundary = true;
                } else if (x >= xr - tol) {
                    onBoundary = true;
                }
            }
            prob.boundary[idx] = onBoundary;

            if (inside && !onBoundary) {
                NodeInfo info{};
                info.i = i;
                info.j = j;
                info.linearIndex = static_cast<int>(idx);
                info.x = x;
                info.y = y;
                prob.toInterior[idx] = static_cast<int>(prob.interiorNodes.size());
                prob.interiorNodes.push_back(info);
            }
        }
    }

    // f(x,y) = 1
    prob.rhs.assign(prob.interiorNodes.size(), 1.0);

    // Dirichlet 边界值 = 0，此处如需非零可在这里改 rhs
    const double boundaryValue = 0.0;
    for (std::size_t k = 0; k < prob.interiorNodes.size(); ++k) {
        const NodeInfo& node = prob.interiorNodes[k];
        int i = node.i;
        int j = node.j;
        int base = node.linearIndex;
        if (i > 0) {
            int neighbor = base - 1;
            if (!prob.inside[neighbor] || prob.boundary[neighbor]) {
                prob.rhs[k] += prob.invHx2 * boundaryValue;
            }
        }
        if (i + 1 < prob.width) {
            int neighbor = base + 1;
            if (!prob.inside[neighbor] || prob.boundary[neighbor]) {
                prob.rhs[k] += prob.invHx2 * boundaryValue;
            }
        }
        if (j > 0) {
            int neighbor = base - prob.width;
            if (!prob.inside[neighbor] || prob.boundary[neighbor]) {
                prob.rhs[k] += prob.invHy2 * boundaryValue;
            }
        }
        if (j + 1 < prob.height) {
            int neighbor = base + prob.width;
            if (!prob.inside[neighbor] || prob.boundary[neighbor]) {
                prob.rhs[k] += prob.invHy2 * boundaryValue;
            }
        }
    }

    return prob;
}

static void applyA(const Problem& prob, const std::vector<double>& u, std::vector<double>& Au) {
    const double diag = 2.0 * (prob.invHx2 + prob.invHy2);
    Au.assign(prob.interiorNodes.size(), 0.0);

    for (std::size_t idx = 0; idx < prob.interiorNodes.size(); ++idx) {
        const NodeInfo& node = prob.interiorNodes[idx];
        double acc = diag * u[idx];

        if (node.i > 0) {
            int neighbor = node.linearIndex - 1;
            int mapIndex = prob.toInterior[neighbor];
            if (mapIndex >= 0) {
                acc -= prob.invHx2 * u[mapIndex];
            }
        }
        if (node.i + 1 < prob.width) {
            int neighbor = node.linearIndex + 1;
            int mapIndex = prob.toInterior[neighbor];
            if (mapIndex >= 0) {
                acc -= prob.invHx2 * u[mapIndex];
            }
        }
        if (node.j > 0) {
            int neighbor = node.linearIndex - prob.width;
            int mapIndex = prob.toInterior[neighbor];
            if (mapIndex >= 0) {
                acc -= prob.invHy2 * u[mapIndex];
            }
        }
        if (node.j + 1 < prob.height) {
            int neighbor = node.linearIndex + prob.width;
            int mapIndex = prob.toInterior[neighbor];
            if (mapIndex >= 0) {
                acc -= prob.invHy2 * u[mapIndex];
            }
        }

        Au[idx] = acc;
    }
}

static double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// 共轭梯度法
static std::vector<double> conjugateGradient(const Problem& prob,
    double tolerance,
    int maxIterations,
    int& iterationCount,
    double& finalResidual)
{
    const int n = static_cast<int>(prob.interiorNodes.size());
    std::vector<double> x(n, 0.0);
    if (n == 0) {
        iterationCount = 0;
        finalResidual = 0.0;
        return x;
    }

    std::vector<double> r = prob.rhs;      // r0 = b - A x0 = b
    std::vector<double> p = r;            // p0 = r0
    std::vector<double> Ap(n, 0.0);

    double rr_old = dot(r, r);
    const double tol2 = tolerance * tolerance;

    iterationCount = 0;

    while (rr_old > tol2 && iterationCount < maxIterations) {
        applyA(prob, p, Ap);

        double denom = dot(p, Ap);
        if (std::abs(denom) < 1e-20) {
            break;  // 防止除零
        }

        double alpha = rr_old / denom;

        for (int i = 0; i < n; ++i)
            x[i] += alpha * p[i];

        for (int i = 0; i < n; ++i)
            r[i] -= alpha * Ap[i];

        double rr_new = dot(r, r);
        if (rr_new < tol2) {
            rr_old = rr_new;
            break;
        }

        double beta = rr_new / rr_old;

        for (int i = 0; i < n; ++i)
            p[i] = r[i] + beta * p[i];

        rr_old = rr_new;
        iterationCount++;
    }

    finalResidual = std::sqrt(rr_old);
    return x;
}

static void writeCsv(const Problem& prob,
    const std::vector<double>& interiorValues,
    const std::string& fileName) {
    std::ofstream out(fileName);
    out << std::fixed << std::setprecision(8);
    out << "x,y,u\n";

    for (int j = 0; j < prob.height; ++j) {
        for (int i = 0; i < prob.width; ++i) {
            std::size_t idx = static_cast<std::size_t>(j) * prob.width + i;
            if (!prob.inside[idx]) {
                continue;
            }
            double value = 0.0;
            int interiorIdx = prob.toInterior[idx];
            if (interiorIdx >= 0) {
                value = interiorValues[interiorIdx];
            }
            double x = i * prob.hx;
            double y = j * prob.hy;
            out << x << ',' << y << ',' << value << '\n';
        }
    }
}

int main() {
    // 只要 400x600 和 800x1200
    const std::vector<std::pair<int, int>> grids = {
        {400, 600},
        {800, 1200}
    };
    const double tolerance = 1e-8;
    const int maxIterations = 200000;

    for (const auto& dims : grids) {
        Problem prob = buildProblem(dims.first, dims.second);

        int iterations = 0;
        double residual = 0.0;

        auto start = std::chrono::high_resolution_clock::now();
        std::vector<double> solution =
            conjugateGradient(prob, tolerance, maxIterations, iterations, residual);
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> elapsed = end - start;

        const std::string fileName = "solution_" + std::to_string(dims.first)
            + "x" + std::to_string(dims.second) + ".csv";
        writeCsv(prob, solution, fileName);

        // 只输出 iters 和 time
        std::cout << "Grid " << dims.first << "x" << dims.second
                  << ": iterations = " << iterations
                  << ", time = " << elapsed.count() << " s\n";
    }

    return 0;
}
