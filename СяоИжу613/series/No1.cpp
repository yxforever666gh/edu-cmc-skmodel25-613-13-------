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

        std::cout << "Grid " << dims.first << "x" << dims.second
                  << ": iterations = " << iterations
                  << ", time = " << elapsed.count() << " s\n";
    }

    return 0;
}
