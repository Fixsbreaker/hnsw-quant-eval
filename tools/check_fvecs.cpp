// Loads an fvecs file with hqe::read_fvecs and prints its shape, norm range
// and the first values, to check files written from Python.
// Usage: check_fvecs FILE [FILE...]

#include <cmath>
#include <cstdio>
#include <exception>

#include "hqe/io.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: check_fvecs FILE [FILE...]\n");
        return 2;
    }
    try {
        for (int a = 1; a < argc; ++a) {
            const hqe::Matrix<float> m = hqe::read_fvecs(argv[a]);
            double nmin = 1e30, nmax = 0;
            size_t bad = 0;
            for (size_t i = 0; i < m.rows; ++i) {
                double s = 0;
                for (size_t j = 0; j < m.dim; ++j) {
                    const float v = m.row(i)[j];
                    if (!std::isfinite(v)) ++bad;
                    s += double(v) * v;
                }
                nmin = std::fmin(nmin, std::sqrt(s));
                nmax = std::fmax(nmax, std::sqrt(s));
            }
            std::printf("%s: %zu x %zu, norm %.6f..%.6f, non-finite %zu, row0[0..3] %.4f %.4f %.4f %.4f\n",
                        argv[a], m.rows, m.dim, nmin, nmax, bad, m.row(0)[0], m.row(0)[1],
                        m.row(0)[2], m.row(0)[3]);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
