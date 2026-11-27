// Small single-head CPU implementation of the Mamba-3 decode recurrence.
//
// Mamba-3 recurrence equations and state interface are adapted from the official
// state-spaces/mamba reference:
//   mamba_ssm/ops/cute/mamba3/mamba3_step_fn.py
//   mamba_ssm/modules/mamba3.py
// The upstream fused kernel is CUDA-only; this file supplies scalar and AVX2 CPU
// versions of the one-step state update. See README.md for exact scope/provenance.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(USE_AVX2) && defined(__AVX2__)
#include <immintrin.h>
#endif

struct Step {
    double a = 0.0, dt = 0.0, trap = 0.0, skip = 0.0;
    std::vector<double> x, b_raw, c_raw, b_bias, c_bias, angle_proj;
    std::vector<double> x_proj, out_proj, z, z_proj;
};

struct Data {
    uint32_t steps = 0, n = 0, p = 0, r = 0, angles = 0;
    std::vector<double> state0, b_state0, x_state0, angle_state0;
    std::vector<Step> seq;
};

struct State {
    std::vector<double> ssm, b_prev, x_prev, angle;
};

struct Scratch {
    std::vector<double> bcur, ccur, y, coeff_now, coeff_prev;
    explicit Scratch(const Data &d)
        : bcur(size_t(d.r) * d.n), ccur(size_t(d.r) * d.n), y(d.p),
          coeff_now(size_t(d.r) * d.p), coeff_prev(size_t(d.r) * d.p) {}
};

static void read_exact(std::ifstream &f, void *dst, size_t n) {
    f.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(n));
    if (!f) throw std::runtime_error("short read in input binary");
}

static std::vector<double> read_vec(std::ifstream &f, size_t n) {
    std::vector<double> v(n);
    if (n) read_exact(f, v.data(), n * sizeof(double));
    return v;
}

static Data read_data(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open input file: " + path);
    char magic[8];
    read_exact(f, magic, 8);
    if (std::memcmp(magic, "M3CPU001", 8) != 0) throw std::runtime_error("bad input magic");
    Data d;
    read_exact(f, &d.steps, sizeof(uint32_t));
    read_exact(f, &d.n, sizeof(uint32_t));
    read_exact(f, &d.p, sizeof(uint32_t));
    read_exact(f, &d.r, sizeof(uint32_t));
    read_exact(f, &d.angles, sizeof(uint32_t));
    if (d.steps != 1000 || d.n == 0 || d.p == 0 || d.r == 0) {
        throw std::runtime_error("unexpected fixture dimensions");
    }
    d.state0 = read_vec(f, size_t(d.p) * d.n);
    d.b_state0 = read_vec(f, size_t(d.r) * d.n);
    d.x_state0 = read_vec(f, d.p);
    d.angle_state0 = read_vec(f, d.angles);
    d.seq.reserve(d.steps);
    for (uint32_t i = 0; i < d.steps; ++i) {
        Step s;
        double scalars[4];
        read_exact(f, scalars, sizeof(scalars));
        s.a = scalars[0]; s.dt = scalars[1]; s.trap = scalars[2]; s.skip = scalars[3];
        s.x = read_vec(f, d.p);
        s.b_raw = read_vec(f, size_t(d.r) * d.n);
        s.c_raw = read_vec(f, size_t(d.r) * d.n);
        s.b_bias = read_vec(f, size_t(d.r) * d.n);
        s.c_bias = read_vec(f, size_t(d.r) * d.n);
        s.angle_proj = read_vec(f, d.angles);
        s.x_proj = read_vec(f, size_t(d.r) * d.p);
        s.out_proj = read_vec(f, size_t(d.r) * d.p);
        s.z = read_vec(f, d.p);
        s.z_proj = read_vec(f, size_t(d.r) * d.p);
        d.seq.emplace_back(std::move(s));
    }
    return d;
}

static void write_output(const std::string &path, const Data &d, uint32_t mode,
                         const std::vector<double> &trace) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open output: " + path);
    const char magic[8] = {'M','3','O','U','T','0','0','1'};
    f.write(magic, 8);
    const uint32_t header[5] = {d.steps, d.n, d.p, d.r, mode};
    f.write(reinterpret_cast<const char *>(header), sizeof(header));
    if (!trace.empty())
        f.write(reinterpret_cast<const char *>(trace.data()), trace.size() * sizeof(double));
    if (!f) throw std::runtime_error("failed writing output trace");
}

static void rmsnorm_bias(const std::vector<double> &v,
                         const std::vector<double> &bias,
                         std::vector<double> &out,
                         uint32_t rank, uint32_t n) {
    for (uint32_t r = 0; r < rank; ++r) {
        const size_t off = size_t(r) * n;
        double ss = 0.0;
        for (uint32_t j = 0; j < n; ++j) ss += v[off + j] * v[off + j];
        const double scale = 1.0 / std::sqrt(ss / double(n) + 1.0e-5);
        for (uint32_t j = 0; j < n; ++j) out[off + j] = v[off + j] * scale + bias[off + j];
    }
}

static void rotate_qk(std::vector<double> &v, const std::vector<double> &theta,
                      uint32_t rank, uint32_t n) {
    const bool pairwise = rank == 1; // as in Mamba3.step: SISO interleaved, MIMO split-half
    const uint32_t half = n / 2;
    for (uint32_t r = 0; r < rank; ++r) {
        const size_t off = size_t(r) * n;
        for (uint32_t i = 0; i < theta.size(); ++i) {
            const uint32_t j0 = pairwise ? 2 * i : i;
            const uint32_t j1 = pairwise ? 2 * i + 1 : i + half;
            const double c = std::cos(theta[i]), sn = std::sin(theta[i]);
            const double u = v[off + j0], w = v[off + j1];
            v[off + j0] = u * c - w * sn;
            v[off + j1] = u * sn + w * c;
        }
    }
}

static double dot_scalar(const double *a, const double *b, uint32_t n) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static double dot_dispatch(const double *a, const double *b, uint32_t n, bool simd) {
#if defined(USE_AVX2) && defined(__AVX2__)
    if (simd) {
        __m256d acc = _mm256_setzero_pd();
        uint32_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const __m256d va = _mm256_loadu_pd(a + i);
            const __m256d vb = _mm256_loadu_pd(b + i);
            acc = _mm256_add_pd(acc, _mm256_mul_pd(va, vb));
        }
        alignas(32) double lane[4];
        _mm256_store_pd(lane, acc);
        double sum = lane[0] + lane[1] + lane[2] + lane[3];
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
    }
#else
    (void)simd;
#endif
    return dot_scalar(a, b, n);
}

static void update_m3_state(const Data &d, const Step &u, State &s,
                            const std::vector<double> &bcur,
                            double alpha, double beta, double gamma, bool simd,
                            Scratch &scratch) {
    const uint32_t n = d.n, p = d.p, rcount = d.r;
    for (uint32_t pidx = 0; pidx < p; ++pidx) {
        const size_t state_off = size_t(pidx) * n;
        for (uint32_t r = 0; r < rcount; ++r) {
            const double xp = u.x_proj[size_t(r) * p + pidx];
            scratch.coeff_now[size_t(r) * p + pidx] = gamma * u.x[pidx] * xp;
            scratch.coeff_prev[size_t(r) * p + pidx] = beta * s.x_prev[pidx] * xp;
        }
        uint32_t j = 0;
#if defined(USE_AVX2) && defined(__AVX2__)
        if (simd) {
            for (; j + 4 <= n; j += 4) {
                __m256d val = _mm256_mul_pd(_mm256_set1_pd(alpha),
                                            _mm256_loadu_pd(s.ssm.data() + state_off + j));
                for (uint32_t r = 0; r < rcount; ++r) {
                    const size_t boff = size_t(r) * n + j;
                    val = _mm256_add_pd(val, _mm256_mul_pd(
                        _mm256_set1_pd(scratch.coeff_now[size_t(r) * p + pidx]), _mm256_loadu_pd(bcur.data() + boff)));
                    val = _mm256_add_pd(val, _mm256_mul_pd(
                        _mm256_set1_pd(scratch.coeff_prev[size_t(r) * p + pidx]), _mm256_loadu_pd(s.b_prev.data() + boff)));
                }
                _mm256_storeu_pd(s.ssm.data() + state_off + j, val);
            }
        }
#else
        (void)simd;
#endif
        for (; j < n; ++j) {
            double val = alpha * s.ssm[state_off + j];
            for (uint32_t r = 0; r < rcount; ++r) {
                const size_t boff = size_t(r) * n + j;
                val += scratch.coeff_now[size_t(r) * p + pidx] * bcur[boff];
                val += scratch.coeff_prev[size_t(r) * p + pidx] * s.b_prev[boff];
            }
            s.ssm[state_off + j] = val;
        }
    }
}

static void update_m2_state(const Data &d, const Step &u, State &s,
                            const std::vector<double> &bcur, double alpha, bool simd) {
    const uint32_t n = d.n, p = d.p;
    for (uint32_t pidx = 0; pidx < p; ++pidx) {
        const size_t off = size_t(pidx) * n;
        const double coeff = u.dt * u.x[pidx];
        uint32_t j = 0;
#if defined(USE_AVX2) && defined(__AVX2__)
        if (simd) {
            for (; j + 4 <= n; j += 4) {
                const __m256d old = _mm256_loadu_pd(s.ssm.data() + off + j);
                const __m256d b = _mm256_loadu_pd(bcur.data() + j);
                const __m256d val = _mm256_add_pd(
                    _mm256_mul_pd(_mm256_set1_pd(alpha), old),
                    _mm256_mul_pd(_mm256_set1_pd(coeff), b));
                _mm256_storeu_pd(s.ssm.data() + off + j, val);
            }
        }
#else
        (void)simd;
#endif
        for (; j < n; ++j)
            s.ssm[off + j] = alpha * s.ssm[off + j] + coeff * bcur[j];
    }
}

static const std::vector<double> &step_m3(const Data &d, const Step &u, State &s,
                                          bool simd, Scratch &scratch) {
    const double alpha = std::exp(u.a * u.dt);
    const double beta = (1.0 - u.trap) * u.dt * alpha;
    const double gamma = u.trap * u.dt;
    for (uint32_t i = 0; i < d.angles; ++i)
        s.angle[i] += std::tanh(u.angle_proj[i]) * u.dt * 3.14159265358979323846;
    rmsnorm_bias(u.b_raw, u.b_bias, scratch.bcur, d.r, d.n);
    rmsnorm_bias(u.c_raw, u.c_bias, scratch.ccur, d.r, d.n);
    rotate_qk(scratch.bcur, s.angle, d.r, d.n);
    rotate_qk(scratch.ccur, s.angle, d.r, d.n);

    update_m3_state(d, u, s, scratch.bcur, alpha, beta, gamma, simd, scratch);
    std::fill(scratch.y.begin(), scratch.y.end(), 0.0);
    for (uint32_t r = 0; r < d.r; ++r) {
        const size_t coff = size_t(r) * d.n;
        for (uint32_t pidx = 0; pidx < d.p; ++pidx) {
            const double d_ssm = dot_dispatch(s.ssm.data() + size_t(pidx) * d.n,
                                              scratch.ccur.data() + coff, d.n, simd);
            const size_t rp = size_t(r) * d.p + pidx;
            const double x_rank = u.x[pidx] * u.x_proj[rp];
            const double z_rank = u.z[pidx] * u.z_proj[rp];
            const double silu = z_rank / (1.0 + std::exp(-z_rank));
            scratch.y[pidx] += (d_ssm + u.skip * x_rank) * silu * u.out_proj[rp];
        }
    }
    std::copy(scratch.bcur.begin(), scratch.bcur.end(), s.b_prev.begin());
    std::copy(u.x.begin(), u.x.end(), s.x_prev.begin());
    return scratch.y;
}

static const std::vector<double> &step_m2(const Data &d, const Step &u, State &s,
                                          bool simd, Scratch &scratch) {
    const double alpha = std::exp(u.a * u.dt);
    // Mamba-2's SISO Euler baseline consumes the B/C vectors directly; unlike
    // this Mamba-3 fixture, it has no RMSNorm+bias+rotary preprocessing here.
    std::copy(u.b_raw.begin(), u.b_raw.end(), scratch.bcur.begin());
    std::copy(u.c_raw.begin(), u.c_raw.end(), scratch.ccur.begin());
    update_m2_state(d, u, s, scratch.bcur, alpha, simd);
    for (uint32_t pidx = 0; pidx < d.p; ++pidx)
        scratch.y[pidx] = dot_dispatch(s.ssm.data() + size_t(pidx) * d.n, scratch.ccur.data(), d.n, simd)
                  + u.skip * u.x[pidx];
    return scratch.y;
}

static State initial_state(const Data &d) {
    return State{d.state0, d.b_state0, d.x_state0, d.angle_state0};
}

static void run_sequence(const Data &d, const std::string &mode, bool simd,
                         State &s, Scratch &scratch, std::vector<double> *trace) {
    if (trace) trace->clear();
    for (const Step &step : d.seq) {
        const std::vector<double> &y = (mode == "m3")
            ? step_m3(d, step, s, simd, scratch)
            : step_m2(d, step, s, simd, scratch);
        if (!trace) continue;
        trace->insert(trace->end(), s.ssm.begin(), s.ssm.end());
        trace->insert(trace->end(), y.begin(), y.end());
        if (mode == "m3") {
            trace->insert(trace->end(), s.angle.begin(), s.angle.end());
            trace->insert(trace->end(), s.b_prev.begin(), s.b_prev.end());
            trace->insert(trace->end(), s.x_prev.begin(), s.x_prev.end());
        }
    }
}

static void benchmark(const Data &d, const std::string &mode, bool simd,
                      int repeats, double &mean_us, double &std_us, double &min_us) {
    std::vector<double> per_step;
    per_step.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        State s = initial_state(d); // reset outside timed interval
        Scratch scratch(d);          // allocate scratch outside timed interval
        const auto start = std::chrono::steady_clock::now();
        run_sequence(d, mode, simd, s, scratch, nullptr);
        const auto stop = std::chrono::steady_clock::now();
        per_step.push_back(std::chrono::duration<double, std::micro>(stop - start).count() / d.steps);
    }
    mean_us = std::accumulate(per_step.begin(), per_step.end(), 0.0) / per_step.size();
    double sq = 0.0;
    min_us = per_step.front();
    for (double x : per_step) {
        sq += (x - mean_us) * (x - mean_us);
        min_us = std::min(min_us, x);
    }
    std_us = std::sqrt(sq / per_step.size());
}

static void write_trace(const std::string &path, const Data &d, uint32_t mode,
                        const std::vector<double> &trace) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open output: " + path);
    const char magic[8] = {'M','3','O','U','T','0','0','1'};
    f.write(magic, 8);
    const uint32_t header[5] = {d.steps, d.n, d.p, d.r, mode};
    f.write(reinterpret_cast<const char *>(header), sizeof(header));
    f.write(reinterpret_cast<const char *>(trace.data()), trace.size() * sizeof(double));
    if (!f) throw std::runtime_error("failed writing trace");
}

int main(int argc, char **argv) {
    try {
        if (argc != 5) {
            std::cerr << "usage: mamba3_cpu <input.bin> <output.bin> <m3|m2> <scalar|avx2>\n";
            return 2;
        }
        const std::string mode = argv[3], backend = argv[4];
        if (mode != "m3" && mode != "m2") throw std::runtime_error("mode must be m3 or m2");
        if (backend != "scalar" && backend != "avx2") throw std::runtime_error("bad backend");
#if !defined(USE_AVX2) || !defined(__AVX2__)
        if (backend == "avx2") throw std::runtime_error("binary was not compiled with AVX2");
#endif
        const bool simd = backend == "avx2";
        Data d = read_data(argv[1]);
        if (mode == "m2" && d.r != 1) throw std::runtime_error("Mamba-2 comparator requires rank 1");

        State s = initial_state(d);
        Scratch scratch(d);
        std::vector<double> trace;
        run_sequence(d, mode, simd, s, scratch, &trace);
        write_trace(argv[2], d, mode == "m3" ? 1u : 2u, trace);

        double mean_us = 0.0, std_us = 0.0, min_us = 0.0;
        benchmark(d, mode, simd, 7, mean_us, std_us, min_us);
        std::cout << "BENCH," << mode << "," << backend << "," << d.steps << ","
                  << mean_us << "," << std_us << "," << min_us << "\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
