// ggml wrapper benchmark for Mamba-3 CPU decode step.
//
// Wraps the same single-head Mamba-3 recurrence used by mamba3_cpu.cpp in a
// ggml custom operator. State tensors are updated in place; the operator
// produces the decode output y. This mirrors the style of src/gdn_bench.cpp.
//
// Build (inside WSL2):
//   g++ -O3 -march=native -std=c++17 \
//     -I$HOME/llama.cpp/ggml/include \
//     bonus/mamba3_cpu/mamba3_ggml_bench.cpp -o $HOME/m3_ggml_bench \
//     -L$HOME/llama.cpp/build/bin -lggml -lggml-cpu -lggml-base \
//     -Wl,-rpath,$HOME/llama.cpp/build/bin -fopenmp -lpthread -ldl
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const int64_t P = 16;
static const int64_t N = 32;
static const int64_t R = 4;
static const int64_t A = N / 4; // rotary angles

struct M3Params {
    // Pointers into ggml tensor data (set by the custom op).
    double *ssm;      // P*N
    double *b_state;  // R*N
    double *x_state;  // P
    double *angle;    // A
    const double *x;         // P
    double a;                // scalar A
    const double *b_raw;     // R*N
    const double *c_raw;     // R*N
    const double *b_bias;    // R*N
    const double *c_bias;    // R*N
    const double *angle_proj;// A
    const double *x_proj;    // R*P
    const double *out_proj;  // R*P
    const double *z;         // P
    const double *z_proj;    // R*P
    double dt, trap, skip;
    double *y;               // P (output)
};

static void m3_rmsnorm_bias(const double *v, const double *bias,
                            double *out, int rank, int n) {
    for (int r = 0; r < rank; ++r) {
        const int off = r * n;
        double ss = 0.0;
        for (int j = 0; j < n; ++j) ss += v[off + j] * v[off + j];
        const double scale = 1.0 / std::sqrt(ss / double(n) + 1e-5);
        for (int j = 0; j < n; ++j) out[off + j] = v[off + j] * scale + bias[off + j];
    }
}

static void m3_rotate_qk(double *v, const double *theta, int rank, int n) {
    const bool pairwise = (rank == 1);
    const int half = n / 2;
    for (int r = 0; r < rank; ++r) {
        const int off = r * n;
        for (int i = 0; i < (int)(N / 4); ++i) {
            const int j0 = pairwise ? 2 * i : i;
            const int j1 = pairwise ? 2 * i + 1 : i + half;
            const double c = std::cos(theta[i]), sn = std::sin(theta[i]);
            const double u = v[off + j0], w = v[off + j1];
            v[off + j0] = u * c - w * sn;
            v[off + j1] = u * sn + w * c;
        }
    }
}

static void m3_step(M3Params &p) {
    const double alpha = std::exp(p.a * p.dt);
    const double beta = (1.0 - p.trap) * p.dt * alpha;
    const double gamma = p.trap * p.dt;

    // angle update
    for (int i = 0; i < A; ++i)
        p.angle[i] += std::tanh(p.angle_proj[i]) * p.dt * 3.14159265358979323846;

    // RMSNorm + bias + rotary for B and C
    std::vector<double> bcur(R * N), ccur(R * N);
    m3_rmsnorm_bias(p.b_raw, p.b_bias, bcur.data(), R, N);
    m3_rmsnorm_bias(p.c_raw, p.c_bias, ccur.data(), R, N);
    m3_rotate_qk(bcur.data(), p.angle, R, N);
    m3_rotate_qk(ccur.data(), p.angle, R, N);

    // state update: h_p = alpha*h_p + sum_r (gamma*x_p*xproj_rp*bcur_rn
    //                                         + beta*xprev_p*xproj_rp*bprev_rn)
    for (int pidx = 0; pidx < P; ++pidx) {
        const int state_off = pidx * N;
        for (int j = 0; j < N; ++j) {
            double val = alpha * p.ssm[state_off + j];
            for (int r = 0; r < R; ++r) {
                const double xp = p.x_proj[r * P + pidx];
                const double coeff_now = gamma * p.x[pidx] * xp;
                const double coeff_prev = beta * p.x_state[pidx] * xp;
                const int boff = r * N + j;
                val += coeff_now * bcur[boff];
                val += coeff_prev * p.b_state[boff];
            }
            p.ssm[state_off + j] = val;
        }
    }

    // output: y_p = sum_r ( (ssm_p . ccur_r) + skip*x_p*xproj_rp ) * silu(z_p*zproj_rp) * outproj_rp
    for (int pidx = 0; pidx < P; ++pidx) {
        double y = 0.0;
        for (int r = 0; r < R; ++r) {
            const int coff = r * N;
            double d_ssm = 0.0;
            for (int j = 0; j < N; ++j)
                d_ssm += p.ssm[pidx * N + j] * ccur[coff + j];
            const int rp = r * P + pidx;
            const double x_rank = p.x[pidx] * p.x_proj[rp];
            const double z_rank = p.z[pidx] * p.z_proj[rp];
            const double silu = z_rank / (1.0 + std::exp(-z_rank));
            y += (d_ssm + p.skip * x_rank) * silu * p.out_proj[rp];
        }
        p.y[pidx] = y;
    }

    // update cached state
    std::memcpy(p.b_state, bcur.data(), R * N * sizeof(double));
    std::memcpy(p.x_state, p.x, P * sizeof(double));
}

static void m3_custom_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void)ith; (void)nth;
    M3Params *params = (M3Params *)userdata;
    params->y = (double *)dst->data;
    m3_step(*params);
}

static void fill_uniform(double *p, size_t n, double mn, double mx) {
    for (size_t i = 0; i < n; ++i) {
        double t = (double)((i * 2654435761u) & 0xffff) / 65535.0;
        p[i] = mn + (mx - mn) * t;
    }
}

int main(int argc, char **argv) {
    int n_threads = 1;
    int warmup = 20, iters = 200;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            n_threads = std::atoi(argv[++i]);
    }

    const size_t ctx_mem = 64 * 1024 * 1024;
    ggml_init_params iparams = { ctx_mem, nullptr, false };
    ggml_context * ctx = ggml_init(iparams);
    if (!ctx) { std::fprintf(stderr, "ggml_init failed\n"); return 1; }

    // State tensors
    ggml_tensor * ssm_state = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, N, P);
    ggml_tensor * b_state = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, N, R);
    ggml_tensor * x_state = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, P);
    ggml_tensor * angle_state = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, A);
    // Input tensors
    ggml_tensor * x_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, P);
    ggml_tensor * a_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, 1);
    ggml_tensor * b_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, N, R);
    ggml_tensor * c_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, N, R);
    ggml_tensor * b_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, N, R);
    ggml_tensor * c_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, N, R);
    ggml_tensor * angle_proj = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, A);
    ggml_tensor * x_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, P, R);
    ggml_tensor * out_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, P, R);
    ggml_tensor * z_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, P);
    ggml_tensor * z_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F64, P, R);
    ggml_tensor * dt_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, 1);
    ggml_tensor * trap_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, 1);
    ggml_tensor * skip_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, 1);
    // Output
    ggml_tensor * y_out = ggml_new_tensor_1d(ctx, GGML_TYPE_F64, P);

    ggml_set_name(ssm_state, "ssm_state");
    ggml_set_name(b_state, "b_state");
    ggml_set_name(x_state, "x_state");
    ggml_set_name(angle_state, "angle_state");
    ggml_set_name(y_out, "y_out");

    // Init state
    fill_uniform((double *)ssm_state->data, P * N, 0.0, 0.0);
    fill_uniform((double *)b_state->data, R * N, 0.0, 0.0);
    fill_uniform((double *)x_state->data, P, 0.0, 0.0);
    fill_uniform((double *)angle_state->data, A, 0.0, 0.0);
    // Init inputs
    fill_uniform((double *)x_in->data, P, -0.12, 0.12);
    *((double *)a_in->data) = -0.2;
    fill_uniform((double *)b_raw->data, R * N, -0.6, 0.6);
    fill_uniform((double *)c_raw->data, R * N, -0.6, 0.6);
    fill_uniform((double *)b_bias->data, R * N, -0.015, 0.015);
    fill_uniform((double *)c_bias->data, R * N, -0.015, 0.015);
    fill_uniform((double *)angle_proj->data, A, -0.06, 0.06);
    for (int r = 0; r < R; ++r)
        for (int p = 0; p < P; ++p) {
            ((double *)x_proj->data)[r * P + p] = 1.0 / R;
        }
    // Actually set x_proj properly
    for (int r = 0; r < R; ++r)
        for (int p = 0; p < P; ++p)
            ((double *)x_proj->data)[r * P + p] = 1.0 / R;
    for (int r = 0; r < R; ++r)
        for (int p = 0; p < P; ++p)
            ((double *)out_proj->data)[r * P + p] = 1.0 / R;
    fill_uniform((double *)z_in->data, P, -0.1, 0.1);
    for (int r = 0; r < R; ++r)
        for (int p = 0; p < P; ++p)
            ((double *)z_proj->data)[r * P + p] = 1.0;
    *((double *)dt_in->data) = 0.03;
    *((double *)trap_in->data) = 0.5;
    *((double *)skip_in->data) = 0.07;

    // Set inputs
    ggml_set_input(x_in); ggml_set_input(a_in); ggml_set_input(b_raw);
    ggml_set_input(c_raw); ggml_set_input(b_bias); ggml_set_input(c_bias);
    ggml_set_input(angle_proj); ggml_set_input(x_proj); ggml_set_input(out_proj);
    ggml_set_input(z_in); ggml_set_input(z_proj); ggml_set_input(dt_in);
    ggml_set_input(trap_in); ggml_set_input(skip_in);
    ggml_set_input(ssm_state); ggml_set_input(b_state);
    ggml_set_input(x_state); ggml_set_input(angle_state);
    ggml_set_output(y_out);

    // Pack all pointers into userdata (ggml max args is 10).
    M3Params *params = (M3Params *)std::malloc(sizeof(M3Params));
    params->ssm = (double *)ssm_state->data;
    params->b_state = (double *)b_state->data;
    params->x_state = (double *)x_state->data;
    params->angle = (double *)angle_state->data;
    params->x = (const double *)x_in->data;
    params->a = *((const double *)a_in->data);
    params->b_raw = (const double *)b_raw->data;
    params->c_raw = (const double *)c_raw->data;
    params->b_bias = (const double *)b_bias->data;
    params->c_bias = (const double *)c_bias->data;
    params->angle_proj = (const double *)angle_proj->data;
    params->x_proj = (const double *)x_proj->data;
    params->out_proj = (const double *)out_proj->data;
    params->z = (const double *)z_in->data;
    params->z_proj = (const double *)z_proj->data;
    params->dt = *((const double *)dt_in->data);
    params->trap = *((const double *)trap_in->data);
    params->skip = *((const double *)skip_in->data);
    params->y = nullptr; // set in custom op

    ggml_tensor *args[1] = { ssm_state };
    ggml_tensor * custom = ggml_custom_4d(
        ctx, GGML_TYPE_F64, P, 1, 1, 1,
        args, 1, m3_custom_op, 1, params);
    // Make custom output point to y_out data.
    custom->data = y_out->data;
    ggml_set_name(custom, "mamba3_decode");
    ggml_build_forward_expand(ggml_new_graph(ctx), custom);

    // Actually need to build graph properly
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, custom);
    ggml_graph_compute_with_ctx(ctx, graph, n_threads); // warmup

    // Benchmark
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < warmup; ++i)
        ggml_graph_compute_with_ctx(ctx, graph, n_threads);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute_with_ctx(ctx, graph, n_threads);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    double sum = 0, mn = times[0];
    for (double t : times) { sum += t; mn = std::min(mn, t); }
    double mean = sum / times.size();
    double var = 0;
    for (double t : times) var += (t - mean) * (t - mean);
    double stdv = std::sqrt(var / times.size());

    std::printf("ggml Mamba-3 decode: threads=%d mean=%.2f us std=%.2f us min=%.2f us\n",
                n_threads, mean, stdv, mn);

    ggml_free(ctx);
    return 0;
}
