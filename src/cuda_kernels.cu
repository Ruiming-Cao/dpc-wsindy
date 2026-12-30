// FP64 CUDA parallel nonlinear-dynamics verification kernels for RTX 3050 (sm_86).
// Provides massively parallel RK4 integration for:
//   1. cuda_lienard_rbr       : global boundedness (RBR) over M models x N_ic grid ICs
//   2. cuda_nes_basin_2d      : 220x220 basin of attraction for 2-DOF host-NES detached isola
//   3. cuda_poly3_rbr         : global boundedness (RBR) for 3D degree-3 polynomial models
//   4. cuda_poly3_bifurcation : 600-slice high-resolution period-doubling bifurcation diagram

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                cudaGetErrorString(err));                                \
        return (int)err;                                                 \
    }                                                                    \
} while (0)

// ---------------------------------------------------------------------------
// 1. Lienard autonomous oscillator RBR: x'' + sum k_q x^q + sum c_p x^p x' = 0
//    theta layout per model (stride 10): [k0..k5, c0..c3]
// ---------------------------------------------------------------------------
__device__ __forceinline__ void lienard_rhs(double x, double v, const double* th, double& dx, double& dv) {
    double k = th[0] + x * (th[1] + x * (th[2] + x * (th[3] + x * (th[4] + x * th[5]))));
    double c = th[6] + x * (th[7] + x * (th[8] + x * th[9]));
    dx = v;
    dv = -c * v - k;
}

__global__ void kernel_lienard_rbr(
    const double* __restrict__ thetas, // (M, 10)
    const double* __restrict__ ics,    // (N_ic, 2)
    int M, int N_ic, int n_steps, double dt, double blow_thresh,
    int* __restrict__ bounded_out      // (M, N_ic)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N_ic) return;
    int m = idx / N_ic;
    int ic = idx % N_ic;
    const double* th = thetas + m * 10;
    double x = ics[ic * 2 + 0];
    double v = ics[ic * 2 + 1];
    int ok = 1;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;

    for (int s = 0; s < n_steps; ++s) {
        double k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;
        lienard_rhs(x, v, th, k1x, k1v);
        lienard_rhs(x + h2 * k1x, v + h2 * k1v, th, k2x, k2v);
        lienard_rhs(x + h2 * k2x, v + h2 * k2v, th, k3x, k3v);
        lienard_rhs(x + dt * k3x, v + dt * k3v, th, k4x, k4v);
        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        v += h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        if (!isfinite(x) || !isfinite(v) || fabs(x) > blow_thresh || fabs(v) > blow_thresh) {
            ok = 0;
            break;
        }
    }
    bounded_out[idx] = ok;
}

// ---------------------------------------------------------------------------
// 2. 2-DOF host-NES global 2D basin of attraction at harmonic frequency Omega
//    x1'' + c1*x1' + k1*x1 + eps*fnl = f0*cos(Om*t)
//    x2'' - fnl = 0,   w = x1 - x2, fnl = cn*w' + kn1*w + kn2*w^2 + kn3*w^3 + kn5*w^5
// ---------------------------------------------------------------------------
__device__ __forceinline__ void nes_rhs(
    double t, double x1, double v1, double x2, double v2,
    double c1, double k1, double f0, double Om, double eps,
    double cn, double kn1, double kn2, double kn3, double kn5,
    double& dx1, double& dv1, double& dx2, double& dv2
) {
    double w = x1 - x2;
    double dw = v1 - v2;
    double w2 = w * w;
    double fnl = cn * dw + w * (kn1 + w * (kn2 + kn3 * w + kn5 * w * w2));
    dx1 = v1;
    dv1 = f0 * cos(Om * t) - c1 * v1 - k1 * x1 - eps * fnl;
    dx2 = v2;
    dv2 = fnl;
}

__global__ void kernel_nes_basin_2d(
    int nx, int ny, double w_min, double w_max, double dw_min, double dw_max,
    double c1, double k1, double f0, double Om, double eps,
    double cn, double kn1, double kn2, double kn3, double kn5,
    int n_steps, int trans_step, double dt, double blow_thresh,
    double* __restrict__ aw_out // (ny, nx) steady-state max |w|
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;
    int ix = idx % nx;
    int iy = idx / nx;
    double w0 = w_min + (w_max - w_min) * (double)ix / (double)(nx - 1);
    double dw0 = dw_min + (dw_max - dw_min) * (double)iy / (double)(ny - 1);

    // Start host at rest and impart initial relative offset/velocity to NES
    double x1 = 0.0, v1 = 0.0;
    double x2 = -w0, v2 = -dw0;
    double t = 0.0;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;
    double max_aw = 0.0;
    int ok = 1;

    for (int s = 0; s < n_steps; ++s) {
        double a1, b1, c1d, d1;
        double a2, b2, c2d, d2;
        double a3, b3, c3d, d3;
        double a4, b4, c4d, d4;
        nes_rhs(t, x1, v1, x2, v2, c1, k1, f0, Om, eps, cn, kn1, kn2, kn3, kn5, a1, b1, c1d, d1);
        nes_rhs(t + h2, x1 + h2 * a1, v1 + h2 * b1, x2 + h2 * c1d, v2 + h2 * d1,
                c1, k1, f0, Om, eps, cn, kn1, kn2, kn3, kn5, a2, b2, c2d, d2);
        nes_rhs(t + h2, x1 + h2 * a2, v1 + h2 * b2, x2 + h2 * c2d, v2 + h2 * d2,
                c1, k1, f0, Om, eps, cn, kn1, kn2, kn3, kn5, a3, b3, c3d, d3);
        nes_rhs(t + dt, x1 + dt * a3, v1 + dt * b3, x2 + dt * c3d, v2 + dt * d3,
                c1, k1, f0, Om, eps, cn, kn1, kn2, kn3, kn5, a4, b4, c4d, d4);
        x1 += h6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
        v1 += h6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
        x2 += h6 * (c1d + 2.0 * c2d + 2.0 * c3d + c4d);
        v2 += h6 * (d1 + 2.0 * d2 + 2.0 * d3 + d4);
        t += dt;
        if (!isfinite(x1) || !isfinite(x2) || fabs(x1) > blow_thresh || fabs(x2) > blow_thresh) {
            ok = 0;
            break;
        }
        if (s >= trans_step) {
            double aw = fabs(x1 - x2);
            if (aw > max_aw) max_aw = aw;
        }
    }
    aw_out[idx] = ok ? max_aw : -1.0;
}

// ---------------------------------------------------------------------------
// 3. 3D degree-3 polynomial (20 terms) RHS helper
//    Order matches poly3_features():
//      deg=0..3, a=deg..0, b=deg-a..0, c=deg-a-b
//    Xi stored row-major (M, 20, 3) -> index ((m*20 + k)*3 + j)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void eval_poly3_basis(double x, double y, double z, double phi[20]) {
    double x2 = x * x, y2 = y * y, z2 = z * z;
    double x3 = x2 * x, y3 = y2 * y, z3 = z2 * z;
    // deg 0
    phi[0] = 1.0;
    // deg 1: (1,0,0), (0,1,0), (0,0,1)
    phi[1] = x; phi[2] = y; phi[3] = z;
    // deg 2: (2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2)
    phi[4] = x2; phi[5] = x * y; phi[6] = x * z;
    phi[7] = y2; phi[8] = y * z; phi[9] = z2;
    // deg 3: (3,0,0), (2,1,0), (2,0,1), (1,2,0), (1,1,1), (1,0,2), (0,3,0), (0,2,1), (0,1,2), (0,0,3)
    phi[10] = x3; phi[11] = x2 * y; phi[12] = x2 * z;
    phi[13] = x * y2; phi[14] = x * y * z; phi[15] = x * z2;
    phi[16] = y3; phi[17] = y2 * z; phi[18] = y * z2; phi[19] = z3;
}

__device__ __forceinline__ void poly3_rhs(
    double x, double y, double z, const double* __restrict__ Xi,
    double& dx, double& dy, double& dz
) {
    double phi[20];
    eval_poly3_basis(x, y, z, phi);
    dx = 0.0; dy = 0.0; dz = 0.0;
    #pragma unroll
    for (int k = 0; k < 20; ++k) {
        double p = phi[k];
        dx += Xi[k * 3 + 0] * p;
        dy += Xi[k * 3 + 1] * p;
        dz += Xi[k * 3 + 2] * p;
    }
}

__global__ void kernel_poly3_rbr(
    const double* __restrict__ Xis, // (M, 20, 3)
    const double* __restrict__ ics, // (N_ic, 3)
    int M, int N_ic, int n_steps, double dt, double blow_thresh,
    int* __restrict__ bounded_out   // (M, N_ic)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N_ic) return;
    int m = idx / N_ic;
    int ic = idx % N_ic;
    const double* Xi = Xis + m * 60;
    double x = ics[ic * 3 + 0];
    double y = ics[ic * 3 + 1];
    double z = ics[ic * 3 + 2];
    int ok = 1;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;

    for (int s = 0; s < n_steps; ++s) {
        double k1x, k1y, k1z, k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z;
        poly3_rhs(x, y, z, Xi, k1x, k1y, k1z);
        poly3_rhs(x + h2 * k1x, y + h2 * k1y, z + h2 * k1z, Xi, k2x, k2y, k2z);
        poly3_rhs(x + h2 * k2x, y + h2 * k2y, z + h2 * k2z, Xi, k3x, k3y, k3z);
        poly3_rhs(x + dt * k3x, y + dt * k3y, z + dt * k3z, Xi, k4x, k4y, k4z);
        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        y += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        z += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
            fabs(x) > blow_thresh || fabs(y) > blow_thresh || fabs(z) > blow_thresh) {
            ok = 0;
            break;
        }
    }
    bounded_out[idx] = ok;
}

// ---------------------------------------------------------------------------
// 4. High-resolution 1-parameter bifurcation diagram for 3D poly3 model
//    Scales the x-channel coefficients by alpha_scales[i] in parallel.
// ---------------------------------------------------------------------------
__global__ void kernel_poly3_bifurcation(
    const double* __restrict__ Xi_base,      // (20, 3)
    const double* __restrict__ alpha_scales, // (n_alpha,)
    int n_alpha, int max_peaks, int n_steps, int trans_step, double dt,
    double x0, double y0, double z0, double blow_thresh,
    double* __restrict__ peaks_out,          // (n_alpha, max_peaks)
    int* __restrict__ counts_out             // (n_alpha,)
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_alpha) return;
    double sc = alpha_scales[i];
    double Xi[60];
    #pragma unroll
    for (int k = 0; k < 20; ++k) {
        Xi[k * 3 + 0] = Xi_base[k * 3 + 0] * sc;
        Xi[k * 3 + 1] = Xi_base[k * 3 + 1];
        Xi[k * 3 + 2] = Xi_base[k * 3 + 2];
    }

    double x = x0, y = y0, z = z0;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;
    double x_prev2 = x, x_prev1 = x;
    int last_peak = -100;
    int n_pk = 0;
    int min_sep = 30; // ~0.15s spacing at dt=0.005

    for (int s = 0; s < n_steps; ++s) {
        double k1x, k1y, k1z, k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z;
        poly3_rhs(x, y, z, Xi, k1x, k1y, k1z);
        poly3_rhs(x + h2 * k1x, y + h2 * k1y, z + h2 * k1z, Xi, k2x, k2y, k2z);
        poly3_rhs(x + h2 * k2x, y + h2 * k2y, z + h2 * k2z, Xi, k3x, k3y, k3z);
        poly3_rhs(x + dt * k3x, y + dt * k3y, z + dt * k3z, Xi, k4x, k4y, k4z);
        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        y += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        z += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
            fabs(x) > blow_thresh || fabs(y) > blow_thresh || fabs(z) > blow_thresh) {
            break;
        }
        if (s >= trans_step && n_pk < max_peaks) {
            if (x_prev1 > x_prev2 && x_prev1 >= x && (s - last_peak) >= min_sep) {
                peaks_out[i * max_peaks + n_pk] = x_prev1;
                n_pk++;
                last_peak = s;
            }
        }
        x_prev2 = x_prev1;
        x_prev1 = x;
    }
    counts_out[i] = n_pk;
}

// ---------------------------------------------------------------------------
// C API wrappers exported for Python ctypes
// ---------------------------------------------------------------------------
extern "C" {

int cuda_device_info(char* name_buf, int buf_len, int* sm_count, int* mem_mb) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    strncpy(name_buf, prop.name, buf_len - 1);
    name_buf[buf_len - 1] = '\0';
    *sm_count = prop.multiProcessorCount;
    *mem_mb = (int)(prop.totalGlobalMem / (1024 * 1024));
    return 0;
}

int cuda_lienard_rbr(
    const double* h_thetas, const double* h_ics,
    int M, int N_ic, int n_steps, double dt, double blow_thresh,
    int* h_bounded_out, double* elapsed_ms
) {
    size_t sz_th = (size_t)M * 10 * sizeof(double);
    size_t sz_ic = (size_t)N_ic * 2 * sizeof(double);
    size_t sz_out = (size_t)M * N_ic * sizeof(int);
    double *d_th = nullptr, *d_ic = nullptr;
    int *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_th, sz_th));
    CUDA_CHECK(cudaMalloc(&d_ic, sz_ic));
    CUDA_CHECK(cudaMalloc(&d_out, sz_out));
    CUDA_CHECK(cudaMemcpy(d_th, h_thetas, sz_th, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ic, h_ics, sz_ic, cudaMemcpyHostToDevice));

    cudaEvent_t st, ed;
    cudaEventCreate(&st); cudaEventCreate(&ed);
    int total = M * N_ic;
    int block = 128;
    int grid = (total + block - 1) / block;
    cudaEventRecord(st);
    kernel_lienard_rbr<<<grid, block>>>(d_th, d_ic, M, N_ic, n_steps, dt, blow_thresh, d_out);
    cudaEventRecord(ed);
    CUDA_CHECK(cudaEventSynchronize(ed));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, st, ed);
    *elapsed_ms = (double)ms;

    CUDA_CHECK(cudaMemcpy(h_bounded_out, d_out, sz_out, cudaMemcpyDeviceToHost));
    cudaEventDestroy(st); cudaEventDestroy(ed);
    cudaFree(d_th); cudaFree(d_ic); cudaFree(d_out);
    return 0;
}

int cuda_nes_basin_2d(
    int nx, int ny, double w_min, double w_max, double dw_min, double dw_max,
    double c1, double k1, double f0, double Om, double eps,
    double cn, double kn1, double kn2, double kn3, double kn5,
    int n_steps, int trans_step, double dt, double blow_thresh,
    double* h_aw_out, double* elapsed_ms
) {
    size_t sz_out = (size_t)nx * ny * sizeof(double);
    double* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sz_out));

    cudaEvent_t st, ed;
    cudaEventCreate(&st); cudaEventCreate(&ed);
    int total = nx * ny;
    int block = 128;
    int grid = (total + block - 1) / block;
    cudaEventRecord(st);
    kernel_nes_basin_2d<<<grid, block>>>(
        nx, ny, w_min, w_max, dw_min, dw_max,
        c1, k1, f0, Om, eps, cn, kn1, kn2, kn3, kn5,
        n_steps, trans_step, dt, blow_thresh, d_out
    );
    cudaEventRecord(ed);
    CUDA_CHECK(cudaEventSynchronize(ed));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, st, ed);
    *elapsed_ms = (double)ms;

    CUDA_CHECK(cudaMemcpy(h_aw_out, d_out, sz_out, cudaMemcpyDeviceToHost));
    cudaEventDestroy(st); cudaEventDestroy(ed);
    cudaFree(d_out);
    return 0;
}

int cuda_poly3_rbr(
    const double* h_xis, const double* h_ics,
    int M, int N_ic, int n_steps, double dt, double blow_thresh,
    int* h_bounded_out, double* elapsed_ms
) {
    size_t sz_x = (size_t)M * 60 * sizeof(double);
    size_t sz_ic = (size_t)N_ic * 3 * sizeof(double);
    size_t sz_out = (size_t)M * N_ic * sizeof(int);
    double *d_x = nullptr, *d_ic = nullptr;
    int *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sz_x));
    CUDA_CHECK(cudaMalloc(&d_ic, sz_ic));
    CUDA_CHECK(cudaMalloc(&d_out, sz_out));
    CUDA_CHECK(cudaMemcpy(d_x, h_xis, sz_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ic, h_ics, sz_ic, cudaMemcpyHostToDevice));

    cudaEvent_t st, ed;
    cudaEventCreate(&st); cudaEventCreate(&ed);
    int total = M * N_ic;
    int block = 128;
    int grid = (total + block - 1) / block;
    cudaEventRecord(st);
    kernel_poly3_rbr<<<grid, block>>>(d_x, d_ic, M, N_ic, n_steps, dt, blow_thresh, d_out);
    cudaEventRecord(ed);
    CUDA_CHECK(cudaEventSynchronize(ed));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, st, ed);
    *elapsed_ms = (double)ms;

    CUDA_CHECK(cudaMemcpy(h_bounded_out, d_out, sz_out, cudaMemcpyDeviceToHost));
    cudaEventDestroy(st); cudaEventDestroy(ed);
    cudaFree(d_x); cudaFree(d_ic); cudaFree(d_out);
    return 0;
}

int cuda_poly3_bifurcation(
    const double* h_xi_base, const double* h_scales,
    int n_alpha, int max_peaks, int n_steps, int trans_step, double dt,
    double x0, double y0, double z0, double blow_thresh,
    double* h_peaks_out, int* h_counts_out, double* elapsed_ms
) {
    size_t sz_x = 60 * sizeof(double);
    size_t sz_sc = (size_t)n_alpha * sizeof(double);
    size_t sz_pk = (size_t)n_alpha * max_peaks * sizeof(double);
    size_t sz_cn = (size_t)n_alpha * sizeof(int);
    double *d_x = nullptr, *d_sc = nullptr, *d_pk = nullptr;
    int *d_cn = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sz_x));
    CUDA_CHECK(cudaMalloc(&d_sc, sz_sc));
    CUDA_CHECK(cudaMalloc(&d_pk, sz_pk));
    CUDA_CHECK(cudaMalloc(&d_cn, sz_cn));
    CUDA_CHECK(cudaMemcpy(d_x, h_xi_base, sz_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_scales, sz_sc, cudaMemcpyHostToDevice));

    cudaEvent_t st, ed;
    cudaEventCreate(&st); cudaEventCreate(&ed);
    int block = 128;
    int grid = (n_alpha + block - 1) / block;
    cudaEventRecord(st);
    kernel_poly3_bifurcation<<<grid, block>>>(
        d_x, d_sc, n_alpha, max_peaks, n_steps, trans_step, dt,
        x0, y0, z0, blow_thresh, d_pk, d_cn
    );
    cudaEventRecord(ed);
    CUDA_CHECK(cudaEventSynchronize(ed));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, st, ed);
    *elapsed_ms = (double)ms;

    CUDA_CHECK(cudaMemcpy(h_peaks_out, d_pk, sz_pk, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_counts_out, d_cn, sz_cn, cudaMemcpyDeviceToHost));
    cudaEventDestroy(st); cudaEventDestroy(ed);
    cudaFree(d_x); cudaFree(d_sc); cudaFree(d_pk); cudaFree(d_cn);
    return 0;
}

} // extern "C"
