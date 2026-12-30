// Round 2 FP64 CUDA verification kernels for DPC-WSINDy Supplementary Material:
//   1. cuda_poly3_lle_batch        : Benettin LLE across N_models 3D poly3 models in parallel
//   2. cuda_poly3_alpha_crit_batch : Double-scroll onset scan (N_models x N_alpha)
//   3. cuda_qzs_basin_2d           : 220x220 FP64 basin of attraction for exact non-polynomial
//                                    QZS isolator and 10-term polynomial surrogates
//
// Target: NVIDIA GeForce RTX 3050 (sm_86), CUDA 12.4.
// Exact poly3 basis ordering matches src/cuda_kernels.cu, src/cuda_qzs_and_scaling.cu,
// and dpc_wsindy.poly3_features():
//   deg 0: 1
//   deg 1: x, y, z
//   deg 2: x^2, xy, xz, y^2, yz, z^2
//   deg 3: x^3, x^2y, x^2z, xy^2, xyz, xz^2, y^3, y^2z, yz^2, z^3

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
// 3D degree-3 polynomial RHS and Jacobian-vector product J(s) @ v
// Xi layout: row-major (20, 3) -> Xi[k * 3 + j]
// ---------------------------------------------------------------------------
__device__ __forceinline__ void poly3_rhs(
    double x, double y, double z, const double* __restrict__ Xi,
    double& dx, double& dy, double& dz
) {
    double x2 = x * x, y2 = y * y, z2 = z * z;
    double x3 = x2 * x, y3 = y2 * y, z3 = z2 * z;
    double phi[20];
    phi[0]  = 1.0;
    phi[1]  = x;       phi[2]  = y;       phi[3]  = z;
    phi[4]  = x2;      phi[5]  = x * y;   phi[6]  = x * z;
    phi[7]  = y2;      phi[8]  = y * z;   phi[9]  = z2;
    phi[10] = x3;      phi[11] = x2 * y;  phi[12] = x2 * z;
    phi[13] = x * y2;  phi[14] = x * y * z; phi[15] = x * z2;
    phi[16] = y3;      phi[17] = y2 * z;  phi[18] = y * z2;
    phi[19] = z3;

    dx = 0.0; dy = 0.0; dz = 0.0;
    #pragma unroll
    for (int k = 0; k < 20; ++k) {
        double p = phi[k];
        dx += Xi[k * 3 + 0] * p;
        dy += Xi[k * 3 + 1] * p;
        dz += Xi[k * 3 + 2] * p;
    }
}

__device__ __forceinline__ void poly3_rhs_and_jv(
    double x, double y, double z,
    double vx, double vy, double vz,
    const double* __restrict__ Xi,
    double& dx, double& dy, double& dz,
    double& dvx, double& dvy, double& dvz
) {
    double x2 = x * x, y2 = y * y, z2 = z * z;
    double xy = x * y, xz = x * z, yz = y * z;
    double x3 = x2 * x, y3 = y2 * y, z3 = z2 * z;

    double phi[20];
    phi[0]  = 1.0;
    phi[1]  = x;       phi[2]  = y;       phi[3]  = z;
    phi[4]  = x2;      phi[5]  = xy;      phi[6]  = xz;
    phi[7]  = y2;      phi[8]  = yz;      phi[9]  = z2;
    phi[10] = x3;      phi[11] = x2 * y;  phi[12] = x2 * z;
    phi[13] = x * y2;  phi[14] = xy * z;  phi[15] = x * z2;
    phi[16] = y3;      phi[17] = y2 * z;  phi[18] = y * z2;
    phi[19] = z3;

    double dpv[20];
    dpv[0]  = 0.0;
    dpv[1]  = vx;
    dpv[2]  = vy;
    dpv[3]  = vz;
    dpv[4]  = 2.0 * x * vx;
    dpv[5]  = y * vx + x * vy;
    dpv[6]  = z * vx + x * vz;
    dpv[7]  = 2.0 * y * vy;
    dpv[8]  = z * vy + y * vz;
    dpv[9]  = 2.0 * z * vz;
    dpv[10] = 3.0 * x2 * vx;
    dpv[11] = 2.0 * xy * vx + x2 * vy;
    dpv[12] = 2.0 * xz * vx + x2 * vz;
    dpv[13] = y2 * vx + 2.0 * xy * vy;
    dpv[14] = yz * vx + xz * vy + xy * vz;
    dpv[15] = z2 * vx + 2.0 * xz * vz;
    dpv[16] = 3.0 * y2 * vy;
    dpv[17] = 2.0 * yz * vy + y2 * vz;
    dpv[18] = z2 * vy + 2.0 * yz * vz;
    dpv[19] = 3.0 * z2 * vz;

    dx = 0.0; dy = 0.0; dz = 0.0;
    dvx = 0.0; dvy = 0.0; dvz = 0.0;
    #pragma unroll
    for (int k = 0; k < 20; ++k) {
        double p = phi[k];
        double q = dpv[k];
        double c0 = Xi[k * 3 + 0];
        double c1 = Xi[k * 3 + 1];
        double c2 = Xi[k * 3 + 2];
        dx  += c0 * p;  dy  += c1 * p;  dz  += c2 * p;
        dvx += c0 * q;  dvy += c1 * q;  dvz += c2 * q;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Batch Benettin LLE for N_models 3D poly3 systems
// ---------------------------------------------------------------------------
__global__ void kernel_poly3_lle_batch(
    const double* __restrict__ Xis, // (N_models, 20, 3)
    int N_models,
    int n_trans, int n_eval, double dt,
    double x0, double y0, double z0,
    double clip,
    double* __restrict__ lle_out    // (N_models,)
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= N_models) return;

    double Xi[60];
    const double* src = Xis + (size_t)m * 60;
    #pragma unroll
    for (int k = 0; k < 60; ++k) {
        Xi[k] = src[k];
    }

    double x = x0, y = y0, z = z0;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;

    for (int s = 0; s < n_trans; ++s) {
        double k1x, k1y, k1z, k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z;
        poly3_rhs(x, y, z, Xi, k1x, k1y, k1z);
        poly3_rhs(x + h2 * k1x, y + h2 * k1y, z + h2 * k1z, Xi, k2x, k2y, k2z);
        poly3_rhs(x + h2 * k2x, y + h2 * k2y, z + h2 * k2z, Xi, k3x, k3y, k3z);
        poly3_rhs(x + dt * k3x, y + dt * k3y, z + dt * k3z, Xi, k4x, k4y, k4z);
        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        y += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        z += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
            fabs(x) > clip || fabs(y) > clip || fabs(z) > clip) {
            lle_out[m] = NAN;
            return;
        }
    }

    double vx = 1.0, vy = 0.0, vz = 0.0;
    double lsum = 0.0;
    for (int s = 0; s < n_eval; ++s) {
        double k1x, k1y, k1z, l1x, l1y, l1z;
        double k2x, k2y, k2z, l2x, l2y, l2z;
        double k3x, k3y, k3z, l3x, l3y, l3z;
        double k4x, k4y, k4z, l4x, l4y, l4z;

        poly3_rhs_and_jv(x, y, z, vx, vy, vz, Xi, k1x, k1y, k1z, l1x, l1y, l1z);
        poly3_rhs_and_jv(x + h2 * k1x, y + h2 * k1y, z + h2 * k1z,
                         vx + h2 * l1x, vy + h2 * l1y, vz + h2 * l1z,
                         Xi, k2x, k2y, k2z, l2x, l2y, l2z);
        poly3_rhs_and_jv(x + h2 * k2x, y + h2 * k2y, z + h2 * k2z,
                         vx + h2 * l2x, vy + h2 * l2y, vz + h2 * l2z,
                         Xi, k3x, k3y, k3z, l3x, l3y, l3z);
        poly3_rhs_and_jv(x + dt * k3x, y + dt * k3y, z + dt * k3z,
                         vx + dt * l3x, vy + dt * l3y, vz + dt * l3z,
                         Xi, k4x, k4y, k4z, l4x, l4y, l4z);

        x  += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        y  += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        z  += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
        vx += h6 * (l1x + 2.0 * l2x + 2.0 * l3x + l4x);
        vy += h6 * (l1y + 2.0 * l2y + 2.0 * l3y + l4y);
        vz += h6 * (l1z + 2.0 * l2z + 2.0 * l3z + l4z);

        if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
            !isfinite(vx) || !isfinite(vy) || !isfinite(vz) ||
            fabs(x) > clip || fabs(y) > clip || fabs(z) > clip) {
            lle_out[m] = NAN;
            return;
        }
        double nrm = sqrt(vx * vx + vy * vy + vz * vz);
        if (nrm == 0.0 || !isfinite(nrm)) {
            lle_out[m] = NAN;
            return;
        }
        lsum += log(nrm);
        double inv = 1.0 / nrm;
        vx *= inv;
        vy *= inv;
        vz *= inv;
    }

    lle_out[m] = lsum / ((double)n_eval * dt);
}

// ---------------------------------------------------------------------------
// Kernel 2: Batch double-scroll onset scan (N_models x N_alpha)
// Scales x-channel (Xi[k*3 + 0]) by alphas[ia] / alpha0.
// Output flag per (m, ia):
//   1  : bounded AND visited both scrolls (min(x) < -scroll_thresh && max(x) > scroll_thresh)
//   0  : bounded single-scroll / periodic / fixed-point
//   -1 : diverged (|x|,|y|,|z| > clip or non-finite)
// ---------------------------------------------------------------------------
__global__ void kernel_poly3_alpha_crit_batch(
    const double* __restrict__ Xis,    // (N_models, 20, 3)
    const double* __restrict__ alphas, // (N_alpha,)
    int N_models, int N_alpha,
    double alpha0,
    int n_trans, int n_eval, double dt,
    double x0, double y0, double z0,
    double clip, double scroll_thresh,
    int* __restrict__ flags_out        // (N_models, N_alpha)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N_models * N_alpha;
    if (idx >= total) return;

    int m  = idx / N_alpha;
    int ia = idx % N_alpha;
    double sa = alphas[ia] / alpha0;

    double Xi[60];
    const double* src = Xis + (size_t)m * 60;
    #pragma unroll
    for (int k = 0; k < 20; ++k) {
        Xi[k * 3 + 0] = src[k * 3 + 0] * sa;
        Xi[k * 3 + 1] = src[k * 3 + 1];
        Xi[k * 3 + 2] = src[k * 3 + 2];
    }

    double x = x0, y = y0, z = z0;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;

    for (int s = 0; s < n_trans; ++s) {
        double k1x, k1y, k1z, k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z;
        poly3_rhs(x, y, z, Xi, k1x, k1y, k1z);
        poly3_rhs(x + h2 * k1x, y + h2 * k1y, z + h2 * k1z, Xi, k2x, k2y, k2z);
        poly3_rhs(x + h2 * k2x, y + h2 * k2y, z + h2 * k2z, Xi, k3x, k3y, k3z);
        poly3_rhs(x + dt * k3x, y + dt * k3y, z + dt * k3z, Xi, k4x, k4y, k4z);
        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        y += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        z += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
            fabs(x) > clip || fabs(y) > clip || fabs(z) > clip) {
            flags_out[idx] = -1;
            return;
        }
    }

    double xmin = x, xmax = x;
    for (int s = 0; s < n_eval; ++s) {
        double k1x, k1y, k1z, k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z;
        poly3_rhs(x, y, z, Xi, k1x, k1y, k1z);
        poly3_rhs(x + h2 * k1x, y + h2 * k1y, z + h2 * k1z, Xi, k2x, k2y, k2z);
        poly3_rhs(x + h2 * k2x, y + h2 * k2y, z + h2 * k2z, Xi, k3x, k3y, k3z);
        poly3_rhs(x + dt * k3x, y + dt * k3y, z + dt * k3z, Xi, k4x, k4y, k4z);
        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        y += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        z += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
            fabs(x) > clip || fabs(y) > clip || fabs(z) > clip) {
            flags_out[idx] = -1;
            return;
        }
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
    }

    flags_out[idx] = (xmin < -scroll_thresh && xmax > scroll_thresh) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Kernel 3: 2D FP64 basin of attraction for QZS isolator
//   is_exact == 1: x'' + 2*zeta*x' + x + 2*alpha_h*x*(1 - 1/sqrt(gamma^2+x^2)) = f0*cos(Omega*t)
//   is_exact == 0: 10-term poly surrogate [k0..k5, c0..c2, gu]:
//                  x'' + (c0+c1*x+c2*x^2)*x' + (k0+k1*x+...+k5*x^5) = gu*f0*cos(Omega*t)
// Outputs max(|x|) over t_eval in amp_out[idx] (-1.0 if diverged),
// and class in cls_out[idx]: -1 diverged, 1 upper branch (> upper_thresh), 0 lower branch.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void qzs_rhs_exact(
    double t, double x, double v,
    double two_zeta, double alpha_h, double gamma2,
    double f0, double Om,
    double& dx, double& dv
) {
    double f_rest = x + 2.0 * alpha_h * x * (1.0 - rsqrt(gamma2 + x * x));
    dx = v;
    dv = f0 * cos(Om * t) - two_zeta * v - f_rest;
}

__device__ __forceinline__ void qzs_rhs_poly(
    double t, double x, double v,
    double k0, double k1, double k2, double k3, double k4, double k5,
    double c0, double c1, double c2, double gu,
    double f0, double Om,
    double& dx, double& dv
) {
    double f_rest = k0 + x * (k1 + x * (k2 + x * (k3 + x * (k4 + x * k5))));
    double c_damp = c0 + x * (c1 + x * c2);
    dx = v;
    dv = gu * f0 * cos(Om * t) - c_damp * v - f_rest;
}

__global__ void kernel_qzs_basin_2d(
    int nx, int ny,
    double x_min, double x_max,
    double v_min, double v_max,
    int is_exact,
    double zeta, double alpha_h, double gamma,
    double k0, double k1, double k2, double k3, double k4, double k5,
    double c0, double c1, double c2, double gu,
    double f0, double Om,
    int n_trans, int n_eval, double dt,
    double blow_thresh, double upper_thresh,
    double* __restrict__ amp_out, // (ny, nx)
    int* __restrict__ cls_out     // (ny, nx)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;

    int ix = idx % nx;
    int iy = idx / nx;
    double x = x_min + (x_max - x_min) * (double)ix / (double)(nx - 1);
    double v = v_min + (v_max - v_min) * (double)iy / (double)(ny - 1);
    double t = 0.0;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;
    double two_zeta = 2.0 * zeta;
    double gamma2 = gamma * gamma;
    int total_steps = n_trans + n_eval;
    double max_ax = 0.0;

    for (int s = 0; s < total_steps; ++s) {
        double k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;
        if (is_exact) {
            qzs_rhs_exact(t, x, v, two_zeta, alpha_h, gamma2, f0, Om, k1x, k1v);
            qzs_rhs_exact(t + h2, x + h2 * k1x, v + h2 * k1v, two_zeta, alpha_h, gamma2, f0, Om, k2x, k2v);
            qzs_rhs_exact(t + h2, x + h2 * k2x, v + h2 * k2v, two_zeta, alpha_h, gamma2, f0, Om, k3x, k3v);
            qzs_rhs_exact(t + dt, x + dt * k3x, v + dt * k3v, two_zeta, alpha_h, gamma2, f0, Om, k4x, k4v);
        } else {
            qzs_rhs_poly(t, x, v, k0, k1, k2, k3, k4, k5, c0, c1, c2, gu, f0, Om, k1x, k1v);
            qzs_rhs_poly(t + h2, x + h2 * k1x, v + h2 * k1v, k0, k1, k2, k3, k4, k5, c0, c1, c2, gu, f0, Om, k2x, k2v);
            qzs_rhs_poly(t + h2, x + h2 * k2x, v + h2 * k2v, k0, k1, k2, k3, k4, k5, c0, c1, c2, gu, f0, Om, k3x, k3v);
            qzs_rhs_poly(t + dt, x + dt * k3x, v + dt * k3v, k0, k1, k2, k3, k4, k5, c0, c1, c2, gu, f0, Om, k4x, k4v);
        }
        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        v += h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        t += dt;

        if (!isfinite(x) || !isfinite(v) || fabs(x) > blow_thresh || fabs(v) > blow_thresh) {
            amp_out[idx] = -1.0;
            cls_out[idx] = -1;
            return;
        }
        if (s >= n_trans) {
            double ax = fabs(x);
            if (ax > max_ax) max_ax = ax;
        }
    }

    amp_out[idx] = max_ax;
    cls_out[idx] = (max_ax >= upper_thresh) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// C API exported for Python ctypes
// ---------------------------------------------------------------------------
extern "C" {

int cuda_r2_device_info(char* name_buf, int buf_len, int* sm_count, int* mem_mb) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    strncpy(name_buf, prop.name, buf_len - 1);
    name_buf[buf_len - 1] = '\0';
    *sm_count = prop.multiProcessorCount;
    *mem_mb = (int)(prop.totalGlobalMem / (1024 * 1024));
    return 0;
}

int cuda_poly3_lle_batch(
    const double* h_xis,
    int N_models,
    int n_trans, int n_eval, double dt,
    double x0, double y0, double z0,
    double clip,
    int do_warmup,
    double* h_lle_out,
    double* kernel_ms,
    double* e2e_ms
) {
    size_t sz_xi = (size_t)N_models * 60 * sizeof(double);
    size_t sz_o  = (size_t)N_models * sizeof(double);
    double *d_xi = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xi, sz_xi));
    CUDA_CHECK(cudaMalloc(&d_o, sz_o));

    int block = 128;
    int grid = (N_models + block - 1) / block;

    if (do_warmup) {
        CUDA_CHECK(cudaMemcpy(d_xi, h_xis, sz_xi, cudaMemcpyHostToDevice));
        kernel_poly3_lle_batch<<<1, 32>>>(d_xi, 1, 50, 50, dt, x0, y0, z0, clip, d_o);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaEvent_t e_st, e_ed, k_st, k_ed;
    CUDA_CHECK(cudaEventCreate(&e_st));
    CUDA_CHECK(cudaEventCreate(&e_ed));
    CUDA_CHECK(cudaEventCreate(&k_st));
    CUDA_CHECK(cudaEventCreate(&k_ed));

    CUDA_CHECK(cudaEventRecord(e_st));
    CUDA_CHECK(cudaMemcpy(d_xi, h_xis, sz_xi, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(k_st));
    kernel_poly3_lle_batch<<<grid, block>>>(
        d_xi, N_models, n_trans, n_eval, dt, x0, y0, z0, clip, d_o
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_ed));

    CUDA_CHECK(cudaMemcpy(h_lle_out, d_o, sz_o, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e_ed));
    CUDA_CHECK(cudaEventSynchronize(e_ed));

    float kms = 0.0f, ems = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kms, k_st, k_ed));
    CUDA_CHECK(cudaEventElapsedTime(&ems, e_st, e_ed));
    *kernel_ms = (double)kms;
    *e2e_ms = (double)ems;

    cudaEventDestroy(e_st); cudaEventDestroy(e_ed);
    cudaEventDestroy(k_st); cudaEventDestroy(k_ed);
    cudaFree(d_xi); cudaFree(d_o);
    return 0;
}

int cuda_poly3_alpha_crit_batch(
    const double* h_xis,
    const double* h_alphas,
    int N_models, int N_alpha,
    double alpha0,
    int n_trans, int n_eval, double dt,
    double x0, double y0, double z0,
    double clip, double scroll_thresh,
    int* h_flags_out,
    double* kernel_ms,
    double* e2e_ms
) {
    size_t sz_xi = (size_t)N_models * 60 * sizeof(double);
    size_t sz_a  = (size_t)N_alpha * sizeof(double);
    size_t sz_o  = (size_t)N_models * N_alpha * sizeof(int);
    double *d_xi = nullptr, *d_a = nullptr;
    int *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xi, sz_xi));
    CUDA_CHECK(cudaMalloc(&d_a, sz_a));
    CUDA_CHECK(cudaMalloc(&d_o, sz_o));

    int total = N_models * N_alpha;
    int block = 128;
    int grid = (total + block - 1) / block;

    cudaEvent_t e_st, e_ed, k_st, k_ed;
    CUDA_CHECK(cudaEventCreate(&e_st));
    CUDA_CHECK(cudaEventCreate(&e_ed));
    CUDA_CHECK(cudaEventCreate(&k_st));
    CUDA_CHECK(cudaEventCreate(&k_ed));

    CUDA_CHECK(cudaEventRecord(e_st));
    CUDA_CHECK(cudaMemcpy(d_xi, h_xis, sz_xi, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_alphas, sz_a, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(k_st));
    kernel_poly3_alpha_crit_batch<<<grid, block>>>(
        d_xi, d_a, N_models, N_alpha, alpha0,
        n_trans, n_eval, dt, x0, y0, z0, clip, scroll_thresh, d_o
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_ed));

    CUDA_CHECK(cudaMemcpy(h_flags_out, d_o, sz_o, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e_ed));
    CUDA_CHECK(cudaEventSynchronize(e_ed));

    float kms = 0.0f, ems = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kms, k_st, k_ed));
    CUDA_CHECK(cudaEventElapsedTime(&ems, e_st, e_ed));
    *kernel_ms = (double)kms;
    *e2e_ms = (double)ems;

    cudaEventDestroy(e_st); cudaEventDestroy(e_ed);
    cudaEventDestroy(k_st); cudaEventDestroy(k_ed);
    cudaFree(d_xi); cudaFree(d_a); cudaFree(d_o);
    return 0;
}

int cuda_qzs_basin_2d(
    int nx, int ny,
    double x_min, double x_max,
    double v_min, double v_max,
    int is_exact,
    double zeta, double alpha_h, double gamma,
    const double* h_theta10, // [k0..k5, c0..c2, gu] (can be NULL if is_exact==1)
    double f0, double Om,
    int n_trans, int n_eval, double dt,
    double blow_thresh, double upper_thresh,
    double* h_amp_out,
    int* h_cls_out,
    double* kernel_ms,
    double* e2e_ms
) {
    double k0=0, k1=0, k2=0, k3=0, k4=0, k5=0, c0=0, c1=0, c2=0, gu=1.0;
    if (!is_exact && h_theta10 != nullptr) {
        k0 = h_theta10[0]; k1 = h_theta10[1]; k2 = h_theta10[2];
        k3 = h_theta10[3]; k4 = h_theta10[4]; k5 = h_theta10[5];
        c0 = h_theta10[6]; c1 = h_theta10[7]; c2 = h_theta10[8];
        gu = h_theta10[9];
    }

    int total = nx * ny;
    size_t sz_a = (size_t)total * sizeof(double);
    size_t sz_c = (size_t)total * sizeof(int);
    double *d_a = nullptr;
    int *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, sz_a));
    CUDA_CHECK(cudaMalloc(&d_c, sz_c));

    int block = 128;
    int grid = (total + block - 1) / block;

    cudaEvent_t e_st, e_ed, k_st, k_ed;
    CUDA_CHECK(cudaEventCreate(&e_st));
    CUDA_CHECK(cudaEventCreate(&e_ed));
    CUDA_CHECK(cudaEventCreate(&k_st));
    CUDA_CHECK(cudaEventCreate(&k_ed));

    CUDA_CHECK(cudaEventRecord(e_st));
    CUDA_CHECK(cudaEventRecord(k_st));
    kernel_qzs_basin_2d<<<grid, block>>>(
        nx, ny, x_min, x_max, v_min, v_max,
        is_exact, zeta, alpha_h, gamma,
        k0, k1, k2, k3, k4, k5, c0, c1, c2, gu,
        f0, Om, n_trans, n_eval, dt, blow_thresh, upper_thresh,
        d_a, d_c
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_ed));

    CUDA_CHECK(cudaMemcpy(h_amp_out, d_a, sz_a, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cls_out, d_c, sz_c, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e_ed));
    CUDA_CHECK(cudaEventSynchronize(e_ed));

    float kms = 0.0f, ems = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kms, k_st, k_ed));
    CUDA_CHECK(cudaEventElapsedTime(&ems, e_st, e_ed));
    *kernel_ms = (double)kms;
    *e2e_ms = (double)ems;

    cudaEventDestroy(e_st); cudaEventDestroy(e_ed);
    cudaEventDestroy(k_st); cudaEventDestroy(k_ed);
    cudaFree(d_a); cudaFree(d_c);
    return 0;
}

} // extern "C"
