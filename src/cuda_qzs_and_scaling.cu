// Extended FP64 CUDA kernels for DPC-WSINDy Supplementary Material:
//   1. cuda_poly3_lle_2d_grid     : 2D (alpha, beta) variational Benettin LLE atlas
//                                   for 3D degree-3 polynomial (poly3) models
//   2. cuda_lienard_scaling_bench : FP64 RK4 forced Lienard (Duffing-VdP) trajectory
//                                   kernel for CPU vs. RTX 3050 scaling benchmarks
//
// Target: NVIDIA GeForce RTX 3050 (sm_86), CUDA 12.4.
// Exact poly3 basis ordering matches src/cuda_kernels.cu and dpc_wsindy.poly3_features():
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
// 1. 3D degree-3 polynomial RHS and Jacobian-vector product J(s) @ v
//    Xi layout: row-major (20, 3) -> Xi[k * 3 + j]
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

__global__ void kernel_poly3_lle_2d_grid(
    const double* __restrict__ Xi_base, // (20, 3)
    const double* __restrict__ alphas,  // (n_alpha,)
    const double* __restrict__ betas,   // (n_beta,)
    int n_alpha, int n_beta,
    double alpha0, double beta0,
    int n_trans, int n_eval, double dt,
    double x0, double y0, double z0,
    double clip,
    double* __restrict__ lle_out        // (n_beta, n_alpha)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_alpha * n_beta;
    if (idx >= total) return;

    int ia = idx % n_alpha;
    int ib = idx / n_alpha;
    double sa = alphas[ia] / alpha0;
    double sb = betas[ib] / beta0;

    // Copy scaled Xi into registers/local array
    double Xi[60];
    #pragma unroll
    for (int k = 0; k < 20; ++k) {
        Xi[k * 3 + 0] = Xi_base[k * 3 + 0] * sa;
        Xi[k * 3 + 1] = Xi_base[k * 3 + 1];
        Xi[k * 3 + 2] = Xi_base[k * 3 + 2] * sb;
    }

    double x = x0, y = y0, z = z0;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;

    // Transient burn-in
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
            lle_out[idx] = NAN;
            return;
        }
    }

    // Variational tangent-vector Benettin LLE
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
            lle_out[idx] = NAN;
            return;
        }
        double nrm = sqrt(vx * vx + vy * vy + vz * vz);
        if (nrm == 0.0 || !isfinite(nrm)) {
            lle_out[idx] = NAN;
            return;
        }
        lsum += log(nrm);
        double inv = 1.0 / nrm;
        vx *= inv;
        vy *= inv;
        vz *= inv;
    }

    lle_out[idx] = lsum / ((double)n_eval * dt);
}

// ---------------------------------------------------------------------------
// 2. Forced Lienard (Duffing-Van der Pol) FP64 RK4 scaling benchmark kernel
//    x'' + (c0 + c1 x + c2 x^2 + c3 x^3) x'
//        + (k0 + k1 x + k2 x^2 + k3 x^3 + k4 x^4 + k5 x^5)
//        = f1 cos(w1 t) + f2 sin(w2 t)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void forced_lienard_rhs(
    double t, double x, double v,
    double k0, double k1, double k2, double k3, double k4, double k5,
    double c0, double c1, double c2, double c3,
    double f1, double f2, double w1, double w2,
    double& dx, double& dv
) {
    double k = k0 + x * (k1 + x * (k2 + x * (k3 + x * (k4 + x * k5))));
    double c = c0 + x * (c1 + x * (c2 + x * c3));
    dx = v;
    dv = f1 * cos(w1 * t) + f2 * sin(w2 * t) - c * v - k;
}

__global__ void kernel_lienard_scaling_bench(
    const double* __restrict__ x0s,
    const double* __restrict__ v0s,
    int n_traj, int n_steps, double dt,
    double k0, double k1, double k2, double k3, double k4, double k5,
    double c0, double c1, double c2, double c3,
    double f1, double f2, double w1, double w2,
    double* __restrict__ x_out,
    double* __restrict__ v_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_traj) return;

    double x = x0s[idx];
    double v = v0s[idx];
    double t = 0.0;
    double h2 = 0.5 * dt;
    double h6 = dt / 6.0;

    for (int s = 0; s < n_steps; ++s) {
        double k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;
        forced_lienard_rhs(t, x, v, k0, k1, k2, k3, k4, k5, c0, c1, c2, c3, f1, f2, w1, w2, k1x, k1v);
        forced_lienard_rhs(t + h2, x + h2 * k1x, v + h2 * k1v,
                           k0, k1, k2, k3, k4, k5, c0, c1, c2, c3, f1, f2, w1, w2, k2x, k2v);
        forced_lienard_rhs(t + h2, x + h2 * k2x, v + h2 * k2v,
                           k0, k1, k2, k3, k4, k5, c0, c1, c2, c3, f1, f2, w1, w2, k3x, k3v);
        forced_lienard_rhs(t + dt, x + dt * k3x, v + dt * k3v,
                           k0, k1, k2, k3, k4, k5, c0, c1, c2, c3, f1, f2, w1, w2, k4x, k4v);
        x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        v += h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        t += dt;
    }

    x_out[idx] = x;
    v_out[idx] = v;
}

// ---------------------------------------------------------------------------
// C API exported for Python ctypes
// ---------------------------------------------------------------------------
extern "C" {

int cuda_ext_device_info(char* name_buf, int buf_len, int* sm_count, int* mem_mb) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    strncpy(name_buf, prop.name, buf_len - 1);
    name_buf[buf_len - 1] = '\0';
    *sm_count = prop.multiProcessorCount;
    *mem_mb = (int)(prop.totalGlobalMem / (1024 * 1024));
    return 0;
}

int cuda_poly3_lle_2d_grid(
    const double* h_xi_base,
    const double* h_alphas,
    const double* h_betas,
    int n_alpha, int n_beta,
    double alpha0, double beta0,
    int n_trans, int n_eval, double dt,
    double x0, double y0, double z0,
    double clip,
    int do_warmup,
    double* h_lle_out,
    double* kernel_ms,
    double* e2e_ms
) {
    int total = n_alpha * n_beta;
    size_t sz_xi = 60 * sizeof(double);
    size_t sz_a  = (size_t)n_alpha * sizeof(double);
    size_t sz_b  = (size_t)n_beta * sizeof(double);
    size_t sz_o  = (size_t)total * sizeof(double);

    double *d_xi = nullptr, *d_a = nullptr, *d_b = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xi, sz_xi));
    CUDA_CHECK(cudaMalloc(&d_a, sz_a));
    CUDA_CHECK(cudaMalloc(&d_b, sz_b));
    CUDA_CHECK(cudaMalloc(&d_o, sz_o));

    int block = 128;
    int grid = (total + block - 1) / block;

    if (do_warmup) {
        CUDA_CHECK(cudaMemcpy(d_xi, h_xi_base, sz_xi, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_alphas, sz_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_betas, sz_b, cudaMemcpyHostToDevice));
        kernel_poly3_lle_2d_grid<<<1, 32>>>(
            d_xi, d_a, d_b, 1, 1, alpha0, beta0, 50, 50, dt, x0, y0, z0, clip, d_o
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaEvent_t e_st, e_ed, k_st, k_ed;
    CUDA_CHECK(cudaEventCreate(&e_st));
    CUDA_CHECK(cudaEventCreate(&e_ed));
    CUDA_CHECK(cudaEventCreate(&k_st));
    CUDA_CHECK(cudaEventCreate(&k_ed));

    CUDA_CHECK(cudaEventRecord(e_st));
    CUDA_CHECK(cudaMemcpy(d_xi, h_xi_base, sz_xi, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_alphas, sz_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_betas, sz_b, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(k_st));
    kernel_poly3_lle_2d_grid<<<grid, block>>>(
        d_xi, d_a, d_b, n_alpha, n_beta, alpha0, beta0,
        n_trans, n_eval, dt, x0, y0, z0, clip, d_o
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
    cudaFree(d_xi); cudaFree(d_a); cudaFree(d_b); cudaFree(d_o);
    return 0;
}

int cuda_lienard_scaling_bench(
    const double* h_x0,
    const double* h_v0,
    int n_traj, int n_steps, double dt,
    const double* h_params14, // [k0..k5, c0..c3, f1, f2, w1, w2]
    int do_warmup,
    double* h_x_out,
    double* h_v_out,
    double* kernel_ms,
    double* e2e_ms
) {
    double k0 = h_params14[0], k1 = h_params14[1], k2 = h_params14[2];
    double k3 = h_params14[3], k4 = h_params14[4], k5 = h_params14[5];
    double c0 = h_params14[6], c1 = h_params14[7], c2 = h_params14[8], c3 = h_params14[9];
    double f1 = h_params14[10], f2 = h_params14[11], w1 = h_params14[12], w2 = h_params14[13];

    size_t sz = (size_t)n_traj * sizeof(double);
    double *d_x0 = nullptr, *d_v0 = nullptr, *d_xo = nullptr, *d_vo = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x0, sz));
    CUDA_CHECK(cudaMalloc(&d_v0, sz));
    CUDA_CHECK(cudaMalloc(&d_xo, sz));
    CUDA_CHECK(cudaMalloc(&d_vo, sz));

    int block = 128;
    int grid = (n_traj + block - 1) / block;

    if (do_warmup) {
        CUDA_CHECK(cudaMemcpy(d_x0, h_x0, sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v0, h_v0, sz, cudaMemcpyHostToDevice));
        kernel_lienard_scaling_bench<<<grid, block>>>(
            d_x0, d_v0, n_traj, n_steps, dt,
            k0, k1, k2, k3, k4, k5, c0, c1, c2, c3, f1, f2, w1, w2,
            d_xo, d_vo
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaEvent_t e_st, e_ed, k_st, k_ed;
    CUDA_CHECK(cudaEventCreate(&e_st));
    CUDA_CHECK(cudaEventCreate(&e_ed));
    CUDA_CHECK(cudaEventCreate(&k_st));
    CUDA_CHECK(cudaEventCreate(&k_ed));

    CUDA_CHECK(cudaEventRecord(e_st));
    CUDA_CHECK(cudaMemcpy(d_x0, h_x0, sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v0, h_v0, sz, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(k_st));
    kernel_lienard_scaling_bench<<<grid, block>>>(
        d_x0, d_v0, n_traj, n_steps, dt,
        k0, k1, k2, k3, k4, k5, c0, c1, c2, c3, f1, f2, w1, w2,
        d_xo, d_vo
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_ed));

    CUDA_CHECK(cudaMemcpy(h_x_out, d_xo, sz, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v_out, d_vo, sz, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e_ed));
    CUDA_CHECK(cudaEventSynchronize(e_ed));

    float kms = 0.0f, ems = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kms, k_st, k_ed));
    CUDA_CHECK(cudaEventElapsedTime(&ems, e_st, e_ed));
    *kernel_ms = (double)kms;
    *e2e_ms = (double)ems;

    cudaEventDestroy(e_st); cudaEventDestroy(e_ed);
    cudaEventDestroy(k_st); cudaEventDestroy(k_ed);
    cudaFree(d_x0); cudaFree(d_v0); cudaFree(d_xo); cudaFree(d_vo);
    return 0;
}

} // extern "C"
