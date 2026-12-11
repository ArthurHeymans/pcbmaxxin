//! GPU-accelerated multi-seed analytical PCB placement and 3D grid wavefront routing
//! on NVIDIA CUDA (via `cudarc` + NVRTC dynamic loading).

#![cfg_attr(feature = "gpu", allow(unsafe_code))]

pub mod octi_shove;
pub mod octi_wave;
pub use octi_shove::{GpuOctiShoveProblem, GpuOctiShoveResult, run_gpu_octi_shove};
pub use octi_wave::{GpuOctiWaveResult, GpuWaveConn, run_gpu_octi_wave_batch};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("GPU feature not enabled (rebuild with `--features gpu`)")]
    Disabled,
    #[cfg(feature = "gpu")]
    #[error("CUDA driver error: {0}")]
    Driver(#[from] cudarc::driver::DriverError),
    #[cfg(feature = "gpu")]
    #[error("NVRTC compile error: {0}")]
    Nvrtc(#[from] cudarc::nvrtc::CompileError),
    #[error("invalid GPU problem: {0}")]
    Invalid(String),
}

/// Flat SoA representation of a PCB placement problem for batched GPU execution.
#[derive(Debug, Clone)]
pub struct GpuPlaceProblem {
    pub num_fp: usize,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub init_x: Vec<f32>,
    pub init_y: Vec<f32>,
    pub half_w: Vec<f32>,
    pub half_h: Vec<f32>,
    /// 0 = Front, 1 = Back.
    pub side: Vec<u32>,
    /// 1 = anchored/fixed, 0 = movable.
    pub fixed: Vec<u32>,
    /// Attraction edges (wirelength + clusters + pin bindings): `(a, b, weight, max_dist)`.
    /// When `max_dist > 0`, pull activates only when `dist > max_dist` (pin-binding deadzone).
    pub attract_a: Vec<u32>,
    pub attract_b: Vec<u32>,
    pub attract_w: Vec<f32>,
    pub attract_max_dist: Vec<f32>,
    /// Domain repulsion edges: `(a, b, weight, min_dist)`.
    pub repel_a: Vec<u32>,
    pub repel_b: Vec<u32>,
    pub repel_w: Vec<f32>,
    pub repel_min_dist: Vec<f32>,
    /// Keepout rects `[x0, y0, x1, y1]` flattened.
    pub keepouts: Vec<f32>,
    pub iterations: u32,
    pub overlap_weight: f32,
    pub boundary_weight: f32,
    pub learning_rate: f32,
}

#[derive(Debug, Clone)]
pub struct GpuPlaceResult {
    pub best_seed: usize,
    pub best_loss: f32,
    pub xs: Vec<f32>,
    pub ys: Vec<f32>,
    pub kernel_ms: f64,
}

/// Flat 3D grid routing batch for GPU wavefront propagation.
#[derive(Debug, Clone)]
pub struct GpuWaveProblem {
    pub nx: u32,
    pub ny: u32,
    pub nlayers: u32,
    pub via_cost: u32,
    /// Per-cell base + history + present congestion cost (length `nx * ny * nlayers`, `u32::MAX` = blocked).
    pub cell_cost: Vec<u32>,
    pub src_cells: Vec<u32>,
    pub dst_cells: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct GpuWaveResult {
    /// Routed cell paths per connection (empty if unreachable).
    pub paths: Vec<Vec<u32>>,
    pub kernel_ms: f64,
}

/// Flat SoA representation for GPU continuous SDF + PBD trace relaxation (parallel push-and-shove).
#[derive(Debug, Clone)]
pub struct GpuRelaxProblem {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub v_layer: Vec<u32>,
    pub v_net: Vec<u32>,
    /// 1 = pinned pad endpoint, 0 = movable interior vertex.
    pub v_pinned: Vec<u32>,
    /// Previous/next vertex along the same polyline (`u32::MAX` if none).
    pub v_prev: Vec<u32>,
    pub v_next: Vec<u32>,
    /// Paired vertex index on the other side of a via (`u32::MAX` if not a via vertex).
    pub v_via_pair: Vec<u32>,
    /// Planar trace segments `(a, b, layer, net)`.
    pub seg_a: Vec<u32>,
    pub seg_b: Vec<u32>,
    pub seg_layer: Vec<u32>,
    pub seg_net: Vec<u32>,
    /// Static pad/drill obstacles `(cx, cy, half_w, half_h, layer_mask, net_id)`.
    pub obs_x: Vec<f32>,
    pub obs_y: Vec<f32>,
    pub obs_hw: Vec<f32>,
    pub obs_hh: Vec<f32>,
    pub obs_layer_mask: Vec<u32>,
    pub obs_net: Vec<u32>,
    pub trace_width: f32,
    pub clearance: f32,
    pub via_diameter: f32,
    pub edge_clearance: f32,
    pub iterations: u32,
}

#[derive(Debug, Clone)]
pub struct GpuRelaxResult {
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub kernel_ms: f64,
}

pub fn gpu_available() -> bool {
    #[cfg(feature = "gpu")]
    {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let ok =
            std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0).is_ok()).unwrap_or(false);
        std::panic::set_hook(prev);
        ok
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

#[cfg(not(feature = "gpu"))]
pub fn run_gpu_place(
    _problem: &GpuPlaceProblem,
    _num_seeds: usize,
) -> Result<GpuPlaceResult, GpuError> {
    Err(GpuError::Disabled)
}

#[cfg(not(feature = "gpu"))]
pub fn run_gpu_wavefront(_problem: &GpuWaveProblem) -> Result<GpuWaveResult, GpuError> {
    Err(GpuError::Disabled)
}

#[cfg(not(feature = "gpu"))]
pub fn run_gpu_relax(_problem: &GpuRelaxProblem) -> Result<GpuRelaxResult, GpuError> {
    Err(GpuError::Disabled)
}

#[cfg(feature = "gpu")]
mod cuda_impl {
    use std::sync::{Arc, OnceLock};
    use std::time::Instant;

    use cudarc::driver::{
        CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg,
    };
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

    use super::{
        GpuError, GpuPlaceProblem, GpuPlaceResult, GpuRelaxProblem, GpuRelaxResult, GpuWaveProblem,
        GpuWaveResult,
    };

    const PLACE_KERNEL_SRC: &str = r#"
extern "C" __global__ void batch_place_seeds(
    const float* __restrict__ init_x,
    const float* __restrict__ init_y,
    const float* __restrict__ half_w,
    const float* __restrict__ half_h,
    const unsigned int* __restrict__ side,
    const unsigned int* __restrict__ fixed,
    const unsigned int* __restrict__ attract_a,
    const unsigned int* __restrict__ attract_b,
    const float* __restrict__ attract_w,
    const float* __restrict__ attract_max_dist,
    const unsigned int* __restrict__ repel_a,
    const unsigned int* __restrict__ repel_b,
    const float* __restrict__ repel_w,
    const float* __restrict__ repel_min_dist,
    const float* __restrict__ keepouts,
    float* __restrict__ out_x,
    float* __restrict__ out_y,
    float* __restrict__ out_loss,
    unsigned int num_fp,
    unsigned int num_attract,
    unsigned int num_repel,
    unsigned int num_keepouts,
    float bx0,
    float by0,
    float bx1,
    float by1,
    unsigned int iterations,
    float overlap_weight,
    float boundary_weight,
    float learning_rate
) {
    unsigned int seed = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;

    float* px = out_x + (size_t)seed * (size_t)num_fp;
    float* py = out_y + (size_t)seed * (size_t)num_fp;

    // Seed 0 starts from current positions; seeds >= 1 add deterministic hash jitter.
    float bw = fmaxf(bx1 - bx0, 1.0f);
    float bh = fmaxf(by1 - by0, 1.0f);
    for (unsigned int i = tid; i < num_fp; i += bdim) {
        if (fixed[i] != 0u || seed == 0u) {
            px[i] = init_x[i];
            py[i] = init_y[i];
        } else {
            unsigned int h1 = (seed * 747796405u + i * 2891336453u + 17u);
            h1 = ((h1 >> ((h1 >> 28u) + 4u)) ^ h1) * 277803737u;
            h1 ^= (h1 >> 22u);
            unsigned int h2 = (seed * 1664525u + i * 1013904223u + 31u);
            h2 = ((h2 >> ((h2 >> 28u) + 4u)) ^ h2) * 277803737u;
            h2 ^= (h2 >> 22u);
            float u = (float)(h1 & 0xFFFFu) / 65535.0f;
            float v = (float)(h2 & 0xFFFFu) / 65535.0f;
            float hw = half_w[i];
            float hh = half_h[i];
            // Mix near-original perturbations (odd seeds) with full-board exploration (even seeds).
            if ((seed & 1u) == 1u) {
                float jx = (u - 0.5f) * 0.35f * bw;
                float jy = (v - 0.5f) * 0.35f * bh;
                px[i] = fminf(fmaxf(init_x[i] + jx, bx0 + hw), bx1 - hw);
                py[i] = fminf(fmaxf(init_y[i] + jy, by0 + hh), by1 - hh);
            } else {
                px[i] = bx0 + hw + u * fmaxf(bw - 2.0f * hw, 0.1f);
                py[i] = by0 + hh + v * fmaxf(bh - 2.0f * hh, 0.1f);
            }
        }
    }
    __syncthreads();

    // Per-thread momentum buffer (supports up to 1024 footprints with 256 threads).
    float vx_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vy_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int iter = 0u; iter < iterations; ++iter) {
        float progress = (float)iter / (float)(iterations > 1u ? iterations - 1u : 1u);
        float lr = learning_rate * (1.0f - 0.75f * progress);
        float ov_scale = overlap_weight * (0.25f + 0.75f * progress);

        unsigned int slot = 0u;
        for (unsigned int i = tid; i < num_fp; i += bdim, ++slot) {
            if (fixed[i] != 0u) continue;

            float xi = px[i];
            float yi = py[i];
            float hwi = half_w[i];
            float hhi = half_h[i];
            unsigned int si = side[i];

            float gx = 0.0f;
            float gy = 0.0f;

            // 1. Attraction springs (wirelength + clusters + pin bindings).
            for (unsigned int e = 0u; e < num_attract; ++e) {
                unsigned int a = attract_a[e];
                unsigned int b = attract_b[e];
                if (a != i && b != i) continue;
                unsigned int other = (a == i) ? b : a;
                float dx = xi - px[other];
                float dy = yi - py[other];
                float dist = sqrtf(dx * dx + dy * dy + 0.04f);
                float max_d = attract_max_dist[e];
                if (max_d <= 0.0f || dist > max_d) {
                    float w = attract_w[e];
                    gx += w * dx / dist;
                    gy += w * dy / dist;
                }
            }

            // 2. Pairwise courtyard overlap repulsion (same side).
            for (unsigned int j = 0u; j < num_fp; ++j) {
                if (j == i || side[j] != si) continue;
                float dx = xi - px[j];
                float dy = yi - py[j];
                float req_x = hwi + half_w[j];
                float req_y = hhi + half_h[j];
                float ox = req_x - fabsf(dx);
                float oy = req_y - fabsf(dy);
                if (ox > 0.0f && oy > 0.0f) {
                    if (ox < oy) {
                        float sgn = (dx >= 0.0f) ? 1.0f : -1.0f;
                        gx -= ov_scale * sgn * ox;
                    } else {
                        float sgn = (dy >= 0.0f) ? 1.0f : -1.0f;
                        gy -= ov_scale * sgn * oy;
                    }
                }
            }

            // 3. Domain repulsion springs.
            for (unsigned int e = 0u; e < num_repel; ++e) {
                unsigned int a = repel_a[e];
                unsigned int b = repel_b[e];
                if (a != i && b != i) continue;
                unsigned int other = (a == i) ? b : a;
                float dx = xi - px[other];
                float dy = yi - py[other];
                float dist = sqrtf(dx * dx + dy * dy + 0.04f);
                float min_d = repel_min_dist[e];
                if (dist < min_d) {
                    float w = repel_w[e] * (min_d - dist) / dist;
                    gx -= w * dx;
                    gy -= w * dy;
                }
            }

            // 4. Keepout expulsion.
            for (unsigned int k = 0u; k < num_keepouts; ++k) {
                float kx0 = keepouts[4u * k + 0u];
                float ky0 = keepouts[4u * k + 1u];
                float kx1 = keepouts[4u * k + 2u];
                float ky1 = keepouts[4u * k + 3u];
                float kcx = 0.5f * (kx0 + kx1);
                float kcy = 0.5f * (ky0 + ky1);
                float khw = 0.5f * (kx1 - kx0);
                float khh = 0.5f * (ky1 - ky0);
                float dx = xi - kcx;
                float dy = yi - kcy;
                float ox = (hwi + khw) - fabsf(dx);
                float oy = (hhi + khh) - fabsf(dy);
                if (ox > 0.0f && oy > 0.0f) {
                    if (ox < oy) {
                        gx -= boundary_weight * ((dx >= 0.0f) ? 1.0f : -1.0f) * ox;
                    } else {
                        gy -= boundary_weight * ((dy >= 0.0f) ? 1.0f : -1.0f) * oy;
                    }
                }
            }

            // 5. Board boundary penalty.
            if (xi - hwi < bx0) gx -= boundary_weight * (bx0 - (xi - hwi));
            if (xi + hwi > bx1) gx += boundary_weight * ((xi + hwi) - bx1);
            if (yi - hhi < by0) gy -= boundary_weight * (by0 - (yi - hhi));
            if (yi + hhi > by1) gy += boundary_weight * ((yi + hhi) - by1);

            // Clamp gradient norm for stability.
            float gnorm = sqrtf(gx * gx + gy * gy);
            if (gnorm > 20.0f) {
                float s = 20.0f / gnorm;
                gx *= s;
                gy *= s;
            }

            unsigned int r = slot < 4u ? slot : 3u;
            vx_reg[r] = 0.80f * vx_reg[r] - lr * gx;
            vy_reg[r] = 0.80f * vy_reg[r] - lr * gy;

            float nx = fminf(fmaxf(xi + vx_reg[r], bx0 + hwi), bx1 - hwi);
            float ny = fminf(fmaxf(yi + vy_reg[r], by0 + hhi), by1 - hhi);
            px[i] = nx;
            py[i] = ny;
        }
        __syncthreads();
    }

    // Evaluate final scalar loss per seed (thread 0).
    if (tid == 0u) {
        float loss = 0.0f;
        for (unsigned int e = 0u; e < num_attract; ++e) {
            unsigned int a = attract_a[e];
            unsigned int b = attract_b[e];
            float dx = px[a] - px[b];
            float dy = py[a] - py[b];
            float dist = sqrtf(dx * dx + dy * dy);
            float max_d = attract_max_dist[e];
            if (max_d <= 0.0f) {
                loss += attract_w[e] * (fabsf(dx) + fabsf(dy));
            } else if (dist > max_d) {
                loss += attract_w[e] * (dist - max_d) * 4.0f;
            }
        }
        for (unsigned int i = 0u; i < num_fp; ++i) {
            for (unsigned int j = i + 1u; j < num_fp; ++j) {
                if (side[i] != side[j]) continue;
                float ox = (half_w[i] + half_w[j]) - fabsf(px[i] - px[j]);
                float oy = (half_h[i] + half_h[j]) - fabsf(py[i] - py[j]);
                if (ox > 0.0f && oy > 0.0f) {
                    loss += overlap_weight * ox * oy * 8.0f;
                }
            }
        }
        for (unsigned int e = 0u; e < num_repel; ++e) {
            unsigned int a = repel_a[e];
            unsigned int b = repel_b[e];
            float dist = hypotf(px[a] - px[b], py[a] - py[b]);
            if (dist < repel_min_dist[e]) {
                loss += repel_w[e] * (repel_min_dist[e] - dist) * 4.0f;
            }
        }
        out_loss[seed] = loss;
    }
}

extern "C" __global__ void grid_wavefront_route(
    const unsigned int* __restrict__ cell_cost,
    const unsigned int* __restrict__ src_cells,
    const unsigned int* __restrict__ dst_cells,
    unsigned long long* __restrict__ dist_parent_all,
    unsigned int* __restrict__ frontier_a_all,
    unsigned int* __restrict__ frontier_b_all,
    unsigned int* __restrict__ in_next_all,
    unsigned int nx,
    unsigned int ny,
    unsigned int nlayers,
    unsigned int via_cost,
    unsigned int max_steps
) {
    unsigned int net = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    unsigned int ncells = nx * ny * nlayers;
    unsigned int plane = nx * ny;
    unsigned int mask_words = (ncells + 31u) / 32u;

    unsigned long long* dp = dist_parent_all + (size_t)net * (size_t)ncells;
    unsigned int* f_in = frontier_a_all + (size_t)net * (size_t)ncells;
    unsigned int* f_out = frontier_b_all + (size_t)net * (size_t)ncells;
    unsigned int* in_next = in_next_all + (size_t)net * (size_t)mask_words;

    const unsigned long long INF = 0x3FFFFFFFULL << 32;
    for (unsigned int c = tid; c < ncells; c += bdim) {
        dp[c] = INF | 0xFFFFFFFFULL;
    }
    for (unsigned int w = tid; w < mask_words; w += bdim) {
        in_next[w] = 0u;
    }
    __syncthreads();

    __shared__ unsigned int s_next_len;
    unsigned int src = src_cells[net];
    unsigned int dst = dst_cells[net];
    if (tid == 0u) {
        dp[src] = (0ULL << 32) | (unsigned long long)src;
        f_in[0] = src;
    }
    unsigned int f_len = 1u;
    __syncthreads();

    for (unsigned int step = 0u; step < max_steps && f_len > 0u; ++step) {
        if (tid == 0u) {
            s_next_len = 0u;
        }
        __syncthreads();

        unsigned int dst_best = (unsigned int)(dp[dst] >> 32);

        for (unsigned int idx = tid; idx < f_len; idx += bdim) {
            unsigned int u = f_in[idx];
            unsigned int u_cost = (unsigned int)(dp[u] >> 32);
            if (u_cost >= dst_best) continue;

            unsigned int l = u / plane;
            unsigned int rem = u - l * plane;
            unsigned int y = rem / nx;
            unsigned int x = rem - y * nx;

            // 4 planar neighbors + 2 adjacent layer via transitions.
            unsigned int nbrs[6];
            unsigned int extra[6];
            unsigned int cnt = 0u;

            if (x > 0u) { nbrs[cnt] = u - 1u; extra[cnt++] = 10u; }
            if (x + 1u < nx) { nbrs[cnt] = u + 1u; extra[cnt++] = 10u; }
            if (y > 0u) { nbrs[cnt] = u - nx; extra[cnt++] = 10u; }
            if (y + 1u < ny) { nbrs[cnt] = u + nx; extra[cnt++] = 10u; }
            if (l > 0u) { nbrs[cnt] = u - plane; extra[cnt++] = via_cost; }
            if (l + 1u < nlayers) { nbrs[cnt] = u + plane; extra[cnt++] = via_cost; }

            for (unsigned int k = 0u; k < cnt; ++k) {
                unsigned int v = nbrs[k];
                unsigned int cc = cell_cost[v];
                if (cc == 0xFFFFFFFFu && v != dst) continue;
                unsigned int step_cost = (v == dst) ? extra[k] : (extra[k] + cc);
                unsigned int nc = u_cost + step_cost;
                if (nc >= dst_best) continue;
                unsigned long long cand = ((unsigned long long)nc << 32) | (unsigned long long)u;
                unsigned long long old = atomicMin(&dp[v], cand);
                if (cand < old) {
                    unsigned int bit = 1u << (v & 31u);
                    unsigned int prev = atomicOr(&in_next[v >> 5u], bit);
                    if ((prev & bit) == 0u) {
                        unsigned int pos = atomicAdd(&s_next_len, 1u);
                        f_out[pos] = v;
                    }
                }
            }
        }
        __syncthreads();

        unsigned int next_len = s_next_len;
        for (unsigned int i = tid; i < next_len; i += bdim) {
            unsigned int v = f_out[i];
            in_next[v >> 5u] = 0u;
        }
        __syncthreads();

        unsigned int* tmp = f_in;
        f_in = f_out;
        f_out = tmp;
        f_len = next_len;
    }
}

__device__ __forceinline__ void push_out_aabb(
    float px, float py,
    float ox, float oy, float hw, float hh,
    float req,
    float& out_dx, float& out_dy
) {
    float rx = px - ox;
    float ry = py - oy;
    float qx = fabsf(rx) - hw;
    float qy = fabsf(ry) - hh;
    if (qx > req || qy > req) return;

    float ex = fmaxf(qx, 0.0f);
    float ey = fmaxf(qy, 0.0f);
    float outside_d = sqrtf(ex * ex + ey * ey);
    float inside_d = fminf(fmaxf(qx, qy), 0.0f);
    float sdf = outside_d + inside_d;
    if (sdf >= req) return;

    float pen = req - sdf;
    float nx = 0.0f, ny = 0.0f;
    if (outside_d > 1e-5f) {
        nx = ((rx >= 0.0f) ? 1.0f : -1.0f) * (ex / outside_d);
        ny = ((ry >= 0.0f) ? 1.0f : -1.0f) * (ey / outside_d);
    } else if (qx > qy) {
        nx = (rx >= 0.0f) ? 1.0f : -1.0f;
    } else {
        ny = (ry >= 0.0f) ? 1.0f : -1.0f;
    }
    out_dx += nx * pen * 0.65f;
    out_dy += ny * pen * 0.65f;
}

extern "C" __global__ void relax_verts_and_obs(
    const float* __restrict__ vx,
    const float* __restrict__ vy,
    const unsigned int* __restrict__ v_layer,
    const unsigned int* __restrict__ v_net,
    const unsigned int* __restrict__ v_pinned,
    const unsigned int* __restrict__ v_prev,
    const unsigned int* __restrict__ v_next,
    const unsigned int* __restrict__ v_via_pair,
    const float* __restrict__ obs_x,
    const float* __restrict__ obs_y,
    const float* __restrict__ obs_hw,
    const float* __restrict__ obs_hh,
    const unsigned int* __restrict__ obs_layer_mask,
    const unsigned int* __restrict__ obs_net,
    float* __restrict__ acc_dx,
    float* __restrict__ acc_dy,
    unsigned int num_verts,
    unsigned int num_obs,
    float bx0, float by0, float bx1, float by1,
    float trace_req,
    float via_req,
    float via_via_req,
    float edge_clr,
    float smooth_w,
    float octi_w
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;
    if (v_pinned[i] != 0u) {
        acc_dx[i] = 0.0f;
        acc_dy[i] = 0.0f;
        return;
    }

    float px = vx[i];
    float py = vy[i];
    unsigned int net = v_net[i];
    unsigned int is_via = (v_via_pair[i] != 0xFFFFFFFFu) ? 1u : 0u;
    unsigned int layer_bit = is_via ? 0xFFFFFFFFu : (1u << (v_layer[i] & 31u));
    float req = is_via ? via_req : trace_req;

    float dx = 0.0f;
    float dy = 0.0f;

    // 1. Rubber-band Laplacian smoothing + optional 45-deg octilinear angle snap.
    unsigned int p = v_prev[i];
    unsigned int n = v_next[i];
    if (p != 0xFFFFFFFFu && n != 0xFFFFFFFFu) {
        float mx = 0.5f * (vx[p] + vx[n]);
        float my = 0.5f * (vy[p] + vy[n]);
        dx += smooth_w * (mx - px);
        dy += smooth_w * (my - py);
        if (octi_w > 0.0f) {
            // Gently snap incoming vector (p -> i) toward nearest multiple of 45 deg.
            float rx = px - vx[p];
            float ry = py - vy[p];
            float len = sqrtf(rx * rx + ry * ry);
            if (len > 0.05f) {
                float ang = atan2f(ry, rx);
                float snap = roundf(ang / 0.78539816f) * 0.78539816f;
                float tx = vx[p] + len * cosf(snap);
                float ty = vy[p] + len * sinf(snap);
                dx += octi_w * (tx - px);
                dy += octi_w * (ty - py);
            }
        }
    }

    // 2. Exact analytic pad/drill AABB SDF repulsion.
    for (unsigned int o = 0u; o < num_obs; ++o) {
        if (obs_net[o] == net) continue;
        if ((obs_layer_mask[o] & layer_bit) == 0u) continue;
        push_out_aabb(px, py, obs_x[o], obs_y[o], obs_hw[o], obs_hh[o], req, dx, dy);
    }

    // 3. Via-to-via repulsion (prevents holes_co_located and hole_to_hole).
    if (is_via) {
        for (unsigned int j = 0u; j < num_verts; ++j) {
            if (j == i || j == v_via_pair[i]) continue;
            if (v_via_pair[j] == 0xFFFFFFFFu) continue;
            // Only interact with the canonical lower-index endpoint of each via pair.
            if (j > v_via_pair[j]) continue;
            float rx = px - vx[j];
            float ry = py - vy[j];
            float d = sqrtf(rx * rx + ry * ry + 1e-6f);
            if (d < via_via_req) {
                float pen = via_via_req - d;
                float nx = (d > 1e-3f) ? (rx / d) : ((i < j) ? -1.0f : 1.0f);
                float ny = (d > 1e-3f) ? (ry / d) : 0.0f;
                dx += nx * pen * 0.55f;
                dy += ny * pen * 0.55f;
            }
        }
    }

    // 4. Board edge clearance.
    if (px < bx0 + edge_clr) dx += (bx0 + edge_clr - px) * 0.8f;
    if (px > bx1 - edge_clr) dx -= (px - (bx1 - edge_clr)) * 0.8f;
    if (py < by0 + edge_clr) dy += (by0 + edge_clr - py) * 0.8f;
    if (py > by1 - edge_clr) dy -= (py - (by1 - edge_clr)) * 0.8f;

    acc_dx[i] = dx;
    acc_dy[i] = dy;
}

__device__ __forceinline__ float clamp01(float t) {
    return fminf(fmaxf(t, 0.0f), 1.0f);
}

// Closest points between 2D segments P1-Q1 and P2-Q2 (Ericson).
__device__ __forceinline__ void closest_seg_seg(
    float p1x, float p1y, float q1x, float q1y,
    float p2x, float p2y, float q2x, float q2y,
    float& s, float& t, float& c1x, float& c1y, float& c2x, float& c2y
) {
    float d1x = q1x - p1x, d1y = q1y - p1y;
    float d2x = q2x - p2x, d2y = q2y - p2y;
    float rx = p1x - p2x, ry = p1y - p2y;
    float a = d1x * d1x + d1y * d1y;
    float e = d2x * d2x + d2y * d2y;
    float f = d2x * rx + d2y * ry;
    if (a <= 1e-8f && e <= 1e-8f) {
        s = 0.0f; t = 0.0f;
    } else if (a <= 1e-8f) {
        s = 0.0f; t = clamp01(f / e);
    } else {
        float c = d1x * rx + d1y * ry;
        if (e <= 1e-8f) {
            t = 0.0f; s = clamp01(-c / a);
        } else {
            float b = d1x * d2x + d1y * d2y;
            float denom = a * e - b * b;
            s = (denom != 0.0f) ? clamp01((b * f - c * e) / denom) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f; s = clamp01(-c / a);
            } else if (t > 1.0f) {
                t = 1.0f; s = clamp01((b - c) / a);
            }
        }
    }
    c1x = p1x + d1x * s; c1y = p1y + d1y * s;
    c2x = p2x + d2x * t; c2y = p2y + d2y * t;
}

extern "C" __global__ void relax_build_seg_grid(
    const float* __restrict__ vx,
    const float* __restrict__ vy,
    const unsigned int* __restrict__ seg_a,
    const unsigned int* __restrict__ seg_b,
    const unsigned int* __restrict__ seg_layer,
    unsigned int* __restrict__ grid_counts,
    unsigned int* __restrict__ grid_entries,
    unsigned int num_segs,
    float bx0,
    float by0,
    float inv_cell,
    unsigned int gnx,
    unsigned int gny,
    unsigned int max_per_cell,
    float pad
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_segs) return;
    unsigned int a = seg_a[i], b = seg_b[i];
    unsigned int l = seg_layer[i];
    float x0 = fminf(vx[a], vx[b]) - pad;
    float x1 = fmaxf(vx[a], vx[b]) + pad;
    float y0 = fminf(vy[a], vy[b]) - pad;
    float y1 = fmaxf(vy[a], vy[b]) + pad;
    int gx0 = max(0, min((int)gnx - 1, (int)floorf((x0 - bx0) * inv_cell)));
    int gx1 = max(0, min((int)gnx - 1, (int)floorf((x1 - bx0) * inv_cell)));
    int gy0 = max(0, min((int)gny - 1, (int)floorf((y0 - by0) * inv_cell)));
    int gy1 = max(0, min((int)gny - 1, (int)floorf((y1 - by0) * inv_cell)));
    unsigned int plane = gnx * gny;
    for (int gy = gy0; gy <= gy1; ++gy) {
        for (int gx = gx0; gx <= gx1; ++gx) {
            unsigned int cell = l * plane + (unsigned int)gy * gnx + (unsigned int)gx;
            unsigned int slot = atomicAdd(&grid_counts[cell], 1u);
            if (slot < max_per_cell) {
                grid_entries[cell * max_per_cell + slot] = i;
            }
        }
    }
}

extern "C" __global__ void relax_seg_push_shove(
    const float* __restrict__ vx,
    const float* __restrict__ vy,
    const unsigned int* __restrict__ v_pinned,
    const unsigned int* __restrict__ v_via_pair,
    const unsigned int* __restrict__ v_net,
    const unsigned int* __restrict__ seg_a,
    const unsigned int* __restrict__ seg_b,
    const unsigned int* __restrict__ seg_layer,
    const unsigned int* __restrict__ seg_net,
    const float* __restrict__ obs_x,
    const float* __restrict__ obs_y,
    const float* __restrict__ obs_hw,
    const float* __restrict__ obs_hh,
    const unsigned int* __restrict__ obs_layer_mask,
    const unsigned int* __restrict__ obs_net,
    const unsigned int* __restrict__ grid_counts,
    const unsigned int* __restrict__ grid_entries,
    float* __restrict__ acc_dx,
    float* __restrict__ acc_dy,
    unsigned int num_verts,
    unsigned int num_segs,
    unsigned int num_obs,
    float bx0,
    float by0,
    float inv_cell,
    unsigned int gnx,
    unsigned int gny,
    unsigned int max_per_cell,
    float seg_req,
    float obs_req,
    float via_seg_req
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_segs) return;

    unsigned int a1 = seg_a[i];
    unsigned int b1 = seg_b[i];
    unsigned int l1 = seg_layer[i];
    unsigned int net1 = seg_net[i];
    float p1x = vx[a1], p1y = vy[a1];
    float q1x = vx[b1], q1y = vy[b1];
    float minx1 = fminf(p1x, q1x) - seg_req;
    float maxx1 = fmaxf(p1x, q1x) + seg_req;
    float miny1 = fminf(p1y, q1y) - seg_req;
    float maxy1 = fmaxf(p1y, q1y) + seg_req;

    // 1. 3-point segment sampling (t = 0.25, 0.50, 0.75) against foreign pad SDFs.
    unsigned int lbit = 1u << (l1 & 31u);
    float d1x = q1x - p1x, d1y = q1y - p1y;
    float seg_len2 = d1x * d1x + d1y * d1y + 1e-8f;
    const float ts[3] = {0.25f, 0.50f, 0.75f};
    for (int k = 0; k < 3; ++k) {
        float t = ts[k];
        float sx = p1x + d1x * t;
        float sy = p1y + d1y * t;
        float sdx = 0.0f, sdy = 0.0f;
        for (unsigned int o = 0u; o < num_obs; ++o) {
            if (obs_net[o] == net1) continue;
            if ((obs_layer_mask[o] & lbit) == 0u) continue;
            push_out_aabb(sx, sy, obs_x[o], obs_y[o], obs_hw[o], obs_hh[o], obs_req, sdx, sdy);
        }
        if (sdx != 0.0f || sdy != 0.0f) {
            bool pa = (v_pinned[a1] != 0u);
            bool pb = (v_pinned[b1] != 0u);
            if (!pa && !pb) {
                atomicAdd(&acc_dx[a1], sdx * (1.0f - t) * 0.6f);
                atomicAdd(&acc_dy[a1], sdy * (1.0f - t) * 0.6f);
                atomicAdd(&acc_dx[b1], sdx * t * 0.6f);
                atomicAdd(&acc_dy[b1], sdy * t * 0.6f);
            } else if (!pa && pb) {
                atomicAdd(&acc_dx[a1], sdx * 0.9f);
                atomicAdd(&acc_dy[a1], sdy * 0.9f);
            } else if (pa && !pb) {
                atomicAdd(&acc_dx[b1], sdx * 0.9f);
                atomicAdd(&acc_dy[b1], sdy * 0.9f);
            }
        }
    }

    // 2. Exact segment-to-foreign-via clearance repulsion (eliminates hole_clearance).
    for (unsigned int v = 0u; v < num_verts; ++v) {
        unsigned int vp = v_via_pair[v];
        if (vp == 0xFFFFFFFFu || v > vp) continue;
        if (v_net[v] == net1) continue;
        float cx = vx[v], cy = vy[v];
        if (cx < minx1 - via_seg_req || cx > maxx1 + via_seg_req ||
            cy < miny1 - via_seg_req || cy > maxy1 + via_seg_req) {
            continue;
        }
        float t = clamp01(((cx - p1x) * d1x + (cy - p1y) * d1y) / seg_len2);
        float px = p1x + d1x * t;
        float py = p1y + d1y * t;
        float rx = px - cx;
        float ry = py - cy;
        float d = sqrtf(rx * rx + ry * ry + 1e-6f);
        if (d < via_seg_req) {
            float pen = (via_seg_req - d) * 0.55f;
            float nx = (d > 1e-4f) ? (rx / d) : (-d1y / sqrtf(seg_len2));
            float ny = (d > 1e-4f) ? (ry / d) : (d1x / sqrtf(seg_len2));
            float fx = nx * pen;
            float fy = ny * pen;
            if (v_pinned[a1] == 0u) { atomicAdd(&acc_dx[a1], fx * (1.0f - t)); atomicAdd(&acc_dy[a1], fy * (1.0f - t)); }
            if (v_pinned[b1] == 0u) { atomicAdd(&acc_dx[b1], fx * t); atomicAdd(&acc_dy[b1], fy * t); }
            if (v_pinned[v] == 0u) { atomicAdd(&acc_dx[v], -fx * 0.6f); atomicAdd(&acc_dy[v], -fy * 0.6f); }
        }
    }

    // 3. Spatial-hashed foreign segment-to-segment push-and-shove on the same layer.
    int gx0 = max(0, min((int)gnx - 1, (int)floorf((minx1 - bx0) * inv_cell)));
    int gx1 = max(0, min((int)gnx - 1, (int)floorf((maxx1 - bx0) * inv_cell)));
    int gy0 = max(0, min((int)gny - 1, (int)floorf((miny1 - by0) * inv_cell)));
    int gy1 = max(0, min((int)gny - 1, (int)floorf((maxy1 - by0) * inv_cell)));
    unsigned int plane = gnx * gny;

    for (int gy = gy0; gy <= gy1; ++gy) {
        for (int gx = gx0; gx <= gx1; ++gx) {
            unsigned int cell = l1 * plane + (unsigned int)gy * gnx + (unsigned int)gx;
            unsigned int cnt = grid_counts[cell];
            if (cnt > max_per_cell) cnt = max_per_cell;
            const unsigned int* entries = grid_entries + cell * max_per_cell;
            for (unsigned int k = 0u; k < cnt; ++k) {
                unsigned int j = entries[k];
                if (j <= i || seg_net[j] == net1) continue;
                unsigned int a2 = seg_a[j];
                unsigned int b2 = seg_b[j];
                float p2x = vx[a2], p2y = vy[a2];
                float q2x = vx[b2], q2y = vy[b2];

                if (fmaxf(p2x, q2x) < minx1 || fminf(p2x, q2x) > maxx1 ||
                    fmaxf(p2y, q2y) < miny1 || fminf(p2y, q2y) > maxy1) {
                    continue;
                }

                float s, t, c1x, c1y, c2x, c2y;
                closest_seg_seg(p1x, p1y, q1x, q1y, p2x, p2y, q2x, q2y, s, t, c1x, c1y, c2x, c2y);
                float rx = c1x - c2x;
                float ry = c1y - c2y;
                float d = sqrtf(rx * rx + ry * ry);
                if (d >= seg_req) continue;

                float pen = fminf((seg_req - d) * 0.40f, 0.035f);
                float nx, ny;
                if (d > 1e-4f) {
                    nx = rx / d;
                    ny = ry / d;
                } else {
                    float len = sqrtf(seg_len2);
                    nx = -d1y / len;
                    ny = d1x / len;
                    pen = 0.015f;
                }

                float fx = nx * pen;
                float fy = ny * pen;
                float w1a = (1.0f - s), w1b = s;
                float w2a = (1.0f - t), w2b = t;
                if (v_pinned[a1] == 0u) { atomicAdd(&acc_dx[a1], fx * w1a); atomicAdd(&acc_dy[a1], fy * w1a); }
                if (v_pinned[b1] == 0u) { atomicAdd(&acc_dx[b1], fx * w1b); atomicAdd(&acc_dy[b1], fy * w1b); }
                if (v_pinned[a2] == 0u) { atomicAdd(&acc_dx[a2], -fx * w2a); atomicAdd(&acc_dy[a2], -fy * w2a); }
                if (v_pinned[b2] == 0u) { atomicAdd(&acc_dx[b2], -fx * w2b); atomicAdd(&acc_dy[b2], -fy * w2b); }
            }
        }
    }
}

extern "C" __global__ void relax_apply_step(
    float* __restrict__ vx,
    float* __restrict__ vy,
    const unsigned int* __restrict__ v_pinned,
    const unsigned int* __restrict__ v_via_pair,
    const float* __restrict__ acc_dx,
    const float* __restrict__ acc_dy,
    unsigned int num_verts,
    float max_step
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts || v_pinned[i] != 0u) return;

    float dx = acc_dx[i];
    float dy = acc_dy[i];
    unsigned int pair = v_via_pair[i];
    if (pair != 0xFFFFFFFFu && pair < num_verts) {
        dx = 0.5f * (dx + acc_dx[pair]);
        dy = 0.5f * (dy + acc_dy[pair]);
    }

    float len = sqrtf(dx * dx + dy * dy);
    if (len > max_step) {
        float s = max_step / len;
        dx *= s;
        dy *= s;
    }
    vx[i] += dx;
    vy[i] += dy;
}
"#;

    struct GpuState {
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        _module: Arc<CudaModule>,
        place_fn: CudaFunction,
        wave_fn: CudaFunction,
        relax_verts_fn: CudaFunction,
        relax_grid_fn: CudaFunction,
        relax_segs_fn: CudaFunction,
        relax_apply_fn: CudaFunction,
    }

    static GPU_STATE: OnceLock<Result<GpuState, String>> = OnceLock::new();

    fn get_state() -> Result<&'static GpuState, GpuError> {
        let res = GPU_STATE.get_or_init(|| {
            let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
            let stream = ctx.default_stream();
            let ptx = compile_ptx_with_opts(PLACE_KERNEL_SRC, CompileOptions::default())
                .map_err(|e| e.to_string())?;
            let module = ctx.load_module(ptx).map_err(|e| e.to_string())?;
            let place_fn = module
                .load_function("batch_place_seeds")
                .map_err(|e| e.to_string())?;
            let wave_fn = module
                .load_function("grid_wavefront_route")
                .map_err(|e| e.to_string())?;
            let relax_verts_fn = module
                .load_function("relax_verts_and_obs")
                .map_err(|e| e.to_string())?;
            let relax_grid_fn = module
                .load_function("relax_build_seg_grid")
                .map_err(|e| e.to_string())?;
            let relax_segs_fn = module
                .load_function("relax_seg_push_shove")
                .map_err(|e| e.to_string())?;
            let relax_apply_fn = module
                .load_function("relax_apply_step")
                .map_err(|e| e.to_string())?;
            Ok(GpuState {
                ctx,
                stream,
                _module: module,
                place_fn,
                wave_fn,
                relax_verts_fn,
                relax_grid_fn,
                relax_segs_fn,
                relax_apply_fn,
            })
        });
        res.as_ref().map_err(|e| GpuError::Invalid(e.clone()))
    }

    pub fn run_gpu_place(
        problem: &GpuPlaceProblem,
        num_seeds: usize,
    ) -> Result<GpuPlaceResult, GpuError> {
        if problem.num_fp == 0 || num_seeds == 0 {
            return Err(GpuError::Invalid("empty placement problem".into()));
        }
        let st = get_state()?;
        let _ = &st.ctx;

        let d_init_x = st.stream.clone_htod(&problem.init_x)?;
        let d_init_y = st.stream.clone_htod(&problem.init_y)?;
        let d_hw = st.stream.clone_htod(&problem.half_w)?;
        let d_hh = st.stream.clone_htod(&problem.half_h)?;
        let d_side = st.stream.clone_htod(&problem.side)?;
        let d_fixed = st.stream.clone_htod(&problem.fixed)?;

        let dummy_u32 = [0u32];
        let dummy_f32 = [0.0f32];
        let d_att_a = st.stream.clone_htod(if problem.attract_a.is_empty() {
            &dummy_u32[..]
        } else {
            &problem.attract_a
        })?;
        let d_att_b = st.stream.clone_htod(if problem.attract_b.is_empty() {
            &dummy_u32[..]
        } else {
            &problem.attract_b
        })?;
        let d_att_w = st.stream.clone_htod(if problem.attract_w.is_empty() {
            &dummy_f32[..]
        } else {
            &problem.attract_w
        })?;
        let d_att_md = st.stream.clone_htod(if problem.attract_max_dist.is_empty() {
            &dummy_f32[..]
        } else {
            &problem.attract_max_dist
        })?;

        let d_rep_a = st.stream.clone_htod(if problem.repel_a.is_empty() {
            &dummy_u32[..]
        } else {
            &problem.repel_a
        })?;
        let d_rep_b = st.stream.clone_htod(if problem.repel_b.is_empty() {
            &dummy_u32[..]
        } else {
            &problem.repel_b
        })?;
        let d_rep_w = st.stream.clone_htod(if problem.repel_w.is_empty() {
            &dummy_f32[..]
        } else {
            &problem.repel_w
        })?;
        let d_rep_md = st.stream.clone_htod(if problem.repel_min_dist.is_empty() {
            &dummy_f32[..]
        } else {
            &problem.repel_min_dist
        })?;
        let d_keepouts = st.stream.clone_htod(if problem.keepouts.is_empty() {
            &dummy_f32[..]
        } else {
            &problem.keepouts
        })?;

        let mut d_out_x = st.stream.alloc_zeros::<f32>(num_seeds * problem.num_fp)?;
        let mut d_out_y = st.stream.alloc_zeros::<f32>(num_seeds * problem.num_fp)?;
        let mut d_out_loss = st.stream.alloc_zeros::<f32>(num_seeds)?;

        let num_fp = problem.num_fp as u32;
        let num_attract = problem.attract_a.len() as u32;
        let num_repel = problem.repel_a.len() as u32;
        let num_keepouts = (problem.keepouts.len() / 4) as u32;

        let cfg = LaunchConfig {
            grid_dim: (num_seeds as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        let t0 = Instant::now();
        let mut builder = st.stream.launch_builder(&st.place_fn);
        builder.arg(&d_init_x);
        builder.arg(&d_init_y);
        builder.arg(&d_hw);
        builder.arg(&d_hh);
        builder.arg(&d_side);
        builder.arg(&d_fixed);
        builder.arg(&d_att_a);
        builder.arg(&d_att_b);
        builder.arg(&d_att_w);
        builder.arg(&d_att_md);
        builder.arg(&d_rep_a);
        builder.arg(&d_rep_b);
        builder.arg(&d_rep_w);
        builder.arg(&d_rep_md);
        builder.arg(&d_keepouts);
        builder.arg(&mut d_out_x);
        builder.arg(&mut d_out_y);
        builder.arg(&mut d_out_loss);
        builder.arg(&num_fp);
        builder.arg(&num_attract);
        builder.arg(&num_repel);
        builder.arg(&num_keepouts);
        builder.arg(&problem.x0);
        builder.arg(&problem.y0);
        builder.arg(&problem.x1);
        builder.arg(&problem.y1);
        builder.arg(&problem.iterations);
        builder.arg(&problem.overlap_weight);
        builder.arg(&problem.boundary_weight);
        builder.arg(&problem.learning_rate);
        unsafe { builder.launch(cfg)? };
        st.stream.synchronize()?;
        let kernel_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let losses = st.stream.clone_dtoh(&d_out_loss)?;
        let (best_seed, &best_loss) = losses
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();

        let all_x = st.stream.clone_dtoh(&d_out_x)?;
        let all_y = st.stream.clone_dtoh(&d_out_y)?;
        let off = best_seed * problem.num_fp;
        let xs = all_x[off..off + problem.num_fp].to_vec();
        let ys = all_y[off..off + problem.num_fp].to_vec();

        Ok(GpuPlaceResult {
            best_seed,
            best_loss,
            xs,
            ys,
            kernel_ms,
        })
    }

    pub fn run_gpu_wavefront(problem: &GpuWaveProblem) -> Result<GpuWaveResult, GpuError> {
        let num_nets = problem.src_cells.len();
        if num_nets == 0 {
            return Ok(GpuWaveResult {
                paths: Vec::new(),
                kernel_ms: 0.0,
            });
        }
        let st = get_state()?;
        let ncells = (problem.nx as usize) * (problem.ny as usize) * (problem.nlayers as usize);
        let mask_words = ncells.div_ceil(32);

        let d_cost = st.stream.clone_htod(&problem.cell_cost)?;
        let d_src = st.stream.clone_htod(&problem.src_cells)?;
        let d_dst = st.stream.clone_htod(&problem.dst_cells)?;
        let mut d_dp = st.stream.alloc_zeros::<u64>(num_nets * ncells)?;
        let mut d_fa = st.stream.alloc_zeros::<u32>(num_nets * ncells)?;
        let mut d_fb = st.stream.alloc_zeros::<u32>(num_nets * ncells)?;
        let mut d_mask = st.stream.alloc_zeros::<u32>(num_nets * mask_words)?;

        let max_steps = (problem.nx + problem.ny) * 3;
        let cfg = LaunchConfig {
            grid_dim: (num_nets as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        let t0 = Instant::now();
        let mut builder = st.stream.launch_builder(&st.wave_fn);
        builder.arg(&d_cost);
        builder.arg(&d_src);
        builder.arg(&d_dst);
        builder.arg(&mut d_dp);
        builder.arg(&mut d_fa);
        builder.arg(&mut d_fb);
        builder.arg(&mut d_mask);
        builder.arg(&problem.nx);
        builder.arg(&problem.ny);
        builder.arg(&problem.nlayers);
        builder.arg(&problem.via_cost);
        builder.arg(&max_steps);
        unsafe { builder.launch(cfg)? };
        st.stream.synchronize()?;
        let kernel_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let dp_host = st.stream.clone_dtoh(&d_dp)?;
        let mut paths = Vec::with_capacity(num_nets);
        for net in 0..num_nets {
            let off = net * ncells;
            let src = problem.src_cells[net];
            let dst = problem.dst_cells[net];
            let mut path = Vec::new();
            let mut cur = dst;
            let mut ok = true;
            for _ in 0..=(ncells.min(8192)) {
                path.push(cur);
                if cur == src {
                    break;
                }
                let entry = dp_host[off + cur as usize];
                let parent = (entry & 0xFFFF_FFFF) as u32;
                if parent == 0xFFFF_FFFF || parent as usize >= ncells {
                    ok = false;
                    break;
                }
                cur = parent;
            }
            if ok && path.last() == Some(&src) {
                path.reverse();
                paths.push(path);
            } else {
                paths.push(Vec::new());
            }
        }

        Ok(GpuWaveResult { paths, kernel_ms })
    }

    pub fn run_gpu_relax(problem: &GpuRelaxProblem) -> Result<GpuRelaxResult, GpuError> {
        let num_verts = problem.vx.len();
        let num_segs = problem.seg_a.len();
        let num_obs = problem.obs_x.len();
        if num_verts == 0 || num_segs == 0 {
            return Ok(GpuRelaxResult {
                vx: problem.vx.clone(),
                vy: problem.vy.clone(),
                kernel_ms: 0.0,
            });
        }
        let st = get_state()?;
        let dummy_f32 = [0.0f32];
        let dummy_u32 = [0u32];

        let mut d_vx = st.stream.clone_htod(&problem.vx)?;
        let mut d_vy = st.stream.clone_htod(&problem.vy)?;
        let d_vlayer = st.stream.clone_htod(&problem.v_layer)?;
        let d_vnet = st.stream.clone_htod(&problem.v_net)?;
        let d_vpinned = st.stream.clone_htod(&problem.v_pinned)?;
        let d_vprev = st.stream.clone_htod(&problem.v_prev)?;
        let d_vnext = st.stream.clone_htod(&problem.v_next)?;
        let d_vpair = st.stream.clone_htod(&problem.v_via_pair)?;

        let d_sa = st.stream.clone_htod(&problem.seg_a)?;
        let d_sb = st.stream.clone_htod(&problem.seg_b)?;
        let d_slayer = st.stream.clone_htod(&problem.seg_layer)?;
        let d_snet = st.stream.clone_htod(&problem.seg_net)?;

        let d_ox = st.stream.clone_htod(if num_obs == 0 { &dummy_f32[..] } else { &problem.obs_x })?;
        let d_oy = st.stream.clone_htod(if num_obs == 0 { &dummy_f32[..] } else { &problem.obs_y })?;
        let d_ohw = st.stream.clone_htod(if num_obs == 0 { &dummy_f32[..] } else { &problem.obs_hw })?;
        let d_ohh = st.stream.clone_htod(if num_obs == 0 { &dummy_f32[..] } else { &problem.obs_hh })?;
        let d_omask = st.stream.clone_htod(if num_obs == 0 { &dummy_u32[..] } else { &problem.obs_layer_mask })?;
        let d_onet = st.stream.clone_htod(if num_obs == 0 { &dummy_u32[..] } else { &problem.obs_net })?;

        let mut d_dx = st.stream.alloc_zeros::<f32>(num_verts)?;
        let mut d_dy = st.stream.alloc_zeros::<f32>(num_verts)?;

        // Spatial-hash grid per layer (2.0 mm cells, up to 96 segments/cell).
        let max_layer = problem
            .seg_layer
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(1) as usize;
        let cell_sz = 2.0f32;
        let inv_cell = 1.0f32 / cell_sz;
        let gnx = (((problem.x1 - problem.x0) / cell_sz).ceil() as u32).clamp(8, 128);
        let gny = (((problem.y1 - problem.y0) / cell_sz).ceil() as u32).clamp(8, 128);
        let max_per_cell = 96u32;
        let total_grid_cells = (gnx as usize) * (gny as usize) * max_layer;
        let mut d_grid_counts = st.stream.alloc_zeros::<u32>(total_grid_cells)?;
        let mut d_grid_entries =
            st.stream.alloc_zeros::<u32>(total_grid_cells * (max_per_cell as usize))?;

        let nv_u32 = num_verts as u32;
        let ns_u32 = num_segs as u32;
        let no_u32 = num_obs as u32;

        let trace_req = 0.5 * problem.trace_width + problem.clearance + 0.045;
        let via_req = 0.5 * problem.via_diameter + problem.clearance + 0.06;
        let via_via_req = problem.via_diameter + problem.clearance + 0.16;
        let via_seg_req = 0.5 * problem.via_diameter + 0.5 * problem.trace_width + problem.clearance + 0.06;
        let seg_req = problem.trace_width + problem.clearance + 0.045;
        let grid_pad = seg_req + 0.25;

        let vert_cfg = LaunchConfig {
            grid_dim: (nv_u32.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let seg_cfg = LaunchConfig {
            grid_dim: (ns_u32.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        let iters = problem.iterations.max(1);
        let safe_max_step = (0.16 * problem.clearance).clamp(0.012, 0.025);
        let t0 = Instant::now();
        for iter in 0..iters {
            let progress = iter as f32 / (iters.saturating_sub(1).max(1) as f32);
            let smooth_w = 0.06 * (1.0 - 0.75 * progress);
            let octi_w = if progress > 0.75 { 0.035 } else { 0.0 };
            let max_step = safe_max_step * (1.0 - 0.65 * progress);

            // Rebuild spatial-hash grid every 10 iterations on GPU.
            if iter % 10 == 0 {
                st.stream.memset_zeros(&mut d_grid_counts)?;
                let mut b = st.stream.launch_builder(&st.relax_grid_fn);
                b.arg(&d_vx);
                b.arg(&d_vy);
                b.arg(&d_sa);
                b.arg(&d_sb);
                b.arg(&d_slayer);
                b.arg(&mut d_grid_counts);
                b.arg(&mut d_grid_entries);
                b.arg(&ns_u32);
                b.arg(&problem.x0);
                b.arg(&problem.y0);
                b.arg(&inv_cell);
                b.arg(&gnx);
                b.arg(&gny);
                b.arg(&max_per_cell);
                b.arg(&grid_pad);
                unsafe { b.launch(seg_cfg)? };
            }

            {
                let mut b = st.stream.launch_builder(&st.relax_verts_fn);
                b.arg(&d_vx);
                b.arg(&d_vy);
                b.arg(&d_vlayer);
                b.arg(&d_vnet);
                b.arg(&d_vpinned);
                b.arg(&d_vprev);
                b.arg(&d_vnext);
                b.arg(&d_vpair);
                b.arg(&d_ox);
                b.arg(&d_oy);
                b.arg(&d_ohw);
                b.arg(&d_ohh);
                b.arg(&d_omask);
                b.arg(&d_onet);
                b.arg(&mut d_dx);
                b.arg(&mut d_dy);
                b.arg(&nv_u32);
                b.arg(&no_u32);
                b.arg(&problem.x0);
                b.arg(&problem.y0);
                b.arg(&problem.x1);
                b.arg(&problem.y1);
                b.arg(&trace_req);
                b.arg(&via_req);
                b.arg(&via_via_req);
                b.arg(&problem.edge_clearance);
                b.arg(&smooth_w);
                b.arg(&octi_w);
                unsafe { b.launch(vert_cfg)? };
            }
            {
                let mut b = st.stream.launch_builder(&st.relax_segs_fn);
                b.arg(&d_vx);
                b.arg(&d_vy);
                b.arg(&d_vpinned);
                b.arg(&d_vpair);
                b.arg(&d_vnet);
                b.arg(&d_sa);
                b.arg(&d_sb);
                b.arg(&d_slayer);
                b.arg(&d_snet);
                b.arg(&d_ox);
                b.arg(&d_oy);
                b.arg(&d_ohw);
                b.arg(&d_ohh);
                b.arg(&d_omask);
                b.arg(&d_onet);
                b.arg(&d_grid_counts);
                b.arg(&d_grid_entries);
                b.arg(&mut d_dx);
                b.arg(&mut d_dy);
                b.arg(&nv_u32);
                b.arg(&ns_u32);
                b.arg(&no_u32);
                b.arg(&problem.x0);
                b.arg(&problem.y0);
                b.arg(&inv_cell);
                b.arg(&gnx);
                b.arg(&gny);
                b.arg(&max_per_cell);
                b.arg(&seg_req);
                b.arg(&trace_req);
                b.arg(&via_seg_req);
                unsafe { b.launch(seg_cfg)? };
            }
            {
                let mut b = st.stream.launch_builder(&st.relax_apply_fn);
                b.arg(&mut d_vx);
                b.arg(&mut d_vy);
                b.arg(&d_vpinned);
                b.arg(&d_vpair);
                b.arg(&d_dx);
                b.arg(&d_dy);
                b.arg(&nv_u32);
                b.arg(&max_step);
                unsafe { b.launch(vert_cfg)? };
            }
        }
        st.stream.synchronize()?;
        let kernel_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let vx = st.stream.clone_dtoh(&d_vx)?;
        let vy = st.stream.clone_dtoh(&d_vy)?;
        Ok(GpuRelaxResult { vx, vy, kernel_ms })
    }
}

#[cfg(feature = "gpu")]
pub use cuda_impl::{run_gpu_place, run_gpu_relax, run_gpu_wavefront};
