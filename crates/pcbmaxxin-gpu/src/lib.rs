//! GPU-accelerated multi-seed analytical PCB placement and 3D grid wavefront routing
//! on NVIDIA CUDA (via `cudarc` + NVRTC dynamic loading).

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

impl GpuPlaceProblem {
    /// Validate parallel SoA slice lengths, index bounds, and `u32` launch limits
    /// before passing host buffers to CUDA kernels.
    pub fn validate(&self, num_seeds: usize) -> Result<(), GpuError> {
        if self.num_fp == 0 || num_seeds == 0 {
            return Err(GpuError::Invalid("empty placement problem".into()));
        }
        let num_fp_u32 = u32::try_from(self.num_fp)
            .map_err(|_| GpuError::Invalid("num_fp exceeds u32".into()))?;
        u32::try_from(num_seeds)
            .map_err(|_| GpuError::Invalid("num_seeds exceeds u32".into()))?;
        num_seeds
            .checked_mul(self.num_fp)
            .and_then(|slots| slots.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| GpuError::Invalid("placement buffer size overflows usize".into()))?;

        let check_len = |name: &str, len: usize, expected: usize| -> Result<(), GpuError> {
            if len != expected {
                return Err(GpuError::Invalid(format!(
                    "{name} length {len} != expected {expected}"
                )));
            }
            Ok(())
        };
        check_len("init_x", self.init_x.len(), self.num_fp)?;
        check_len("init_y", self.init_y.len(), self.num_fp)?;
        check_len("half_w", self.half_w.len(), self.num_fp)?;
        check_len("half_h", self.half_h.len(), self.num_fp)?;
        check_len("side", self.side.len(), self.num_fp)?;
        check_len("fixed", self.fixed.len(), self.num_fp)?;

        let n_att = self.attract_a.len();
        u32::try_from(n_att)
            .map_err(|_| GpuError::Invalid("attract edge count exceeds u32".into()))?;
        check_len("attract_b", self.attract_b.len(), n_att)?;
        check_len("attract_w", self.attract_w.len(), n_att)?;
        check_len("attract_max_dist", self.attract_max_dist.len(), n_att)?;
        if self
            .attract_a
            .iter()
            .chain(&self.attract_b)
            .any(|&idx| idx >= num_fp_u32)
        {
            return Err(GpuError::Invalid("attract edge index out of bounds".into()));
        }

        let n_rep = self.repel_a.len();
        u32::try_from(n_rep)
            .map_err(|_| GpuError::Invalid("repel edge count exceeds u32".into()))?;
        check_len("repel_b", self.repel_b.len(), n_rep)?;
        check_len("repel_w", self.repel_w.len(), n_rep)?;
        check_len("repel_min_dist", self.repel_min_dist.len(), n_rep)?;
        if self
            .repel_a
            .iter()
            .chain(&self.repel_b)
            .any(|&idx| idx >= num_fp_u32)
        {
            return Err(GpuError::Invalid("repel edge index out of bounds".into()));
        }

        if !self.keepouts.len().is_multiple_of(4) {
            return Err(GpuError::Invalid(
                "keepouts length must be a multiple of 4".into(),
            ));
        }
        u32::try_from(self.keepouts.len() / 4)
            .map_err(|_| GpuError::Invalid("keepout count exceeds u32".into()))?;

        Ok(())
    }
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

impl GpuWaveProblem {
    /// Validate grid dimensions, cost buffer length, and source/destination cell bounds.
    pub fn validate(&self) -> Result<usize, GpuError> {
        if self.nx == 0 || self.ny == 0 || self.nlayers == 0 {
            return Err(GpuError::Invalid("zero grid dimension".into()));
        }
        let ncells = (self.nx as usize)
            .checked_mul(self.ny as usize)
            .and_then(|v| v.checked_mul(self.nlayers as usize))
            .ok_or_else(|| GpuError::Invalid("grid cell count overflows usize".into()))?;
        let ncells_u32 = u32::try_from(ncells)
            .ok()
            .filter(|&n| n <= u32::MAX - 31)
            .ok_or_else(|| GpuError::Invalid("grid cell count exceeds u32 mask limit".into()))?;
        if self.cell_cost.len() != ncells {
            return Err(GpuError::Invalid(format!(
                "cell_cost length {} != expected {ncells}",
                self.cell_cost.len()
            )));
        }
        let max_step = self.via_cost.max(10);
        let max_cell_cost = 0x3FFF_FFFFu32
            .checked_sub(max_step)
            .ok_or_else(|| GpuError::Invalid("via_cost exceeds wavefront cost ceiling".into()))?;
        if self
            .cell_cost
            .iter()
            .any(|&c| c != u32::MAX && c > max_cell_cost)
        {
            return Err(GpuError::Invalid(
                "cell_cost exceeds wavefront cost ceiling".into(),
            ));
        }
        if self.src_cells.len() != self.dst_cells.len() {
            return Err(GpuError::Invalid(format!(
                "src_cells length {} != dst_cells length {}",
                self.src_cells.len(),
                self.dst_cells.len()
            )));
        }
        let num_nets = self.src_cells.len();
        u32::try_from(num_nets)
            .map_err(|_| GpuError::Invalid("net count exceeds u32".into()))?;
        num_nets
            .checked_mul(ncells)
            .and_then(|v| v.checked_mul(std::mem::size_of::<u64>()))
            .ok_or_else(|| GpuError::Invalid("wavefront buffer size overflows usize".into()))?;
        if self
            .src_cells
            .iter()
            .chain(&self.dst_cells)
            .any(|&c| c >= ncells_u32)
        {
            return Err(GpuError::Invalid("src/dst cell index out of bounds".into()));
        }
        Ok(ncells)
    }
}

#[derive(Debug, Clone)]
pub struct GpuWaveResult {
    /// Routed cell paths per connection (empty if unreachable).
    pub paths: Vec<Vec<u32>>,
    pub kernel_ms: f64,
}

pub fn gpu_available() -> bool {
    #[cfg(feature = "gpu")]
    {
        cuda_impl::probe_available()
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

#[cfg(feature = "gpu")]
mod cuda_impl {
    use std::sync::{Arc, OnceLock};
    use std::time::Instant;

    use cudarc::driver::{
        CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg,
    };
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

    use super::{
        GpuError, GpuPlaceProblem, GpuPlaceResult, GpuWaveProblem,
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
    float* __restrict__ scratch_x,
    float* __restrict__ scratch_y,
    float* __restrict__ vel_x,
    float* __restrict__ vel_y,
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

    size_t base = (size_t)seed * (size_t)num_fp;
    float* cur_x = out_x + base;
    float* cur_y = out_y + base;
    float* nxt_x = scratch_x + base;
    float* nxt_y = scratch_y + base;
    float* vx = vel_x + base;
    float* vy = vel_y + base;

    // Seed 0 starts from current positions; seeds >= 1 add deterministic hash jitter.
    float bw = fmaxf(bx1 - bx0, 1.0f);
    float bh = fmaxf(by1 - by0, 1.0f);
    for (unsigned int i = tid; i < num_fp; i += bdim) {
        float x0, y0;
        if (fixed[i] != 0u || seed == 0u) {
            x0 = init_x[i];
            y0 = init_y[i];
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
                x0 = fminf(fmaxf(init_x[i] + jx, bx0 + hw), bx1 - hw);
                y0 = fminf(fmaxf(init_y[i] + jy, by0 + hh), by1 - hh);
            } else {
                x0 = bx0 + hw + u * fmaxf(bw - 2.0f * hw, 0.1f);
                y0 = by0 + hh + v * fmaxf(bh - 2.0f * hh, 0.1f);
            }
        }
        cur_x[i] = x0;
        cur_y[i] = y0;
        nxt_x[i] = x0;
        nxt_y[i] = y0;
        vx[i] = 0.0f;
        vy[i] = 0.0f;
    }
    __syncthreads();

    for (unsigned int iter = 0u; iter < iterations; ++iter) {
        float progress = (float)iter / (float)(iterations > 1u ? iterations - 1u : 1u);
        float lr = learning_rate * (1.0f - 0.75f * progress);
        float ov_scale = overlap_weight * (0.25f + 0.75f * progress);

        for (unsigned int i = tid; i < num_fp; i += bdim) {
            if (fixed[i] != 0u) {
                nxt_x[i] = cur_x[i];
                nxt_y[i] = cur_y[i];
                continue;
            }

            float xi = cur_x[i];
            float yi = cur_y[i];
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
                float dx = xi - cur_x[other];
                float dy = yi - cur_y[other];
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
                float dx = xi - cur_x[j];
                float dy = yi - cur_y[j];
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
                float dx = xi - cur_x[other];
                float dy = yi - cur_y[other];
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

            float vxi = 0.80f * vx[i] - lr * gx;
            float vyi = 0.80f * vy[i] - lr * gy;
            vx[i] = vxi;
            vy[i] = vyi;

            float nx = fminf(fmaxf(xi + vxi, bx0 + hwi), bx1 - hwi);
            float ny = fminf(fmaxf(yi + vyi, by0 + hhi), by1 - hhi);
            nxt_x[i] = nx;
            nxt_y[i] = ny;
        }
        __syncthreads();

        float* tx = cur_x; cur_x = nxt_x; nxt_x = tx;
        float* ty = cur_y; cur_y = nxt_y; nxt_y = ty;
    }

    // Ensure final positions reside in out_x/out_y when iterations is odd.
    if (cur_x != out_x + base) {
        for (unsigned int i = tid; i < num_fp; i += bdim) {
            out_x[base + i] = cur_x[i];
            out_y[base + i] = cur_y[i];
        }
        __syncthreads();
    }

    float* px = out_x + base;
    float* py = out_y + base;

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
        for (unsigned int i = 0u; i < num_fp; ++i) {
            if (fixed[i] != 0u) continue;
            float hwi = half_w[i];
            float hhi = half_h[i];
            for (unsigned int k = 0u; k < num_keepouts; ++k) {
                float kx0 = keepouts[4u * k + 0u];
                float ky0 = keepouts[4u * k + 1u];
                float kx1 = keepouts[4u * k + 2u];
                float ky1 = keepouts[4u * k + 3u];
                float kcx = 0.5f * (kx0 + kx1);
                float kcy = 0.5f * (ky0 + ky1);
                float khw = 0.5f * (kx1 - kx0);
                float khh = 0.5f * (ky1 - ky0);
                float ox = (hwi + khw) - fabsf(px[i] - kcx);
                float oy = (hhi + khh) - fabsf(py[i] - kcy);
                if (ox > 0.0f && oy > 0.0f) {
                    loss += boundary_weight * ox * oy * 8.0f;
                }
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

        unsigned int dst_best = (unsigned int)(atomicAdd(&dp[dst], 0ULL) >> 32);

        for (unsigned int idx = tid; idx < f_len; idx += bdim) {
            unsigned int u = f_in[idx];
            unsigned int u_cost = (unsigned int)(atomicAdd(&dp[u], 0ULL) >> 32);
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
            atomicAnd(&in_next[v >> 5u], ~(1u << (v & 31u)));
        }
        __syncthreads();

        unsigned int* tmp = f_in;
        f_in = f_out;
        f_out = tmp;
        f_len = next_len;
    }
}

"#;

    struct GpuState {
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        _module: Arc<CudaModule>,
        place_fn: CudaFunction,
        wave_fn: CudaFunction,
    }

    static GPU_STATE: OnceLock<Result<GpuState, String>> = OnceLock::new();
    static GPU_AVAILABLE: OnceLock<bool> = OnceLock::new();

    pub fn probe_available() -> bool {
        *GPU_AVAILABLE.get_or_init(|| {
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let ok = std::panic::catch_unwind(|| CudaContext::new(0).is_ok()).unwrap_or(false);
            std::panic::set_hook(prev);
            ok
        })
    }

    fn upload_or_dummy<T: cudarc::driver::DeviceRepr + Copy>(
        stream: &Arc<CudaStream>,
        slice: &[T],
        dummy: &[T; 1],
    ) -> Result<cudarc::driver::CudaSlice<T>, GpuError> {
        Ok(stream.clone_htod(if slice.is_empty() { &dummy[..] } else { slice })?)
    }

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
            Ok(GpuState {
                ctx,
                stream,
                _module: module,
                place_fn,
                wave_fn,
            })
        });
        res.as_ref().map_err(|e| GpuError::Invalid(e.clone()))
    }

    pub fn run_gpu_place(
        problem: &GpuPlaceProblem,
        num_seeds: usize,
    ) -> Result<GpuPlaceResult, GpuError> {
        problem.validate(num_seeds)?;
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
        let d_att_a = upload_or_dummy(&st.stream, &problem.attract_a, &dummy_u32)?;
        let d_att_b = upload_or_dummy(&st.stream, &problem.attract_b, &dummy_u32)?;
        let d_att_w = upload_or_dummy(&st.stream, &problem.attract_w, &dummy_f32)?;
        let d_att_md = upload_or_dummy(&st.stream, &problem.attract_max_dist, &dummy_f32)?;
        let d_rep_a = upload_or_dummy(&st.stream, &problem.repel_a, &dummy_u32)?;
        let d_rep_b = upload_or_dummy(&st.stream, &problem.repel_b, &dummy_u32)?;
        let d_rep_w = upload_or_dummy(&st.stream, &problem.repel_w, &dummy_f32)?;
        let d_rep_md = upload_or_dummy(&st.stream, &problem.repel_min_dist, &dummy_f32)?;
        let d_keepouts = upload_or_dummy(&st.stream, &problem.keepouts, &dummy_f32)?;

        let total_slots = num_seeds * problem.num_fp;
        let mut d_out_x = st.stream.alloc_zeros::<f32>(total_slots)?;
        let mut d_out_y = st.stream.alloc_zeros::<f32>(total_slots)?;
        let mut d_scratch_x = st.stream.alloc_zeros::<f32>(total_slots)?;
        let mut d_scratch_y = st.stream.alloc_zeros::<f32>(total_slots)?;
        let mut d_vel_x = st.stream.alloc_zeros::<f32>(total_slots)?;
        let mut d_vel_y = st.stream.alloc_zeros::<f32>(total_slots)?;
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
        builder.arg(&mut d_scratch_x);
        builder.arg(&mut d_scratch_y);
        builder.arg(&mut d_vel_x);
        builder.arg(&mut d_vel_y);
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
        // SAFETY: `problem.validate(num_seeds)` verified all buffer lengths, edge indices,
        // and `u32` launch dimensions match the `batch_place_seeds` signature.
        #[allow(unsafe_code)]
        unsafe {
            builder.launch(cfg)?;
        }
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
        let ncells = problem.validate()?;
        let num_nets = problem.src_cells.len();
        if num_nets == 0 {
            return Ok(GpuWaveResult {
                paths: Vec::new(),
                kernel_ms: 0.0,
            });
        }
        let st = get_state()?;
        let mask_words = ncells.div_ceil(32);

        let d_cost = st.stream.clone_htod(&problem.cell_cost)?;
        let d_src = st.stream.clone_htod(&problem.src_cells)?;
        let d_dst = st.stream.clone_htod(&problem.dst_cells)?;
        let mut d_dp = st.stream.alloc_zeros::<u64>(num_nets * ncells)?;
        let mut d_fa = st.stream.alloc_zeros::<u32>(num_nets * ncells)?;
        let mut d_fb = st.stream.alloc_zeros::<u32>(num_nets * ncells)?;
        let mut d_mask = st.stream.alloc_zeros::<u32>(num_nets * mask_words)?;

        let max_steps = problem.nx.saturating_add(problem.ny).saturating_mul(3);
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
        // SAFETY: `problem.validate()` verified `cell_cost.len() == ncells`,
        // `src_cells`/`dst_cells` bounds, and `u32` launch dimensions.
        #[allow(unsafe_code)]
        unsafe {
            builder.launch(cfg)?;
        }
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

}

#[cfg(feature = "gpu")]
pub use cuda_impl::{run_gpu_place, run_gpu_wavefront};
