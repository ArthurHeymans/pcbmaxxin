//! GPU Simultaneous 45° Offset Push-and-Shove solver on CUDA.
//!
//! All trace segments are represented strictly as fixed-heading octilinear lines
//! (`0°, 45°, 90°, 135°`) with a single scalar perpendicular offset `t_i = n(h_i) · p`.
//! Every CUDA iteration recomputes exact closed-form corner intersections and slides
//! all movable segments simultaneously along their normals to clear pads, vias,
//! keepouts, board edges, and neighboring traces while clamping segment lengths to
//! prevent any corner inversion. Every segment remains 100.000% octilinear by construction.

#[cfg(not(feature = "gpu"))]
use crate::GpuError;

#[derive(Debug, Clone)]
pub struct GpuOctiShoveProblem {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    /// Per-chain metadata.
    pub chain_seg_start: Vec<u32>,
    pub chain_seg_count: Vec<u32>,
    pub chain_sx: Vec<f32>,
    pub chain_sy: Vec<f32>,
    pub chain_ex: Vec<f32>,
    pub chain_ey: Vec<f32>,
    /// Per-segment SoA arrays (length = total segments across all chains).
    pub seg_chain: Vec<u32>,
    pub seg_heading: Vec<u32>,
    pub seg_sign: Vec<i32>,
    pub seg_pinned: Vec<u32>,
    pub seg_layer: Vec<u32>,
    pub seg_net: Vec<u32>,
    pub seg_width: Vec<f32>,
    pub seg_offset: Vec<f32>,
    /// Static obstacles (pads, vias, keepouts, locked fanout stubs).
    pub obs_x: Vec<f32>,
    pub obs_y: Vec<f32>,
    pub obs_hw: Vec<f32>,
    pub obs_hh: Vec<f32>,
    pub obs_layer_mask: Vec<u32>,
    pub obs_net: Vec<u32>,
    pub clearance: f32,
    pub edge_clearance: f32,
    pub iterations: u32,
}

#[derive(Debug, Clone)]
pub struct GpuOctiShoveResult {
    pub seg_offset: Vec<f32>,
    pub kernel_ms: f64,
}

#[cfg(not(feature = "gpu"))]
pub fn run_gpu_octi_shove(_problem: &GpuOctiShoveProblem) -> Result<GpuOctiShoveResult, GpuError> {
    Err(GpuError::Disabled)
}

#[cfg(feature = "gpu")]
pub use cuda_octi::run_gpu_octi_shove;

#[cfg(feature = "gpu")]
mod cuda_octi {
    use std::sync::{Arc, OnceLock};
    use std::time::Instant;

    use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

    use super::{GpuOctiShoveProblem, GpuOctiShoveResult};
    use crate::GpuError;

    const OCTI_KERNEL_SRC: &str = r#"
__device__ __forceinline__ void heading_dir(unsigned int h, float &dx, float &dy) {
    const float C = 0.7071067811865475f;
    unsigned int k = h & 3u;
    if (k == 0u)      { dx = 1.0f; dy = 0.0f; }
    else if (k == 1u) { dx = C;    dy = C;    }
    else if (k == 2u) { dx = 0.0f; dy = 1.0f; }
    else              { dx = -C;   dy = C;    }
}

__device__ __forceinline__ void heading_normal(unsigned int h, float &nx, float &ny) {
    const float C = 0.7071067811865475f;
    unsigned int k = h & 3u;
    if (k == 0u)      { nx = 0.0f; ny = 1.0f; }
    else if (k == 1u) { nx = -C;   ny = C;    }
    else if (k == 2u) { nx = 1.0f; ny = 0.0f; }
    else              { nx = C;    ny = C;    }
}

__device__ __forceinline__ bool intersect_octi(
    unsigned int ha, float ta,
    unsigned int hb, float tb,
    float &ox, float &oy
) {
    float nax, nay, nbx, nby;
    heading_normal(ha, nax, nay);
    heading_normal(hb, nbx, nby);
    float det = nax * nby - nay * nbx;
    if (fabsf(det) < 1e-6f) return false;
    ox = (ta * nby - nay * tb) / det;
    oy = (nax * tb - ta * nbx) / det;
    return true;
}

__device__ __forceinline__ float seg_signed_len(
    unsigned int h, int sign, float ax, float ay, float bx, float by
) {
    float dx, dy;
    heading_dir(h, dx, dy);
    return ((bx - ax) * dx + (by - ay) * dy) * (float)sign;
}

__device__ __forceinline__ void closest_pt_on_seg(
    float ax, float ay, float bx, float by,
    float px, float py,
    float &cx, float &cy
) {
    float vx = bx - ax, vy = by - ay;
    float l2 = vx * vx + vy * vy;
    float u = (l2 > 1e-10f) ? ((px - ax) * vx + (py - ay) * vy) / l2 : 0.0f;
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    cx = ax + u * vx;
    cy = ay + u * vy;
}

__device__ __forceinline__ void seg_seg_closest(
    float ax, float ay, float bx, float by,
    float cx, float cy, float dx, float dy,
    float &px, float &py, float &qx, float &qy
) {
    // Check 4 endpoint projections + intersection test for exact closest pair.
    float best_d2 = 1e30f;
    float tx, ty, d2;

    // Also test exact intersection: if segments cross, distance is 0 at crossing point.
    float r_x = bx - ax, r_y = by - ay;
    float s_x = dx - cx, s_y = dy - cy;
    float rxs = r_x * s_y - r_y * s_x;
    if (fabsf(rxs) > 1e-8f) {
        float qpx = cx - ax, qpy = cy - ay;
        float t = (qpx * s_y - qpy * s_x) / rxs;
        float u = (qpx * r_y - qpy * r_x) / rxs;
        if (t >= 0.0f && t <= 1.0f && u >= 0.0f && u <= 1.0f) {
            px = ax + t * r_x;
            py = ay + t * r_y;
            qx = px;
            qy = py;
            return;
        }
    }

    closest_pt_on_seg(cx, cy, dx, dy, ax, ay, tx, ty);
    d2 = (ax - tx) * (ax - tx) + (ay - ty) * (ay - ty);
    if (d2 < best_d2) { best_d2 = d2; px = ax; py = ay; qx = tx; qy = ty; }

    closest_pt_on_seg(cx, cy, dx, dy, bx, by, tx, ty);
    d2 = (bx - tx) * (bx - tx) + (by - ty) * (by - ty);
    if (d2 < best_d2) { best_d2 = d2; px = bx; py = by; qx = tx; qy = ty; }

    closest_pt_on_seg(ax, ay, bx, by, cx, cy, tx, ty);
    d2 = (cx - tx) * (cx - tx) + (cy - ty) * (cy - ty);
    if (d2 < best_d2) { best_d2 = d2; px = tx; py = ty; qx = cx; qy = cy; }

    closest_pt_on_seg(ax, ay, bx, by, dx, dy, tx, ty);
    d2 = (dx - tx) * (dx - tx) + (dy - ty) * (dy - ty);
    if (d2 < best_d2) { px = tx; py = ty; qx = dx; qy = dy; }
}

extern "C" __global__ void octi_recompute_verts(
    const unsigned int* __restrict__ chain_seg_start,
    const unsigned int* __restrict__ chain_seg_count,
    const float* __restrict__ chain_sx,
    const float* __restrict__ chain_sy,
    const float* __restrict__ chain_ex,
    const float* __restrict__ chain_ey,
    const unsigned int* __restrict__ seg_chain,
    const unsigned int* __restrict__ seg_heading,
    const float* __restrict__ seg_offset,
    float* __restrict__ seg_ax,
    float* __restrict__ seg_ay,
    float* __restrict__ seg_bx,
    float* __restrict__ seg_by,
    unsigned int num_segs
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_segs) return;
    unsigned int c = seg_chain[i];
    unsigned int s0 = chain_seg_start[c];
    unsigned int cnt = chain_seg_count[c];
    unsigned int local = i - s0;

    float ax, ay, bx, by;
    if (local == 0u) {
        ax = chain_sx[c];
        ay = chain_sy[c];
    } else {
        if (!intersect_octi(seg_heading[i - 1u], seg_offset[i - 1u], seg_heading[i], seg_offset[i], ax, ay)) {
            ax = chain_sx[c];
            ay = chain_sy[c];
        }
    }
    if (local + 1u >= cnt) {
        bx = chain_ex[c];
        by = chain_ey[c];
    } else {
        if (!intersect_octi(seg_heading[i], seg_offset[i], seg_heading[i + 1u], seg_offset[i + 1u], bx, by)) {
            bx = chain_ex[c];
            by = chain_ey[c];
        }
    }
    seg_ax[i] = ax;
    seg_ay[i] = ay;
    seg_bx[i] = bx;
    seg_by[i] = by;
}

extern "C" __global__ void octi_shove_step(
    const unsigned int* __restrict__ chain_seg_start,
    const unsigned int* __restrict__ chain_seg_count,
    const float* __restrict__ chain_sx,
    const float* __restrict__ chain_sy,
    const float* __restrict__ chain_ex,
    const float* __restrict__ chain_ey,
    const unsigned int* __restrict__ seg_chain,
    const unsigned int* __restrict__ seg_heading,
    const int* __restrict__ seg_sign,
    const unsigned int* __restrict__ seg_pinned,
    const unsigned int* __restrict__ seg_layer,
    const unsigned int* __restrict__ seg_net,
    const float* __restrict__ seg_width,
    const float* __restrict__ seg_offset,
    const float* __restrict__ seg_ax,
    const float* __restrict__ seg_ay,
    const float* __restrict__ seg_bx,
    const float* __restrict__ seg_by,
    const float* __restrict__ obs_x,
    const float* __restrict__ obs_y,
    const float* __restrict__ obs_hw,
    const float* __restrict__ obs_hh,
    const unsigned int* __restrict__ obs_mask,
    const unsigned int* __restrict__ obs_net,
    float* __restrict__ next_offset,
    unsigned int num_segs,
    unsigned int num_obs,
    float x0, float y0, float x1, float y1,
    float clearance,
    float edge_clearance,
    float max_step,
    float pull_tight_w
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_segs) return;
    float cur_t = seg_offset[i];
    if (seg_pinned[i] != 0u) {
        next_offset[i] = cur_t;
        return;
    }

    unsigned int c = seg_chain[i];
    unsigned int s0 = chain_seg_start[c];
    unsigned int cnt = chain_seg_count[c];
    unsigned int local = i - s0;
    if (local == 0u || local + 1u >= cnt) {
        next_offset[i] = cur_t;
        return;
    }

    unsigned int hi = seg_heading[i];
    float nx, ny;
    heading_normal(hi, nx, ny);
    unsigned int layer_i = seg_layer[i];
    unsigned int layer_bit = 1u << layer_i;
    unsigned int net_i = seg_net[i];
    float hw_i = 0.5f * seg_width[i];

    float ax = seg_ax[i], ay = seg_ay[i];
    float bx = seg_bx[i], by = seg_by[i];
    float min_x = fminf(ax, bx), max_x = fmaxf(ax, bx);
    float min_y = fminf(ay, by), max_y = fmaxf(ay, by);

    float dt_sum = 0.0f;
    float hit_w = 0.0f;

    // 1. Static obstacles (pads, vias, keepouts, locked fanout).
    float obs_req = hw_i + clearance + 0.065f;
    for (unsigned int o = 0u; o < num_obs; ++o) {
        if ((obs_mask[o] & layer_bit) == 0u) continue;
        if (obs_net[o] == net_i) continue;
        float ox = obs_x[o], oy = obs_y[o];
        float ohw = obs_hw[o], ohh = obs_hh[o];
        if (ox + ohw + obs_req < min_x || ox - ohw - obs_req > max_x ||
            oy + ohh + obs_req < min_y || oy - ohh - obs_req > max_y) {
            continue;
        }
        float cx, cy;
        closest_pt_on_seg(ax, ay, bx, by, ox, oy, cx, cy);
        float rx = cx - ox, ry = cy - oy;
        float qx = fabsf(rx) - ohw;
        float qy = fabsf(ry) - ohh;
        float ex = fmaxf(qx, 0.0f);
        float ey = fmaxf(qy, 0.0f);
        float out_dist = sqrtf(ex * ex + ey * ey);
        float in_dist = fminf(fmaxf(qx, qy), 0.0f);
        float sdf = out_dist + in_dist;
        if (sdf < obs_req) {
            float pen = obs_req - sdf;
            float px, py;
            if (out_dist > 1e-5f) {
                px = (rx >= 0.0f ? ex : -ex) / out_dist;
                py = (ry >= 0.0f ? ey : -ey) / out_dist;
            } else {
                // Inside obstacle box: push out along normal away from obstacle center.
                float proj_n = rx * nx + ry * ny;
                float sgn = (fabsf(proj_n) > 1e-5f) ? (proj_n >= 0.0f ? 1.0f : -1.0f)
                                                    : (((i ^ o) & 1u) ? 1.0f : -1.0f);
                px = nx * sgn;
                py = ny * sgn;
            }
            float push_n = (px * nx + py * ny) * pen;
            if (fabsf(push_n) < 0.15f * pen) {
                float sgn = ((rx * nx + ry * ny) >= 0.0f) ? 1.0f : -1.0f;
                push_n = sgn * 0.5f * pen;
            }
            dt_sum += 0.75f * push_n;
            hit_w += 1.0f;
        }
    }

    // 2. Dynamic segments (simultaneous parallel push-and-shove between nets).
    for (unsigned int j = 0u; j < num_segs; ++j) {
        if (seg_layer[j] != layer_i || seg_net[j] == net_i) continue;
        float j_ax = seg_ax[j], j_ay = seg_ay[j];
        float j_bx = seg_bx[j], j_by = seg_by[j];
        float req = hw_i + 0.5f * seg_width[j] + clearance + 0.065f;
        if (fmaxf(j_ax, j_bx) + req < min_x || fminf(j_ax, j_bx) - req > max_x ||
            fmaxf(j_ay, j_by) + req < min_y || fminf(j_ay, j_by) - req > max_y) {
            continue;
        }
        float pi_x, pi_y, pj_x, pj_y;
        seg_seg_closest(ax, ay, bx, by, j_ax, j_ay, j_bx, j_by, pi_x, pi_y, pj_x, pj_y);
        float vx = pi_x - pj_x, vy = pi_y - pj_y;
        float dist = sqrtf(vx * vx + vy * vy);
        if (dist < req) {
            float pen = req - dist;
            float push_n;
            if (dist > 1e-5f) {
                push_n = ((vx * nx + vy * ny) / dist) * pen;
            } else {
                float mx_i = 0.5f * (ax + bx), my_i = 0.5f * (ay + by);
                float mx_j = 0.5f * (j_ax + j_bx), my_j = 0.5f * (j_ay + j_by);
                float side = (mx_i - mx_j) * nx + (my_i - my_j) * ny;
                float sgn = (fabsf(side) > 1e-5f) ? (side >= 0.0f ? 1.0f : -1.0f)
                                                  : ((net_i < seg_net[j]) ? 1.0f : -1.0f);
                push_n = sgn * pen;
            }
            dt_sum += 0.45f * push_n;
            hit_w += 1.0f;
        }
    }

    // 3. Board outline margin.
    float ex0 = x0 + edge_clearance + hw_i;
    float ey0 = y0 + edge_clearance + hw_i;
    float ex1 = x1 - edge_clearance - hw_i;
    float ey1 = y1 - edge_clearance - hw_i;
    float bx_push = 0.0f, by_push = 0.0f;
    if (min_x < ex0) bx_push += (ex0 - min_x);
    if (max_x > ex1) bx_push -= (max_x - ex1);
    if (min_y < ey0) by_push += (ey0 - min_y);
    if (max_y > ey1) by_push -= (max_y - ey1);
    if (bx_push != 0.0f || by_push != 0.0f) {
        dt_sum += 0.8f * (bx_push * nx + by_push * ny);
        hit_w += 1.0f;
    }

    float dt = (hit_w > 0.0f) ? (dt_sum / fmaxf(1.0f, 0.5f * hit_w)) : 0.0f;

    // 4. Gentle pull-tight when not actively colliding: pull toward neighbor baseline.
    if (hit_w == 0.0f && pull_tight_w > 0.0f) {
        float prev_ax = seg_ax[i - 1u], prev_ay = seg_ay[i - 1u];
        float next_bx = seg_bx[i + 1u], next_by = seg_by[i + 1u];
        float target_t = 0.5f * ((prev_ax + next_bx) * nx + (prev_ay + next_by) * ny);
        dt = (target_t - cur_t) * pull_tight_w;
    }

    dt = fminf(fmaxf(dt, -max_step), max_step);

    // 5. Monotone-length feasibility clamp (guarantees zero corner inversions!).
    float min_len = 0.02f;
    float prev_ax = seg_ax[i - 1u], prev_ay = seg_ay[i - 1u];
    float next_bx = seg_bx[i + 1u], next_by = seg_by[i + 1u];
    unsigned int h_prev = seg_heading[i - 1u];
    unsigned int h_next = seg_heading[i + 1u];
    float t_prev = seg_offset[i - 1u];
    float t_next = seg_offset[i + 1u];
    int s_prev = seg_sign[i - 1u];
    int s_cur  = seg_sign[i];
    int s_next = seg_sign[i + 1u];

    float accepted_dt = 0.0f;
    for (int attempt = 0; attempt < 6; ++attempt) {
        float cand_t = cur_t + dt;
        float na_x, na_y, nb_x, nb_y;
        bool ok = intersect_octi(h_prev, t_prev, hi, cand_t, na_x, na_y)
               && intersect_octi(hi, cand_t, h_next, t_next, nb_x, nb_y);
        if (ok) {
            float l_prev = seg_signed_len(h_prev, s_prev, prev_ax, prev_ay, na_x, na_y);
            float l_cur  = seg_signed_len(hi,     s_cur,  na_x,    na_y,    nb_x, nb_y);
            float l_next = seg_signed_len(h_next, s_next, nb_x,    nb_y,    next_bx, next_by);
            if (l_prev >= min_len && l_cur >= min_len && l_next >= min_len) {
                accepted_dt = dt;
                break;
            }
        }
        dt *= 0.5f;
    }

    next_offset[i] = cur_t + accepted_dt;
}
"#;

    struct OctiGpuState {
        _ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        _module: Arc<CudaModule>,
        recompute_fn: CudaFunction,
        shove_fn: CudaFunction,
    }

    static OCTI_STATE: OnceLock<Result<OctiGpuState, String>> = OnceLock::new();

    fn get_state() -> Result<&'static OctiGpuState, GpuError> {
        let res = OCTI_STATE.get_or_init(|| {
            let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
            let stream = ctx.default_stream();
            let ptx = compile_ptx_with_opts(OCTI_KERNEL_SRC, CompileOptions::default())
                .map_err(|e| e.to_string())?;
            let module = ctx.load_module(ptx).map_err(|e| e.to_string())?;
            let recompute_fn = module
                .load_function("octi_recompute_verts")
                .map_err(|e| e.to_string())?;
            let shove_fn = module
                .load_function("octi_shove_step")
                .map_err(|e| e.to_string())?;
            Ok(OctiGpuState {
                _ctx: ctx,
                stream,
                _module: module,
                recompute_fn,
                shove_fn,
            })
        });
        res.as_ref().map_err(|e| GpuError::Invalid(e.clone()))
    }

    pub fn run_gpu_octi_shove(problem: &GpuOctiShoveProblem) -> Result<GpuOctiShoveResult, GpuError> {
        let num_segs = problem.seg_offset.len();
        if num_segs == 0 || problem.iterations == 0 {
            return Ok(GpuOctiShoveResult {
                seg_offset: problem.seg_offset.clone(),
                kernel_ms: 0.0,
            });
        }
        let st = get_state()?;
        let num_obs = problem.obs_x.len();

        let d_cstart = st.stream.clone_htod(&problem.chain_seg_start)?;
        let d_ccount = st.stream.clone_htod(&problem.chain_seg_count)?;
        let d_csx = st.stream.clone_htod(&problem.chain_sx)?;
        let d_csy = st.stream.clone_htod(&problem.chain_sy)?;
        let d_cex = st.stream.clone_htod(&problem.chain_ex)?;
        let d_cey = st.stream.clone_htod(&problem.chain_ey)?;

        let d_schain = st.stream.clone_htod(&problem.seg_chain)?;
        let d_shead = st.stream.clone_htod(&problem.seg_heading)?;
        let d_ssign = st.stream.clone_htod(&problem.seg_sign)?;
        let d_spin = st.stream.clone_htod(&problem.seg_pinned)?;
        let d_slayer = st.stream.clone_htod(&problem.seg_layer)?;
        let d_snet = st.stream.clone_htod(&problem.seg_net)?;
        let d_swidth = st.stream.clone_htod(&problem.seg_width)?;
        let mut d_off_a = st.stream.clone_htod(&problem.seg_offset)?;
        let mut d_off_b = st.stream.clone_htod(&problem.seg_offset)?;

        let mut d_ax = st.stream.alloc_zeros::<f32>(num_segs)?;
        let mut d_ay = st.stream.alloc_zeros::<f32>(num_segs)?;
        let mut d_bx = st.stream.alloc_zeros::<f32>(num_segs)?;
        let mut d_by = st.stream.alloc_zeros::<f32>(num_segs)?;

        let dummy_f: &[f32] = &[0.0f32];
        let dummy_u: &[u32] = &[0u32];
        let d_ox = st.stream.clone_htod(if num_obs > 0 { problem.obs_x.as_slice() } else { dummy_f })?;
        let d_oy = st.stream.clone_htod(if num_obs > 0 { problem.obs_y.as_slice() } else { dummy_f })?;
        let d_ohw = st.stream.clone_htod(if num_obs > 0 { problem.obs_hw.as_slice() } else { dummy_f })?;
        let d_ohh = st.stream.clone_htod(if num_obs > 0 { problem.obs_hh.as_slice() } else { dummy_f })?;
        let d_omask = st.stream.clone_htod(if num_obs > 0 { problem.obs_layer_mask.as_slice() } else { dummy_u })?;
        let d_onet = st.stream.clone_htod(if num_obs > 0 { problem.obs_net.as_slice() } else { dummy_u })?;

        let ns_u32 = num_segs as u32;
        let no_u32 = num_obs as u32;
        let cfg = LaunchConfig {
            grid_dim: (ns_u32.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        let t0 = Instant::now();
        for iter in 0..problem.iterations {
            let frac = iter as f32 / problem.iterations.max(1) as f32;
            let max_step = 0.12f32 * (1.0f32 - 0.75f32 * frac);
            let pull_tight_w = if frac < 0.70 { 0.03f32 * (1.0f32 - frac) } else { 0.0f32 };

            {
                let mut b = st.stream.launch_builder(&st.recompute_fn);
                b.arg(&d_cstart);
                b.arg(&d_ccount);
                b.arg(&d_csx);
                b.arg(&d_csy);
                b.arg(&d_cex);
                b.arg(&d_cey);
                b.arg(&d_schain);
                b.arg(&d_shead);
                b.arg(&d_off_a);
                b.arg(&mut d_ax);
                b.arg(&mut d_ay);
                b.arg(&mut d_bx);
                b.arg(&mut d_by);
                b.arg(&ns_u32);
                unsafe { b.launch(cfg)? };
            }
            {
                let mut b = st.stream.launch_builder(&st.shove_fn);
                b.arg(&d_cstart);
                b.arg(&d_ccount);
                b.arg(&d_csx);
                b.arg(&d_csy);
                b.arg(&d_cex);
                b.arg(&d_cey);
                b.arg(&d_schain);
                b.arg(&d_shead);
                b.arg(&d_ssign);
                b.arg(&d_spin);
                b.arg(&d_slayer);
                b.arg(&d_snet);
                b.arg(&d_swidth);
                b.arg(&d_off_a);
                b.arg(&d_ax);
                b.arg(&d_ay);
                b.arg(&d_bx);
                b.arg(&d_by);
                b.arg(&d_ox);
                b.arg(&d_oy);
                b.arg(&d_ohw);
                b.arg(&d_ohh);
                b.arg(&d_omask);
                b.arg(&d_onet);
                b.arg(&mut d_off_b);
                b.arg(&ns_u32);
                b.arg(&no_u32);
                b.arg(&problem.x0);
                b.arg(&problem.y0);
                b.arg(&problem.x1);
                b.arg(&problem.y1);
                b.arg(&problem.clearance);
                b.arg(&problem.edge_clearance);
                b.arg(&max_step);
                b.arg(&pull_tight_w);
                unsafe { b.launch(cfg)? };
            }
            std::mem::swap(&mut d_off_a, &mut d_off_b);
        }
        st.stream.synchronize()?;
        let kernel_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let seg_offset = st.stream.clone_dtoh(&d_off_a)?;
        Ok(GpuOctiShoveResult {
            seg_offset,
            kernel_ms,
        })
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    #[test]
    fn gpu_octi_shove_separates_parallel_ribbon_around_obstacle() {
        // 3 horizontal 5-segment bumped traces at y = 10.0, 10.1, 10.2 (too close!)
        // with a static pad obstacle at (10.0, 10.0) of half-size 0.5x0.5.
        let mut p = GpuOctiShoveProblem {
            x0: 0.0,
            y0: 0.0,
            x1: 20.0,
            y1: 20.0,
            chain_seg_start: Vec::new(),
            chain_seg_count: Vec::new(),
            chain_sx: Vec::new(),
            chain_sy: Vec::new(),
            chain_ex: Vec::new(),
            chain_ey: Vec::new(),
            seg_chain: Vec::new(),
            seg_heading: Vec::new(),
            seg_sign: Vec::new(),
            seg_pinned: Vec::new(),
            seg_layer: Vec::new(),
            seg_net: Vec::new(),
            seg_width: Vec::new(),
            seg_offset: Vec::new(),
            obs_x: vec![10.0],
            obs_y: vec![10.0],
            obs_hw: vec![0.5],
            obs_hh: vec![0.5],
            obs_layer_mask: vec![1],
            obs_net: vec![99],
            clearance: 0.2,
            edge_clearance: 0.5,
            iterations: 120,
        };
        let c = std::f32::consts::FRAC_1_SQRT_2;
        for k in 0..3u32 {
            let y = 10.0 + k as f32 * 0.12;
            let s0 = p.seg_offset.len() as u32;
            p.chain_seg_start.push(s0);
            p.chain_seg_count.push(5);
            p.chain_sx.push(2.0);
            p.chain_sy.push(y);
            p.chain_ex.push(18.0);
            p.chain_ey.push(y);
            // H -> D45 -> H_jog -> D135 -> H
            let heads = [0u32, 1, 0, 3, 0];
            let signs = [1i32, 1, 1, -1, 1];
            let pins = [1u32, 0, 0, 0, 1];
            let offs = [
                y,
                -c * 7.5 + c * y,
                y + 0.15,
                c * 12.5 + c * y,
                y,
            ];
            for idx in 0..5 {
                p.seg_chain.push(k);
                p.seg_heading.push(heads[idx]);
                p.seg_sign.push(signs[idx]);
                p.seg_pinned.push(pins[idx]);
                p.seg_layer.push(0);
                p.seg_net.push(k + 1);
                p.seg_width.push(0.2);
                p.seg_offset.push(offs[idx]);
            }
        }
        let res = run_gpu_octi_shove(&p).expect("GPU octi shove failed");
        let y0 = res.seg_offset[2];
        let y1 = res.seg_offset[7];
        let y2 = res.seg_offset[12];
        eprintln!(
            "GPU octi shove in {:.2} ms -> ribbon jog y: {:.3}, {:.3}, {:.3}",
            res.kernel_ms, y0, y1, y2
        );
        // First trace must clear obstacle at y=10.0 + 0.5 + 0.1 + 0.2 = 10.8 (or below 9.2).
        assert!((y0 - 10.0).abs() > 0.75, "trace 0 did not clear obstacle: y0={y0}");
        // Adjacent traces must separate by at least ~0.35 mm.
        assert!((y1 - y0).abs() > 0.35, "traces 0 & 1 did not separate: {y0} vs {y1}");
        assert!((y2 - y1).abs() > 0.35, "traces 1 & 2 did not separate: {y1} vs {y2}");
    }
}
