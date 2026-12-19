//! Batched Bounding-Box 8-Direction Octilinear Wavefront Router on CUDA.
//!
//! Routes a batch of `B` connections in parallel on the RTX 3090 (`blockIdx.y = conn_id`),
//! relaxing each connection's padded 3D bounding box over 8 planar directions (0°/45°/90°)
//! plus high-cost via transitions, then backtracing all `B` paths directly on GPU.

#[cfg(not(feature = "gpu"))]
use crate::GpuError;

#[derive(Debug, Clone, Copy)]
pub struct GpuWaveConn {
    pub net_id: u32,
    pub sx: u32,
    pub sy: u32,
    pub src_mask: u32,
    pub tx: u32,
    pub ty: u32,
    pub dst_mask: u32,
    pub bx0: u32,
    pub by0: u32,
    pub bx1: u32,
    pub by1: u32,
}

#[derive(Debug, Clone)]
pub struct GpuOctiWaveResult {
    /// Routed global cell indices `l * (nx * ny) + gy * nx + gx` (src -> dst) per connection.
    pub paths: Vec<Vec<u32>>,
    pub kernel_ms: f64,
}

#[cfg(not(feature = "gpu"))]
#[allow(clippy::too_many_arguments)]
pub fn run_gpu_octi_wave_batch(
    _nx: u32,
    _ny: u32,
    _nlayers: u32,
    _via_cost: u32,
    _hv_mode: u32,
    _cell_cost: &[u32],
    _cell_owner: &[u32],
    _via_owner: &[u32],
    _conns: &[GpuWaveConn],
    _max_steps: u32,
) -> Result<GpuOctiWaveResult, GpuError> {
    Err(GpuError::Disabled)
}

#[cfg(feature = "gpu")]
pub use cuda_wave::run_gpu_octi_wave_batch;

#[cfg(feature = "gpu")]
mod cuda_wave {
    use std::sync::{Arc, OnceLock};
    use std::time::Instant;

    use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

    use super::{GpuOctiWaveResult, GpuWaveConn};
    use crate::GpuError;

    const MAX_PATH_LEN: usize = 2048;

    const OCTI_WAVE_SRC: &str = r#"
#define INF_DIST 0x3FFFFFFFu
#define MAX_PATH_LEN 2048u

extern "C" __global__ void octi_wave_init(
    const unsigned int* __restrict__ c_sx,
    const unsigned int* __restrict__ c_sy,
    const unsigned int* __restrict__ c_smask,
    const unsigned int* __restrict__ c_bx0,
    const unsigned int* __restrict__ c_by0,
    const unsigned int* __restrict__ c_bw,
    const unsigned int* __restrict__ c_bh,
    const unsigned int* __restrict__ c_off,
    unsigned int* __restrict__ dist_a,
    unsigned int* __restrict__ dist_b,
    unsigned int nlayers
) {
    unsigned int k = blockIdx.y;
    unsigned int local = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int bw = c_bw[k];
    unsigned int bh = c_bh[k];
    unsigned int b2d = bw * bh;
    if (local >= b2d * nlayers) return;

    unsigned int l = local / b2d;
    unsigned int rem = local - l * b2d;
    unsigned int ly = rem / bw;
    unsigned int lx = rem - ly * bw;
    unsigned int gx = c_bx0[k] + lx;
    unsigned int gy = c_by0[k] + ly;

    unsigned int val = INF_DIST;
    if (gx == c_sx[k] && gy == c_sy[k] && ((c_smask[k] & (1u << l)) != 0u)) {
        val = 0u;
    }
    unsigned int idx = c_off[k] + local;
    dist_a[idx] = val;
    dist_b[idx] = val;
}

extern "C" __global__ void octi_wave_relax(
    const unsigned int* __restrict__ cell_cost,
    const unsigned int* __restrict__ cell_owner,
    const unsigned int* __restrict__ via_owner,
    const unsigned int* __restrict__ c_net,
    const unsigned int* __restrict__ c_sx,
    const unsigned int* __restrict__ c_sy,
    const unsigned int* __restrict__ c_tx,
    const unsigned int* __restrict__ c_ty,
    const unsigned int* __restrict__ c_bx0,
    const unsigned int* __restrict__ c_by0,
    const unsigned int* __restrict__ c_bw,
    const unsigned int* __restrict__ c_bh,
    const unsigned int* __restrict__ c_off,
    const unsigned int* __restrict__ dist_in,
    unsigned int* __restrict__ dist_out,
    unsigned int* __restrict__ changed_flag,
    unsigned int nx,
    unsigned int ny,
    unsigned int nlayers,
    unsigned int via_cost,
    unsigned int hv_mode
) {
    unsigned int k = blockIdx.y;
    unsigned int local = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int bw = c_bw[k];
    unsigned int bh = c_bh[k];
    unsigned int b2d = bw * bh;
    if (local >= b2d * nlayers) return;

    unsigned int off = c_off[k];
    unsigned int cur = dist_in[off + local];
    unsigned int l = local / b2d;
    unsigned int rem = local - l * b2d;
    unsigned int ly = rem / bw;
    unsigned int lx = rem - ly * bw;
    unsigned int gx = c_bx0[k] + lx;
    unsigned int gy = c_by0[k] + ly;

    unsigned int net_id = c_net[k];
    unsigned int n2d = nx * ny;
    unsigned int gidx = l * n2d + gy * nx + gx;

    bool is_src = (gx == c_sx[k] && gy == c_sy[k]);
    bool is_dst = (gx == c_tx[k] && gy == c_ty[k]);
    unsigned int c_cost = cell_cost[gidx];
    unsigned int c_own  = cell_owner[gidx];

    // Check if this cell is blocked for this net.
    unsigned int enter_pen = 0u;
    if (!is_src && !is_dst) {
        if (c_own != net_id) {
            if (c_cost == 0xFFFFFFFFu) {
                dist_out[off + local] = cur;
                return;
            }
            enter_pen = c_cost;
        }
    }

    unsigned int best = cur;

    // 8 planar octilinear neighbors.
    const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const unsigned int BASE[8] = {10u, 10u, 10u, 10u, 14u, 14u, 14u, 14u};

    unsigned int lbase = off + l * b2d;
    for (int d = 0; d < 8; ++d) {
        int nlx = (int)lx + DX[d];
        int nly = (int)ly + DY[d];
        if (nlx < 0 || nlx >= (int)bw || nly < 0 || nly >= (int)bh) continue;
        unsigned int nd = dist_in[lbase + (unsigned int)nly * bw + (unsigned int)nlx];
        if (nd >= INF_DIST) continue;
        unsigned int step = BASE[d];
        if (hv_mode == 0u) {
            if (((l & 1u) == 0u && DY[d] == 0) || ((l & 1u) == 1u && DX[d] == 0)) step -= 1u;
            else step += 1u;
        } else if (hv_mode == 1u) {
            if (((l & 1u) == 0u && DX[d] == 0) || ((l & 1u) == 1u && DY[d] == 0)) step -= 1u;
            else step += 1u;
        }
        unsigned int cand = nd + step + enter_pen;
        if (cand < best) best = cand;
    }

    // Via transitions from other layers at (lx, ly).
    if (nlayers > 1u) {
        unsigned int vown = via_owner[gy * nx + gx];
        if (vown == 0u || vown == net_id) {
            for (unsigned int nl = 0u; nl < nlayers; ++nl) {
                if (nl == l) continue;
                unsigned int nd = dist_in[off + nl * b2d + ly * bw + lx];
                if (nd >= INF_DIST) continue;
                unsigned int cand = nd + via_cost + enter_pen;
                if (cand < best) best = cand;
            }
        }
    }

    dist_out[off + local] = best;
    if (best < cur) {
        *changed_flag = 1u;
    }
}

extern "C" __global__ void octi_wave_backtrace(
    const unsigned int* __restrict__ c_sx,
    const unsigned int* __restrict__ c_sy,
    const unsigned int* __restrict__ c_tx,
    const unsigned int* __restrict__ c_ty,
    const unsigned int* __restrict__ c_dmask,
    const unsigned int* __restrict__ c_bx0,
    const unsigned int* __restrict__ c_by0,
    const unsigned int* __restrict__ c_bw,
    const unsigned int* __restrict__ c_bh,
    const unsigned int* __restrict__ c_off,
    const unsigned int* __restrict__ dist,
    unsigned int* __restrict__ out_paths,
    unsigned int* __restrict__ out_lens,
    unsigned int batch_size,
    unsigned int nx,
    unsigned int ny,
    unsigned int nlayers
) {
    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= batch_size) return;

    unsigned int bw = c_bw[k];
    unsigned int bh = c_bh[k];
    unsigned int b2d = bw * bh;
    unsigned int off = c_off[k];
    unsigned int lx = c_tx[k] - c_bx0[k];
    unsigned int ly = c_ty[k] - c_by0[k];
    unsigned int slx = c_sx[k] - c_bx0[k];
    unsigned int sly = c_sy[k] - c_by0[k];
    unsigned int n2d = nx * ny;

    unsigned int best_l = 0xFFFFFFFFu;
    unsigned int best_d = INF_DIST;
    for (unsigned int l = 0u; l < nlayers; ++l) {
        if ((c_dmask[k] & (1u << l)) == 0u) continue;
        unsigned int d = dist[off + l * b2d + ly * bw + lx];
        if (d < best_d) {
            best_d = d;
            best_l = l;
        }
    }
    if (best_l == 0xFFFFFFFFu || best_d >= INF_DIST) {
        out_lens[k] = 0u;
        return;
    }

    const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    unsigned int cur_l = best_l;
    unsigned int cur_x = lx;
    unsigned int cur_y = ly;
    unsigned int cur_d = best_d;
    unsigned int len = 0u;
    unsigned int pbase = k * MAX_PATH_LEN;

    while (len < MAX_PATH_LEN) {
        unsigned int gx = c_bx0[k] + cur_x;
        unsigned int gy = c_by0[k] + cur_y;
        out_paths[pbase + len] = cur_l * n2d + gy * nx + gx;
        len += 1u;
        if (cur_x == slx && cur_y == sly && cur_d == 0u) {
            break;
        }

        unsigned int next_d = cur_d;
        unsigned int next_x = cur_x;
        unsigned int next_y = cur_y;
        unsigned int next_l = cur_l;

        // Prefer staying on same layer if a planar neighbor strictly decreases distance.
        unsigned int lbase = off + cur_l * b2d;
        for (int d = 0; d < 8; ++d) {
            int nlx = (int)cur_x + DX[d];
            int nly = (int)cur_y + DY[d];
            if (nlx < 0 || nlx >= (int)bw || nly < 0 || nly >= (int)bh) continue;
            unsigned int nd = dist[lbase + (unsigned int)nly * bw + (unsigned int)nlx];
            if (nd < next_d) {
                next_d = nd;
                next_x = (unsigned int)nlx;
                next_y = (unsigned int)nly;
                next_l = cur_l;
            }
        }
        // Check other layers via transitions.
        for (unsigned int nl = 0u; nl < nlayers; ++nl) {
            if (nl == cur_l) continue;
            unsigned int nd = dist[off + nl * b2d + cur_y * bw + cur_x];
            if (nd < next_d) {
                next_d = nd;
                next_x = cur_x;
                next_y = cur_y;
                next_l = nl;
            }
        }
        if (next_d >= cur_d) {
            // Stuck — abort invalid path.
            out_lens[k] = 0u;
            return;
        }
        cur_x = next_x;
        cur_y = next_y;
        cur_l = next_l;
        cur_d = next_d;
    }

    if (cur_x != slx || cur_y != sly) {
        out_lens[k] = 0u;
        return;
    }
    out_lens[k] = len;
}
"#;

    struct WaveGpuState {
        _ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        _module: Arc<CudaModule>,
        init_fn: CudaFunction,
        relax_fn: CudaFunction,
        backtrace_fn: CudaFunction,
    }

    static WAVE_STATE: OnceLock<Result<WaveGpuState, String>> = OnceLock::new();

    fn get_state() -> Result<&'static WaveGpuState, GpuError> {
        let res = WAVE_STATE.get_or_init(|| {
            let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
            let stream = ctx.default_stream();
            let ptx = compile_ptx_with_opts(OCTI_WAVE_SRC, CompileOptions::default())
                .map_err(|e| e.to_string())?;
            let module = ctx.load_module(ptx).map_err(|e| e.to_string())?;
            let init_fn = module.load_function("octi_wave_init").map_err(|e| e.to_string())?;
            let relax_fn = module.load_function("octi_wave_relax").map_err(|e| e.to_string())?;
            let backtrace_fn = module
                .load_function("octi_wave_backtrace")
                .map_err(|e| e.to_string())?;
            Ok(WaveGpuState {
                _ctx: ctx,
                stream,
                _module: module,
                init_fn,
                relax_fn,
                backtrace_fn,
            })
        });
        res.as_ref().map_err(|e| GpuError::Invalid(e.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_gpu_octi_wave_batch(
        nx: u32,
        ny: u32,
        nlayers: u32,
        via_cost: u32,
        hv_mode: u32,
        cell_cost: &[u32],
        cell_owner: &[u32],
        via_owner: &[u32],
        conns: &[GpuWaveConn],
        max_steps: u32,
    ) -> Result<GpuOctiWaveResult, GpuError> {
        let batch = conns.len();
        if batch == 0 {
            return Ok(GpuOctiWaveResult {
                paths: Vec::new(),
                kernel_ms: 0.0,
            });
        }
        let st = get_state()?;

        let mut c_net = Vec::with_capacity(batch);
        let mut c_sx = Vec::with_capacity(batch);
        let mut c_sy = Vec::with_capacity(batch);
        let mut c_smask = Vec::with_capacity(batch);
        let mut c_tx = Vec::with_capacity(batch);
        let mut c_ty = Vec::with_capacity(batch);
        let mut c_dmask = Vec::with_capacity(batch);
        let mut c_bx0 = Vec::with_capacity(batch);
        let mut c_by0 = Vec::with_capacity(batch);
        let mut c_bw = Vec::with_capacity(batch);
        let mut c_bh = Vec::with_capacity(batch);
        let mut c_off = Vec::with_capacity(batch);

        let mut total_buf: usize = 0;
        let mut max_box_cells: u32 = 1;
        for c in conns {
            let bw = c.bx1 - c.bx0 + 1;
            let bh = c.by1 - c.by0 + 1;
            let cells = bw * bh * nlayers;
            c_net.push(c.net_id);
            c_sx.push(c.sx);
            c_sy.push(c.sy);
            c_smask.push(c.src_mask);
            c_tx.push(c.tx);
            c_ty.push(c.ty);
            c_dmask.push(c.dst_mask);
            c_bx0.push(c.bx0);
            c_by0.push(c.by0);
            c_bw.push(bw);
            c_bh.push(bh);
            c_off.push(total_buf as u32);
            total_buf += cells as usize;
            max_box_cells = max_box_cells.max(cells);
        }

        let d_ccost = st.stream.clone_htod(cell_cost)?;
        let d_cown = st.stream.clone_htod(cell_owner)?;
        let d_vown = st.stream.clone_htod(via_owner)?;

        let d_net = st.stream.clone_htod(&c_net)?;
        let d_sx = st.stream.clone_htod(&c_sx)?;
        let d_sy = st.stream.clone_htod(&c_sy)?;
        let d_smask = st.stream.clone_htod(&c_smask)?;
        let d_tx = st.stream.clone_htod(&c_tx)?;
        let d_ty = st.stream.clone_htod(&c_ty)?;
        let d_dmask = st.stream.clone_htod(&c_dmask)?;
        let d_bx0 = st.stream.clone_htod(&c_bx0)?;
        let d_by0 = st.stream.clone_htod(&c_by0)?;
        let d_bw = st.stream.clone_htod(&c_bw)?;
        let d_bh = st.stream.clone_htod(&c_bh)?;
        let d_off = st.stream.clone_htod(&c_off)?;

        let mut d_dist_a = st.stream.alloc_zeros::<u32>(total_buf)?;
        let mut d_dist_b = st.stream.alloc_zeros::<u32>(total_buf)?;
        let mut d_changed = st.stream.alloc_zeros::<u32>(1)?;
        let mut d_out_paths = st.stream.alloc_zeros::<u32>(batch * MAX_PATH_LEN)?;
        let mut d_out_lens = st.stream.alloc_zeros::<u32>(batch)?;

        let cfg = LaunchConfig {
            grid_dim: (max_box_cells.div_ceil(256), batch as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        let t0 = Instant::now();
        {
            let mut b = st.stream.launch_builder(&st.init_fn);
            b.arg(&d_sx);
            b.arg(&d_sy);
            b.arg(&d_smask);
            b.arg(&d_bx0);
            b.arg(&d_by0);
            b.arg(&d_bw);
            b.arg(&d_bh);
            b.arg(&d_off);
            b.arg(&mut d_dist_a);
            b.arg(&mut d_dist_b);
            b.arg(&nlayers);
            unsafe { b.launch(cfg)? };
        }

        for step in 0..max_steps {
            if step % 24 == 0 {
                let zero = [0u32];
                st.stream.memcpy_htod(&zero, &mut d_changed)?;
            }
            {
                let mut b = st.stream.launch_builder(&st.relax_fn);
                b.arg(&d_ccost);
                b.arg(&d_cown);
                b.arg(&d_vown);
                b.arg(&d_net);
                b.arg(&d_sx);
                b.arg(&d_sy);
                b.arg(&d_tx);
                b.arg(&d_ty);
                b.arg(&d_bx0);
                b.arg(&d_by0);
                b.arg(&d_bw);
                b.arg(&d_bh);
                b.arg(&d_off);
                b.arg(&d_dist_a);
                b.arg(&mut d_dist_b);
                b.arg(&mut d_changed);
                b.arg(&nx);
                b.arg(&ny);
                b.arg(&nlayers);
                b.arg(&via_cost);
                b.arg(&hv_mode);
                unsafe { b.launch(cfg)? };
            }
            std::mem::swap(&mut d_dist_a, &mut d_dist_b);

            if step % 24 == 23 {
                let flag = st.stream.clone_dtoh(&d_changed)?;
                if flag[0] == 0 {
                    break;
                }
            }
        }

        let batch_u32 = batch as u32;
        let bt_cfg = LaunchConfig {
            grid_dim: (batch_u32.div_ceil(64), 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let mut b = st.stream.launch_builder(&st.backtrace_fn);
            b.arg(&d_sx);
            b.arg(&d_sy);
            b.arg(&d_tx);
            b.arg(&d_ty);
            b.arg(&d_dmask);
            b.arg(&d_bx0);
            b.arg(&d_by0);
            b.arg(&d_bw);
            b.arg(&d_bh);
            b.arg(&d_off);
            b.arg(&d_dist_a);
            b.arg(&mut d_out_paths);
            b.arg(&mut d_out_lens);
            b.arg(&batch_u32);
            b.arg(&nx);
            b.arg(&ny);
            b.arg(&nlayers);
            unsafe { b.launch(bt_cfg)? };
        }
        st.stream.synchronize()?;
        let kernel_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let lens = st.stream.clone_dtoh(&d_out_lens)?;
        let flat = st.stream.clone_dtoh(&d_out_paths)?;
        let mut paths = Vec::with_capacity(batch);
        for (k, &len) in lens.iter().enumerate() {
            let l = (len as usize).min(MAX_PATH_LEN);
            let mut p = flat[k * MAX_PATH_LEN..k * MAX_PATH_LEN + l].to_vec();
            p.reverse();
            paths.push(p);
        }

        Ok(GpuOctiWaveResult { paths, kernel_ms })
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    #[test]
    fn gpu_octi_wave_batch_routes_16_nets_around_wall() {
        let nx = 120u32;
        let ny = 80u32;
        let nlayers = 2u32;
        let n2d = (nx * ny) as usize;
        let mut cell_cost = vec![0u32; n2d * nlayers as usize];
        let cell_owner = vec![0u32; n2d * nlayers as usize];
        let via_owner = vec![0u32; n2d];

        // Vertical wall on layer 0 at x = 60, y = 10..70 (forces either detour or layer 1 hop).
        for y in 10..70u32 {
            cell_cost[(y * nx + 60) as usize] = u32::MAX;
        }

        let conns: Vec<GpuWaveConn> = (0..16u32)
            .map(|k| GpuWaveConn {
                net_id: k + 1,
                sx: 20,
                sy: 15 + k * 3,
                src_mask: 1,
                tx: 100,
                ty: 15 + k * 3,
                dst_mask: 1,
                bx0: 0,
                by0: 0,
                bx1: nx - 1,
                by1: ny - 1,
            })
            .collect();

        let res = run_gpu_octi_wave_batch(
            nx,
            ny,
            nlayers,
            300,
            0,
            &cell_cost,
            &cell_owner,
            &via_owner,
            &conns,
            240,
        )
        .expect("GPU octi wave batch failed");

        eprintln!(
            "GPU 8-dir octi wavefront (16 nets on 120x80x2): {:.2} ms, net0 len={}",
            res.kernel_ms,
            res.paths[0].len()
        );
        assert_eq!(res.paths.len(), 16);
        for (k, p) in res.paths.iter().enumerate() {
            assert!(p.len() >= 80, "net {k} failed to route: len={}", p.len());
            assert_eq!(p[0], (15 + k as u32 * 3) * nx + 20);
            assert_eq!(*p.last().unwrap(), (15 + k as u32 * 3) * nx + 100);
        }
    }
}
