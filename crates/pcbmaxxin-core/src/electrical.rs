//! Quasi-static outer microstrip cross sections. Solve div(ε grad V)=0
//! twice on the same conforming mesh: air and the supplied substrate.
//! No dispersion, solder mask, neighboring traces or plane voids here.
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Microstrip {
    pub layer: String,
    pub adjacent: String,
    pub thickness_mm: f64,
    pub height_mm: f64,
    pub epsilon_r: f64,
}

#[derive(Debug, Serialize)]
pub struct Estimate {
    pub ohm: f64,
    pub ps_per_mm: f64,
    pub effective_er: f64,
    pub differential: bool,
    pub refinement_percent: f64,
}

// Mesh lines coincide with all dielectric and conductor boundaries. Grow
// the outer air cells geometrically; the far boundary has zero normal flux.
fn axis(spans: &[f64], h: f64, resolution: f64) -> Vec<f64> {
    let step = h / resolution;
    let extent = 24. * h;
    let mut x = vec![0.];
    let mut origin = 0.;
    for &w in spans {
        // Refine even a half-gap or thin copper span smaller than the
        // nominal cell size. Otherwise successive estimates can use the
        // identical two cells across the strongest field gradient.
        let count = ((w / h * 10.).ceil().max(2.) * (resolution / 10.)) as usize;
        x.extend((1..=count).map(|i| origin + w * i as f64 / count as f64));
        origin += w;
    }
    let mut dx = step;
    while x.last().unwrap() - origin < extent {
        dx *= 1.13;
        x.push(x.last().unwrap() + dx);
    }
    x
}

struct Mesh {
    x: Vec<f64>,
    y: Vec<f64>,
    left: usize,
    base: usize,
    right: usize,
    top: usize,
    odd: bool,
}

impl Mesh {
    fn new(line: &Microstrip, width: f64, gap: Option<f64>, resolution: f64) -> Self {
        let h = line.height_mm;
        let t = line.thickness_mm;
        let odd = gap.is_some();
        let a = gap.unwrap_or(0.) * 0.5;
        let w = if odd { width } else { width * 0.5 };
        let x = if odd {
            axis(&[a, w], h, resolution)
        } else {
            axis(&[w], h, resolution)
        };
        let y = axis(&[h, t], h, resolution);
        let index = |xs: &[f64], v: f64| xs.partition_point(|&p| p < v - 1e-10);
        Self {
            left: index(&x, a),
            right: index(&x, a + w),
            base: index(&y, h),
            top: index(&y, h + t),
            x,
            y,
            odd,
        }
    }

    // The energy form is a weighted sum over horizontal/vertical edges.
    // Each rectangular cell contributes half its face width on each side.
    fn capacitance(&self, er: f64) -> Result<f64, &'static str> {
        let nx = self.x.len();
        let ny = self.y.len();
        let vol = nx * ny;
        let mut voltage = vec![0.; vol];
        let mut right = vec![0.; vol];
        let mut up = vec![0.; vol];
        for (j, ys) in self.y.windows(2).enumerate() {
            let eps = if j < self.base { er } else { 1. };
            let dy = ys[1] - ys[0];
            for (i, xs) in self.x.windows(2).enumerate() {
                let k = j * nx + i;
                let dx = xs[1] - xs[0];
                let ex = 0.5 * eps * dy / dx;
                let ey = 0.5 * eps * dx / dy;
                right[k] += ex;
                right[k + nx] += ex;
                up[k] += ey;
                up[k + 1] += ey;
            }
        }
        let mut free = Vec::new();
        let mut diagonal = vec![0.; vol];
        for j in 1..ny {
            for i in usize::from(self.odd)..nx {
                let k = j * nx + i;
                if (self.left..=self.right).contains(&i) && (self.base..=self.top).contains(&j) {
                    voltage[k] = 1.;
                    continue;
                }
                diagonal[k] = right[k - 1] + right[k] + up[k - nx] + up[k];
                free.push(k);
            }
        }
        // Padding avoids branches at the insulating top/right boundaries.
        voltage.resize(vol + nx, 0.);
        // Conjugate gradients on the free-node Laplacian. The incomplete
        // LDLᵀ factor keeps only left and bottom neighbors. Dirichlet nodes
        // have zero inverse pivot, so they contribute only to the RHS.
        let mut inv = vec![0.; vol + nx];
        for &k in &free {
            let pivot =
                diagonal[k] - right[k - 1].powi(2) * inv[k - 1] - up[k - nx].powi(2) * inv[k - nx];
            if !(pivot > 0. && pivot.is_finite()) {
                return Err("invalid microstrip field pivot");
            }
            inv[k] = 1. / pivot;
        }
        let apply = |x: &[f64], y: &mut [f64]| {
            for &k in &free {
                y[k] = diagonal[k] * x[k]
                    - right[k - 1] * x[k - 1]
                    - right[k] * x[k + 1]
                    - up[k - nx] * x[k - nx]
                    - up[k] * x[k + nx];
            }
        };
        let precondition = |r: &[f64], z: &mut [f64]| {
            for &k in &free {
                z[k] = (r[k] + right[k - 1] * z[k - 1] + up[k - nx] * z[k - nx]) * inv[k];
            }
            for &k in free.iter().rev() {
                z[k] += (right[k] * z[k + 1] + up[k] * z[k + nx]) * inv[k];
            }
        };
        let dot = |a: &[f64], b: &[f64]| free.iter().map(|&k| a[k] * b[k]).sum::<f64>();
        let mut r = vec![0.; vol + nx];
        apply(&voltage, &mut r);
        for &k in &free {
            r[k] = -r[k];
        }
        let threshold = dot(&r, &r) * 1e-18;
        let mut direction = vec![0.; vol + nx];
        precondition(&r, &mut direction);
        let mut rz = dot(&r, &direction);
        let mut work = vec![0.; vol + nx];
        for _ in 0..(nx + ny) * 4 {
            apply(&direction, &mut work);
            let alpha = rz / dot(&direction, &work);
            if !alpha.is_finite() {
                break;
            }
            for &k in &free {
                voltage[k] += alpha * direction[k];
                r[k] -= alpha * work[k];
            }
            if dot(&r, &r) <= threshold {
                // Confirm against the actual field, not just the recursively
                // updated residual, before accepting the stored energy.
                apply(&voltage, &mut work);
                if dot(&work, &work) > threshold * 4. {
                    break;
                }
                let mut energy = 0.;
                for k in 0..vol {
                    energy += right[k] * (voltage[k] - voltage[k + 1]).powi(2)
                        + up[k] * (voltage[k] - voltage[k + nx]).powi(2);
                }
                // The magnetic symmetry plane bisects a single conductor.
                // For an odd pair the electric wall leaves one whole leg.
                return Ok(energy * 8.8541878128e-12 * if self.odd { 1. } else { 2. });
            }
            precondition(&r, &mut work);
            let next = dot(&r, &work);
            let beta = next / rz;
            for &k in &free {
                direction[k] = work[k] + beta * direction[k];
            }
            rz = next;
        }
        Err("microstrip field did not converge")
    }
}

impl Microstrip {
    pub fn estimate(&self, width: f64, gap: Option<f64>) -> Result<Estimate, &'static str> {
        let h = self.height_mm;
        if !(0.005..=5.).contains(&h)
            || !(1.0..=20.).contains(&self.epsilon_r)
            || !(0.001..=1.).contains(&(self.thickness_mm / h))
            || !(0.1..=10.).contains(&(width / h))
            || gap.is_some_and(|s| !(0.1..=10.).contains(&(s / h)))
        {
            return Err("unsupported microstrip dimensions or dielectric");
        }
        let solve = |resolution| -> Result<_, &'static str> {
            let m = Mesh::new(self, width, gap, resolution);
            let air = m.capacitance(1.)?;
            let loaded = m.capacitance(self.epsilon_r)?;
            let c = 299_792_458.;
            let er = loaded / air;
            let ohm = if gap.is_some() { 2. } else { 1. } / (c * (loaded * air).sqrt());
            if !ohm.is_finite() || !(0.999..=self.epsilon_r + 0.001).contains(&er) {
                return Err("invalid field solution");
            }
            Ok((ohm, er, 1e9 * er.sqrt() / c))
        };
        let mut coarse = solve(10.)?.0;
        for resolution in [20., 40., 80.] {
            let (ohm, effective_er, ps_per_mm) = solve(resolution)?;
            let refinement_percent = 100. * (ohm - coarse).abs() / ohm;
            if refinement_percent <= 3. {
                return Ok(Estimate {
                    ohm,
                    ps_per_mm,
                    effective_er,
                    differential: gap.is_some(),
                    refinement_percent,
                });
            }
            coarse = ohm;
        }
        Err("microstrip mesh refinement changed impedance by more than 3%")
    }
}
