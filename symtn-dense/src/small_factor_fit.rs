//! The fit and the gate of one device's small-factor split constants
//! ([`CudaSmallFactorCosts`]) from rows measured on that device: `J` equal
//! blocks forced onto each route.
//!
//! Every model term is read from the router's own pricing (`cta_ns`,
//! `per_block_ns`, `resident`) evaluated at unit prices, and every route
//! decision the gate checks is [`CudaSmallFactorCosts::kernel_jobs`], so the
//! fitted constants and the router price one model.
//!
//! The fit, in ns with `F` the call floor both routes pay, `t` a row's
//! minimum time and every least squares non-negative and in relative error:
//!
//! - QR, one stage for each `ctas_per_sm` in 1..=8 (the best kept):
//!   `F + J·per_block` over the per-block rows with `J ≤ 8`, and
//!   `F + launch + J·job + waves·cta` over every kernel row.
//! - EIGH and SVD, in stages:
//!   1. the CTA prices and the kernel's single-block intercept `Fk` from the
//!      `J = 1` kernel rows, each priced at its own measured mean sweeps;
//!   2. the per-block prices and `F` from the per-block rows with `J ≤ 8`;
//!   3. `job` and `ctas_per_sm` from the `J > 1` kernel rows given the CTA
//!      prices; `launch = Fk − F − job`, signed;
//!   4. the expected sweeps `s̄(k) = sweeps + sweeps_per_doubling·log2 k`
//!      from every kernel row's mean sweeps: in absolute error for EIGH, in
//!      relative error for SVD.
//!
//! Per-block rows with `J > 8` are left out of the fit: there tenferro's
//! per-block submissions overlap the device work of earlier blocks, which a
//! per-block price cannot express.

use crate::cost::{CudaSmallFactorCosts, CudaSmallFactorDevice};
use crate::machine_profile::MAX_CTAS_PER_SM;
use crate::CudaSmallFactorOp;

/// The largest `J` whose per-block rows the fit reads.
const MAX_PER_BLOCK_J: usize = 8;
/// The most a chosen route may lose against the better one.
const GATE: f64 = 1.05;
/// Shapes whose two routes are within this ratio are near the crossover:
/// the holdout re-measures them.
const NEAR_CROSSOVER: f64 = 1.10;
/// The `J` of the rows whose per-block route is not timed: the kernel must
/// win them by the model alone.
const DOMINANCE_J: [usize; 2] = [64, 512];
/// `(payload, real lane)` bytes of each slot ([`DTYPES`](crate::machine_profile::DTYPES)).
const SLOT_BYTES: [(usize, usize); 4] = [(4, 4), (8, 8), (8, 4), (16, 8)];
/// Iterations of the least-squares solver.
const NNLS_ITERATIONS: usize = 4000;

/// One measured row: `j` equal `m×n` blocks of payload `slot` ([`DTYPES`](crate::machine_profile::DTYPES))
/// forced onto one route.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub op: CudaSmallFactorOp,
    pub slot: usize,
    /// The kernel route (one launch), else the per-block route.
    pub kernel: bool,
    /// The input class (random, graded, ...); the gate averages over it.
    pub class: String,
    pub j: usize,
    pub m: usize,
    pub n: usize,
    pub min_ns: f64,
    pub median_ns: f64,
    /// The kernel's mean Jacobi sweeps per block, the final check sweep
    /// included (EIGH and SVD).
    pub sweeps: f64,
}

/// Non-negative least squares `min ‖a·x − b‖`, `x ≥ 0`: projected
/// coordinate descent on the normal equations with the columns scaled to a
/// largest entry of 1. `None` without rows.
fn nnls(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let p = a.first()?.len();
    let scale: Vec<f64> = (0..p)
        .map(|i| {
            let max = a.iter().map(|row| row[i].abs()).fold(0.0, f64::max);
            if max == 0.0 {
                1.0
            } else {
                max
            }
        })
        .collect();
    let a: Vec<Vec<f64>> = a
        .iter()
        .map(|row| row.iter().zip(&scale).map(|(x, s)| x / s).collect())
        .collect();
    let g: Vec<Vec<f64>> = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| a.iter().map(|row| row[i] * row[j]).sum())
                .collect()
        })
        .collect();
    let h: Vec<f64> = (0..p)
        .map(|i| a.iter().zip(b).map(|(row, y)| row[i] * y).sum())
        .collect();
    let mut x = vec![0.0; p];
    for _ in 0..NNLS_ITERATIONS {
        for i in 0..p {
            if g[i][i] != 0.0 {
                let gx: f64 = (0..p).map(|j| g[i][j] * x[j]).sum();
                x[i] = f64::max(0.0, x[i] + (h[i] - gx) / g[i][i]);
            }
        }
    }
    Some(x.iter().zip(&scale).map(|(x, s)| x / s).collect())
}

/// One price field of [`CudaSmallFactorCosts`].
type Field = fn(&mut CudaSmallFactorCosts) -> &mut f64;

/// `base` with `field` at 1: evaluated through the router's pricing, the
/// term that field multiplies.
fn unit(base: CudaSmallFactorCosts, field: Field) -> CudaSmallFactorCosts {
    let mut costs = base;
    *field(&mut costs) = 1.0;
    costs
}

/// The waves of `row`'s `j` blocks, as the router places them, at the
/// footprint the kernel takes. A block whose footprint overflows never ran
/// on the kernel; it is priced at one CTA per SM, the router's minimum.
fn waves(costs: &CudaSmallFactorCosts, device: CudaSmallFactorDevice, row: &Row) -> f64 {
    let (payload, real) = SLOT_BYTES[row.slot];
    let footprint = row
        .op
        .footprint(row.m, row.n, payload, real)
        .unwrap_or(usize::MAX);
    let wave = device.sms.max(1) * costs.resident(device, footprint);
    row.j.div_ceil(wave) as f64
}

/// The router's kernel time of `row`'s `j` blocks over the call floor.
fn kernel_ns(costs: &CudaSmallFactorCosts, row: &Row, device: CudaSmallFactorDevice) -> f64 {
    costs.launch_ns
        + costs.job_ns * row.j as f64
        + waves(costs, device, row) * costs.cta_ns(row.op, row.m, row.n)
}

/// The router's per-block time of `row`'s `j` blocks over the call floor.
fn per_block_ns(costs: &CudaSmallFactorCosts, row: &Row) -> f64 {
    row.j as f64 * costs.per_block_ns(row.op, row.m, row.n)
}

/// The per-block prices `op` reads.
fn per_block_fields(op: CudaSmallFactorOp) -> Vec<Field> {
    let mut fields: Vec<Field> = vec![|c| &mut c.block_ns, |c| &mut c.column_ns, |c| {
        &mut c.flop_ns
    }];
    if op == CudaSmallFactorOp::Svd {
        fields.push(|c| &mut c.rect_column_ns);
    }
    fields
}

/// The rows of `op` and `slot`, in their order.
fn of(op: CudaSmallFactorOp, slot: usize, rows: &[Row]) -> impl Iterator<Item = &Row> {
    rows.iter()
        .filter(move |row| row.op == op && row.slot == slot)
}

/// The constants of `op` and payload `slot` fitted to `rows` (rows of other
/// ops and payloads are skipped), or `None` when a stage has no rows.
fn fit(
    op: CudaSmallFactorOp,
    slot: usize,
    rows: &[Row],
    device: CudaSmallFactorDevice,
) -> Option<CudaSmallFactorCosts> {
    let rows: Vec<&Row> = of(op, slot, rows).collect();
    match op {
        CudaSmallFactorOp::Qr => fit_qr(&rows, device),
        _ => fit_jacobi(op, &rows, device),
    }
}

fn fit_qr(rows: &[&Row], device: CudaSmallFactorDevice) -> Option<CudaSmallFactorCosts> {
    let per_block = per_block_fields(CudaSmallFactorOp::Qr);
    let kernel: [Field; 5] = [
        |c| &mut c.launch_ns,
        |c| &mut c.job_ns,
        |c| &mut c.step_ns,
        |c| &mut c.task_ns,
        |c| &mut c.chunk_ns,
    ];
    let mut best: Option<(f64, CudaSmallFactorCosts)> = None;
    for cap in 1..=MAX_CTAS_PER_SM {
        let base = CudaSmallFactorCosts {
            ctas_per_sm: cap,
            ..CudaSmallFactorCosts::FREE
        };
        // Unknowns: F, the per-block prices, then the kernel prices.
        let mut a = Vec::new();
        for row in rows {
            let t = row.min_ns;
            let mut terms = vec![1.0 / t];
            if row.kernel {
                terms.extend(per_block.iter().map(|_| 0.0));
                terms.extend(
                    kernel
                        .iter()
                        .map(|&f| kernel_ns(&unit(base, f), row, device) / t),
                );
            } else if row.j <= MAX_PER_BLOCK_J {
                terms.extend(
                    per_block
                        .iter()
                        .map(|&f| per_block_ns(&unit(base, f), row) / t),
                );
                terms.extend(kernel.iter().map(|_| 0.0));
            } else {
                continue;
            }
            a.push(terms);
        }
        let ones = vec![1.0; a.len()];
        let x = nnls(&a, &ones)?;
        let err: f64 = a
            .iter()
            .map(|row| (row.iter().zip(&x).map(|(p, q)| p * q).sum::<f64>() - 1.0).powi(2))
            .sum();
        let mut costs = base;
        for (&field, &value) in per_block.iter().chain(&kernel).zip(&x[1..]) {
            *field(&mut costs) = value;
        }
        if best.is_none_or(|(least, _)| err < least) {
            best = Some((err, costs));
        }
    }
    best.map(|(_, costs)| costs)
}

fn fit_jacobi(
    op: CudaSmallFactorOp,
    rows: &[&Row],
    device: CudaSmallFactorDevice,
) -> Option<CudaSmallFactorCosts> {
    let kernel_rows = || rows.iter().filter(|row| row.kernel);
    let log2k = |row: &Row| (row.m.min(row.n).max(1) as f64).log2();
    // 4. The expected sweeps; SVD in relative error, as the gate measures a
    // misprice: the ratio s/s̄.
    let s = if op == CudaSmallFactorOp::Svd {
        let swept: Vec<&&Row> = kernel_rows().filter(|row| row.sweeps > 0.0).collect();
        let a: Vec<Vec<f64>> = swept
            .iter()
            .map(|row| vec![1.0 / row.sweeps, log2k(row) / row.sweeps])
            .collect();
        nnls(&a, &vec![1.0; a.len()])?
    } else {
        let a: Vec<Vec<f64>> = kernel_rows().map(|row| vec![1.0, log2k(row)]).collect();
        let b: Vec<f64> = kernel_rows().map(|row| row.sweeps).collect();
        nnls(&a, &b)?
    };
    // 1. The CTA prices from single blocks at their own sweeps.
    let cta: [Field; 4] = [
        |c| &mut c.step_ns,
        |c| &mut c.task_ns,
        |c| &mut c.chunk_ns,
        |c| &mut c.tail_ns,
    ];
    let at_sweeps = |sweeps| CudaSmallFactorCosts {
        sweeps,
        ..CudaSmallFactorCosts::FREE
    };
    let a: Vec<Vec<f64>> = kernel_rows()
        .filter(|row| row.j == 1)
        .map(|row| {
            let t = row.min_ns;
            let base = at_sweeps(row.sweeps);
            let mut terms = vec![1.0 / t];
            terms.extend(
                cta.iter()
                    .map(|&f| unit(base, f).cta_ns(op, row.m, row.n) / t),
            );
            terms
        })
        .collect();
    let x = nnls(&a, &vec![1.0; a.len()])?;
    let floor_kernel = x[0];
    let mut prices = CudaSmallFactorCosts::FREE;
    for (&field, &value) in cta.iter().zip(&x[1..]) {
        *field(&mut prices) = value;
    }
    // 2. The per-block prices.
    let per_block = per_block_fields(op);
    let a: Vec<Vec<f64>> = rows
        .iter()
        .filter(|row| !row.kernel && row.j <= MAX_PER_BLOCK_J)
        .map(|row| {
            let t = row.min_ns;
            let mut terms = vec![1.0 / t];
            terms.extend(
                per_block
                    .iter()
                    .map(|&f| per_block_ns(&unit(CudaSmallFactorCosts::FREE, f), row) / t),
            );
            terms
        })
        .collect();
    let x = nnls(&a, &vec![1.0; a.len()])?;
    let floor = x[0];
    for (&field, &value) in per_block.iter().zip(&x[1..]) {
        *field(&mut prices) = value;
    }
    // 3. The per-job price and the CTAs per SM, given the CTA prices.
    let mut best: Option<(f64, usize, f64)> = None;
    for cap in 1..=MAX_CTAS_PER_SM {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for row in kernel_rows().filter(|row| row.j > 1) {
            let t = row.min_ns;
            let costs = CudaSmallFactorCosts {
                ctas_per_sm: cap,
                sweeps: row.sweeps,
                sweeps_per_doubling: 0.0,
                ..prices
            };
            let ctas = waves(&costs, device, row) * costs.cta_ns(op, row.m, row.n);
            a.push(vec![(row.j - 1) as f64 / t]);
            b.push((t - floor_kernel - ctas) / t);
        }
        let job = nnls(&a, &b).map_or(0.0, |x| x[0]);
        let err: f64 = a
            .iter()
            .zip(&b)
            .map(|(p, q)| (p[0] * job - q).powi(2))
            .sum();
        if best.is_none_or(|(least, _, _)| err < least) {
            best = Some((err, cap, job));
        }
    }
    let (_, cap, job) = best?;
    Some(CudaSmallFactorCosts {
        launch_ns: floor_kernel - floor - job,
        job_ns: job,
        ctas_per_sm: cap,
        sweeps: s[0],
        sweeps_per_doubling: s[1],
        ..prices
    })
}

/// A shape's (or a row's) two measured routes: minimum times, with the
/// medians alongside.
#[derive(Clone, Debug, PartialEq)]
pub struct Timed {
    /// The input class of a row; empty for a shape's class mean.
    pub class: String,
    pub j: usize,
    pub m: usize,
    pub n: usize,
    pub kernel_ns: f64,
    pub per_block_ns: f64,
    pub kernel_median_ns: f64,
    pub per_block_median_ns: f64,
}

/// Gate (b) of one table on a set of rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gate {
    /// The `(J, m, n)` shapes timed on both routes.
    pub shapes: usize,
    /// The worst loss of the chosen route against the better one, the
    /// geometric mean over the input classes, on minimum times.
    pub worst: f64,
    /// The same on median times (reported, not gated).
    pub worst_median: f64,
    /// The shapes whose loss on minimum times is above 1.05.
    pub over: Vec<Timed>,
    /// Diagnostic: the rows where the kernel is chosen and is slower than
    /// the per-block route, worst first.
    pub slower: Vec<Timed>,
}

/// Each `(J, m, n)` timed on both routes, with its per-class rows (rows of
/// one class timed on one route only are left out).
fn shapes(op: CudaSmallFactorOp, slot: usize, rows: &[Row]) -> Vec<Vec<Timed>> {
    // Linear lookups: a calibration has a few hundred rows per slot.
    let mut shapes: Vec<Vec<Timed>> = Vec::new();
    for kernel in of(op, slot, rows).filter(|row| row.kernel) {
        let Some(per_block) = of(op, slot, rows).find(|row| {
            !row.kernel
                && (&row.class, row.j, row.m, row.n)
                    == (&kernel.class, kernel.j, kernel.m, kernel.n)
        }) else {
            continue;
        };
        let timed = Timed {
            class: kernel.class.clone(),
            j: kernel.j,
            m: kernel.m,
            n: kernel.n,
            kernel_ns: kernel.min_ns,
            per_block_ns: per_block.min_ns,
            kernel_median_ns: kernel.median_ns,
            per_block_median_ns: per_block.median_ns,
        };
        let same = |shape: &&mut Vec<Timed>| {
            (shape[0].j, shape[0].m, shape[0].n) == (timed.j, timed.m, timed.n)
        };
        match shapes.iter_mut().find(same) {
            Some(shape) => shape.push(timed),
            None => shapes.push(vec![timed]),
        }
    }
    shapes
}

/// The class mean of a shape's rows.
fn class_mean(rows: &[Timed]) -> Timed {
    let geo = |time: fn(&Timed) -> f64| {
        (rows.iter().map(|row| time(row).ln()).sum::<f64>() / rows.len() as f64).exp()
    };
    Timed {
        class: String::new(),
        kernel_ns: geo(|row| row.kernel_ns),
        per_block_ns: geo(|row| row.per_block_ns),
        kernel_median_ns: geo(|row| row.kernel_median_ns),
        per_block_median_ns: geo(|row| row.per_block_median_ns),
        ..rows[0].clone()
    }
}

/// The router's route for `j` equal `m×n` blocks: `Some(true)` when all go
/// to the kernel, `Some(false)` when none, `None` for a split.
fn route(
    costs: &CudaSmallFactorCosts,
    op: CudaSmallFactorOp,
    slot: usize,
    [j, m, n]: [usize; 3],
    device: CudaSmallFactorDevice,
) -> Option<bool> {
    let (payload, real) = SLOT_BYTES[slot];
    let routed = costs.kernel_jobs(op, &vec![[m, n]; j], payload, real, device);
    match routed.iter().filter(|&&kernel| kernel).count() {
        0 => Some(false),
        all if all == j => Some(true),
        _ => None,
    }
}

/// The loss of the chosen route over the better one. A split, which no
/// row measured, is charged the slower route.
fn loss(kernel: Option<bool>, kernel_ns: f64, per_block_ns: f64) -> f64 {
    let chosen = match kernel {
        Some(true) => kernel_ns,
        Some(false) => per_block_ns,
        None => kernel_ns.max(per_block_ns),
    };
    chosen / kernel_ns.min(per_block_ns)
}

/// Gate (b): for every `(J, m, n)` timed on both routes, the route `costs`
/// chooses against the better route on the geometric mean over the input
/// classes, within [`GATE`]. The route rule cannot see the input, so the
/// gate checks what it controls: its route per shape.
fn gate(
    costs: &CudaSmallFactorCosts,
    op: CudaSmallFactorOp,
    slot: usize,
    rows: &[Row],
    device: CudaSmallFactorDevice,
) -> Gate {
    let mut gate = Gate {
        worst: 1.0,
        worst_median: 1.0,
        ..Gate::default()
    };
    for shape in shapes(op, slot, rows) {
        let kernel = route(
            costs,
            op,
            slot,
            [shape[0].j, shape[0].m, shape[0].n],
            device,
        );
        let mean = class_mean(&shape);
        let positive = |time: f64| time.is_finite() && time > 0.0;
        let timed = [mean.kernel_ns, mean.per_block_ns].map(positive) == [true; 2];
        // A time that is not finite and positive measured nothing: the shape
        // fails, and the comparison below must not see NaN.
        let at_min = if timed {
            loss(kernel, mean.kernel_ns, mean.per_block_ns)
        } else {
            f64::INFINITY
        };
        gate.shapes += 1;
        gate.worst = gate.worst.max(at_min);
        gate.worst_median = gate.worst_median.max(loss(
            kernel,
            mean.kernel_median_ns,
            mean.per_block_median_ns,
        ));
        if at_min > GATE {
            gate.over.push(mean);
        }
        if kernel != Some(false) {
            gate.slower.extend(
                shape
                    .into_iter()
                    .filter(|row| row.kernel_ns > row.per_block_ns),
            );
        }
    }
    let ratio = |row: &Timed| row.kernel_ns / row.per_block_ns;
    gate.slower.sort_by(|a, b| ratio(b).total_cmp(&ratio(a)));
    gate
}

/// The `[J, m, n]` shapes whose two routes are within 10 % on
/// the class mean of minimum times: the rows the holdout re-measures.
pub fn near_crossover(op: CudaSmallFactorOp, slot: usize, rows: &[Row]) -> Vec<[usize; 3]> {
    shapes(op, slot, rows)
        .iter()
        .map(|shape| class_mean(shape))
        .filter(|mean| {
            loss(Some(true), mean.kernel_ns, mean.per_block_ns) <= NEAR_CROSSOVER
                && loss(Some(false), mean.kernel_ns, mean.per_block_ns) <= NEAR_CROSSOVER
        })
        .map(|mean| [mean.j, mean.m, mean.n])
        .collect()
}

/// Every check of one table on a device's rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Checks {
    /// Gate (b) on the rows the fit read.
    pub gate: Gate,
    /// Gate (b) on the fresh re-measurement of the near-crossover shapes.
    pub holdout: Gate,
    /// Why the table fails, empty when it passes.
    pub failures: Vec<String>,
}

impl Checks {
    /// The worst loss over the fit's rows and the holdout.
    pub fn worst(&self) -> f64 {
        self.gate.worst.max(self.holdout.worst)
    }
}

/// Checks `costs` for `op` and `slot` on `rows` and the `holdout` rows:
/// gate (b) on each; the kernel for every `J = 64` or `J = 512` shape whose
/// per-block route was not timed; and finite prices, 1..=8 CTAs per SM and
/// positive expected sweeps at every swept size of at least 2.
fn check(
    costs: &CudaSmallFactorCosts,
    op: CudaSmallFactorOp,
    slot: usize,
    rows: &[Row],
    holdout: &[Row],
    device: CudaSmallFactorDevice,
) -> Checks {
    let gate_of = |rows| gate(costs, op, slot, rows, device);
    let (fit_gate, holdout_gate) = (gate_of(rows), gate_of(holdout));
    let mut failures = Vec::new();
    let prices = [
        costs.launch_ns,
        costs.job_ns,
        costs.step_ns,
        costs.task_ns,
        costs.chunk_ns,
        costs.block_ns,
        costs.column_ns,
        costs.flop_ns,
        costs.sweeps,
        costs.sweeps_per_doubling,
        costs.tail_ns,
        costs.rect_column_ns,
    ];
    if !prices.iter().all(|price| price.is_finite()) {
        failures.push("a price is not finite".to_string());
    }
    if !(1..=MAX_CTAS_PER_SM).contains(&costs.ctas_per_sm) {
        failures.push(format!("{} CTAs per SM", costs.ctas_per_sm));
    }
    if op != CudaSmallFactorOp::Qr {
        // A 1×1 block takes no rotation; its expected sweeps are not priced.
        for row in of(op, slot, rows).filter(|row| row.m.min(row.n) >= 2) {
            let k = row.m.min(row.n) as f64;
            let expected = costs.sweeps + costs.sweeps_per_doubling * k.log2();
            if expected.is_nan() || expected <= 0.0 {
                failures.push(format!("expected sweeps {expected} at k = {k}"));
                break;
            }
        }
    }
    if fit_gate.shapes == 0 {
        failures.push("no shape timed on both routes".to_string());
    }
    for (name, gate) in [("gate", &fit_gate), ("holdout", &holdout_gate)] {
        for shape in &gate.over {
            failures.push(format!(
                "{name}: J={} {}x{}: kernel {:.1} us, per-block {:.1} us, loss {:.3} > {GATE}",
                shape.j,
                shape.m,
                shape.n,
                shape.kernel_ns / 1e3,
                shape.per_block_ns / 1e3,
                shape.kernel_ns.max(shape.per_block_ns) / shape.kernel_ns.min(shape.per_block_ns),
            ));
        }
    }
    let untimed = of(op, slot, rows).filter(|row| {
        row.kernel
            && DOMINANCE_J.contains(&row.j)
            && !of(op, slot, rows)
                .any(|other| !other.kernel && (other.j, other.m, other.n) == (row.j, row.m, row.n))
    });
    let mut seen = Vec::new();
    for row in untimed {
        let shape = [row.j, row.m, row.n];
        if !seen.contains(&shape) {
            seen.push(shape);
            if route(costs, op, slot, shape, device) != Some(true) {
                failures.push(format!(
                    "dominance: J={} {}x{} not all on the kernel",
                    row.j, row.m, row.n
                ));
            }
        }
    }
    Checks {
        gate: fit_gate,
        holdout: holdout_gate,
        failures,
    }
}

/// What a calibration does with one `(op, payload)` slot.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// The fitted table passes and loses less than the built-in one.
    Written(CudaSmallFactorCosts),
    /// The built-in table passes and loses no more than the fit.
    KeptBuiltIn,
    /// Neither table passes; the built-in one stays.
    Failed,
}

/// The fit and checks of one slot.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotReport {
    /// The fitted table and its checks; `None` when a stage had no rows.
    pub fitted: Option<(CudaSmallFactorCosts, Checks)>,
    /// The built-in sm_80 table's checks on the same rows.
    pub built_in: Checks,
    pub verdict: Verdict,
}

/// Fits `op` and `slot` to `rows` and decides between the fit and the
/// built-in table, both checked on `rows` and the `holdout`
/// re-measurement. A calibration never routes worse than the
/// built-in table on the device's own rows.
pub fn judge(
    op: CudaSmallFactorOp,
    slot: usize,
    rows: &[Row],
    holdout: &[Row],
    device: CudaSmallFactorDevice,
) -> SlotReport {
    let built_in_costs = CudaSmallFactorCosts::sm80_for(op, slot);
    let built_in = check(&built_in_costs, op, slot, rows, holdout, device);
    let fitted = fit(op, slot, rows, device)
        .map(|costs| (costs, check(&costs, op, slot, rows, holdout, device)));
    let built_in_passes = built_in.failures.is_empty();
    let verdict = match &fitted {
        Some((costs, checks))
            if checks.failures.is_empty()
                && !(built_in_passes && built_in.worst() <= checks.worst()) =>
        {
            Verdict::Written(*costs)
        }
        _ if built_in_passes => Verdict::KeptBuiltIn,
        _ => Verdict::Failed,
    };
    SlotReport {
        fitted,
        built_in,
        verdict,
    }
}

#[cfg(test)]
mod tests;
