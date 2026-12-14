use super::*;
use crate::CudaSmallFactorOp::{Eigh, Qr, Svd};

/// An A100's device terms.
const A100: CudaSmallFactorDevice = CudaSmallFactorDevice {
    shared_limit: 166_912,
    sms: 108,
    shared_per_sm: 167_936,
};

/// The call floor both routes pay in the synthetic rows.
const FLOOR_NS: f64 = 80_000.0;

/// Every op with its built-in table.
const TABLES: [(CudaSmallFactorOp, [CudaSmallFactorCosts; 4]); 3] = [
    (Qr, CudaSmallFactorCosts::SM80_QR),
    (Eigh, CudaSmallFactorCosts::SM80_EIGH),
    (Svd, CudaSmallFactorCosts::SM80_SVD),
];

/// Rows of every swept shape priced by `costs` itself plus [`FLOOR_NS`]:
/// square, 2:1 and 4:1 tall and wide blocks (EIGH square only) at `J` ∈
/// {1, 8, 64, 512}, one input class at the expected sweeps, each time scaled
/// by `1 + noise·u` with `u` a fixed sequence in [-1, 1].
fn synthesize(
    costs: &CudaSmallFactorCosts,
    op: CudaSmallFactorOp,
    slot: usize,
    noise: f64,
) -> Vec<Row> {
    let (payload, real) = SLOT_BYTES[slot];
    let mut shapes: Vec<[usize; 2]> = [2, 4, 8, 16, 24, 32, 48, 64, 96].map(|k| [k, k]).to_vec();
    if op != Eigh {
        for k in [8, 16, 32, 48] {
            shapes.extend([[2 * k, k], [k, 2 * k], [4 * k, k], [k, 4 * k]]);
        }
    }
    let mut rows = Vec::new();
    for [m, n] in shapes {
        if op
            .footprint(m, n, payload, real)
            .is_none_or(|footprint| footprint > A100.shared_limit)
        {
            continue;
        }
        let k = m.min(n) as f64;
        let sweeps = match op {
            Qr => 0.0,
            _ => costs.sweeps + costs.sweeps_per_doubling * k.log2(),
        };
        for j in [1, 8, 64, 512] {
            for kernel in [true, false] {
                let mut row = Row {
                    op,
                    slot,
                    kernel,
                    class: "random".to_string(),
                    j,
                    m,
                    n,
                    min_ns: 0.0,
                    median_ns: 0.0,
                    sweeps,
                };
                let model = if kernel {
                    kernel_ns(costs, &row, A100)
                } else {
                    per_block_ns(costs, &row)
                };
                let u = (rows.len() as f64 * 0.7).sin();
                row.min_ns = (FLOOR_NS + model) * (1.0 + noise * u);
                row.median_ns = row.min_ns * 1.01;
                rows.push(row);
            }
        }
    }
    rows
}

/// Hand-solved: `a = [[1, 0], [0, 1], [1, 1]]`, `b = [1, −1, 0]`. The
/// unconstrained solution `(1, −1)` violates `x₂ ≥ 0`; with `x₂ = 0` active,
/// `(x₁ − 1)² + x₁²` is least at `x₁ = 1/2`.
#[test]
fn nnls_active_bound() {
    let a = [vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let x = nnls(&a, &[1.0, -1.0, 0.0]).unwrap();
    assert!((x[0] - 0.5).abs() < 1e-12 && x[1] == 0.0, "{x:?}");
}

/// Noise-free rows priced by every built-in table give back that table: the
/// CTAs per SM exactly, and each price within 1e-3 relative. A price that is
/// zero may come back small: its error, times the largest term it
/// multiplies on any row, stays within 1e-3 of that row's time.
#[test]
fn fit_recovers_constants() {
    let fields: [Field; 12] = [
        |c| &mut c.launch_ns,
        |c| &mut c.job_ns,
        |c| &mut c.step_ns,
        |c| &mut c.task_ns,
        |c| &mut c.chunk_ns,
        |c| &mut c.block_ns,
        |c| &mut c.column_ns,
        |c| &mut c.flop_ns,
        |c| &mut c.sweeps,
        |c| &mut c.sweeps_per_doubling,
        |c| &mut c.tail_ns,
        |c| &mut c.rect_column_ns,
    ];
    let model = |costs: &CudaSmallFactorCosts, row: &Row| {
        if row.kernel {
            kernel_ns(costs, row, A100)
        } else {
            per_block_ns(costs, row)
        }
    };
    for (op, table) in TABLES {
        for (slot, want) in table.iter().enumerate() {
            let rows = synthesize(want, op, slot, 0.0);
            let fitted = fit(op, slot, &rows, A100).unwrap();
            assert_eq!(fitted.ctas_per_sm, want.ctas_per_sm, "{op:?} {slot}");
            for field in fields {
                let price = |costs: &CudaSmallFactorCosts| *field(&mut costs.clone());
                let (got, expected) = (price(&fitted), price(want));
                if expected != 0.0 {
                    assert!(
                        (got - expected).abs() <= 1e-3 * expected.abs(),
                        "{op:?} {slot}: {got} for {expected}"
                    );
                    continue;
                }
                // The term the price multiplies on each row: the model's change
                // for a unit step of that price.
                let mut raised = *want;
                *field(&mut raised) += 1.0;
                let effect = rows
                    .iter()
                    .map(|row| {
                        got.abs() * (model(&raised, row) - model(want, row)).abs() / row.min_ns
                    })
                    .fold(0.0, f64::max);
                assert!(
                    effect <= 1e-3,
                    "{op:?} {slot}: zero price at {got}, effect {effect}"
                );
            }
        }
    }
}

/// With 1 % noise on its own rows, every built-in table routes every shape
/// within the gate.
#[test]
fn gate_accepts_generating_constants() {
    for (op, table) in TABLES {
        for (slot, costs) in table.iter().enumerate() {
            let rows = synthesize(costs, op, slot, 0.01);
            let gate = gate(costs, op, slot, &rows, A100);
            assert!(
                gate.shapes > 0 && gate.over.is_empty(),
                "{op:?} {slot}: {gate:?}"
            );
        }
    }
}

/// A launch price of a second sends the many-block shapes, where the kernel
/// is far faster, per block.
#[test]
fn gate_rejects_wrong_constants() {
    let costs = CudaSmallFactorCosts::SM80_SVD[1];
    let rows = synthesize(&costs, Svd, 1, 0.0);
    let wrong = CudaSmallFactorCosts {
        launch_ns: 1e9,
        ..costs
    };
    let gate = gate(&wrong, Svd, 1, &rows, A100);
    assert!(gate.worst > GATE && gate.over.iter().any(|shape| shape.j == 512));
}

/// On rows the built-in table priced itself, a fit can at best tie it, so
/// nothing is written.
#[test]
fn judge_keeps_built_in() {
    for (op, table) in TABLES {
        let rows = synthesize(&table[0], op, 0, 0.01);
        assert_eq!(judge(op, 0, &rows, &[], A100).verdict, Verdict::KeptBuiltIn);
    }
}

/// On a device whose per-block route is half the built-in price, the
/// built-in table fails its gate and the fit is written.
#[test]
fn judge_writes_better_fit() {
    for (op, table) in TABLES {
        let device = CudaSmallFactorCosts {
            block_ns: table[1].block_ns / 2.0,
            column_ns: table[1].column_ns / 2.0,
            flop_ns: table[1].flop_ns / 2.0,
            ..table[1]
        };
        let report = judge(op, 1, &synthesize(&device, op, 1, 0.01), &[], A100);
        assert!(!report.built_in.failures.is_empty(), "{op:?}");
        assert!(
            matches!(report.verdict, Verdict::Written(_)),
            "{op:?}: {report:?}"
        );
    }
}

/// A table that passes on the fit's rows but loses on the holdout's fails.
#[test]
fn holdout_gated() {
    let costs = CudaSmallFactorCosts::SM80_QR[1];
    let rows = synthesize(&costs, Qr, 1, 0.0);
    let holdout: Vec<Row> = synthesize(&costs, Qr, 1, 0.0)
        .into_iter()
        .map(|row| Row {
            // The kernel route twice as slow as priced.
            min_ns: if row.kernel {
                2.0 * row.min_ns
            } else {
                row.min_ns
            },
            ..row
        })
        .collect();
    let checks = check(&costs, Qr, 1, &rows, &holdout, A100);
    assert!(checks.gate.over.is_empty());
    assert!(checks
        .failures
        .iter()
        .any(|reason| reason.starts_with("holdout")));
}

/// When the built-in table and the fit both fail (here both route the shapes
/// the holdout finds twice as slow on the kernel), the slot fails and nothing
/// is written.
#[test]
fn judge_both_fail() {
    let costs = CudaSmallFactorCosts::SM80_QR[1];
    let rows = synthesize(&costs, Qr, 1, 0.0);
    let holdout: Vec<Row> = rows
        .iter()
        .map(|row| Row {
            min_ns: if row.kernel {
                2.0 * row.min_ns
            } else {
                row.min_ns
            },
            ..row.clone()
        })
        .collect();
    let report = judge(Qr, 1, &rows, &holdout, A100);
    assert!(!report.built_in.failures.is_empty());
    assert_eq!(report.verdict, Verdict::Failed);
}

/// A `J = 64` or `J = 512` shape timed on the kernel route only must be
/// routed to the kernel.
#[test]
fn dominance_checked() {
    let costs = CudaSmallFactorCosts::SM80_QR[1];
    let rows: Vec<Row> = synthesize(&costs, Qr, 1, 0.0)
        .into_iter()
        .filter(|row| row.kernel || row.j < 64)
        .collect();
    assert!(check(&costs, Qr, 1, &rows, &[], A100).failures.is_empty());
    let per_block = CudaSmallFactorCosts {
        launch_ns: 1e12,
        ..costs
    };
    let failures = check(&per_block, Qr, 1, &rows, &[], A100).failures;
    assert!(failures
        .iter()
        .any(|reason| reason.starts_with("dominance")));
}

/// A shape with a time that is not finite and positive measured nothing and
/// fails the gate, whichever route the table chooses.
#[test]
fn unmeasured_time_fails() {
    let costs = CudaSmallFactorCosts::SM80_QR[1];
    for bad in [f64::NAN, 0.0] {
        let mut rows = synthesize(&costs, Qr, 1, 0.0);
        rows.iter_mut()
            .filter(|row| !row.kernel && row.j == 1)
            .for_each(|row| row.min_ns = bad);
        let gate = gate(&costs, Qr, 1, &rows, A100);
        assert!(gate.over.iter().all(|shape| shape.j == 1));
        assert_eq!(
            gate.over.len(),
            rows.iter().filter(|row| !row.kernel && row.j == 1).count()
        );
    }
}
