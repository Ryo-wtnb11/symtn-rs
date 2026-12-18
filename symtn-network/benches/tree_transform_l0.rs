//! One whole-TensorMap tree transform (`permute_into`, overwrite) under the
//! shared protocol, on the heff output transform and a structure sweep.
//!
//! Fixture `heff-*`: the heff output transform of contraction order Q, step
//! 3 (`(GL θ)·(M M)`): `C0[a', b; s1', s2', w3]`, the matrix-form GEMM
//! output, permuted onto `C[a', s1', s2'; b, w3]`, the orientation its next
//! step wants. `C` is drawn on `V ⊗ P ⊗ P ← V ⊗ W'` from the heff spaces of
//! `tests/support/network_fixtures.rs` and `C0` is its permute, so `C0` has
//! the legs, duals and block structure the planned step produces. Rows
//! (`--row NAME:D`):
//!
//! - `heff-u1:D`, `heff-su2:D`, `heff-u1su2:D`: that transform;
//! - `peps-fz2u1:D`: the same shape over fZ2 ⊠ U(1), `V` the PEPS boundary
//!   bond (`χ = D`), `P` the physical leg, `W` the PEPS bond;
//! - `heff-su3:D` (feature `cgc-gen`): the same shape over SU(3), which has
//!   fusion multiplicity: `V` irreps `[p, q]` with `p + q ≤ 2`, `P = [1, 0]`,
//!   `W = [0, 0]² ⊕ [1, 1]`;
//! - `r3-su2:D`: `X[V, P; V]` onto `[V; V', P']` (codomain `[0]`);
//! - `r4-su2:D`: `X[V, P; V, P]` onto `[V, V'; P', P]` (codomain `[0, 2]`);
//! - `r5-su2:D`: the heff `C` onto codomain `[0, 4, 1]`, domain `[2, 3]`;
//! - `r6-su2:D`: `X[V, P, P; P, P, V]` onto codomain `[0, 3, 1]`, domain
//!   `[4, 2, 5]`;
//! - `empty-su2:D`: `X[V, P; V, P]` onto codomain `[0, 2, 1, 3]` and an
//!   empty domain;
//! - `dim1-su2:D`: the heff transform with `W` replaced by the
//!   one-dimensional unit space, so the outer destination leg has dimension
//!   one.
//!
//! Before the row, a `# slabs` line describes the destination's
//! (coupled sector, domain tree) column slabs: their count by column count
//! (1, 2..7, 8 and more), the share of the payload in slabs of at least 8
//! columns, and the smallest, median and largest column count.
//!
//! `--threads T` sets the CPU engine's pool. Timings are evidence, never a
//! CI gate.

#[path = "../../tests/support/bench_protocol.rs"]
mod bench_protocol;
#[path = "../../tests/support/network_fixtures.rs"]
mod network_fixtures;
#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn_core as sector_types;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use bench_protocol::{diagnostics, run_row, timed, Call, Hooks, Limits, RuleOrder, ROUNDS};
use su2::{su2_irrep, su2_rule, Su2Rule};
use symtn::sector::{ProductFusionRule, ProductSector, U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, Dest, GradedSpace, Pool, Runtime, TensorMap};

type U1Su2 = ProductFusionRule<U1FusionRule, Su2Rule>;

struct Config {
    threads: usize,
    row: (String, usize),
    limits: Limits,
    rule_order: RuleOrder,
}

fn parse_config() -> Config {
    let mut config = Config {
        threads: 1,
        row: (String::new(), 0),
        limits: Limits {
            min_reps: 5,
            max_reps: 50,
            budget: Duration::from_millis(2000) / ROUNDS as u32,
        },
        rule_order: RuleOrder::Forward,
    };
    let mut args = std::env::args().skip(1).filter(|arg| arg != "--bench");
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--threads" => config.threads = value.parse().unwrap(),
            "--row" => {
                let (name, d) = value.split_once(':').expect("--row is NAME:D");
                config.row = (name.to_string(), d.parse().unwrap());
            }
            "--min-reps" => config.limits.min_reps = value.parse().unwrap(),
            "--max-reps" => config.limits.max_reps = value.parse().unwrap(),
            "--budget-ms" => config.limits.budget = Duration::from_millis(value.parse().unwrap()),
            "--rule-order" => config.rule_order = RuleOrder::parse(&value),
            _ => panic!("unknown flag {flag}"),
        }
    }
    assert!(!config.row.0.is_empty(), "--row is required");
    let cpus = bench_protocol::affinity_cpus();
    assert!(
        config.threads <= cpus,
        "--threads {} exceeds the {cpus} CPUs of the affinity mask",
        config.threads
    );
    config
}

const HOOKS: Hooks<CpuEngine> = Hooks {
    clear: |_| symtn::cache::clear(),
    window_start: || {},
    window_end: || [0, 0],
};

/// The heff `tc` destination: `[a', s1', s2'; b, w3]` on `V ⊗ P ⊗ P ← V ⊗ W'`.
macro_rules! heff_c {
    ($v:expr, $p:expr, $w:expr) => {{
        let (v, p, w) = ($v, $p, $w);
        [
            vec![v.clone(), p.clone(), p.clone()],
            vec![v.clone(), w.dual().unwrap()],
        ]
    }};
}

/// U(1) × SU(2) heff spaces: `V` over charges −2..2 and spins 0..2 (one
/// weight `exp(−(q² + 4j²)/8)`, `D` multiplets in total), `P = (±1, ½)`,
/// `W = (0, 0)² ⊕ (0, 1)`.
fn u1su2_spaces(d: usize) -> [GradedSpace<U1Su2>; 3] {
    let rule = Arc::new(U1Su2::try_new(U1FusionRule, su2_rule()).unwrap());
    let s =
        |q: i32, doubled: usize| ProductSector::new(U1Irrep::new(q).unwrap(), su2_irrep(doubled));
    let space = |pairs: Vec<(ProductSector<U1Irrep, _>, usize)>| {
        GradedSpace::try_new(Arc::clone(&rule), pairs).unwrap()
    };
    let mut labels = Vec::new();
    for q in -2..=2i32 {
        for doubled in 0..=4usize {
            labels.push((
                q,
                doubled,
                (-((q * q) as f64 + (doubled * doubled) as f64) / 8.0).exp(),
            ));
        }
    }
    let total: f64 = labels.iter().map(|x| x.2).sum();
    let v = space(
        labels
            .iter()
            .map(|&(q, j, w)| (s(q, j), ((d as f64 * w / total).round() as usize).max(1)))
            .collect(),
    );
    let p = space(vec![(s(1, 1), 1), (s(-1, 1), 1)]);
    let w = space(vec![(s(0, 0), 2), (s(0, 2), 1)]);
    [v, p, w]
}

/// `[C0, destination]` of `row` and the transform's `(codomain, domain)`:
/// `C0` drawn as the permute of a random tensor shaped like the destination
/// (see the module docs).
macro_rules! fixture {
    ($cpu:expr, $rt:expr, $c:expr, $to_c0:expr, $tc:expr) => {{
        let [codomain, domain] = $c;
        let c = TensorMap::<_, f64>::rand_with_seed($cpu, $rt, codomain.iter(), domain.iter(), 17)
            .unwrap();
        let (cod0, dom0): (&[usize], &[usize]) = $to_c0;
        let c0 = c.permute($cpu, cod0, dom0).unwrap();
        let tc: (Vec<usize>, Vec<usize>) = $tc;
        let dst = c0.permute($cpu, &tc.0, &tc.1).unwrap();
        (c0, dst, tc)
    }};
}

/// Prints the `# slabs` line of `$dst` (see the module docs).
macro_rules! slabs {
    ($config:expr, $dst:expr) => {{
        let dst = &$dst;
        let nout = dst.codomain().len();
        let mut slabs = HashMap::<String, (usize, usize)>::new();
        for (trees, view) in dst.subblocks().unwrap() {
            let key = format!(
                "{:?}|{:?}|{:?}|{:?}",
                trees.coupled(),
                trees.domain_uncoupled(),
                trees.domain_innerlines(),
                trees.domain_vertices()
            );
            let cols: usize = view.shape()[nout..].iter().product();
            let elements: usize = view.shape().iter().product();
            let slab = slabs.entry(key).or_insert((cols, 0));
            slab.1 += elements;
        }
        let mut cols: Vec<usize> = slabs.values().map(|slab| slab.0).collect();
        cols.sort_unstable();
        let total: usize = slabs.values().map(|slab| slab.1).sum();
        let wide: usize = slabs
            .values()
            .filter(|slab| slab.0 >= 8)
            .map(|slab| slab.1)
            .sum();
        println!(
            "# slabs {}:{} count={} cols1={} cols2_7={} cols8+={} payload_cols8+={:.3} cols_min={} cols_median={} cols_max={}",
            $config.row.0,
            $config.row.1,
            cols.len(),
            cols.iter().filter(|&&c| c == 1).count(),
            cols.iter().filter(|&&c| (2..8).contains(&c)).count(),
            cols.iter().filter(|&&c| c >= 8).count(),
            wide as f64 / total.max(1) as f64,
            cols.first().copied().unwrap_or(0),
            cols.get(cols.len() / 2).copied().unwrap_or(0),
            cols.last().copied().unwrap_or(0),
        );
    }};
}

/// The row's body on the fixture `($c0, $dst, $tc)`.
macro_rules! run {
    ($cpu:expr, $config:expr, $fixture:expr) => {{
        let (c0, mut dst, (cod, dom)) = $fixture;
        let src_elems = c0.dense_data().unwrap().len();
        println!(
            "# fixture {}:{} src_elems={} src_blocks={} src_trees={} dst_blocks={} dst_trees={}",
            $config.row.0,
            $config.row.1,
            src_elems,
            c0.blocks().unwrap().len(),
            c0.subblock_count(),
            dst.blocks().unwrap().len(),
            dst.subblock_count(),
        );
        slabs!($config, dst);
        tc_arm($cpu, $config, &c0, &mut dst, &cod, &dom, src_elems);
    }};
}

/// The protocol row of one `permute_into` overwrite.
fn tc_arm<R>(
    cpu: &mut CpuEngine,
    config: &Config,
    c0: &TensorMap<R, f64>,
    dst: &mut TensorMap<R, f64>,
    cod: &[usize],
    dom: &[usize],
    src_elems: usize,
) where
    TensorMap<R, f64>: Permutable,
{
    let mut cells: Vec<Call<'_, CpuEngine>> = vec![Box::new(|cpu, out| {
        out.push(timed(
            cpu,
            |cpu| c0.permute_overwrite(cpu, cod, dom, dst),
            |_| {},
        ))
    })];
    let measured = run_row(cpu, &config.limits, &HOOKS, config.rule_order, &mut cells);
    drop(cells);
    let (warm, stats) = (&measured[0], &measured[0].columns[0]);
    println!(
        "arm,row,D,threads,cold_us,median_us,min_us,reps,round_lo_us,round_hi_us,ns_per_elem,{}",
        bench_protocol::DIAGNOSTICS
    );
    println!(
        "tc,{},{},{},{:.1},{:.1},{:.1},{},{:.1},{:.1},{:.3}{}",
        config.row.0,
        config.row.1,
        config.threads,
        warm.cold_us[0],
        stats.median_us,
        stats.min_us,
        stats.reps,
        stats.round_lo_us,
        stats.round_hi_us,
        stats.median_us * 1e3 / src_elems as f64,
        diagnostics(stats, warm),
    );
}

/// `permute_into` with an overwrite destination, over every rule the rows
/// use.
trait Permutable {
    fn permute_overwrite(&self, cpu: &mut CpuEngine, cod: &[usize], dom: &[usize], dst: &mut Self);
}

macro_rules! impl_permutable {
    ($($rule:ty),*) => {$(
        impl Permutable for TensorMap<$rule, f64> {
            fn permute_overwrite(&self, cpu: &mut CpuEngine, cod: &[usize], dom: &[usize], dst: &mut Self) {
                self.permute_into(cpu, cod, dom, Dest::overwrite(dst)).unwrap();
            }
        }
    )*};
}
impl_permutable!(U1FusionRule, Su2Rule, U1Su2, network_fixtures::Fz2U1);
#[cfg(feature = "cgc-gen")]
impl_permutable!(symtn::sector::LieGroupFusionRule);

/// SU(3) heff spaces (see the module docs): `D` multiplets over the irreps
/// `[p, q]`, `p + q ≤ 2`, weighted `exp(−(p + q)²/4)`.
#[cfg(feature = "cgc-gen")]
fn su3_spaces(d: usize) -> [GradedSpace<symtn::sector::LieGroupFusionRule>; 3] {
    use symtn::sector::{CheckedGenericAdmissionMode, GroupId, LieGroupFusionRule};
    let rule = Arc::new(
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap(),
    );
    let irrep = |p: i64, q: i64| rule.category().irrep(&[p, q]).unwrap();
    let labels: Vec<(i64, i64, f64)> = (0..=2i64)
        .flat_map(|p| (0..=2 - p).map(move |q| (p, q, (-((p + q) * (p + q)) as f64 / 4.0).exp())))
        .collect();
    let total: f64 = labels.iter().map(|x| x.2).sum();
    let space = |pairs: Vec<(symtn::sector::LieIrrep, usize)>| {
        GradedSpace::try_new(Arc::clone(&rule), pairs).unwrap()
    };
    let v = space(
        labels
            .iter()
            .map(|&(p, q, w)| {
                (
                    irrep(p, q),
                    ((d as f64 * w / total).round() as usize).max(1),
                )
            })
            .collect(),
    );
    let p = space(vec![(irrep(1, 0), 1)]);
    let w = space(vec![(irrep(0, 0), 2), (irrep(1, 1), 1)]);
    [v, p, w]
}

fn main() {
    let config = &parse_config();
    let cpu = &mut if config.threads == 1 {
        CpuEngine::serial()
    } else {
        CpuEngine::new(Pool::builder().threads(config.threads).build().unwrap())
    };
    let rt = &Runtime::new();
    bench_protocol::prime(cpu);
    let movement = bench_protocol::movement(cpu);
    println!(
        "{}",
        bench_protocol::header(
            config.rule_order,
            movement,
            bench_protocol::affinity_cpus(),
            &format!("{}:{}", config.row.0, config.row.1),
        )
    );
    println!(
        "# tree_transform_l0: arm=tc cpu_threads={} provider=cpu-faer dtype=f64 build={} \
         min_reps={} max_reps={} budget_ms={}",
        config.threads,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        config.limits.min_reps,
        config.limits.max_reps,
        config.limits.budget.as_millis(),
    );
    let d = config.row.1;
    // heff `tc`: C0[a', b; s1', s2', w3] onto C[a', s1', s2'; b, w3].
    let heff = || (&[0usize, 3][..], &[1usize, 2, 4][..]);
    let heff_tc = || (vec![0, 2, 3], vec![1, 4]);
    // V and P from θ's codomain, W from M's.
    macro_rules! spaces {
        ($t:expr) => {{
            let (cod, w) = ($t[3].codomain(), $t[1].codomain());
            (cod[0].clone(), cod[1].clone(), w[1].clone())
        }};
    }
    match config.row.0.as_str() {
        "heff-u1" => {
            let (v, p, w) = spaces!(network_fixtures::heff_u1(cpu, rt, d, false));
            run!(
                cpu,
                config,
                fixture!(cpu, rt, heff_c!(&v, &p, &w), heff(), heff_tc())
            )
        }
        "heff-su2" => {
            let (v, p, w) = spaces!(network_fixtures::heff_su2(cpu, rt, d, false));
            run!(
                cpu,
                config,
                fixture!(cpu, rt, heff_c!(&v, &p, &w), heff(), heff_tc())
            )
        }
        "heff-u1su2" => {
            let [v, p, w] = u1su2_spaces(d);
            run!(
                cpu,
                config,
                fixture!(cpu, rt, heff_c!(&v, &p, &w), heff(), heff_tc())
            )
        }
        "peps-fz2u1" => {
            let t = network_fixtures::peps_fz2u1(cpu, rt, d, false);
            // M[cl, u; u2, cr] and A[d, r, p; l, u].
            let (x, a) = (t[0].codomain(), t[1].codomain());
            let (v, w, p) = (x[0].clone(), a[0].clone(), a[2].clone());
            run!(
                cpu,
                config,
                fixture!(cpu, rt, heff_c!(&v, &p, &w), heff(), heff_tc())
            )
        }
        #[cfg(feature = "cgc-gen")]
        "heff-su3" => {
            let [v, p, w] = su3_spaces(d);
            run!(
                cpu,
                config,
                fixture!(cpu, rt, heff_c!(&v, &p, &w), heff(), heff_tc())
            )
        }
        "r3-su2" | "r4-su2" | "r5-su2" | "r6-su2" | "empty-su2" | "dim1-su2" => {
            let (v, p, w) = spaces!(network_fixtures::heff_su2(cpu, rt, d, false));
            let (v, p) = (&v, &p);
            match config.row.0.as_str() {
                "r3-su2" => {
                    let c = [vec![v.clone(), p.clone()], vec![v.clone()]];
                    let identity = (&[0usize, 1][..], &[2usize][..]);
                    run!(
                        cpu,
                        config,
                        fixture!(cpu, rt, c, identity, (vec![0], vec![2, 1]))
                    )
                }
                "r4-su2" | "empty-su2" => {
                    let c = [vec![v.clone(), p.clone()], vec![v.clone(), p.clone()]];
                    let identity = (&[0usize, 1][..], &[2usize, 3][..]);
                    let tc = if config.row.0 == "r4-su2" {
                        (vec![0, 2], vec![1, 3])
                    } else {
                        (vec![0, 2, 1, 3], vec![])
                    };
                    run!(cpu, config, fixture!(cpu, rt, c, identity, tc))
                }
                "r5-su2" => {
                    let identity = (&[0usize, 1, 2][..], &[3usize, 4][..]);
                    run!(
                        cpu,
                        config,
                        fixture!(
                            cpu,
                            rt,
                            heff_c!(v, p, &w),
                            identity,
                            (vec![0, 4, 1], vec![2, 3])
                        )
                    )
                }
                "r6-su2" => {
                    let c = [
                        vec![v.clone(), p.clone(), p.clone()],
                        vec![p.clone(), p.clone(), v.clone()],
                    ];
                    let identity = (&[0usize, 1, 2][..], &[3usize, 4, 5][..]);
                    run!(
                        cpu,
                        config,
                        fixture!(cpu, rt, c, identity, (vec![0, 3, 1], vec![4, 2, 5]))
                    )
                }
                _ => {
                    let unit = v.unitspace().unwrap();
                    run!(
                        cpu,
                        config,
                        fixture!(cpu, rt, heff_c!(v, p, &unit), heff(), heff_tc())
                    )
                }
            }
        }
        other => panic!("unknown row {other}"),
    }
    assert!(bench_protocol::row_ran(), "--row matched no row");
}
