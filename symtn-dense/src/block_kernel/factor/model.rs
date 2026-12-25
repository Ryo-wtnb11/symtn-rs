use super::*;

/// [`Scalar::plan`] of one scalar.
type PlanOf = fn(Geometry) -> Result<Arc<ErasedPlan>, DenseError>;

/// The matrix extents and batch product of an input of `shape` that reaches
/// its solve; `None` for one whose rank, squareness or extents `F` refuses
/// or that holds no element.
pub(super) fn solvable<F: FactorInto>(shape: &[usize]) -> Option<([usize; 2], usize)> {
    let [m, n, ref batch @ ..] = *shape else {
        return None;
    };
    if F::SQUARE && m != n || F::admit([m, n]).is_err() || shape.contains(&0) {
        return None;
    }
    // The view's element count fits, so its batch product does.
    Some(([m, n], batch.iter().product()))
}

/// Resolves the product plans of every job that reaches its solve (a
/// nonempty input of rank two or more that `F` admits) before the lanes,
/// once per distinct scalar and geometry, from the geometry-plan cache; a
/// failure is that job's own outcome. `serial` tells a serial engine.
pub(super) fn resolve_plans<F: FactorInto>(jobs: &mut [IntoJob<'_, '_, '_>], serial: bool) {
    let mut resolved: HashMap<(u8, Geometry), Arc<ErasedPlan>> = HashMap::new();
    for job in jobs {
        let Some((dims, _)) = solvable::<F>(job.input.shape()) else {
            continue;
        };
        let geometries = match F::geometries(dims) {
            Ok(geometries) => geometries,
            Err(error) => {
                job.sizing = Some(error);
                continue;
            }
        };
        let (tag, plan): (u8, PlanOf) = match job.input {
            DenseRead::F32(_) => (0, f32::plan),
            DenseRead::F64(_) => (1, f64::plan),
            DenseRead::C32(_) => (2, Complex32::plan),
            DenseRead::C64(_) => (3, Complex64::plan),
            _ => continue,
        };
        for (slot, geometry) in job.plans.iter_mut().zip(geometries) {
            let Some(geometry) = geometry else {
                continue;
            };
            let geometry = geometry.on_serial_engine(serial);
            let found = match resolved.entry((tag, geometry)) {
                std::collections::hash_map::Entry::Occupied(entry) => Ok(entry.get().clone()),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    plan(geometry).map(|plan| entry.insert(plan).clone())
                }
            };
            match found {
                Ok(plan) => *slot = Some(plan),
                Err(error) => {
                    job.sizing = Some(error);
                    break;
                }
            }
        }
    }
}

/// tlinalg's per-item estimates of `F` for `input`'s scalar (see
/// [`Factor::estimates`]) and its batch product, or `None` for an input the
/// provider refuses (rank or dtype).
fn item_estimates<F: Factor>(input: DenseRead<'_>) -> Option<([f64; 2], f64)> {
    // Direct generic calls, not a function pointer: the estimates inline, and
    // `work`, which reads only the total, need not evaluate the payback.
    fn of<F: Factor, T: tlinalg::FaerScalar>(shape: &[usize]) -> Option<([f64; 2], f64)> {
        let [m, n, batch @ ..] = shape else {
            return None;
        };
        let items = batch.iter().map(|&b| b as f64).product();
        Some((F::estimates::<T>(*m, *n), items))
    }
    match input {
        DenseRead::F32(view) => of::<F, f32>(view.shape()),
        DenseRead::F64(view) => of::<F, f64>(view.shape()),
        DenseRead::C32(view) => of::<F, Complex32>(view.shape()),
        DenseRead::C64(view) => of::<F, Complex64>(view.shape()),
        _ => None,
    }
}

/// tlinalg's work estimate of `F` over every batch item of `input`, in
/// weighted multiply-adds (four per complex multiply-add).
pub(crate) fn work<F: Factor>(input: DenseRead<'_>) -> f64 {
    item_estimates::<F>(input).map_or(0.0, |([total, _], items)| total * items)
}

/// tlinalg's (total, payback) estimates of `F` for `input` when its batch
/// product is one, the only inputs whose provider width [`grant`] composes.
///
/// Why not a batched input: tlinalg's route for several items first gates the
/// whole batch, then splits it into lanes and caps each item at
/// `ceil(budget / lanes)` (`batch::decide`), a decision its public queries do
/// not expose; a batch holding such an input keeps the baseline placement.
pub(crate) fn single_item<F: Factor>(input: DenseRead<'_>) -> Option<[f64; 2]> {
    item_estimates::<F>(input).and_then(|(item, items)| (items == 1.0).then_some(item))
}

/// The width tlinalg gives one item of `estimates = [total, payback]`
/// weighted multiply-adds on a lane of `budget` slots of `exec` under Auto:
/// `batch::decide` for a batch of one takes the batch decision's item width
/// (`width_for` over the total's time, one section) and caps it at the width
/// the payback work's time pays for, both under the engine's work model; a
/// token without a team runs the item serially.
pub(crate) fn grant(exec: &Exec<'_>, budget: usize, [total, payback]: [f64; 2]) -> usize {
    if !exec.token_ref().carries_team() {
        return 1;
    }
    let model = &exec.batch_policy().model;
    let width = |work| exec.width_for_within(budget, cost::work_model_ns(model, work), 1);
    width(total).min(width(payback))
}

/// [`grant`] at every lane width, into the first stage of `row`:
/// `row[b - 1][0] == grant(exec, b, estimates)` for each `b` in
/// `1..=row.len()`; the other stages are left alone. `scratch` holds the
/// profiles.
///
/// Why exact: `width_for_within(b, ns, 1)` is threadteam's `width_for_by`
/// over `ns_duration(ns)` (which [`cost::estimate`] mirrors), one section,
/// the ceiling `min(b, B)` for the token's budget B and the token's dispatch
/// cost, and `width_profile_by` returns that rule at every ceiling up to its
/// own from one scan, so the ceilings above B read the profile at B. The
/// minimum of the two widths is taken per ceiling, as [`grant`] takes it.
/// Two scans of `min(len, B)` widths instead of `len` scans of up to `len`.
pub(crate) fn grant_row(
    exec: &Exec<'_>,
    [total, payback]: [f64; 2],
    row: &mut [Grant],
    scratch: &mut Vec<NonZeroUsize>,
) {
    let token = exec.token_ref();
    let place = cost::Place::Exec(exec);
    let Some(len) = NonZeroUsize::new(row.len()) else {
        return;
    };
    if !token.carries_team() {
        row.iter_mut().for_each(|cell| cell[0] = 1);
        return;
    }
    let model = &exec.batch_policy().model;
    let ceiling = len.min(token.budget());
    let n = ceiling.get();
    scratch.clear();
    scratch.resize(2 * n, NonZeroUsize::MIN);
    let (by_total, by_payback) = scratch.split_at_mut(n);
    for (work, out) in [(total, &mut *by_total), (payback, &mut *by_payback)] {
        let estimate = cost::estimate(cost::work_model_ns(model, work));
        threadteam::width_profile_by(estimate, 1, ceiling, |k| place.dispatch(k), out);
    }
    for (b, cell) in row.iter_mut().enumerate() {
        let b = b.min(n - 1);
        cell[0] = by_total[b].min(by_payback[b]).get();
    }
}

/// A single-stage row: [`grant_row`] of `item`, or one slot at every width
/// for an input without one; the other stages one slot.
pub(super) fn single_row(
    exec: &Exec<'_>,
    item: Option<[f64; 2]>,
    row: &mut [Grant],
    scratch: &mut Vec<NonZeroUsize>,
) {
    row.fill([1; STAGES]);
    if let Some(item) = item {
        grant_row(exec, item, row, scratch);
    }
}

/// A composite job's whole (total, payback) estimates: its factorization's
/// plus its products' weighted work, which a team inside the item can also
/// use. The batch decision's query reads them; the lane model prices the
/// stages one by one.
pub(super) fn composite_estimates(stages: Option<([f64; 2], [f64; 2])>) -> [f64; 2] {
    let Some(([total, payback], [first, second])) = stages else {
        unreachable!("a composite job has stages")
    };
    let products = first + second;
    [total + products, payback + products]
}

/// A single-stage factorization's grant key: its (total, payback) estimates
/// by bits, zero for an input without one; the third word, zero, keeps it
/// apart from every composite key.
pub(super) fn item_key(item: Option<[f64; 2]>) -> GrantKey {
    let [total, payback] = item.map_or([0; 2], |item| item.map(f64::to_bits));
    [total, payback, 0, 0]
}

/// `input`'s scalar, among the provider's.
pub(super) fn dtype_tag(input: DenseRead<'_>) -> u64 {
    match input {
        DenseRead::F32(_) => 0,
        DenseRead::F64(_) => 1,
        DenseRead::C32(_) => 2,
        _ => 3,
    }
}

/// The products a composite job of matrix extents `[m, n]` runs: those of
/// nonzero work (whether a work is zero does not depend on the scalar).
pub(super) fn products<F: FactorInto>([m, n]: [usize; 2]) -> usize {
    F::stage_works::<f64>(m, n).map_or(0, |(_, works)| works.iter().filter(|&&w| w > 0.0).count())
}

/// A composite job's sequential stages (see [`FactorInto::stage_works`]),
/// `None` for a single-stage `F` or an input the provider refuses: its
/// factorization, then each product, each with its serial time over every
/// batch item under `model` and, given a `lane` of `budget` slots of
/// `exec`, its provider's width there for one item (one slot otherwise; the
/// factorization's width is the lane's third field when the caller already
/// has it, see [`factorization_item`]). A
/// product whose plan the batch did not resolve belongs to a job that runs no
/// solve; it keeps its time and takes one slot.
pub(super) fn stages<F: FactorInto>(
    job: &IntoJob<'_, '_, '_>,
    model: &WorkModel,
    lane: Option<(&Exec<'_>, usize, Option<usize>)>,
) -> Option<[(Duration, usize); STAGES]> {
    if F::COMPOSITE == 0 {
        return None;
    }
    let shape = job.input.shape();
    match job.input {
        DenseRead::F32(_) => stages_of::<F, f32>(shape, &job.plans, model, lane),
        DenseRead::F64(_) => stages_of::<F, f64>(shape, &job.plans, model, lane),
        DenseRead::C32(_) => stages_of::<F, Complex32>(shape, &job.plans, model, lane),
        DenseRead::C64(_) => stages_of::<F, Complex64>(shape, &job.plans, model, lane),
        _ => None,
    }
}

/// The (total, payback) estimates of a composite job's factorization stage,
/// whose [`grant`] is [`stages`]' first width; `None` exactly when
/// [`stages`] is.
pub(super) fn factorization_item<F: FactorInto>(job: &IntoJob<'_, '_, '_>) -> Option<[f64; 2]> {
    fn of<F: FactorInto, T: tlinalg::FaerScalar>(shape: &[usize]) -> Option<[f64; 2]> {
        let [m, n, ..] = *shape else {
            return None;
        };
        F::stage_works::<T>(m, n).map(|(factorization, _)| factorization)
    }
    if F::COMPOSITE == 0 {
        return None;
    }
    let shape = job.input.shape();
    match job.input {
        DenseRead::F32(_) => of::<F, f32>(shape),
        DenseRead::F64(_) => of::<F, f64>(shape),
        DenseRead::C32(_) => of::<F, Complex32>(shape),
        DenseRead::C64(_) => of::<F, Complex64>(shape),
        _ => None,
    }
}

/// [`stages`] at scalar `T`.
fn stages_of<F: FactorInto, T: Scalar>(
    shape: &[usize],
    plans: &Plans,
    model: &WorkModel,
    lane: Option<(&Exec<'_>, usize, Option<usize>)>,
) -> Option<[(Duration, usize); STAGES]> {
    let [m, n, ref batch @ ..] = *shape else {
        return None;
    };
    let items: f64 = batch.iter().map(|&b| b as f64).product();
    let (factorization, products) = F::stage_works::<T>(m, n)?;
    let mut stages = [(Duration::ZERO, 1); STAGES];
    stages[0] = (
        driver::cost(OpKind::Factorization, factorization[0] * items, model),
        lane.map_or(1, |(exec, budget, known)| {
            known.unwrap_or_else(|| grant(exec, budget, factorization))
        }),
    );
    for ((stage, work), plan) in stages[1..].iter_mut().zip(products).zip(plans) {
        let time = driver::cost(OpKind::Gemm, work * items, model);
        let width = match (lane, plan) {
            (Some((exec, budget, _)), Some(plan)) if work > 0.0 => {
                T::product_grant(plan.as_ref(), exec, budget)
            }
            _ => 1,
        };
        *stage = (time, width);
    }
    Some(stages)
}
