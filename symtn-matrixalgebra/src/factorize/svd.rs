use super::*;
use symtn_dense::Engine;

#[cfg(test)]
/// Compact (thin, untruncated) fusion-tensor SVD `t = U * S * Vh`
/// (MatrixAlgebraKit `svd_compact`).
///
/// This is the pure device-boundary factorization: the dense per-sector SVDs
/// run through the [`DenseExecutor`] and no truncation logic is involved.
/// Per block the bond is `min(rows, cols)`; the square-`U` variant is
/// MatrixAlgebraKit `svd_full` ([`SvdFull`]).
#[derive(Clone, Debug)]
pub(crate) struct SvdCompact<R, D: FactorScalar> {
    pub u: BoundTensorMap<R, D>,
    pub s: BoundTensorMap<R, D::Real>,
    pub vh: BoundTensorMap<R, D>,
    pub singular_values: Vec<SectorSpectrum<D::Real>>,
}

#[cfg(test)]
/// Dynamic-rank [`SvdCompact`].
#[derive(Clone, Debug)]
pub(crate) struct SvdCompactDyn<R, D: FactorScalar> {
    pub(super) u: BoundDynFactor<R, D>,
    pub(super) s: BoundDynFactor<R, D::Real>,
    pub(super) vh: BoundDynFactor<R, D>,
    pub(super) singular_values: Vec<SectorSpectrum<D::Real>>,
}

#[cfg(test)]
impl<R, D: FactorScalar> SvdCompactDyn<R, D> {
    pub fn u(&self) -> &BoundDynFactor<R, D> {
        &self.u
    }

    pub fn s(&self) -> &BoundDynFactor<R, D::Real> {
        &self.s
    }

    pub fn vh(&self) -> &BoundDynFactor<R, D> {
        &self.vh
    }

    pub fn singular_values(&self) -> &[SectorSpectrum<D::Real>] {
        &self.singular_values
    }
}

#[cfg(test)]
pub(super) fn diagonal_bond_svd_factor<R, D, V>(
    authority: &BoundDynamicFusionMapSpace<R>,
    spectrum: &[SectorSpectrum<V>],
    to_scalar: &dyn Fn(V) -> D,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
    V: Copy,
{
    #[cfg(test)]
    {
        crate::probe::hit(crate::probe::Event::DiagonalBondBuilds);
        crate::probe::add(
            crate::probe::Event::DiagonalBondValues,
            spectrum.iter().map(|entry| entry.values.len()).sum(),
        );
    }
    let space = spectrum_bond::<MultiplicityFreeAdmissionMode, _, _>(authority, spectrum)?;
    let data = diagonal_bond_data(space.space(), spectrum, to_scalar)?;
    BoundDynFactor::from_bound(space, data, 1, 1)
}

/// Fills the dense block-diagonal data of `space` from `spectrum`, mapping
/// each value through `to_scalar`. Only the
/// per-block diagonal is written; the rest stays zero.
#[doc(hidden)]
pub fn diagonal_bond_data<D, V>(
    space: &DynamicFusionMapSpace,
    spectrum: &[SectorSpectrum<V>],
    to_scalar: &dyn Fn(V) -> D,
) -> Result<Vec<D>, OperationError>
where
    D: FactorScalar,
    V: Copy,
{
    let spectrum_by_sector: FxHashMap<SectorId, &SectorSpectrum<V>> =
        spectrum.iter().map(|entry| (entry.sector, entry)).collect();
    let len = space.required_len();
    let mut data = vec![D::zero(); len];
    let structure = Arc::clone(space.structure());
    for index in 0..structure.block_count() {
        let block = structure
            .block(index)
            .map_err(OperationError::from_core_preserving_context)?;
        let BlockKey::FusionTree(tree) = block.key() else {
            continue;
        };
        let sector = tree.codomain_tree().coupled();
        let Some(&entry) = spectrum_by_sector.get(&sector) else {
            continue;
        };
        let strides = block.strides();
        let offset = block.offset();
        let count = block.shape()[0].min(block.shape()[1]);
        copy_mapped_to_strided_diagonal(
            &mut data,
            offset,
            strides[0] + strides[1],
            spectrum_values(entry, count)?,
            to_scalar,
        );
    }
    Ok(data)
}

/// `entry`'s values, one per index of the bond axis of degeneracy
/// `degeneracy` they fill or scale.
///
/// # Errors
///
/// [`OperationError::Internal`] when the lengths differ: the facade only
/// pairs a spectrum with the bond it was built on or admitted against.
fn spectrum_values<V>(
    entry: &SectorSpectrum<V>,
    degeneracy: usize,
) -> Result<&[V], OperationError> {
    if entry.values.len() != degeneracy {
        return Err(OperationError::Internal {
            message: "spectrum length differs from its bond degeneracy",
        });
    }
    Ok(&entry.values)
}

/// Scales one bond axis of `data` (laid out per `space`) by the per-sector
/// `spectrum`, in place — the block-local realization of TensorKit's
/// `DiagonalTensorMap` multiplication. `axis = None` scales each block's
/// trailing axis (`t * D`, `rmul!`, column scaling); `axis = Some(0)` scales
/// the leading axis (`D * t`, `lmul!`, row scaling). Verified twist-free
/// against TK `diagonal.jl`: diagonal multiplication is pure per-block scaling
/// with no braiding or fusion-tree recoupling (`block(D, c)` is a `Diagonal`,
/// so LinearAlgebra dispatches to scaling, not GEMM). A real `spectrum` on a
/// complex `data` promotes each entry the same way (`D::from_real`).
#[cfg(test)]
pub(crate) fn scale_axis_by_spectrum<D>(
    space: &DynamicFusionMapSpace,
    data: &mut [D],
    axis: Option<usize>,
    spectrum: &[SectorSpectrum<D::Real>],
) -> Result<(), OperationError>
where
    D: FactorScalar,
{
    scale_axis_by_spectrum_mapped(space, data, axis, spectrum, |value| {
        D::from_real(value.into())
    })
}

/// Scales one axis of `data` by a per-sector spectrum whose values are mapped
/// to the payload type. Why not convert the spectrum before this call: a
/// complex spectrum cannot pass through the real-only `SectorSpectrum` alias
/// without losing its imaginary component.
pub fn scale_axis_by_spectrum_mapped<D, V>(
    space: &DynamicFusionMapSpace,
    data: &mut [D],
    axis: Option<usize>,
    spectrum: &[SectorSpectrum<V>],
    to_scalar: impl Fn(V) -> D,
) -> Result<(), OperationError>
where
    D: FactorScalar,
    V: Copy,
{
    let spectrum_by_sector: FxHashMap<SectorId, &SectorSpectrum<V>> =
        spectrum.iter().map(|entry| (entry.sector, entry)).collect();
    let nout = space.nout();
    let structure = Arc::clone(space.structure());
    for index in 0..structure.block_count() {
        let block = structure
            .block(index)
            .map_err(OperationError::from_core_preserving_context)?;
        let BlockKey::FusionTree(tree) = block.key() else {
            continue;
        };
        let shape = block.shape();
        if shape.is_empty() {
            continue;
        }
        let strides = block.strides();
        let offset = block.offset();
        let bond_axis = axis.unwrap_or(shape.len() - 1);
        // Index the spectrum by the charge ON THE SCALED LEG — its uncoupled
        // charge in this block's fusion tree — NOT the block's coupled charge.
        // For an SVD/eigh factor's sole bond leg the two coincide, but scaling a
        // general tensor leg (diagonal-aware `contract`) is only correct per
        // leg charge.
        let leg_charge = leg_charge(tree, nout, bond_axis);
        // Absent charge => this leg slice is structurally zero for the spectrum;
        // nothing to scale (as `diagonal_bond_data` skips a sector the spectrum lacks).
        let Some(&entry) = spectrum_by_sector.get(&leg_charge) else {
            continue;
        };
        let values = spectrum_values(entry, shape[bond_axis])?;
        let bond_stride = strides[bond_axis];
        // Walk every combination of the non-bond axes; for each, scale the
        // `bond` entries along `bond_axis` by the spectrum.
        let lead_axes: Vec<usize> = (0..shape.len()).filter(|&a| a != bond_axis).collect();
        let outer: usize = lead_axes.iter().map(|&a| shape[a]).product();
        let mut coord = vec![0usize; lead_axes.len()];
        for _ in 0..outer {
            let mut base = offset;
            for (k, &a) in lead_axes.iter().enumerate() {
                base += coord[k] * strides[a];
            }
            for (j, &value) in values.iter().enumerate() {
                let scale = to_scalar(value);
                let idx = base + j * bond_stride;
                data[idx] = data[idx] * scale;
            }
            for k in (0..coord.len()).rev() {
                coord[k] += 1;
                if coord[k] < shape[lead_axes[k]] {
                    break;
                }
                coord[k] = 0;
            }
        }
    }
    Ok(())
}

/// The uncoupled charge of `tree` on tensor axis `axis`, codomain axes
/// first.
fn leg_charge(tree: &FusionTreePairKey, nout: usize, axis: usize) -> SectorId {
    if axis < nout {
        tree.codomain_tree().uncoupled()[axis]
    } else {
        tree.domain_tree().uncoupled()[axis - nout]
    }
}

/// `dst = beta · dst + alpha · scale_axis(src)`, where `scale_axis` is
/// [`scale_axis_by_spectrum_mapped`] on `src` (laid out per `space`, the
/// layout `dst` shares): TensorKit `mul!(C, A, Diagonal, α, β)` in one pass,
/// without the scaled copy of `src`. Every element of `dst` is written; one
/// [`scale_axis_by_spectrum_mapped`] leaves unscaled is `alpha · src`.
/// `beta == 0` never reads `dst` and `alpha == 0` never reads `src`.
#[allow(clippy::too_many_arguments)]
pub fn axpby_axis_by_spectrum_into<D, V>(
    space: &DynamicFusionMapSpace,
    dst: &mut [D],
    src: &[D],
    axis: Option<usize>,
    spectrum: &[SectorSpectrum<V>],
    to_scalar: impl Fn(V) -> D,
    alpha: D,
    beta: D,
) -> Result<(), OperationError>
where
    D: FactorScalar,
    V: Copy,
{
    if dst.len() != src.len() {
        return Err(OperationError::InvalidArgument {
            message: "scaled-axis axpby source and destination lengths differ",
        });
    }
    if alpha.is_zero() {
        if beta.is_zero() {
            dst.fill(D::zero());
        } else if beta != D::one() {
            for value in dst.iter_mut() {
                *value = beta * *value;
            }
        }
        return Ok(());
    }
    let spectrum_by_sector: FxHashMap<SectorId, &SectorSpectrum<V>> =
        spectrum.iter().map(|entry| (entry.sector, entry)).collect();
    let nout = space.nout();
    let structure = space.structure();
    // One coordinate buffer for every block. Why not a `SmallVec`: this
    // crate does not depend on `smallvec`, and one reused buffer already
    // makes the walk's allocations independent of the block count.
    let mut coord = Vec::new();
    for index in 0..structure.block_count() {
        let block = structure
            .block(index)
            .map_err(OperationError::from_core_preserving_context)?;
        let shape = block.shape();
        let strides = block.strides();
        let scaled = match block.key() {
            BlockKey::FusionTree(tree) if !shape.is_empty() => {
                let bond_axis = axis.unwrap_or(shape.len() - 1);
                spectrum_by_sector
                    .get(&leg_charge(tree, nout, bond_axis))
                    .map(|&entry| spectrum_values(entry, shape[bond_axis]))
                    .transpose()?
                    .map(|values| (bond_axis, values))
            }
            _ => None,
        };
        coord.clear();
        coord.resize(shape.len(), 0usize);
        let count: usize = shape.iter().product();
        for _ in 0..count {
            let idx = block.offset()
                + coord
                    .iter()
                    .zip(strides)
                    .map(|(&c, &stride)| c * stride)
                    .sum::<usize>();
            let mut value = src[idx];
            if let Some((bond_axis, values)) = scaled {
                value = value * to_scalar(values[coord[bond_axis]]);
            }
            dst[idx] = if beta.is_zero() {
                alpha * value
            } else {
                beta * dst[idx] + alpha * value
            };
            for k in (0..coord.len()).rev() {
                coord[k] += 1;
                if coord[k] < shape[k] {
                    break;
                }
                coord[k] = 0;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
/// All singular values per coupled sector, descending (MatrixAlgebraKit
/// `svd_vals`). Runs the dense SVD per sector through the executor and keeps
/// only the spectra.
pub(crate) fn svd_vals<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundTensorMapRef<'_, R, D>,
) -> Result<Vec<SectorSpectrum<D::Real>>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    svd_vals_dyn(engine, dense, &input.dynamic())
}

/// Dynamic-rank `svd_vals`: the dense stage, the same in every fusion mode.
pub(crate) fn svd_vals_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<Vec<SectorSpectrum<D::Real>>, OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    let space = input.space().space();
    // Values-only: per coupled sector call the no-vector SVD (`svd_vals`,
    // LAPACK `job='N'`) and keep the spectrum. Unlike `svd_compact_dyn` this
    // never builds the U/Vt spaces, allocates the factor buffers, gauge-fixes,
    // or scatters blocks into the fusion-tree layout — all of which
    // `svd_compact_dyn(..).map(|svd| svd.singular_values)` would compute then
    // throw away. Valid no-vector and full-factor drivers can differ in the last
    // bits, so comparisons use dtype-appropriate tolerances.
    let matricizations = input_matricizations(space.structure(), input.data(), space.nout())?;
    svd_vals_spectra(engine, dense, &matricizations)
}

/// Singular values of every coupled-sector matrix through one no-vector SVD
/// batch, truncated to the sector rank.
pub(super) fn svd_vals_spectra<E, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    matrices: &(impl SectorMatrices<D> + ?Sized),
) -> Result<Vec<SectorSpectrum<D::Real>>, OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    let (sectors, blocks) = sector_blocks(matrices)?;
    let mut layouts = Vec::new();
    let inputs = col_major_reads(&blocks, &mut layouts)?;
    let mut singular_values = Vec::with_capacity(blocks.len());
    factorize_batch_staged(
        engine,
        dense,
        DenseFactorization::SvdVals,
        &inputs,
        |index, outcome| {
            let s_tensor = single_output(outcome, "svd_vals")?;
            let (_, rows, cols) = blocks[index];
            let mut s = <D::Real as DenseIo>::dense_into_vec(DENSE_IO, s_tensor)
                .map_err(OperationError::Dense)?;
            s.truncate(rows.min(cols));
            singular_values.push(SectorSpectrum {
                sector: sectors[index],
                values: s,
            });
            Ok(())
        },
    )?;
    Ok(singular_values)
}

/// Singular values of a compact diagonal: MAK `svd_vals!(::DiagonalAlgorithm)`
/// (`abs` then a descending sort), per coupled sector.
fn svd_vals_diagonal<A, R, D>(
    authority: &A,
    space: &BoundDynamicFusionMapSpace<R>,
    spectrum: &[SectorSpectrum<D>],
) -> Result<Vec<SectorSpectrum<D::Real>>, A::Error>
where
    A: FactorSpaceAuthority<R>,
    A::Error: From<OperationError>,
    D: FactorScalar,
{
    let bond = diagonal_bond(authority, space, spectrum, FactorFamily::Svd)?;
    let mut values = Vec::with_capacity(bond.len());
    for region in bond.iter() {
        let mut sorted: Vec<D::Real> = bond
            .entry(region)
            .values
            .iter()
            .map(|&value| D::Real::from_real(value.widen_complex().norm()))
            .collect();
        sorted.sort_unstable_by(|a, b| real_total_cmp(b, a));
        values.push(SectorSpectrum {
            sector: region.coupled(),
            values: sorted,
        });
    }
    Ok(values)
}

impl<R, D: FactorScalar> FactorOp<R, D> for op::SvdVals {
    type Output = Vec<SectorSpectrum<D::Real>>;
}

/// Singular values, descending per coupled sector. A compact diagonal is
/// read directly; only dense storage leases an executor. The facade reads a
/// lazy adjoint's parent as dense storage (the values are invariant).
impl<R, D: FactorScalar> Run<R, D> for op::SvdVals {
    fn run<M, L>(
        self,
        _: Token,
        engine: &mut dyn Engine,
        lease: L,
        source: FactorSource<'_, R, D>,
    ) -> Result<<Self as FactorOp<R, D>>::Output, M::Error>
    where
        M: FactorMode<R>,
        L: ExecutorLease,
    {
        factor_from_source(
            engine,
            lease,
            source,
            Some(FactorFamily::Svd),
            |space, spectrum| svd_vals_diagonal(&M::authority(space), space, spectrum),
            |engine, dense, input| Ok(svd_vals_dyn(engine, dense, input)?),
            no_adjoint(),
        )
    }
}

#[cfg(test)]
/// Compact (untruncated) fusion-tensor SVD through the device boundary.
pub(crate) fn svd_compact<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundTensorMapRef<'_, R, D>,
) -> Result<SvdCompact<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let out = svd_compact_dyn(engine, dense, &input.dynamic())?;
    Ok(SvdCompact {
        u: typed_from_bound_factor(out.u)?,
        s: typed_from_bound_factor(out.s)?,
        vh: typed_from_bound_factor(out.vh)?,
        singular_values: out.singular_values,
    })
}

/// The compact-SVD factors without materializing the diagonal `S`:
/// `(U, Vh, spectrum)`. The shared core of every SVD entry point; polar and
/// the matrix-function paths scale by the spectrum directly (TensorKit
/// `DiagonalTensorMap` `rmul!`) and never build `S`.
pub type SvdFactorsDyn<R, D> = (
    BoundDynFactor<R, D>,
    BoundDynFactor<R, D>,
    Vec<SectorSpectrum<<D as FactorScalar>::Real>>,
);

/// Compact diagonal input, MAK `svd_full!(::DiagonalAlgorithm)`: sort each
/// sector's magnitudes and write the permutation/phase factors directly into
/// the dense factor layout. Compact and full SVD coincide on a diagonal.
pub(crate) fn svd_compact_diagonal_factors_dyn<R, D>(
    authority: &BoundDynamicFusionMapSpace<R>,
    spectrum: &[SectorSpectrum<D>],
) -> Result<SvdFactorsDyn<R, D>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let bond = diagonal_bond(
        &MfAuthority(authority),
        authority,
        spectrum,
        FactorFamily::Svd,
    )?;
    let authority = bond.space();
    let plan = compact_factor_plan(authority)?;
    let (u_data, vh_data, singular_values) = compact_diagonal_svd_factor_data(
        &plan.routes,
        plan.left_regions.len(),
        plan.right_regions.len(),
        plan.left_layout.required_len(),
        plan.right_layout.required_len(),
        &bond.by_sector,
    )?;
    let u = BoundDynFactor::from_bound(
        plan.left_space(authority)?,
        u_data,
        authority.space().nout(),
        1,
    )?;
    let vh = BoundDynFactor::from_bound(
        plan.right_space(authority)?,
        vh_data,
        1,
        authority.space().nin(),
    )?;
    Ok((u, vh, singular_values))
}

#[expect(clippy::type_complexity)]
fn compact_diagonal_svd_factor_data<D: FactorScalar>(
    routes: &[CompactFactorRoute],
    left_region_count: usize,
    right_region_count: usize,
    left_len: usize,
    right_len: usize,
    by_sector: &FxHashMap<SectorId, &SectorSpectrum<D>>,
) -> Result<(Vec<D>, Vec<D>, Vec<SectorSpectrum<D::Real>>), OperationError> {
    if by_sector.len() != routes.len() {
        return Err(OperationError::InvalidArgument {
            message: "compact diagonal spectrum does not match source sectors",
        });
    }
    let mut u_regions = vec![None; left_region_count];
    let mut vh_regions = vec![None; right_region_count];
    let mut singular_values = Vec::with_capacity(routes.len());
    for route in routes {
        let entry = by_sector
            .get(&route.sector)
            .ok_or(OperationError::InvalidArgument {
                message: "compact diagonal spectrum is missing a source sector",
            })?;
        let k = route.rank;
        if entry.values.len() != k {
            return Err(OperationError::InvalidArgument {
                message: "compact diagonal spectrum length does not match source region",
            });
        }
        let (u, vh, values) = compact_diagonal_svd_sector(&entry.values);
        if let (Some(left), Some(right)) = (route.left_region, route.right_region) {
            u_regions[left] = Some(u);
            vh_regions[right] = Some(vh);
        }
        singular_values.push(SectorSpectrum {
            sector: route.sector,
            values,
        });
    }
    let u_data = concat_compact_svd_factor_regions(u_regions, left_len);
    let vh_data = concat_compact_svd_factor_regions(vh_regions, right_len);
    Ok((u_data, vh_data, singular_values))
}

fn compact_diagonal_svd_sector<D: FactorScalar>(values: &[D]) -> (Vec<D>, Vec<D>, Vec<D::Real>) {
    let k = values.len();
    let mut order = values
        .iter()
        .enumerate()
        .map(|(index, &value)| (index, value.widen_complex().norm()))
        .collect::<Vec<_>>();
    // MAK `sortperm(Ad; by = abs, rev = true)`, stable.
    order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut u = vec![D::zero(); k * k];
    let mut vh = vec![D::zero(); k * k];
    for (column, &(source, _)) in order.iter().enumerate() {
        u[source + column * k] = D::from_real(1.0);
        vh[column + source * k] = diagonal_phase_magnitude(values[source]).0;
    }
    (
        u,
        vh,
        order
            .into_iter()
            .map(|(_, magnitude)| D::Real::from_real(magnitude))
            .collect(),
    )
}

/// Checked-provider diagonal SVD factors, MAK `svd_full!(::DiagonalAlgorithm)`;
/// outputs use the usual checked factor builder.
pub(super) fn svd_compact_diagonal_factors_dyn_checked_generic<R, D>(
    authority: &BoundDynamicFusionMapSpace<R>,
    spectrum: &[SectorSpectrum<D>],
) -> Result<CheckedCompactSvdFactorsWithSpectrum<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    let bond = diagonal_bond(
        &CheckedAuthority(authority.provider_arc()),
        authority,
        spectrum,
        FactorFamily::Svd,
    )?;
    let authority = bond.space();
    let source = authority.space();
    let source_regions = &bond.regions;
    let mut pairs = Vec::with_capacity(source_regions.len());
    let mut singular_values = Vec::with_capacity(source_regions.len());
    for region in source_regions.iter() {
        let entry = bond.entry(region);
        let (left, right, values) = compact_diagonal_svd_sector(&entry.values);
        pairs.push(FactorPair {
            sector: region.coupled(),
            kept: region.rows(),
            left,
            left_rows: region.rows(),
            right,
            right_leading: region.rows(),
        });
        singular_values.push(SectorSpectrum {
            sector: region.coupled(),
            values,
        });
    }
    if factor_bond_is_input_bond(source, || {
        SectorLeg::new(pairs.iter().map(|pair| (pair.sector, pair.kept)), false)
    }) {
        let (left, right): (Vec<_>, Vec<_>) = pairs
            .into_iter()
            .map(|pair| (pair.left, pair.right))
            .unzip();
        let u = factor_on_input_space(authority, source_regions, left)?;
        let vh = factor_on_input_space(authority, source_regions, right)?;
        return Ok((u, vh, singular_values));
    }
    let (u, vh) = build_left_right_bound_pair_generic_checked(
        authority.provider_arc(),
        source.homspace(),
        source_regions,
        pairs,
    )?;
    Ok((u, vh, singular_values))
}

pub(crate) fn svd_compact_factors_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFactorsDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    svd_compact_factors_dyn_placed(engine, dense, input, FactorPlacement::AsComputed)
}

/// Compact SVD factors for the logical adjoint without constructing its input:
/// if `A = U S Vh`, returns `(V, Uh, spectrum)` with the phase gauge applied
/// to the final left factor `V`.
pub(crate) fn svd_compact_adjoint_factors_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFactorsDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    svd_compact_factors_dyn_placed(engine, dense, input, FactorPlacement::Adjoint)
}

/// One sector of [`compact_svd_sectors_staged`]: its gauged factors, in
/// place in the batch's storage at `u_range`/`vt_range` (the whole
/// per-sector factor under [`SvdStorage::PerSector`]), and its spectrum.
pub(super) struct CompactSvdSector<'s, D: FactorScalar> {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) rank: usize,
    pub(super) u: &'s mut [D],
    pub(super) u_range: std::ops::Range<usize>,
    pub(super) singular_values: Vec<D::Real>,
    pub(super) vt: &'s mut [D],
    pub(super) vt_range: std::ops::Range<usize>,
}

/// Where [`compact_svd_sectors_staged`] keeps the solved factors.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SvdStorage {
    /// One packed transient per factor, written by the destination batch in
    /// the given gauge: for a caller that scatters or publishes the factors,
    /// where it replaces the per-sector owners and their copy.
    Packed(FactorGauge),
    /// The owned batch's per-sector factors, as the executor publishes
    /// them, in the solver's gauge: for a gauge-invariant caller that only
    /// reads the factors in place. Why not
    /// packed there: the transient must be zero-initialized before the
    /// destination entry overwrites it, a serial pass the owned batch's
    /// provider-published outputs do not pay and that such a caller never
    /// recovers (TensorKit's `pinv` likewise solves each block into its own
    /// temporaries).
    PerSector,
}

/// The factors [`compact_svd_sectors_staged`] solved, in sector order.
pub(super) enum StagedSvdFactors<D> {
    /// Every sector's `u` and `vt` concatenated.
    Packed { u: Vec<D>, vt: Vec<D> },
    /// Each sector's own `(u, vt)`; empty for a zero-rank sector.
    PerSector(Vec<(Vec<D>, Vec<D>)>),
}

impl<D> StagedSvdFactors<D> {
    /// Sector `position`'s `(u, vt)`, at `u_range`/`vt_range` of the
    /// packed transient.
    pub(super) fn sector_mut(
        &mut self,
        position: usize,
        u_range: std::ops::Range<usize>,
        vt_range: std::ops::Range<usize>,
    ) -> (&mut [D], &mut [D]) {
        match self {
            Self::Packed { u, vt } => (&mut u[u_range], &mut vt[vt_range]),
            Self::PerSector(sectors) => {
                let (u, vt) = &mut sectors[position];
                (u, vt)
            }
        }
    }
}

/// Compact SVDs of the column-major sectors `blocks` (`(data, rows, cols)`)
/// as one executor batch, the factors kept (and gauged) as `storage` says:
/// `stage` receives every sector in sector order, and a zero-rank sector as an empty
/// sector that makes no dense call. Each zero-rank sector is staged as soon
/// as every sector before it has been, so a per-matrix executor sees the
/// same call sequence as a sector loop. Either failure of a sector stops the
/// batch. `observe` sees each solved sector's gauged `u` and `vt`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compact_svd_sectors_staged<E, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    blocks: &[(&[D], usize, usize)],
    storage: SvdStorage,
    mut observe: impl FnMut(&[D], &[D]),
    mut stage: impl FnMut(usize, CompactSvdSector<'_, D>) -> Result<(), OperationError>,
) -> Result<StagedSvdFactors<D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    let rank_of = |position: usize| blocks[position].1.min(blocks[position].2);
    let u_ranges = packed_ranges((0..blocks.len()).map(|p| blocks[p].1 * rank_of(p)));
    let vt_ranges = packed_ranges((0..blocks.len()).map(|p| rank_of(p) * blocks[p].2));
    let empty = |position: usize| CompactSvdSector {
        rows: blocks[position].1,
        cols: blocks[position].2,
        rank: 0,
        u: &mut [],
        u_range: u_ranges[position].clone(),
        singular_values: Vec::new(),
        vt: &mut [],
        vt_range: vt_ranges[position].clone(),
    };
    let solved = (0..blocks.len())
        .filter(|&position| rank_of(position) != 0)
        .collect::<Vec<_>>();
    let solved_blocks = solved.iter().map(|&p| blocks[p]).collect::<Vec<_>>();
    let mut layouts = Vec::new();
    let inputs = col_major_reads(&solved_blocks, &mut layouts)?;
    let mut next = 0;
    while next < blocks.len() && rank_of(next) == 0 {
        stage(next, empty(next))?;
        next += 1;
    }
    // One solved sector, gauged and staged, then the zero-rank sectors after
    // it.
    let mut deliver = |position: usize,
                       u: &mut [D],
                       singular_values: Vec<D::Real>,
                       vt: &mut [D],
                       ranges: [std::ops::Range<usize>; 2]|
     -> Result<(), OperationError> {
        let (_, rows, cols) = blocks[position];
        let rank = rows.min(cols);
        observe(u, vt);
        let [u_range, vt_range] = ranges;
        stage(
            position,
            CompactSvdSector {
                rows,
                cols,
                rank,
                u,
                u_range,
                singular_values,
                vt,
                vt_range,
            },
        )?;
        next = position + 1;
        while next < blocks.len() && rank_of(next) == 0 {
            stage(next, empty(next))?;
            next += 1;
        }
        Ok(())
    };
    let gauge = match storage {
        SvdStorage::Packed(gauge) => gauge,
        SvdStorage::PerSector => {
            let mut sectors = (0..blocks.len())
                .map(|_| (Vec::new(), Vec::new()))
                .collect::<Vec<_>>();
            if !inputs.is_empty() {
                factorize_batch_staged(
                    engine,
                    dense,
                    DenseFactorization::Svd,
                    &inputs,
                    |index, outcome| {
                        let position = solved[index];
                        let (_, rows, cols) = blocks[position];
                        let (mut u, singular_values, mut vt) = compact_svd_outputs(
                            outcome.map_err(OperationError::Dense)?,
                            rows,
                            cols,
                        )?;
                        let ranges = [0..u.len(), 0..vt.len()];
                        deliver(position, &mut u, singular_values, &mut vt, ranges)?;
                        sectors[position] = (u, vt);
                        Ok(())
                    },
                )?;
            }
            return Ok(StagedSvdFactors::PerSector(sectors));
        }
    };
    let s_ranges = packed_ranges((0..blocks.len()).map(rank_of));
    let end = |ranges: &[std::ops::Range<usize>]| ranges.last().map_or(0, |range| range.end);
    // Why allocator zeroing rather than uninitialized outputs: see
    // `exp_by_sector_dyn_into`.
    let mut u = zeroed_payload::<D>(end(&u_ranges));
    let mut vt = zeroed_payload::<D>(end(&vt_ranges));
    let mut s = vec![D::Real::zero(); end(&s_ranges)];
    let dest_layouts = solved_blocks
        .iter()
        .map(|&(_, rows, cols)| {
            let rank = rows.min(cols);
            [
                matrix_layout(rows, rank),
                vector_layout(rank),
                matrix_layout(rank, cols),
            ]
        })
        .collect::<Vec<DestLayouts>>();
    {
        let mut u_slices = split_ranges(&mut u, &u_ranges)?;
        let mut vt_slices = split_ranges(&mut vt, &vt_ranges)?;
        let mut s_slices = split_ranges(&mut s, &s_ranges)?;
        let mut dests = solved
            .iter()
            .zip(&dest_layouts)
            .map(|(&position, layout)| {
                Ok(FactorDest::new(
                    [
                        Some(dest_write(
                            std::mem::take(&mut u_slices[position]),
                            &layout[0],
                        )?),
                        Some(dest_write(
                            std::mem::take(&mut s_slices[position]),
                            &layout[1],
                        )?),
                        Some(dest_write(
                            std::mem::take(&mut vt_slices[position]),
                            &layout[2],
                        )?),
                    ],
                    FactorPlacement::AsComputed,
                )
                .with_gauge(gauge))
            })
            .collect::<Result<Vec<_>, OperationError>>()?;
        if !inputs.is_empty() {
            factorize_batch_into_staged(
                engine,
                dense,
                DenseFactorization::Svd,
                &inputs,
                &mut dests,
                |index, dest, outcome| {
                    outcome.map_err(|failure| OperationError::Dense(failure.into_error()))?;
                    let position = solved[index];
                    let [u, s, vt] = dest.outputs_mut();
                    let (u, vt) = (
                        dest_data::<D>(u, "svd_into")?,
                        dest_data::<D>(vt, "svd_into")?,
                    );
                    let singular_values = dest_data::<D::Real>(s, "svd_into")?.to_vec();
                    let ranges = [u_ranges[position].clone(), vt_ranges[position].clone()];
                    deliver(position, u, singular_values, vt, ranges)
                },
            )?;
        }
    }
    Ok(StagedSvdFactors::Packed { u, vt })
}

fn svd_compact_factors_dyn_placed<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    placement: FactorPlacement,
) -> Result<SvdFactorsDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let space = input.space().space();
    let plan = compact_factor_plan(input.space())?;
    let adjoint_spaces = if placement == FactorPlacement::Adjoint {
        let adjoint_hom = symtn_tensors::FusionOperand::adjoint(space).logical_homspace();
        let bond = compact_bond_leg(&plan.source_regions);
        Some((
            build_bound_factor_space(input.space(), adjoint_hom, bond.clone(), FactorSide::Left)?,
            build_bound_factor_space(input.space(), adjoint_hom, bond, FactorSide::Right)?,
        ))
    } else {
        None
    };
    svd_compact_direct_regions(engine, dense, input, &plan, placement, adjoint_spaces)
}

/// Compact SVD into final factor regions: each sector's outcome, gauge and
/// spectrum are checked before staging the next sector. One scope spans the
/// batch; its refusal takes precedence over the first failing sector's error.
pub(super) fn svd_compact_direct_regions<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    plan: &CompactFactorPlan,
    placement: FactorPlacement,
    adjoint_spaces: Option<(BoundDynamicFusionMapSpace<R>, BoundDynamicFusionMapSpace<R>)>,
) -> Result<SvdFactorsDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: FusionRule,
    D: FactorScalar,
{
    let space = input.space().space();
    debug_assert_eq!(plan.source_layout, input.space().validated_layout());
    let (left_space, right_space) = match adjoint_spaces {
        Some(spaces) => spaces,
        None => (
            plan.left_space(input.space())?,
            plan.right_space(input.space())?,
        ),
    };
    // The adjoint's own factor regions, per route. Why an internal error,
    // not a by-tree scatter: the adjoint's factors are canonical over the
    // parent's sides swapped, so each lists the parent's trees of that side
    // in the parent's order, and every sector has a nonzero rank (a leg keeps
    // no zero-degeneracy sector), so each route's adjoint factors are one
    // contiguous region.
    let adjoint_regions = if placement == FactorPlacement::Adjoint {
        let left = input_regions(left_space.space().structure(), left_space.space().nout())?;
        let right = input_regions(right_space.space().structure(), right_space.space().nout())?;
        let left_by_sector = SectorRegionIndex::new(&left)?;
        let right_by_sector = SectorRegionIndex::new(&right)?;
        let mut routes = Vec::with_capacity(plan.routes.len());
        for route in &plan.routes {
            let source = &plan.source_regions[route.source_region];
            let pair = left_by_sector
                .get(route.sector)
                .zip(right_by_sector.get(route.sector))
                .filter(|&(li, ri)| {
                    left[li].row_trees() == source.col_trees()
                        && right[ri].col_trees() == source.row_trees()
                        && left[li].rows() == source.cols()
                        && right[ri].cols() == source.rows()
                });
            debug_assert!(
                pair.is_some(),
                "adjoint factor regions do not transpose the source"
            );
            let (li, ri) = pair.ok_or(OperationError::Internal {
                message: "adjoint SVD factor trees do not transpose the source",
            })?;
            routes.push((left[li].range(), right[ri].range()));
        }
        Some(routes)
    } else {
        None
    };
    let (u_data, vh_data, singular_values) = svd_compact_regions_placed(
        engine,
        dense,
        input.data(),
        plan,
        placement,
        adjoint_regions.as_deref(),
        [
            left_space.space().required_len(),
            right_space.space().required_len(),
        ],
    )?;
    let u = BoundDynFactor::from_bound(
        left_space,
        u_data,
        match placement {
            FactorPlacement::AsComputed => space.nout(),
            FactorPlacement::Adjoint => space.nin(),
        },
        1,
    )?;
    let vh = BoundDynFactor::from_bound(
        right_space,
        vh_data,
        1,
        match placement {
            FactorPlacement::AsComputed => space.nin(),
            FactorPlacement::Adjoint => space.nout(),
        },
    )?;
    Ok((u, vh, singular_values))
}

/// The compute step of compact SVD on direct regions: every nonzero-rank
/// route of `plan` from `data` into fresh `u` and `vh` buffers of
/// [`CompactFactorPlan::left_len`] and [`CompactFactorPlan::right_len`],
/// each factor written at its region, with the singular values per route.
///
/// The one Host body of a whole payload (the plan itself) and of a part of a
/// mixed-residency payload ([`CompactFactorPlan::restrict`]); publishing is
/// the caller's.
#[allow(clippy::type_complexity)]
pub fn svd_compact_regions<E, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    data: &[D],
    plan: &CompactFactorPlan,
) -> Result<(Vec<D>, Vec<D>, Vec<SectorSpectrum<D::Real>>), OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    svd_compact_regions_placed(
        engine,
        dense,
        data,
        plan,
        FactorPlacement::AsComputed,
        None,
        [plan.left_len(), plan.right_len()],
    )
}

/// [`svd_compact_regions`] as computed or as the adjoint problem's factors,
/// landing in `adjoint_regions` (per route) for the latter.
#[allow(clippy::type_complexity)]
fn svd_compact_regions_placed<E, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    data: &[D],
    plan: &CompactFactorPlan,
    placement: FactorPlacement,
    adjoint_regions: Option<&[(std::ops::Range<usize>, std::ops::Range<usize>)]>,
    [u_len, vh_len]: [usize; 2],
) -> Result<(Vec<D>, Vec<D>, Vec<SectorSpectrum<D::Real>>), OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    // A zero-rank route is not solved; its spectrum stays empty.
    let mut singular_values = plan
        .routes
        .iter()
        .map(|route| SectorSpectrum {
            sector: route.sector,
            values: Vec::new(),
        })
        .collect::<Vec<_>>();
    // A route's position is its `source_region` ([`CompactFactorPlan::routes`]).
    let solved = plan.executed_routes().collect::<Vec<_>>();
    let blocks = solved
        .iter()
        .map(|(route, _, _)| plan.source_block(data, route))
        .collect::<Result<Vec<_>, OperationError>>()?;
    let mut u_data = zeroed_payload::<D>(u_len);
    let mut vh_data = zeroed_payload::<D>(vh_len);

    // Where each solved route's factors land: the final regions, as computed
    // or as the adjoint problem's factors in the adjoint's regions.
    let (u_ranges, vh_ranges) = match adjoint_regions {
        None => (
            solved
                .iter()
                .map(|&(_, left, _)| plan.left_regions[left].range())
                .collect::<Vec<_>>(),
            solved
                .iter()
                .map(|&(_, _, right)| plan.right_regions[right].range())
                .collect::<Vec<_>>(),
        ),
        Some(routes) => (
            solved
                .iter()
                .map(|(route, _, _)| routes[route.source_region].0.clone())
                .collect(),
            solved
                .iter()
                .map(|(route, _, _)| routes[route.source_region].1.clone())
                .collect(),
        ),
    };
    let end = |ranges: &[std::ops::Range<usize>]| ranges.last().map_or(0, |range| range.end);
    let s_ranges = packed_ranges(blocks.iter().map(|&(_, rows, cols)| rows.min(cols)));
    let mut s_data = vec![D::Real::zero(); end(&s_ranges)];
    let layouts = blocks
        .iter()
        .map(|&(_, rows, cols)| {
            let rank = rows.min(cols);
            match placement {
                FactorPlacement::Adjoint => [
                    matrix_layout(cols, rank),
                    vector_layout(rank),
                    matrix_layout(rank, rows),
                ],
                _ => [
                    matrix_layout(rows, rank),
                    vector_layout(rank),
                    matrix_layout(rank, cols),
                ],
            }
        })
        .collect::<Vec<DestLayouts>>();
    {
        let u_slices = split_ranges(&mut u_data, &u_ranges)?;
        let vh_slices = split_ranges(&mut vh_data, &vh_ranges)?;
        let s_slices = split_ranges(&mut s_data, &s_ranges)?;
        let mut dests = u_slices
            .into_iter()
            .zip(s_slices)
            .zip(vh_slices)
            .zip(&layouts)
            .map(|(((u, s), vh), layout)| {
                Ok(FactorDest::new(
                    [
                        Some(dest_write(u, &layout[0])?),
                        Some(dest_write(s, &layout[1])?),
                        Some(dest_write(vh, &layout[2])?),
                    ],
                    placement,
                )
                // The adjoint's `u` columns are the conjugated parent `Vh`
                // rows, so its left gauge is the parent-row gauge.
                .with_gauge(FactorGauge::LargestInLeft))
            })
            .collect::<Result<Vec<_>, OperationError>>()?;
        let mut layouts = Vec::new();
        let inputs = col_major_reads(&blocks, &mut layouts)?;
        in_linalg_scope(engine, dense, |dense, engine| {
            factorize_batch_into_staged(
                engine,
                dense,
                DenseFactorization::Svd,
                &inputs,
                &mut dests,
                |index, dest, outcome| {
                    outcome.map_err(|failure| OperationError::Dense(failure.into_error()))?;
                    let [_, s, _] = dest.outputs_mut();
                    singular_values[solved[index].0.source_region].values =
                        dest_data::<D::Real>(s, "svd_into")?.to_vec();
                    Ok(())
                },
            )
        })?;
    }
    Ok((u_data, vh_data, singular_values))
}

#[cfg(test)]
/// Dynamic-rank [`svd_compact`]: the [`svd_compact_factors_dyn`] core plus the
/// diagonal `S` materialized as a `bond <- bond` tensor.
pub(crate) fn svd_compact_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdCompactDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let (u, vh, singular_values) = svd_compact_factors_dyn(engine, dense, input)?;
    let s = diagonal_bond_svd_factor(input.space(), &singular_values, &|value| value)?;
    Ok(SvdCompactDyn {
        u,
        s,
        vh,
        singular_values,
    })
}

/// Host-side truncation decision over the spectra of a bond factorization:
/// the selection magnitude is `|value|`, each `spectra` entry is in the
/// factorization's stored order (any order), and the kept set is a per-sector
/// mask over those stored positions (TensorKit's `findtruncated`).
///
/// The mode `M` supplies the `dim(c)` weight (exact `try_dim_scalar` on the
/// checked tier). The rule identity and sector order are arguments
/// because the multiplicity-free and checked providers expose them through
/// different traits (`FusionRule` and `CheckedGenericFusion`).
///
/// `values` of a spectrum holds the values of `members >= 1` members one after
/// another, as many of each; a single tensor is one member.
///
/// Public and `doc(hidden)` only because the typed facade's
/// `GradedSpace::find_truncated`, in the `symtn` crate, is its caller; it is
/// not an API of its own.
#[doc(hidden)]
pub fn decide_bond_truncation<M, R, V>(
    rule: &R,
    spectra: &[SectorSpectrum<V>],
    members: usize,
    truncation: &Truncation,
    rule_identity: &RuleIdentity,
    sector_order_key: impl Fn(SectorId) -> SectorOrderKey,
) -> Result<BondTruncation, M::Error>
where
    M: RigidCoefficientAlgebra<R>,
    V: SpectrumMagnitude,
{
    let magnitudes: Vec<Vec<f64>> = spectra
        .iter()
        .map(|entry| entry.values.iter().map(|value| value.magnitude()).collect())
        .collect();
    let mut weighted = Vec::with_capacity(spectra.len());
    for (entry, values) in spectra.iter().zip(&magnitudes) {
        weighted.push(WeightedSpectrum {
            sector: entry.sector,
            weight: M::dim(rule, entry.sector)?,
            values,
        });
    }
    let mut own = Vec::with_capacity(members);
    let mut errors = Vec::with_capacity(members);
    for member in 0..members {
        read_member(&mut weighted, &magnitudes, member, members);
        let decision = select_truncation(&weighted, truncation, rule_identity, &sector_order_key)
            .map_err(|error| M::Error::from(OperationError::from(error)))?;
        own.push(decision.kept);
        errors.push(decision.error);
    }
    // The mask of a single member is the union.
    let mut kept = match members {
        1 => own.swap_remove(0),
        _ => own[0].clone(),
    };
    for own in &own {
        for (kept, own) in kept.iter_mut().flatten().zip(own.iter().flatten()) {
            *kept |= own;
        }
    }
    for (member, (own, error)) in own.iter().zip(&mut errors).enumerate() {
        if *own != kept {
            read_member(&mut weighted, &magnitudes, member, members);
            *error = discarded_weight(&weighted, &kept, &sector_order_key);
        }
    }
    Ok(BondTruncation {
        kept,
        members: own,
        errors,
    })
}

/// Points `weighted` at the values of `member`, one of `members`.
fn read_member<'a>(
    weighted: &mut [WeightedSpectrum<'a>],
    magnitudes: &'a [Vec<f64>],
    member: usize,
    members: usize,
) {
    for (entry, values) in weighted.iter_mut().zip(magnitudes) {
        let len = values.len() / members;
        entry.values = &values[member * len..][..len];
    }
}

/// The truncation of one bond that every member of a stack has, with one
/// mask over the stored values per sector (see
/// [`TruncationDecision::kept`](crate::TruncationDecision)).
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct BondTruncation {
    /// The states that at least one member keeps when it is decided alone.
    pub kept: Vec<Vec<bool>>,
    /// The states each member keeps when it is decided alone. Empty for a
    /// single member, whose states are `kept`.
    pub members: Vec<Vec<Vec<bool>>>,
    /// Each member's [`TruncationDecision::error`](crate::TruncationDecision)
    /// with the states `kept`.
    pub errors: Vec<f64>,
}

#[cfg(test)]
/// Full fusion-tensor SVD `t = U * S * Vh` (MatrixAlgebraKit `svd_full`):
/// per sector `U` is the square `m x m` unitary, `S` the rectangular
/// `m x n` diagonal, and `Vh` the square `n x n` unitary.
#[derive(Clone, Debug)]
pub(crate) struct SvdFull<R, D: FactorScalar> {
    pub u: BoundTensorMap<R, D>,
    pub s: BoundTensorMap<R, D::Real>,
    pub vh: BoundTensorMap<R, D>,
}

#[cfg(test)]
/// Dynamic-rank [`SvdFull`].
#[derive(Clone, Debug)]
pub(crate) struct SvdFullDyn<R, D: FactorScalar> {
    pub(super) u: BoundDynFactor<R, D>,
    pub(super) s: BoundDynFactor<R, D::Real>,
    pub(super) vh: BoundDynFactor<R, D>,
    pub(super) singular_values: Vec<SectorSpectrum<D::Real>>,
}

/// Numerical full-SVD factors before choosing the storage of `S`.
#[doc(hidden)]
pub struct SvdFullFactorsDyn<R, D: FactorScalar> {
    u: BoundDynFactor<R, D>,
    vh: BoundDynFactor<R, D>,
    singular_values: Vec<SectorSpectrum<D::Real>>,
    row_dimensions: BTreeMap<SectorId, usize>,
    col_dimensions: BTreeMap<SectorId, usize>,
    #[cfg(test)]
    adjoint_space: Option<BoundDynamicFusionMapSpace<R>>,
}

impl<R, D: FactorScalar> SvdFullFactorsDyn<R, D> {
    #[expect(
        clippy::type_complexity,
        reason = "full-SVD factors retain both output bond maps"
    )]
    pub fn into_parts(
        self,
    ) -> (
        BoundDynFactor<R, D>,
        BoundDynFactor<R, D>,
        Vec<SectorSpectrum<D::Real>>,
        BTreeMap<SectorId, usize>,
        BTreeMap<SectorId, usize>,
    ) {
        (
            self.u,
            self.vh,
            self.singular_values,
            self.row_dimensions,
            self.col_dimensions,
        )
    }
}

#[cfg(test)]
impl<R, D: FactorScalar> SvdFullDyn<R, D> {
    pub fn u(&self) -> &BoundDynFactor<R, D> {
        &self.u
    }
    pub fn s(&self) -> &BoundDynFactor<R, D::Real> {
        &self.s
    }
    pub fn vh(&self) -> &BoundDynFactor<R, D> {
        &self.vh
    }
    pub fn singular_values(&self) -> &[SectorSpectrum<D::Real>] {
        &self.singular_values
    }
}

#[cfg(test)]
/// Full fusion-tensor SVD through the device boundary: every sector in one
/// [`DenseFactorization::SvdFull`] batch (see [`full_svd_packed`]). The
/// native provider solves the blocks on its lanes; the basis spanning the
/// null space is not unique and may differ between providers.
pub(crate) fn svd_full<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundTensorMapRef<'_, R, D>,
) -> Result<SvdFull<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let out = svd_full_dyn(engine, dense, &input.dynamic())?;
    Ok(SvdFull {
        u: typed_from_bound_factor(out.u)?,
        s: typed_from_bound_factor(out.s)?,
        vh: typed_from_bound_factor(out.vh)?,
    })
}

#[cfg(test)]
/// Dynamic-rank [`svd_full`].
pub(crate) fn svd_full_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFullDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    svd_full_oriented_dyn(engine, dense, input, FactorPlacement::AsComputed)
}

/// Full-SVD numerical factors without publishing a dense `S` tensor.
pub(crate) fn svd_full_factors_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFullFactorsDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    svd_full_oriented_factors_dyn(engine, dense, input, FactorPlacement::AsComputed)
}

pub(crate) fn svd_full_adjoint_factors_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFullFactorsDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    svd_full_oriented_factors_dyn(engine, dense, input, FactorPlacement::Adjoint)
}

#[cfg(test)]
/// Full SVD factors for the logical adjoint without constructing its input.
pub(crate) fn svd_full_adjoint_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFullDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    svd_full_oriented_dyn(engine, dense, input, FactorPlacement::Adjoint)
}

/// Full SVD of every coupled-sector matrix in one solver-first executor
/// batch ([`DenseFactorization::SvdFull`]), each solved block gauged on
/// its lane ([`FactorGauge::LargestInLeft`]), as square `u` (left) and `vh`
/// (right) factors written once into one buffer per side in matrix order,
/// laid out from the
/// matrix shapes before the dense call, as TensorKit's `svd_full!` writes
/// each block of its preallocated `U`/`Vᴴ` in place; plus each sector's
/// spectrum. Under [`FactorPlacement::Adjoint`] the matrices are the parent
/// blocks `A` of a lazy adjoint `X = A^H`, read in place and placed as the
/// full SVD of `X` (`u = Vh^H`, `vh = U^H`), so no adjoint is staged.
/// Past `min(rows, cols)`, `u`'s columns and `vh`'s rows are any
/// orthonormal basis of the complement, which may differ by executor.
#[allow(clippy::type_complexity)]
fn full_svd_packed<E, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    matrices: &(impl SectorMatrices<D> + ?Sized),
    placement: FactorPlacement,
) -> Result<(PackedFactorPairs<D>, Vec<SectorSpectrum<D::Real>>), OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    let (sectors, blocks) = sector_blocks(matrices)?;
    // `X`'s `(rows, cols)`: an adjoint parent block is `X^H`.
    let left_ranges = packed_ranges(
        blocks
            .iter()
            .map(|block| placed_dims(placement, block).0.pow(2)),
    );
    let right_ranges = packed_ranges(
        blocks
            .iter()
            .map(|block| placed_dims(placement, block).1.pow(2)),
    );
    let s_ranges = packed_ranges(blocks.iter().map(|&(_, rows, cols)| rows.min(cols)));
    let end = |ranges: &[std::ops::Range<usize>]| ranges.last().map_or(0, |range| range.end);
    let mut left = zeroed_payload::<D>(end(&left_ranges));
    let mut right = zeroed_payload::<D>(end(&right_ranges));
    let mut s = vec![D::Real::zero(); end(&s_ranges)];
    let mut read_layouts = Vec::new();
    let inputs = col_major_reads(&blocks, &mut read_layouts)?;
    let layouts = blocks
        .iter()
        .map(|block| {
            let (rows, cols) = placed_dims(placement, block);
            [
                matrix_layout(rows, rows),
                vector_layout(rows.min(cols)),
                matrix_layout(cols, cols),
            ]
        })
        .collect::<Vec<DestLayouts>>();
    let mut singular_values = sectors
        .iter()
        .map(|&sector| SectorSpectrum {
            sector,
            values: Vec::new(),
        })
        .collect::<Vec<_>>();
    {
        let mut dests = split_ranges(&mut left, &left_ranges)?
            .into_iter()
            .zip(split_ranges(&mut s, &s_ranges)?)
            .zip(split_ranges(&mut right, &right_ranges)?)
            .zip(&layouts)
            .map(|(((u, s), vh), layout)| {
                Ok(FactorDest::new(
                    [
                        Some(dest_write(u, &layout[0])?),
                        Some(dest_write(s, &layout[1])?),
                        Some(dest_write(vh, &layout[2])?),
                    ],
                    placement,
                )
                .with_gauge(FactorGauge::LargestInLeft))
            })
            .collect::<Result<Vec<_>, OperationError>>()?;
        factorize_into_solver_first(
            engine,
            dense,
            DenseFactorization::SvdFull,
            &inputs,
            &mut dests,
            |index, dest| {
                let [_, s, _] = dest.outputs_mut();
                singular_values[index].values = dest_data::<D::Real>(s, "svd_into")?.to_vec();
                Ok(())
            },
        )?;
    }
    let pairs = blocks
        .iter()
        .zip(sectors)
        .zip(left_ranges.into_iter().zip(right_ranges))
        .map(|((block, sector), (left, right))| {
            let (rows, cols) = placed_dims(placement, block);
            PackedFactorPair {
                sector,
                kept: rows,
                left,
                left_rows: rows,
                right,
                right_leading: cols,
            }
        })
        .collect();
    Ok((PackedFactorPairs { pairs, left, right }, singular_values))
}

#[cfg(test)]
pub(super) fn svd_full_oriented_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    placement: FactorPlacement,
) -> Result<SvdFullDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let parts = svd_full_oriented_factors_dyn(engine, dense, input, placement)?;
    let authority = parts.adjoint_space.as_ref().unwrap_or(input.space());
    let s = rectangular_diagonal_bond_tensor(
        &MfAuthority(authority),
        &parts.singular_values,
        &parts.row_dimensions,
        &parts.col_dimensions,
    )?;
    Ok(SvdFullDyn {
        u: parts.u,
        s,
        vh: parts.vh,
        singular_values: parts.singular_values,
    })
}

fn svd_full_oriented_factors_dyn<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    placement: FactorPlacement,
) -> Result<SvdFullFactorsDyn<R, D>, OperationError>
where
    E: DenseExecutor + ?Sized,
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
{
    let space = input.space().space();
    let matrices = input_matricizations(space.structure(), input.data(), space.nout())?;
    let authority = MfAuthority(input.space());
    let row_dimensions = authority.coupled_dimensions(space.homspace().codomain())?;
    let col_dimensions = authority.coupled_dimensions(space.homspace().domain())?;
    let (mut pairs, singular_values) = full_svd_packed(engine, dense, &matrices, placement)?;

    let adjoint_space = match placement {
        FactorPlacement::AsComputed => None,
        FactorPlacement::Adjoint => Some(<MultiplicityFreeAdmissionMode as CoefficientAlgebra<
            R,
        >>::adjoint_space(input.space())?),
    };
    let authority = adjoint_space.as_ref().unwrap_or(input.space());
    let homspace = authority.space().homspace();
    let (row_dimensions, col_dimensions) = match placement {
        FactorPlacement::AsComputed => (row_dimensions, col_dimensions),
        FactorPlacement::Adjoint => (col_dimensions, row_dimensions),
    };
    // The left/right bond legs differ in the full SVD (rows vs columns), so
    // build the two factors with separate bond dimensions.
    let (u, vh) = {
        let geometry: &[CoupledSectorRegion] = &matrices.regions;
        {
            let mut publish = |dimensions, side| {
                build_bound_factor_with_placement(
                    authority, homspace, geometry, &mut pairs, dimensions, side, placement,
                )
            };
            Ok::<_, OperationError>((
                publish(&row_dimensions, FactorSide::Left)?,
                publish(&col_dimensions, FactorSide::Right)?,
            ))
        }
    }?;
    Ok(SvdFullFactorsDyn {
        u,
        vh,
        singular_values,
        row_dimensions,
        col_dimensions,
        #[cfg(test)]
        adjoint_space,
    })
}

fn adjoint_square_col_major_in_place<D: FactorScalar>(data: &mut [D], dimension: usize) {
    for column in 0..dimension {
        let diagonal = column * dimension + column;
        data[diagonal] = FactorScalar::adjoint(data[diagonal]);
        for row in 0..column {
            let a = row + dimension * column;
            let b = column + dimension * row;
            let value = data[a];
            data[a] = FactorScalar::adjoint(data[b]);
            data[b] = FactorScalar::adjoint(value);
        }
    }
}

fn adjoint_col_major_in_place<D: FactorScalar>(data: &mut [D], rows: usize, cols: usize) {
    if rows == cols {
        adjoint_square_col_major_in_place(data, rows);
        return;
    }
    if rows <= 1 || cols <= 1 {
        for value in data {
            *value = FactorScalar::adjoint(*value);
        }
        return;
    }
    let mut visited = vec![false; data.len()];
    for start in 0..data.len() {
        if visited[start] {
            continue;
        }
        let mut current = start;
        let mut value = data[current];
        loop {
            let next = current / rows + cols * (current % rows);
            let displaced = data[next];
            data[next] = FactorScalar::adjoint(value);
            visited[current] = true;
            current = next;
            value = displaced;
            if current == start {
                break;
            }
        }
    }
}

/// The space `W_row <- W_col` of the `S` of a full SVD.
fn rectangular_bond_space<A, R>(
    authority: &A,
    row_dimensions: &BTreeMap<SectorId, usize>,
    col_dimensions: &BTreeMap<SectorId, usize>,
) -> Result<BoundDynamicFusionMapSpace<R>, A::Error>
where
    A: FactorSpaceAuthority<R>,
    A::Error: From<A::RootError>,
{
    let row_leg = SectorLeg::new(
        row_dimensions
            .iter()
            .map(|(&sector, &dimension)| (sector, dimension)),
        false,
    );
    let col_leg = SectorLeg::new(
        col_dimensions
            .iter()
            .map(|(&sector, &dimension)| (sector, dimension)),
        false,
    );
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new([row_leg]),
        FusionProductSpace::new([col_leg]),
    );
    Ok(authority.output_space(homspace)?)
}

/// The spaces `[u, vh, s]` of the full SVD of a payload on `space` in fusion
/// mode `M`: the bonds have the codomain's and the domain's coupled-sector
/// dimensions, whichever sectors the payload has a block in.
pub fn full_svd_spaces<M, R>(
    space: &BoundDynamicFusionMapSpace<R>,
) -> Result<[BoundDynamicFusionMapSpace<R>; 3], M::Error>
where
    M: FactorMode<R>,
{
    let homspace = space.space().homspace();
    let authority = M::authority(space);
    let rows = authority.coupled_dimensions(homspace.codomain())?;
    let cols = authority.coupled_dimensions(homspace.domain())?;
    Ok([
        one_sided_factor_space(&authority, homspace, &rows, FactorSide::Left)?,
        one_sided_factor_space(&authority, homspace, &cols, FactorSide::Right)?,
        rectangular_bond_space(&authority, &rows, &cols)?,
    ])
}

/// Rectangular diagonal `W_row <- W_col` bond factor (the `S` of the full
/// SVD): per sector shape `[rows, cols]` with the spectrum on the diagonal.
/// One body for both modes; `authority` owns the output space, so the mode
/// shows only in that space's derivation and in the error type.
#[doc(hidden)]
pub fn rectangular_diagonal_bond_tensor<A, R, D>(
    authority: &A,
    spectra: &[SectorSpectrum<D>],
    row_dimensions: &BTreeMap<SectorId, usize>,
    col_dimensions: &BTreeMap<SectorId, usize>,
) -> Result<BoundDynFactor<R, D>, A::Error>
where
    A: FactorSpaceAuthority<R>,
    A::Error: From<A::RootError>,
    D: FactorScalar,
{
    let space = rectangular_bond_space(authority, row_dimensions, col_dimensions)?;
    let data = diagonal_bond_data(space.space(), spectra, &|value| value)?;
    Ok(BoundDynFactor::from_bound(space, data, 1, 1)?)
}

#[expect(
    clippy::type_complexity,
    reason = "the dense SVD ownership boundary returns its documented U, S, Vt tuple"
)]
pub(super) fn compact_svd_outputs<D: FactorScalar>(
    mut outputs: Vec<DenseTensor>,
    rows: usize,
    cols: usize,
) -> Result<(Vec<D>, Vec<D::Real>, Vec<D>), OperationError> {
    let rank = rows.min(cols);
    if outputs.len() != 3 {
        return Err(OperationError::Dense(arity_mismatch(
            "svd_into",
            3,
            outputs.len(),
        )));
    }
    let u = compact_factor_output_owned::<D>(outputs.remove(0), &[rows, rank], "svd_into")?;
    let singular_values =
        compact_factor_output_owned::<D::Real>(outputs.remove(0), &[rank], "svd_into")?;
    let vt = compact_factor_output_owned::<D>(outputs.remove(0), &[rank, cols], "svd_into")?;
    Ok((u, singular_values, vt))
}

/// The compact diagonal SVD's per-route factors concatenated in region order.
pub(super) fn concat_compact_svd_factor_regions<D>(
    regions: Vec<Option<Vec<D>>>,
    required_len: usize,
) -> Vec<D> {
    #[cfg(test)]
    let first = regions
        .iter()
        .find_map(|region| region.as_ref().map(Vec::as_ptr));
    let output = concat_owned_factor_regions(regions, required_len);
    #[cfg(test)]
    crate::probe::svd_owned_output(
        first.is_some_and(|pointer| std::ptr::eq(pointer, output.as_ptr())),
    );
    output
}

#[cfg(test)]
pub(crate) fn diagonal_bond_svd_factor_generic_checked<R, D, V>(
    source: &BoundDynamicFusionMapSpace<R>,
    spectrum: &[SectorSpectrum<V>],
    to_scalar: &dyn Fn(V) -> D,
) -> Result<BoundDynFactor<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    R: CheckedGenericFusion,
    D: FactorScalar,
    V: Copy,
{
    let space = spectrum_bond::<CheckedGenericAdmissionMode, _, _>(source, spectrum)?;
    let data = diagonal_bond_data(space.space(), spectrum, to_scalar)
        .map_err(CheckedGenericFactorPlanError::from)?;
    BoundDynFactor::from_bound(space, data, 1, 1).map_err(CheckedGenericFactorPlanError::from)
}

/// Checked-Generic compact SVD. Dense SVD is unchanged; all provider-bound
/// output spaces are admitted through the checked staging boundary.
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn svd_compact_dyn_checked_generic<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<
    Svd<BoundDynFactor<R, D>, BoundDynFactor<R, D::Real>>,
    CheckedGenericFactorPlanError<R::Error>,
>
where
    E: DenseExecutor + ?Sized,
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    let (u, vh, singular_values) =
        svd_compact_factors_with_spectrum_dyn_checked_generic(engine, dense, input)?;
    let s =
        diagonal_bond_svd_factor_generic_checked(input.space(), &singular_values, &|value| value)?;
    Ok(Svd { u, s, vh })
}

#[doc(hidden)]
pub type CheckedCompactSvdFactorsWithSpectrum<R, D> = (
    BoundDynFactor<R, D>,
    BoundDynFactor<R, D>,
    Vec<SectorSpectrum<<D as FactorScalar>::Real>>,
);

/// Checked compact SVD factors and sector values before diagonal publication.
pub(crate) fn svd_compact_factors_with_spectrum_dyn_checked_generic<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<CheckedCompactSvdFactorsWithSpectrum<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    E: DenseExecutor + ?Sized,
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    svd_compact_oriented_factors_dyn_checked_generic(
        engine,
        dense,
        input,
        FactorPlacement::AsComputed,
    )
}

/// Checked compact SVD factors of the logical adjoint of `parent`, read in
/// place: `A = U S Vh` gives `(V, Uh)` on the swapped hom space, with the
/// phase gauge applied to the final left factor `V` (the multiplicity-free
/// [`svd_compact_adjoint_factors_dyn`] contract).
pub(crate) fn svd_compact_adjoint_factors_dyn_checked_generic<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    parent: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<CheckedCompactSvdFactorsWithSpectrum<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    E: DenseExecutor + ?Sized,
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    svd_compact_oriented_factors_dyn_checked_generic(
        engine,
        dense,
        parent,
        FactorPlacement::Adjoint,
    )
}

fn svd_compact_oriented_factors_dyn_checked_generic<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    placement: FactorPlacement,
) -> Result<CheckedCompactSvdFactorsWithSpectrum<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    E: DenseExecutor + ?Sized,
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    let provider = input.space().provider_arc();
    let space = input.space().space();
    let matrices = input_matricizations(space.structure(), input.data(), space.nout())
        .map_err(CheckedGenericFactorPlanError::from)?;
    // The adjoint's left factor is the parent's `Vh` adjointed, so its gauge
    // is the parent's right gauge.
    let gauge = match placement {
        FactorPlacement::AsComputed => FactorGauge::LargestInLeft,
        FactorPlacement::Adjoint => FactorGauge::LargestInRight,
    };
    let mut pairs = Vec::with_capacity(matrices.len());
    let mut ranks = BTreeMap::new();
    let mut singular_values = Vec::with_capacity(matrices.len());
    #[cfg(test)]
    let data = input.data();
    let packed = in_linalg_scope(engine, dense, |dense, engine| {
        let (sectors, blocks) = sector_blocks(&matrices)?;
        #[cfg(test)]
        for &(matrix, _, _) in &blocks {
            crate::probe::checked_compact_input(
                crate::probe::CheckedCompactOperation::Svd,
                data,
                matrix,
            );
        }
        compact_svd_sectors_staged(
            engine,
            dense,
            &blocks,
            SvdStorage::Packed(gauge),
            |_u, _vt| {
                #[cfg(test)]
                if placement == FactorPlacement::AsComputed {
                    crate::probe::checked_svd_stage(_u, _vt);
                }
            },
            |index, stage| {
                let sector = sectors[index];
                let CompactSvdSector {
                    rows,
                    cols,
                    rank,
                    u,
                    u_range,
                    singular_values: values,
                    vt,
                    vt_range,
                } = stage;
                singular_values.push(SectorSpectrum { sector, values });
                pairs.push(match placement {
                    FactorPlacement::AsComputed => PackedFactorPair {
                        sector,
                        kept: rank,
                        left: u_range,
                        left_rows: rows,
                        right: vt_range,
                        right_leading: rank,
                    },
                    // `A^H = V S U^H`: the adjoint's left factor is `vt^H`,
                    // adjointed in place in the packed `vt`.
                    FactorPlacement::Adjoint => {
                        ranks.insert(sector, rank);
                        adjoint_col_major_in_place(vt, rank, cols);
                        adjoint_col_major_in_place(u, rows, rank);
                        PackedFactorPair {
                            sector,
                            kept: rank,
                            left: vt_range,
                            left_rows: cols,
                            right: u_range,
                            right_leading: rank,
                        }
                    }
                });
                Ok(())
            },
        )
    })
    .map_err(CheckedGenericFactorPlanError::from)?;
    let StagedSvdFactors::Packed {
        u: packed_u,
        vt: packed_vt,
    } = packed
    else {
        unreachable!("the packed storage was requested")
    };
    if matches!(placement, FactorPlacement::AsComputed) {
        let pairs = PackedFactorPairs {
            pairs,
            left: packed_u,
            right: packed_vt,
        };
        let (u, vh) = build_checked_pair_from_input(provider, space.homspace(), &matrices, pairs)?;
        return Ok((u, vh, singular_values));
    }
    let mut pairs = PackedFactorPairs {
        pairs,
        left: packed_vt,
        right: packed_u,
    };
    // Why not the direct pair builder: it orders and admits factor keys by
    // the input's own sides, while the adjoint publishes on the swapped hom
    // space with the parent's sides exchanged.
    let adjoint = FusionTreeHomSpace::new(
        space.homspace().domain().clone(),
        space.homspace().codomain().clone(),
    );
    let authority = CheckedAuthority(provider);
    let mut publish = |side| {
        publish_one_sided_factor(
            &authority,
            &adjoint,
            matrices.regions.as_ref(),
            &mut pairs,
            &ranks,
            side,
            FactorPlacement::Adjoint,
        )
    };
    let u = publish(FactorSide::Left)?;
    let vh = publish(FactorSide::Right)?;
    Ok((u, vh, singular_values))
}

#[cfg(test)]
/// Checked-Generic full SVD. Dense work is performed before any output-space
/// publication; checked factor builders then admit square outer factors and
/// the rectangular diagonal, including unmatched structural sectors.
pub(crate) fn svd_full_dyn_checked_generic<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFullDyn<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    E: DenseExecutor + ?Sized,
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    let parts = svd_full_factors_dyn_checked_generic(engine, dense, input)?;
    let (u, vh, singular_values, row_dimensions, col_dimensions) = parts.into_parts();
    let s = rectangular_diagonal_bond_tensor(
        &CheckedAuthority(input.space().provider_arc()),
        &singular_values,
        &row_dimensions,
        &col_dimensions,
    )?;
    Ok(SvdFullDyn {
        u,
        s,
        vh,
        singular_values,
    })
}

/// Checked full-SVD numerical factors of a dense input, before choosing `S`
/// storage.
pub(crate) fn svd_full_factors_dyn_checked_generic<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFullFactorsDyn<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    E: DenseExecutor + ?Sized,
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    svd_full_oriented_factors_dyn_checked_generic(engine, dense, input, FactorPlacement::AsComputed)
}

/// Checked full-SVD factors of the logical adjoint of `parent`, read in
/// place (the multiplicity-free [`svd_full_adjoint_factors_dyn`] contract).
pub(crate) fn svd_full_adjoint_factors_dyn_checked_generic<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    parent: &BoundDynamicTensorRef<'_, R, D>,
) -> Result<SvdFullFactorsDyn<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    E: DenseExecutor + ?Sized,
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    svd_full_oriented_factors_dyn_checked_generic(engine, dense, parent, FactorPlacement::Adjoint)
}

fn svd_full_oriented_factors_dyn_checked_generic<E, R, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    input: &BoundDynamicTensorRef<'_, R, D>,
    placement: FactorPlacement,
) -> Result<SvdFullFactorsDyn<R, D>, CheckedGenericFactorPlanError<R::Error>>
where
    E: DenseExecutor + ?Sized,
    R: CheckedGenericFusion,
    D: FactorScalar,
{
    let provider = input.space().provider_arc();
    let space = input.space().space();
    let matrices = input_matricizations(space.structure(), input.data(), space.nout())
        .map_err(CheckedGenericFactorPlanError::from)?;
    let checked = CheckedAuthority(provider);
    let row_dimensions = checked.coupled_dimensions(space.homspace().codomain())?;
    let col_dimensions = checked.coupled_dimensions(space.homspace().domain())?;
    let (mut pairs, singular_values) = full_svd_packed(engine, dense, &matrices, placement)
        .map_err(CheckedGenericFactorPlanError::from)?;
    let (homspace, row_dimensions, col_dimensions) = match placement {
        FactorPlacement::AsComputed => (space.homspace().clone(), row_dimensions, col_dimensions),
        FactorPlacement::Adjoint => (
            FusionTreeHomSpace::new(
                space.homspace().domain().clone(),
                space.homspace().codomain().clone(),
            ),
            col_dimensions,
            row_dimensions,
        ),
    };
    let (u, vh) = {
        let geometry: &[CoupledSectorRegion] = &matrices.regions;
        {
            let mut publish = |dimensions, side| {
                publish_one_sided_factor(
                    &checked, &homspace, geometry, &mut pairs, dimensions, side, placement,
                )
            };
            Ok::<_, CheckedGenericFactorPlanError<R::Error>>((
                publish(&row_dimensions, FactorSide::Left)?,
                publish(&col_dimensions, FactorSide::Right)?,
            ))
        }
    }?;
    Ok(SvdFullFactorsDyn {
        u,
        vh,
        singular_values,
        row_dimensions,
        col_dimensions,
        #[cfg(test)]
        adjoint_space: None,
    })
}

impl<R, D: FactorScalar> FactorOp<R, D> for op::SvdCompact {
    type Output = SvdFactorsDyn<R, D>;
}

/// Compact SVD factors and singular values; only dense storage leases an
/// executor. A lazy adjoint's dense parent is read in place, and the mode's
/// adjoint stage gauges the final left factor as materialize-then-SVD would.
impl<R, D: FactorScalar> Run<R, D> for op::SvdCompact {
    fn run<M, L>(
        self,
        _: Token,
        engine: &mut dyn Engine,
        lease: L,
        source: FactorSource<'_, R, D>,
    ) -> Result<<Self as FactorOp<R, D>>::Output, M::Error>
    where
        M: FactorMode<R>,
        L: ExecutorLease,
    {
        factor_from_source(
            engine,
            lease,
            source,
            Some(FactorFamily::Svd),
            |space, spectrum| M::svd_compact_diagonal(TOKEN, space, spectrum),
            |engine, dense, input| M::svd_compact_dense(TOKEN, engine, dense, input),
            Some(
                |engine: &mut dyn Engine,
                 dense: &mut L::Executor,
                 parent: &BoundDynamicTensorRef<'_, R, D>| {
                    M::svd_compact_adjoint_dense(TOKEN, engine, dense, parent)
                },
            ),
        )
    }
}

impl<R, D: FactorScalar> FactorOp<R, D> for op::SvdFull {
    type Output = SvdFullFactorsDyn<R, D>;
}

/// Full SVD factors and singular values of dense storage or of a lazy
/// adjoint's dense parent. A compact diagonal is refused: its compact and
/// full SVD coincide (TensorKit `svd_compact!(::DiagonalAlgorithm)` is
/// `svd_full!`), so every mode factors it through [`op::SvdCompact`].
impl<R, D: FactorScalar> Run<R, D> for op::SvdFull {
    fn run<M, L>(
        self,
        _: Token,
        engine: &mut dyn Engine,
        lease: L,
        source: FactorSource<'_, R, D>,
    ) -> Result<<Self as FactorOp<R, D>>::Output, M::Error>
    where
        M: FactorMode<R>,
        L: ExecutorLease,
    {
        factor_from_source(
            engine,
            lease,
            source,
            Some(FactorFamily::Svd),
            |_, _| {
                Err(OperationError::Internal {
                    message: "full SVD of a compact diagonal runs the compact route",
                }
                .into())
            },
            |engine, dense, input| M::svd_full_dense(TOKEN, engine, dense, input),
            Some(
                |engine: &mut dyn Engine,
                 dense: &mut L::Executor,
                 parent: &BoundDynamicTensorRef<'_, R, D>| {
                    M::svd_full_adjoint_dense(TOKEN, engine, dense, parent)
                },
            ),
        )
    }
}
