//! The stacked pseudo-inverse: a compact SVD of the stack, the cutoff of each
//! member, and one batch of products for all members.

use super::factor::missing_factor;
use super::routes::{regions_of, routed_op, FactorSpaces, ModeError, Read, RoutedOp};
use super::*;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::factorize::{admit_rcond, products, swapped_space};
use crate::typed::{AdvancedLinalgScalar, ExecContext, Svd};
use symtn_core::MultiplicityFreeAdmissionMode;
use symtn_dense::{DenseFactorization, DenseGemmBatchJob, FactorGauge, MatrixOp};
use symtn_matrixalgebra::seam::{apply_pinv_spectrum, op::SvdCompact, pinv_cutoff, FactorFamily};

/// The compact SVD a pseudo-inverse reads: no gauge is fixed, because the
/// result does not depend on it.
struct PinvSvd;

routed_op!(
    PinvSvd,
    "pinv",
    Pinv,
    Svd,
    AsSolved,
    Block,
    |source| SvdCompact::spaces(source)?,
    Svd<T, V>,
    |next, spectrum| Svd {
        u: next()?,
        s: spectrum()?,
        vh: next()?
    },
);

impl<R, D> StackedTensorMap<R, D>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    R::Mode: TypedTensorTransformDispatch<R, D>,
    D: AdvancedLinalgScalar,
{
    /// The pseudo-inverse `t⁺ = vh† s⁺ u†` of every member:
    /// [`TensorMap::pinv`] of member `i`, on its space. The cutoff is that
    /// method's, `rcond` times the largest singular value of the member over
    /// all its coupled sectors, so no member's cutoff depends on another.
    ///
    /// `rows` and `cols` must be the members' current split, as for
    /// [`Self::svd_compact`]. The result agrees with the eager one to
    /// rounding.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let mut member = |values: [f64; 2]| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { values[at[0]] } else { 0.0 }
    ///     })
    /// };
    /// let stack = StackedTensorMap::pack(&[member([8.0, 0.5])?, member([1.0, 0.5])?])?;
    ///
    /// // `0.5` is below a tenth of `8`, but not below a tenth of `1`.
    /// let inverse = stack.pinv(engine, &[0], &[1], 0.1)?;
    /// let expected: [f64; 4] = [0.125, 0.0, 1.0, 2.0];
    /// for (got, want) in inverse.diagview(engine)?[0].values.iter().zip(expected) {
    ///     assert!((got - want).abs() < 1e-12);
    /// }
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// The solve of [`Self::svd_compact`], then one GEMM batch over all
    /// coupled sectors and members on the engine's lanes. The factors of all
    /// members, `s` as dense blocks, exist until the products are done.
    ///
    /// # Errors
    ///
    /// The call fails as a whole with [`BatchError::Operation`], for the
    /// reasons of [`TensorMap::pinv`] and for leg roles other than the current
    /// split.
    ///
    /// # CUDA storage
    ///
    /// A device stack has no pseudo-inverse, so the call does not compile.
    pub fn pinv(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        rcond: f64,
    ) -> Result<Self, BatchError> {
        self.admit_split("pinv", rows, cols)?;
        admit_rcond(rcond)?;
        let (routes, payloads) = self.solve(cx, rows, cols, &PinvSvd)?;
        let ([u_out, vh_out], Some(s_out)) = (&routes.payload[..], &routes.real) else {
            return Err(missing_factor().into());
        };
        let (Ok([u, mut vh]), Some(s)) = (<[Vec<D>; 2]>::try_from(payloads.payload), payloads.real)
        else {
            return Err(missing_factor().into());
        };

        // Solved blocks and nonempty output blocks are both all sectors with
        // entries, in sector order.
        let space = swapped_space(&self.space)?;
        let targets = regions_of(&space)?;
        let nonempty = |region: &&CoupledSectorRegion| !region.range().is_empty();
        let mut jobs = Vec::with_capacity(routes.shapes.len());
        for (target, source) in targets
            .iter()
            .filter(nonempty)
            .zip(routes.source_regions.iter().filter(nonempty))
        {
            if target.coupled() != source.coupled()
                || target.row_trees() != source.col_trees()
                || target.col_trees() != source.row_trees()
            {
                break;
            }
            let (Some(u), Some(vh)) = (u_out.blocks.get(jobs.len()), vh_out.blocks.get(jobs.len()))
            else {
                break;
            };
            jobs.push(DenseGemmBatchJob {
                dst_offset: target.range().start,
                lhs_offset: vh.offset,
                rhs_offset: u.offset,
                rows: source.cols(),
                contracted: source.rows().min(source.cols()),
                cols: source.rows(),
            });
        }
        if jobs.len() != routes.shapes.len()
            || jobs.len() != targets.iter().filter(nonempty).count()
        {
            return Err(internal_layout_error(
                "a pseudo-inverse block does not reproduce its source layout",
            )
            .into());
        }

        let (s_len, u_len, vh_len) = (s_out.member_len(), u_out.member_len(), vh_out.member_len());
        let mut values = Vec::new();
        for member in 0..self.members {
            let s = &s[member * s_len..][..s_len];
            // The values of every block, one after another.
            values.clear();
            for (job, diagonal) in jobs.iter().zip(&s_out.blocks) {
                let entries = s[diagonal.offset..].iter().step_by(diagonal.strides[0]);
                values.extend(entries.take(job.contracted).copied());
            }
            let cutoff = pinv_cutoff(values.iter().map(|&value| value.into()), rcond)
                .map_err(Error::from)?;
            let vh = &mut vh[member * vh_len..][..vh_len];
            let mut rest = values.as_slice();
            for job in &jobs {
                let (block_values, others) = rest.split_at(job.contracted);
                let block = &mut vh[job.lhs_offset..][..job.contracted * job.rows];
                apply_pinv_spectrum(block, block_values, cutoff);
                rest = others;
            }
        }
        drop(s);

        let member_len = space.space().required_len();
        let mut storage = symtn_tensors::zeroed_payload(member_len * self.members);
        // `(s⁺ vh)† u†`.
        products(
            crate::typed::host_engine(&mut cx.engines()),
            crate::engine_lease::lease_dense().dense(),
            (&vh, &u),
            [MatrixOp::Adjoint; 2],
            &jobs,
            (self.members, [member_len, vh_len, u_len]),
            &mut storage,
        )
        .map_err(|error| Error::from(OperationError::Dense(error)))?;
        Ok(self.with_space(space, storage)?)
    }
}
