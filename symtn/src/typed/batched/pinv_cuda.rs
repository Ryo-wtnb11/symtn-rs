//! The device products of a pseudo-inverse.

use super::super::cuda_factor::{cuda_products, missing_factor, zeroed_members};
use super::super::cuda_ops::cuda_diagonals;
use super::super::cuda_storage::CudaAdmission;
use super::super::cuda_transfer::cuda_unit_moves;
use super::factor::StackPayloads;
use super::pinv::{pinv_plan, PinvExec, PinvPlan, PinvSvd};
use super::*;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::factorize::admit_rcond;
use crate::typed::inspection::dense_diagonals;
use crate::typed::{ExecToken, EXEC};
use symtn_dense::{CudaMoveItem, CudaMoveKind, DenseGemmBatchJob, MatrixOp};
use symtn_matrixalgebra::seam::{pinv_cutoff, pinv_reciprocal};

/// The entries of `s⁺` in the order of `spectra`, the singular values of
/// every coupled sector, each `members` members one after the other. A
/// member's cutoff is `rcond` times its largest singular value of all sectors.
fn reciprocals<D: FactorScalar>(
    spectra: &[Vec<RealOf<D>>],
    members: usize,
    rcond: f64,
) -> Result<Vec<D>, Error> {
    let count = |values: &[RealOf<D>]| (values.len() / members.max(1)).max(1);
    let cutoffs = (0..members)
        .map(|member| {
            let own = spectra
                .iter()
                .filter_map(|values| values.chunks_exact(count(values)).nth(member))
                .flatten();
            pinv_cutoff(own.map(|&value| value.into()), rcond)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut reciprocals = Vec::with_capacity(spectra.iter().map(Vec::len).sum());
    for values in spectra {
        for (own, &cutoff) in values.chunks_exact(count(values)).zip(&cutoffs) {
            reciprocals.extend(own.iter().map(|&value| pinv_reciprocal::<D>(value, cutoff)));
        }
    }
    Ok(reciprocals)
}

impl<R, D> PinvExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R> + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    fn pinv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        rcond: f64,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            admit_rcond(rcond)?;
            let (routes, factors) = t.routed_factors::<PinvSvd>(engines)?;
            let (space, plan) = pinv_plan(t.logical_space(), routes, 1)?;
            let data =
                <Self as PinvExec<R, D>>::pinv_products(EXEC, engines, &plan, factors, rcond)?;
            Ok(TensorMap::published(space, data))
        })
    }

    /// One download of the spectra, one upload of `s⁺` and one move launch
    /// that lays it out as `s`, then the two product lists `s⁺ vh` and
    /// `(s⁺ vh)† u†`.
    fn pinv_products(
        _: ExecToken,
        engines: &mut Engines<'_>,
        plan: &PinvPlan<R>,
        factors: StackPayloads<Self, Self::Spectrum>,
        rcond: f64,
    ) -> Result<Self, Error> {
        let (Ok([u, vh]), Some(s)) = (<[Self; 2]>::try_from(factors.payload), factors.spectrum)
        else {
            return Err(missing_factor());
        };
        let &PinvPlan {
            members,
            u_len,
            vh_len,
            len,
            ..
        } = plan;
        let s_len = plan.s.member_len();
        let mut diagonals = dense_diagonals(&plan.s.space, "pinv")?;
        diagonals.retain(|diagonal| diagonal.count > 0);
        let spectra = cuda_diagonals(engines, &s, (s_len, members), &diagonals, "pinv")?;
        drop(s);
        let reciprocals = reciprocals::<D>(&spectra, members, rcond)?;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, &u))?;
        let cuda = &mut *lease;
        if reciprocals.is_empty() {
            return zeroed_members(cuda, len, members);
        }
        let mut start = 0;
        let mut items = Vec::with_capacity(diagonals.len());
        let mut scalings = Vec::with_capacity(plan.jobs.len());
        for (diagonal, job) in diagonals.iter().zip(&plan.jobs) {
            if (diagonal.count, diagonal.step) != (job.contracted, job.contracted + 1) {
                return Err(internal_layout_error(
                    "the spectrum of a CUDA pseudo-inverse is not a compact square block",
                ));
            }
            items.push(CudaMoveItem {
                kind: CudaMoveKind::Move,
                dims: vec![diagonal.count, members],
                dst_strides: vec![diagonal.step, s_len],
                src_strides: vec![1, diagonal.count],
                dst_offset: diagonal.offset,
                src_offset: start,
                coefficient: None,
                theta_bits: None,
                conjugate: false,
                sources: None,
            });
            start += diagonal.count * members;
            scalings.push(DenseGemmBatchJob {
                lhs_offset: diagonal.offset,
                rhs_offset: job.lhs_offset,
                dst_offset: job.lhs_offset,
                rows: job.contracted,
                contracted: job.contracted,
                cols: job.rows,
            });
        }
        let inverse = CudaStorage::upload_owned(cuda, reciprocals)?;
        let stacked = (members != 1).then_some(members);
        let inverse = cuda_unit_moves(cuda, &inverse, s_len, stacked, &items, "pinv")?;
        let operands = [(&inverse.0, s_len), (&vh.0, vh_len)];
        let scaled = cuda_products::<D>(
            cuda,
            members,
            [MatrixOp::Identity; 2],
            operands,
            vh_len,
            &scalings,
        )?;
        drop((inverse, vh));
        let operands = [(&scaled.0, vh_len), (&u.0, u_len)];
        cuda_products(
            cuda,
            members,
            [MatrixOp::Adjoint; 2],
            operands,
            len,
            &plan.jobs,
        )
    }
}
