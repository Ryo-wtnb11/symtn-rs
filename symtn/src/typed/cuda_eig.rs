//! The device core of the general eigendecomposition of tensors and stacks:
//! cuSOLVER solves every block of every member, the Host orders the values,
//! and one launch writes and checks the eigenvectors.

use super::cuda_factor::{factor_members, require_finite_eigenvalues, zeroed_members};
use super::cuda_factor::{FactorFault, FactorJobs};
use super::*;
use num_complex::Complex64;
use symtn_dense::{CudaEigFault, CudaSmallFactorJob, DenseBackend, DenseError};
use symtn_matrixalgebra::seam::{lexicographic_eig_order, order_eig_values, EIG_EIGENVALUE_CHECK};

/// The payload of the factors of a general eigendecomposition of `D`.
type EigOf<D> = <D as FactorScalar>::Eig;

/// The fault of a call on `blocks`, each with its coupled sector.
fn fault(blocks: &[(usize, CudaSmallFactorJob)], fault: CudaEigFault) -> FactorFault {
    let error = fault.error;
    match fault.block.and_then(|block| blocks.get(block)) {
        Some(&(region, _)) => FactorFault::Solver { region, error },
        None => error.into(),
    }
}

/// The error of one tensor's call. A numerical failure stays one, as on the
/// Host: the caller can answer it by solving there.
pub(super) fn eig_error(fault: FactorFault) -> Error {
    match fault {
        FactorFault::Solver { error, .. } => dense_err(error),
        FactorFault::NonFinite(_) => dense_err(DenseError::NumericalFailure {
            backend: DenseBackend::Cuda,
            op: EIG_EIGENVALUE_CHECK,
            message: "eigenvalues must be finite".to_string(),
        }),
        FactorFault::Call(error) => error,
    }
}

/// `d` and `v` of the finite `source` on the blocks of `jobs`, which are those
/// of an EIGH: `v` is the left factor, `d` the middle one.
#[allow(clippy::type_complexity)]
pub(super) fn cuda_eig_pairs<D>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    jobs: &FactorJobs,
) -> Result<(CudaStorage<EigOf<D>>, CudaStorage<EigOf<D>>), FactorFault>
where
    D: CudaFactorizationPayload + FactorScalar<Eig: CudaPayload>,
{
    let members = jobs.members;
    let blocks: Vec<_> = jobs.blocks.iter().map(|&(_, block)| block).collect();
    let fault = |own| fault(&jobs.blocks, own);
    let from = (&source.0, jobs.source_len);
    let solution =
        symtn_dense::cuda_eig_solve::<D>(cuda, &blocks, members, from, true).map_err(fault)?;
    let mut order = vec![0; solution.values.len()];
    let mut nonfinite = Vec::new();
    let mut start = 0;
    for &(region, block) in &jobs.blocks {
        for member in 0..members {
            let own = start..start + block.cols;
            let values = &solution.values[own.clone()];
            if values.iter().any(|value| !value.norm().is_finite()) {
                nonfinite.push((member, region));
            }
            lexicographic_eig_order(values, &mut order[own]);
            start += block.cols;
        }
    }
    require_finite_eigenvalues(nonfinite)?;
    let mut d = zeroed_members::<EigOf<D>>(cuda, jobs.middle_len, members)?;
    let mut v = factor_members::<EigOf<D>>(cuda, jobs.left_len, members, &jobs.identities[0])?;
    symtn_dense::cuda_eig_vectors::<D, EigOf<D>>(
        cuda,
        &blocks,
        members,
        from,
        &solution,
        &order,
        (&mut d.0, jobs.middle_len),
        (&mut v.0, jobs.left_len),
    )
    .map_err(fault)?;
    Ok((d, v))
}

/// The ordered eigenvalues of the finite `source`: one list per region with
/// entries, the members one after the other.
pub(super) fn cuda_eig_spectra<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    regions: &[CoupledSectorRegion],
    (members, source_len): (usize, usize),
) -> Result<Vec<Vec<Complex64>>, FactorFault> {
    let regions = regions.iter().enumerate();
    let blocks: Vec<_> = regions
        .filter(|(_, region)| !region.range().is_empty())
        .map(|(index, region)| {
            let job = CudaSmallFactorJob {
                src_offset: region.range().start,
                rows: region.rows(),
                cols: region.cols(),
                left_offset: 0,
                right_offset: 0,
                diagonal_offset: 0,
            };
            (index, job)
        })
        .collect();
    let jobs: Vec<_> = blocks.iter().map(|&(_, block)| block).collect();
    let solution =
        symtn_dense::cuda_eig_solve::<D>(cuda, &jobs, members, (&source.0, source_len), false)
            .map_err(|own| fault(&blocks, own))?;
    let mut values = solution.values.as_slice();
    let mut nonfinite = Vec::new();
    let mut solved = Vec::with_capacity(blocks.len());
    for &(region, block) in &blocks {
        let (own, rest) = values.split_at(block.cols * members);
        values = rest;
        let mut own = own.to_vec();
        for (member, own) in own.chunks_exact_mut(block.cols).enumerate() {
            if order_eig_values(own).is_err() {
                nonfinite.push((member, region));
            }
        }
        solved.push(own);
    }
    require_finite_eigenvalues(nonfinite)?;
    Ok(solved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{BatchError, MemberFault};

    fn job() -> CudaSmallFactorJob {
        CudaSmallFactorJob {
            src_offset: 0,
            rows: 1,
            cols: 1,
            left_offset: 0,
            right_offset: 0,
            diagonal_offset: 0,
        }
    }

    /// A call lists the blocks with entries only, so a block's place in it is
    /// not its coupled sector.
    #[test]
    fn a_fault_names_the_coupled_sector_of_its_block() {
        let failure = DenseError::NumericalFailure {
            backend: DenseBackend::Cuda,
            op: "eig",
            message: "refused".to_string(),
        };
        let own = |block| {
            let error = failure.clone();
            fault(&[(0, job()), (3, job())], CudaEigFault { block, error })
        };
        let source = dense_err(failure.clone());
        let named = BatchError::Solver { block: 3, source };
        assert_eq!(BatchError::from(own(Some(1))), named);
        assert_eq!(eig_error(own(Some(1))), dense_err(failure.clone()));
        let unnamed = BatchError::Operation(dense_err(failure.clone()));
        assert_eq!(BatchError::from(own(None)), unnamed);
    }

    #[test]
    fn a_nonfinite_eigenvalue_rejects_its_members_and_fails_a_tensor_numerically() {
        let nonfinite = || require_finite_eigenvalues(vec![(1, 3), (4, 0)]).unwrap_err();
        let members = [1, 4].map(|member| (member, MemberFault::NonFiniteEigenvalue));
        let members = members.to_vec();
        assert_eq!(
            BatchError::from(nonfinite()),
            BatchError::MemberRejected { members }
        );
        let expected = DenseError::NumericalFailure {
            backend: DenseBackend::Cuda,
            op: EIG_EIGENVALUE_CHECK,
            message: "eigenvalues must be finite".to_string(),
        };
        assert_eq!(eig_error(nonfinite()), dense_err(expected));
    }
}
