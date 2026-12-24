//! The polar factors of a compact device SVD: `W = U Vh` with `P = Vhᴴ S Vh`
//! on the right of it, or `P = U S Uᴴ` on its left.

use super::cuda_factor::{dense_err, missing_factor, zeroed_members, CudaFactors, FactorJobs};
use super::*;
use symtn_dense::{
    CudaGemmJob, CudaGemmMembers, CudaGemmOperands, CudaGemmTable, CudaGemmTableHost, CudaMoveItem,
    CudaMoveKind, CudaMoveOperands, CudaMoveTable, CudaMoveTableHost, CudaRegionBeta,
    CudaSmallFactorJob, DenseGemmBatchJob, MatrixOp,
};

/// The side of the polar decomposition the Hermitian factor is on.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum HermitianSide {
    Left,
    Right,
}

/// The polar factors of the blocks of `jobs`, in place of their compact SVD
/// `svd`. The jobs are those of the polar's own layout: with the shorter side
/// of every block facing the Hermitian factor, each SVD factor has the shape
/// of the polar factor on its side, and `S` that of the Hermitian one, so `svd`
/// was written in their places.
///
/// `P` is formed as the Host forms it, from the rows of the square unitary
/// factor scaled by `S`, and then made exactly Hermitian by `(P + Pᴴ)/2`.
/// Whatever the blocks and members: three grouped GEMM launches, two move
/// launches and four table uploads, and for a complex payload one cast of `S`.
pub(super) fn cuda_polar<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    jobs: &FactorJobs,
    svd: CudaFactors<D>,
    side: HermitianSide,
) -> Result<CudaFactors<D>, Error> {
    use MatrixOp::{Adjoint, Identity};
    if jobs.blocks.is_empty() || jobs.members == 0 {
        return Ok(CudaFactors {
            middle: None,
            ..svd
        });
    }
    let CudaFactors {
        left: u,
        right: Some(vh),
        middle: Some(s),
    } = svd
    else {
        return Err(missing_factor());
    };
    let (u_len, vh_len) = (jobs.left_len, jobs.right_len);
    let w_job = |job: &CudaSmallFactorJob| DenseGemmBatchJob {
        lhs_offset: job.left_offset,
        rhs_offset: job.right_offset,
        dst_offset: match side {
            HermitianSide::Left => job.right_offset,
            HermitianSide::Right => job.left_offset,
        },
        rows: job.rows,
        contracted: job.rows.min(job.cols),
        cols: job.cols,
    };
    let w_len = match side {
        HermitianSide::Left => vh_len,
        HermitianSide::Right => u_len,
    };
    let operands = [(&u.0, u_len), (&vh.0, vh_len)];
    let w = products(cuda, jobs, [Identity; 2], operands, w_len, w_job)?;

    // `P = X S Xᴴ` for the square unitary factor, `X = U` or `Vhᴴ`.
    let (v, into, back) = match side {
        HermitianSide::Left => {
            drop(vh);
            (u, Adjoint, Identity)
        }
        HermitianSide::Right => {
            drop(u);
            (vh, Identity, Adjoint)
        }
    };
    let len = jobs.middle_len;
    let square = |job: &CudaSmallFactorJob| {
        let (offset, order) = (job.diagonal_offset, job.rows.min(job.cols));
        DenseGemmBatchJob {
            lhs_offset: offset,
            rhs_offset: offset,
            dst_offset: offset,
            rows: order,
            contracted: order,
            cols: order,
        }
    };
    let s = if <D as symtn_dense::CudaScalar>::IS_COMPLEX {
        symtn_dense::cuda_cast::<RealOf<D>, D>(cuda, &s.0).map_err(dense_err)?
    } else {
        s.0
    };
    let operands = [(&s, len), (&v.0, len)];
    let scaled = products::<D>(cuda, jobs, [Identity, into], operands, len, square)?;
    drop(s);
    let operands = [(&v.0, len), (&scaled.0, len)];
    let p = products::<D>(cuda, jobs, [back, Identity], operands, len, square)?;
    drop((v, scaled));
    let p = hermitian_part(cuda, jobs, &p)?;
    let (left, right) = match side {
        HermitianSide::Left => (p, w),
        HermitianSide::Right => (w, p),
    };
    Ok(CudaFactors {
        left,
        right: Some(right),
        middle: None,
    })
}

/// `job`'s product of every block and member, `ops` applied to `operands`
/// (each with its member length), into zeroed members of `len` elements: one
/// table upload and one launch.
fn products<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    jobs: &FactorJobs,
    ops: [MatrixOp; 2],
    [(lhs, lhs_len), (rhs, rhs_len)]: [(&CudaDenseStorage, usize); 2],
    len: usize,
    job: impl Fn(&CudaSmallFactorJob) -> DenseGemmBatchJob,
) -> Result<CudaStorage<D>, Error> {
    let mut output = zeroed_members::<D>(cuda, len, jobs.members)?;
    let list: Vec<_> = jobs
        .blocks
        .iter()
        .map(|(_, block)| CudaGemmJob {
            job: job(block),
            coefficient_bits: None,
        })
        .collect();
    // The destinations are factor blocks of distinct coupled sectors, whose
    // regions are disjoint.
    let complex = <D as symtn_dense::CudaScalar>::IS_COMPLEX;
    let table = CudaGemmTableHost::build(ops, complex, &list)
        .map_err(|_| internal_layout_error("the CUDA polar products have no table"))?;
    if let Some(table) = CudaGemmTable::upload(cuda, &table).map_err(dense_err)? {
        let operands = CudaGemmOperands {
            lhs,
            rhs,
            dst: &mut output.0,
            members: Some(CudaGemmMembers {
                count: jobs.members,
                strides: [lhs_len, rhs_len, len],
            }),
        };
        symtn_dense::cuda_grouped_gemm_launch::<D>(
            cuda,
            &table,
            operands,
            D::ONE,
            CudaRegionBeta::Overwrite,
        )
        .map_err(dense_err)?;
    }
    Ok(output)
}

/// `(P + Pᴴ)/2` of every Hermitian block and member of `p`, by one table
/// upload and two launches: the halves of an entry and of its mirror are the
/// same two numbers, conjugated, so the result is Hermitian bit for bit.
fn hermitian_part<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    jobs: &FactorJobs,
    p: &CudaStorage<D>,
) -> Result<CudaStorage<D>, Error> {
    let (members, len) = (jobs.members, jobs.middle_len);
    let mut output = zeroed_members::<D>(cuda, len, members)?;
    let half = D::from_real(0.5);
    let items = |adjoint: bool| -> Vec<_> {
        let item = |&(_, block): &(usize, CudaSmallFactorJob)| {
            let order = block.rows.min(block.cols);
            CudaMoveItem {
                kind: CudaMoveKind::Move,
                dims: vec![order, order, members],
                dst_strides: vec![1, order, len],
                src_strides: match adjoint {
                    true => vec![order, 1, len],
                    false => vec![1, order, len],
                },
                dst_offset: block.diagonal_offset,
                src_offset: block.diagonal_offset,
                coefficient: None,
                theta_bits: None,
                conjugate: adjoint,
                sources: None,
            }
        };
        jobs.blocks.iter().map(item).collect()
    };
    // Each launch writes every entry of the disjoint blocks once.
    let table = CudaMoveTableHost::build([&items(false), &items(true)], &[])
        .map_err(|_| internal_layout_error("the CUDA polar projection has no table"))?;
    let Some(table) = CudaMoveTable::upload(cuda, &table).map_err(dense_err)? else {
        return Ok(output);
    };
    for (wave, beta) in [CudaRegionBeta::Overwrite, CudaRegionBeta::Accumulate]
        .into_iter()
        .enumerate()
    {
        let operands = CudaMoveOperands {
            source: &p.0,
            destination: &mut output.0,
            workspace: None,
            coefficients: None,
            second: None,
            members: None,
        };
        symtn_dense::cuda_move_launch::<D>(cuda, &table, wave, operands, half, beta)
            .map_err(dense_err)?;
    }
    Ok(output)
}
