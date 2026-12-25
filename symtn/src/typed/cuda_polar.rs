//! The polar factors of a compact device SVD: `W = U Vh` with `P = Vhᴴ S Vh`
//! on the right of it, or `P = U S Uᴴ` on its left.

use super::cuda_factor::{
    cuda_products, dense_err, missing_factor, zeroed_members, CudaFactors, FactorJobs,
};
use super::*;
use symtn_dense::{
    CudaMoveItem, CudaMoveKind, CudaMoveOperands, CudaMoveTable, CudaMoveTableHost, CudaRegionBeta,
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
/// Each of the three products is one [`cuda_products`], the projection one
/// table upload and two move launches, and a complex payload casts `S` once.
/// Nothing grows with the members.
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
    let list = |job: &dyn Fn(&CudaSmallFactorJob) -> DenseGemmBatchJob| -> Vec<_> {
        jobs.blocks.iter().map(|(_, block)| job(block)).collect()
    };
    let members = jobs.members;
    let operands = [(&u.0, u_len), (&vh.0, vh_len)];
    let w = cuda_products::<D>(cuda, members, [Identity; 2], operands, w_len, &list(&w_job))?;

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
    let square = list(&square);
    let operands = [(&s, len), (&v.0, len)];
    let scaled = cuda_products::<D>(cuda, members, [Identity, into], operands, len, &square)?;
    drop(s);
    let operands = [(&v.0, len), (&scaled.0, len)];
    let p = cuda_products::<D>(cuda, members, [back, Identity], operands, len, &square)?;
    drop((v, scaled));
    let blocks: Vec<_> = square
        .iter()
        .map(|job| (job.dst_offset, job.rows))
        .collect();
    let p = hermitian_part(cuda, &blocks, (members, len), &p)?;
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

/// `(P + Pᴴ)/2` of each of the square `blocks`, by offset and order, of
/// `members` members of `len` elements of `p`, by one table upload and two
/// launches: the halves of an entry and of its mirror are the
/// same two numbers, conjugated, so the result is Hermitian bit for bit.
pub(super) fn hermitian_part<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    blocks: &[(usize, usize)],
    (members, len): (usize, usize),
    p: &CudaStorage<D>,
) -> Result<CudaStorage<D>, Error> {
    let mut output = zeroed_members::<D>(cuda, len, members)?;
    let half = D::from_real(0.5);
    let items = |adjoint: bool| -> Vec<_> {
        let item = |&(offset, order): &(usize, usize)| CudaMoveItem {
            kind: CudaMoveKind::Move,
            dims: vec![order, order, members],
            dst_strides: vec![1, order, len],
            src_strides: match adjoint {
                true => vec![order, 1, len],
                false => vec![1, order, len],
            },
            dst_offset: offset,
            src_offset: offset,
            coefficient: None,
            theta_bits: None,
            conjugate: adjoint,
            sources: None,
        };
        blocks.iter().map(item).collect()
    };
    // Each launch writes every entry of the disjoint blocks once.
    let table = CudaMoveTableHost::build([&items(false), &items(true)], &[])
        .map_err(|_| internal_layout_error("a CUDA Hermitian projection has no table"))?;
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
