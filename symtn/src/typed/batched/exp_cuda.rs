//! The device body of the exponential.

use super::super::cuda_factor::{
    cuda_factor, cuda_products, factor_members, zeroed_members, CudaFactors, FactorJobs,
    RegionError,
};
use super::super::cuda_ops::{cuda_diagonal_blocks, cuda_diagonals, device_error};
use super::super::cuda_polar::hermitian_part;
use super::super::cuda_storage::CudaAdmission;
use super::super::cuda_transfer::{launch_unit_moves, unit_move_table};
use super::factor::{missing_factor, StackRoutes};
use super::matrix_functions::{exp_routes, ExpExec};
use super::matrix_functions_cuda::{singular_error, solve_blocks};
use super::*;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::inspection::BlockDiagonal;
use crate::typed::{ensure_cuda_owns, ExecToken};
use symtn_dense::{
    CudaDenseContext, CudaDenseStorage, CudaEighForm, CudaGemmMembers, CudaMoveItem, CudaMoveKind,
    CudaMoveOperands, CudaMoveTable, CudaRegionBeta, CudaSmallFactorJob, CudaSmallFactorOp,
    DenseGemmBatchJob, MatrixOp, PADE13_B,
};
use symtn_matrixalgebra::seam::{
    exp_error, exp_hermitian_tol, require_finite_factor_input, EndomorphismFamily, FactorFamily,
};
use symtn_operations::{cuda_products_into, CudaProducts};

const NAME: &str = "exp";

/// The blocks of `members` members of `len` elements each, by offset and
/// order. They tile a member.
#[derive(Clone, Copy)]
struct Blocks<'a> {
    list: &'a [(usize, usize)],
    members: usize,
    len: usize,
}

/// The product of two `order x order` blocks into a third, all compact, by
/// their offsets.
fn square_job([dst, lhs, rhs]: [usize; 3], order: usize) -> DenseGemmBatchJob {
    DenseGemmBatchJob {
        dst_offset: dst,
        lhs_offset: lhs,
        rhs_offset: rhs,
        rows: order,
        contracted: order,
        cols: order,
    }
}

impl Blocks<'_> {
    /// One product per block, for every member.
    fn jobs(&self) -> Vec<DenseGemmBatchJob> {
        let job = |&(offset, order): &(usize, usize)| square_job([offset; 3], order);
        self.list.iter().map(job).collect()
    }

    /// `ops[0](a) ops[1](b)` of every block and member.
    fn product<D: CudaFactorizationPayload>(
        &self,
        cuda: &mut CudaDenseContext,
        ops: [MatrixOp; 2],
        [a, b]: [&CudaStorage<D>; 2],
    ) -> Result<CudaStorage<D>, Error> {
        let operands = [(&a.0, self.len), (&b.0, self.len)];
        cuda_products(cuda, self.members, ops, operands, self.len, &self.jobs())
    }

    /// The squarings of the blocks and members `runs` selects: one job per
    /// block for all members if they agree on every block, else one per block
    /// and member.
    fn squarings(
        &self,
        runs: impl Fn(usize, usize) -> bool,
    ) -> (Vec<DenseGemmBatchJob>, Option<CudaGemmMembers>) {
        let agree = |block| (1..self.members).all(|member| runs(block, member) == runs(block, 0));
        let strided = self.members != 1 && (0..self.list.len()).all(agree);
        let listed = if strided { 1 } else { self.members };
        let mut jobs = Vec::new();
        for (block, &(offset, order)) in self.list.iter().enumerate() {
            for member in (0..listed).filter(|&member| runs(block, member)) {
                jobs.push(square_job([member * self.len + offset; 3], order));
            }
        }
        let members = strided.then_some(CudaGemmMembers {
            count: self.members,
            strides: [self.len; 3],
        });
        (jobs, members)
    }

    /// The squaring rounds for the counts `squarings` of each block and member.
    /// A round reads one of two buffers that both start as the blocks to square,
    /// and writes the other. One of `s` squarings takes the last `s` rounds, so
    /// all end in the buffer the last round writes.
    fn rounds(
        &self,
        squarings: &[Vec<u32>],
    ) -> impl Iterator<Item = (Vec<DenseGemmBatchJob>, Option<CudaGemmMembers>)> {
        let rounds = squarings.iter().flatten().copied().max().unwrap_or(0);
        (0..rounds)
            .rev()
            .map(move |round| self.squarings(|block, member| squarings[block][member] > round))
    }
}

/// `dst = lhs rhs` for `jobs`, which write disjoint blocks; the rest of `dst`
/// keeps its values.
fn products_into<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    (jobs, members): (&[DenseGemmBatchJob], Option<CudaGemmMembers>),
    dst: &mut CudaDenseStorage,
    [lhs, rhs]: [&CudaDenseStorage; 2],
) -> Result<(), Error> {
    let products = CudaProducts {
        ops: [MatrixOp::Identity; 2],
        jobs,
        coefficients: &vec![1.0; jobs.len()],
    };
    let (one, zero) = (
        <D as symtn_dense::CudaScalar>::ONE,
        <D as symtn_dense::CudaScalar>::ZERO,
    );
    cuda_products_into::<D, f64>(cuda, products, dst, lhs, rhs, members, one, zero)?;
    Ok(())
}

/// Linear combinations of whole payloads of one layout, one launch per term.
struct Combination<'a> {
    blocks: Blocks<'a>,
    table: CudaMoveTable,
}

impl<'a> Combination<'a> {
    fn new(cuda: &mut CudaDenseContext, blocks: Blocks<'a>) -> Result<Self, Error> {
        let whole = CudaMoveItem {
            kind: CudaMoveKind::Move,
            dims: vec![blocks.len, blocks.members],
            dst_strides: vec![1, blocks.len],
            src_strides: vec![1, blocks.len],
            dst_offset: 0,
            src_offset: 0,
            coefficient: None,
            theta_bits: None,
            conjugate: false,
            sources: None,
        };
        let table = CudaMoveTable::upload(cuda, &unit_move_table(&[whole], NAME)?);
        let table = table.map_err(dense_err)?;
        Ok(Self {
            blocks,
            table: table.ok_or_else(|| internal_layout_error("an empty CUDA exponential"))?,
        })
    }

    /// `sum + Σ coefficient * term`.
    fn add<D: CudaFactorizationPayload>(
        &self,
        cuda: &mut CudaDenseContext,
        mut sum: CudaStorage<D>,
        terms: &[(f64, &CudaStorage<D>)],
    ) -> Result<CudaStorage<D>, Error> {
        for &(coefficient, term) in terms {
            let operands = CudaMoveOperands {
                source: &term.0,
                destination: &mut sum.0,
                workspace: None,
                coefficients: None,
                second: None,
                members: None,
            };
            let coefficient = D::from_real(coefficient);
            let beta = CudaRegionBeta::Accumulate;
            symtn_dense::cuda_move_launch(cuda, &self.table, 0, operands, coefficient, beta)
                .map_err(dense_err)?;
        }
        Ok(sum)
    }

    /// `Σ coefficient * term`.
    fn sum<D: CudaFactorizationPayload>(
        &self,
        cuda: &mut CudaDenseContext,
        terms: &[(f64, &CudaStorage<D>)],
    ) -> Result<CudaStorage<D>, Error> {
        let zero = zeroed_members(cuda, self.blocks.len, self.blocks.members)?;
        self.add(cuda, zero, terms)
    }
}

/// `exp(A) = Y Yᴴ` with `Y = V exp(D/2)` for Hermitian blocks `A = V D Vᴴ`, as
/// the Host forms it.
fn exp_hermitian<R, D: CudaFactorizationPayload>(
    engines: &mut Engines<'_>,
    source: &CudaStorage<D>,
    routes: &StackRoutes<R>,
    blocks: Blocks<'_>,
) -> Result<CudaStorage<D>, Error> {
    let Blocks { members, len, .. } = blocks;
    let job = |(index, &(offset, order)): (usize, &(usize, usize))| {
        let job = CudaSmallFactorJob {
            src_offset: offset,
            rows: order,
            cols: order,
            left_offset: offset,
            right_offset: 0,
            diagonal_offset: offset,
        };
        (index, job)
    };
    let jobs = FactorJobs {
        op: CudaSmallFactorOp::Eigh(CudaEighForm::Full),
        blocks: blocks.list.iter().enumerate().map(job).collect(),
        members,
        source_len: len,
        left_len: len,
        right_len: 0,
        middle_len: len,
        identities: [Vec::new(), Vec::new()],
    };
    let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
    let factors = cuda_factor(&mut lease, source, &jobs).map_err(RegionError::from)?;
    drop(lease);
    let CudaFactors {
        left: v,
        middle: Some(d),
        ..
    } = factors
    else {
        return Err(missing_factor());
    };
    let sectors = routes.source_regions.iter();
    let diagonals: Vec<_> = sectors
        .filter(|region| !region.range().is_empty())
        .zip(blocks.list)
        .map(|(region, &(offset, order))| BlockDiagonal {
            sector: region.coupled(),
            offset,
            step: order + 1,
            count: order,
        })
        .collect();
    let values = cuda_diagonals(engines, &d, (len, members), &diagonals, NAME)?;
    drop(d);
    let half = |value: RealOf<D>| D::from_real((value.into() / 2.0).exp());
    let scales = values.into_iter().flatten().map(half).collect();
    let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
    let cuda = &mut *lease;
    let scales = cuda_diagonal_blocks(cuda, scales, (len, members), &diagonals, NAME)?;
    let y = blocks.product(cuda, [MatrixOp::Identity; 2], [&v, &scales])?;
    drop((v, scales));
    let exp = blocks.product(cuda, [MatrixOp::Identity, MatrixOp::Adjoint], [&y, &y])?;
    drop(y);
    hermitian_part(cuda, blocks.list, (members, len), &exp)
}

/// What the Host decides for blocks that are not Hermitian.
struct Scaling {
    /// Per block, the squarings of each member.
    squarings: Vec<Vec<u32>>,
    /// The offset of a block and member whose balancing is undone, that of its
    /// left factor, behind which the right one lies, and the order.
    undo: Vec<([usize; 2], usize)>,
}

/// Balances and scales every block of the members `data` as the Host
/// exponential does, and appends the factors that undo a balancing. As in a
/// Host stack, a non-finite entry anywhere is refused before a 1-norm that
/// overflows.
fn scale_members<D: CudaFactorizationPayload>(
    data: &mut Vec<D>,
    blocks: Blocks<'_>,
) -> Result<Scaling, Error> {
    require_finite_factor_input(data, FactorFamily::Exp)?;
    let (mut balance, mut factors, mut undo) = (Vec::new(), Vec::new(), Vec::new());
    let mut squarings = Vec::with_capacity(blocks.list.len());
    for &(offset, order) in blocks.list {
        let mut own = Vec::with_capacity(blocks.members);
        for member in 0..blocks.members {
            let (at, start) = (member * blocks.len + offset, factors.len());
            let block = &mut data[at..][..order * order];
            let count = symtn_dense::cuda_scale_for_exp(block, order, &mut balance, &mut factors);
            own.push(count.map_err(exp_error)?);
            if factors.len() > start {
                undo.push(([at, blocks.len * blocks.members + start], order));
            }
        }
        squarings.push(own);
    }
    data.extend(factors);
    Ok(Scaling { squarings, undo })
}

/// `V - U` and `V + U` of the [13/13] Padé approximant
/// `exp(B) = (V - U)⁻¹ (V + U)` of the blocks `b`, with the products of the
/// Host's.
fn pade<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    b: &CudaStorage<D>,
    combination: &Combination<'_>,
) -> Result<[CudaStorage<D>; 2], Error> {
    let blocks = combination.blocks;
    let c = &PADE13_B;
    let mul = |cuda: &mut CudaDenseContext, x: &CudaStorage<D>, y: &CudaStorage<D>| {
        blocks.product(cuda, [MatrixOp::Identity; 2], [x, y])
    };
    let one = factor_members::<D>(cuda, blocks.len, blocks.members, blocks.list)?;
    let p2 = mul(cuda, b, b)?;
    let p4 = mul(cuda, &p2, &p2)?;
    let p6 = mul(cuda, &p2, &p4)?;
    let mut polynomial = |high: [f64; 3], low: [f64; 4]| {
        let terms = [(high[0], &p6), (high[1], &p4), (high[2], &p2)];
        let inner = combination.sum(cuda, &terms)?;
        let outer = mul(cuda, &p6, &inner)?;
        let terms = [(low[0], &p6), (low[1], &p4), (low[2], &p2), (low[3], &one)];
        combination.add(cuda, outer, &terms)
    };
    let odd = polynomial([c[13], c[11], c[9]], [c[7], c[5], c[3], c[1]])?;
    let v = polynomial([c[12], c[10], c[8]], [c[6], c[4], c[2], c[0]])?;
    drop((one, p2, p4, p6));
    let u = mul(cuda, b, &odd)?;
    drop(odd);
    let difference = combination.sum(cuda, &[(1.0, &v), (-1.0, &u)])?;
    let sum = combination.add(cuda, v, &[(1.0, &u)])?;
    Ok([difference, sum])
}

/// Scaling and squaring of blocks that are not all Hermitian.
fn exp_general<R, D: CudaFactorizationPayload>(
    engines: &mut Engines<'_>,
    source: &CudaStorage<D>,
    routes: &StackRoutes<R>,
    blocks: Blocks<'_>,
) -> Result<CudaStorage<D>, Error> {
    let Blocks { members, len, .. } = blocks;
    let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
    let mut payload = source.download(&lease)?;
    let Scaling { squarings, undo } = scale_members(&mut payload, blocks)?;
    let payload = CudaStorage::upload_owned(&lease, payload)?;
    let combination = Combination::new(&mut lease, blocks)?;
    let [divisor, rhs] = pade(&mut lease, &payload, &combination)?;
    drop(lease);
    let divisors = (&divisor, len, &routes.sources[..]);
    let solved = solve_blocks(engines, NAME, divisors, Some(&rhs), routes, members)?;
    let mut image = solved.map_err(|_| singular_error(NAME))?;
    drop((divisor, rhs));

    if undo.is_empty() && squarings.iter().flatten().all(|&count| count == 0) {
        return Ok(image);
    }
    let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
    let cuda = &mut *lease;
    let mut other = combination.sum(cuda, &[(1.0, &image)])?;
    for (jobs, members) in blocks.rounds(&squarings) {
        products_into::<D>(cuda, (&jobs, members), &mut other.0, [&image.0; 2])?;
        std::mem::swap(&mut image, &mut other);
    }
    if !undo.is_empty() {
        let jobs = |right: bool| -> Vec<_> {
            let job = |&([at, factor], order): &([usize; 2], usize)| match right {
                false => square_job([at, factor, at], order),
                true => square_job([at, at, factor + order * order], order),
            };
            undo.iter().map(job).collect()
        };
        let (left, right) = (jobs(false), jobs(true));
        products_into::<D>(cuda, (&left, None), &mut other.0, [&payload.0, &image.0])?;
        products_into::<D>(cuda, (&right, None), &mut image.0, [&other.0, &payload.0])?;
    }
    Ok(image)
}

/// The members of `part`, one after the other, to the places `members` of
/// `output`.
fn place_members<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    part: &CudaStorage<D>,
    members: &[usize],
    len: usize,
    output: &mut CudaStorage<D>,
) -> Result<(), Error> {
    let mut start = 0;
    let runs = members.chunk_by(|a, b| a + 1 == *b).map(|run| {
        let item = CudaMoveItem {
            kind: CudaMoveKind::Move,
            dims: vec![len, run.len()],
            dst_strides: vec![1, len],
            src_strides: vec![1, len],
            dst_offset: run[0] * len,
            src_offset: start * len,
            coefficient: None,
            theta_bits: None,
            conjugate: false,
            sources: None,
        };
        start += run.len();
        item
    });
    let table = unit_move_table(&runs.collect::<Vec<_>>(), NAME)?;
    launch_unit_moves(cuda, part, output, &table)
}

/// The exponential of every block of `routes` ([`exp_routes`]) and each of
/// `members` members of `source`. A member takes the algorithm the Host takes
/// for it; those not Hermitian come first, because only they can hold a
/// non-finite entry.
fn exp_blocks<R, D: CudaFactorizationPayload>(
    engines: &mut Engines<'_>,
    source: &CudaStorage<D>,
    routes: &StackRoutes<R>,
    members: usize,
) -> Result<CudaStorage<D>, Error> {
    let len = routes
        .payload
        .first()
        .ok_or_else(missing_factor)?
        .member_len();
    let list: Vec<_> = routes
        .shapes
        .iter()
        .zip(&routes.sources)
        .map(|(&[order, _], source)| (source.offset, order))
        .collect();
    let blocks = Blocks {
        list: &list,
        members,
        len,
    };
    let mut kinds = [Vec::new(), Vec::new()];
    {
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let cuda = &mut *lease;
        ensure_cuda_owns(cuda, NAME, &[&source.0])?;
        if members == 0 || list.is_empty() {
            return zeroed_members(cuda, len, members);
        }
        let hermitian = symtn_dense::cuda_hermitian_regions_batched::<D>(
            cuda,
            &source.0,
            &list,
            members,
            len,
            exp_hermitian_tol::<D>(),
        )
        .map_err(dense_err)?;
        for (member, blocks) in hermitian.chunks_exact(list.len()).enumerate() {
            kinds[usize::from(!blocks.contains(&false))].push(member);
        }
    }
    let image = |engines: &mut Engines<'_>, source: &CudaStorage<D>, members, hermitian| {
        let blocks = Blocks { members, ..blocks };
        match hermitian {
            true => exp_hermitian(engines, source, routes, blocks),
            false => exp_general(engines, source, routes, blocks),
        }
    };
    if let Some(only) = kinds.iter().position(Vec::is_empty) {
        return image(engines, source, members, only == 0);
    }
    let mut parts = Vec::with_capacity(2);
    for (hermitian, own) in kinds.iter().enumerate() {
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let part = source.gather_members(&mut lease, len, members, own)?;
        drop(lease);
        parts.push(image(engines, &part, own.len(), hermitian == 1)?);
    }
    let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
    let mut output = zeroed_members(&mut lease, len, members)?;
    for (own, part) in kinds.iter().zip(&parts) {
        place_members(&mut lease, part, own, len, &mut output)?;
    }
    Ok(output)
}

impl<R, D> ExpExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R> + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    fn exp(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<TensorMap<R, D, Self>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let source = t.cuda_factor_source(engines, NAME, Some(EndomorphismFamily::Exp))?;
            let routes = exp_routes(t.logical_space()).map_err(device_error::<R>)?;
            let data = exp_blocks(engines, source, &routes, 1).map_err(device_error::<R>)?;
            Ok(TensorMap::published(t.logical_space().clone(), data))
        })
    }

    fn stack_exp(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError> {
        Ok(exp_blocks(
            engines,
            &source.storage,
            routes,
            source.members,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One member-strided job per block that has a squaring left while the
    /// members agree on every block, one job per block and member otherwise.
    #[test]
    fn squarings_are_strided_while_the_members_agree() {
        let blocks = Blocks {
            list: &[(0, 2), (4, 1)],
            members: 3,
            len: 5,
        };
        let offsets = |counts: [[u32; 3]; 2], round| {
            let (jobs, members) = blocks.squarings(|block, member| counts[block][member] > round);
            let strides = members.map(|members| (members.count, members.strides));
            let jobs = jobs.iter().map(|job| (job.dst_offset, job.rows));
            (jobs.collect::<Vec<_>>(), strides)
        };
        let strided = Some((3, [5; 3]));
        let counts = [[2, 3, 2], [1, 1, 1]];
        assert_eq!(offsets(counts, 0), (vec![(0, 2), (4, 1)], strided));
        assert_eq!(offsets(counts, 1), (vec![(0, 2)], strided));
        assert_eq!(offsets(counts, 2), (vec![(5, 2)], None));
    }

    /// Every block and member ends in the buffer the last round writes, squared
    /// as often as its count says, for an odd and an even largest count.
    #[test]
    fn rounds_leave_every_block_in_the_last_buffer() {
        let blocks = Blocks {
            list: &[(0, 1), (1, 1)],
            members: 3,
            len: 2,
        };
        for counts in [
            [[0, 1, 2], [2, 0, 1]],
            [[0, 1, 2], [3, 0, 1]],
            [[1; 3], [2; 3]],
            [[1; 3], [3; 3]],
        ] {
            // Exponents of a common base, so a squaring doubles one.
            let (mut image, mut other) = ([1; 6], [1; 6]);
            for (jobs, members) in blocks.rounds(&counts.map(Vec::from)) {
                let (count, stride) = members.map_or((1, 0), |own| (own.count, own.strides[0]));
                for job in &jobs {
                    for at in (0..count).map(|member| job.dst_offset + member * stride) {
                        other[at] = 2 * image[at];
                    }
                }
                std::mem::swap(&mut image, &mut other);
            }
            let expected: [i32; 6] = std::array::from_fn(|at| 1 << counts[at % 2][at / 2]);
            assert_eq!(image, expected, "{counts:?}");
        }
    }

    /// A 1-norm that overflows is refused, but not before a non-finite entry
    /// of a later member.
    #[test]
    fn a_nonfinite_entry_is_refused_before_an_overflowing_norm() {
        let blocks = Blocks {
            list: &[(0, 2)],
            members: 2,
            len: 4,
        };
        let fault = |mut data: Vec<f64>| scale_members(&mut data, blocks).err();
        let over = [f64::MAX, f64::MAX / 2.0, 0.0, f64::MAX];
        let nan = [f64::NAN, 1.0, 0.0, 1.0];
        let nonfinite = require_finite_factor_input(&nan, FactorFamily::Exp).err();
        assert_eq!(fault([over, nan].concat()), nonfinite.map(Error::from));
        assert_eq!(
            fault([over, [0.0; 4]].concat()),
            Some(Error::from(OperationError::InvalidArgument {
                message: "exp requires coupled-sector blocks with a finite 1-norm",
            }))
        );
    }
}
