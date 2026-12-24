//! The dense half of every stacked factorization: one strided batch input per
//! coupled sector, solved into the caller's slabs.

use super::*;
use symtn_dense::Engine;

/// A strided column-major matrix within one member of a stack: entry
/// `(i, j)` is at `offset + i * strides[0] + j * strides[1]`. A spectrum on
/// a dense diagonal is one column whose row stride is the diagonal's step.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct MemberBlock {
    pub offset: usize,
    pub strides: [usize; 2],
}

/// What a solver writes for one block of consecutive members: its factors in
/// [`FactorDest`]'s output order and its real spectrum. Each slice holds the
/// members' compact column-major outputs one after the other, and is empty
/// for an absent output.
#[doc(hidden)]
pub struct Solved<'a, D: FactorScalar> {
    pub payload: [&'a mut [D]; 2],
    /// The row count of each factor.
    pub rows: [usize; 2],
    pub real: &'a mut [D::Real],
}

impl<'a, D: FactorScalar> Solved<'a, D> {
    /// The `outputs` of one block of `members` members, cut off the front of
    /// the slabs `payload` and `real`.
    #[inline]
    pub fn cut(
        outputs: &[Option<DestinationOutput>; 3],
        members: usize,
        payload: &mut &'a mut [D],
        real: &mut &'a mut [D::Real],
    ) -> Self {
        fn front<'a, T>(slab: &mut &'a mut [T], len: usize) -> &'a mut [T] {
            let (front, rest) = std::mem::take(slab).split_at_mut(len);
            *slab = rest;
            front
        }
        let mut solved = Self {
            payload: [&mut [], &mut []],
            rows: [0; 2],
            real: &mut [],
        };
        let mut factors = solved.payload.iter_mut().zip(&mut solved.rows);
        for output in outputs.iter().flatten() {
            match *output {
                DestinationOutput::Spectrum(len) => solved.real = front(real, len * members),
                DestinationOutput::Factor([rows, cols]) => {
                    if let Some(factor) = factors.next() {
                        *factor.0 = front(payload, rows * cols * members);
                        *factor.1 = rows;
                    }
                }
            }
        }
        solved
    }

    /// The outputs of member `member` of `members`.
    #[inline]
    pub fn member(&mut self, member: usize, members: usize) -> Solved<'_, D> {
        fn part<T>(slab: &mut [T], member: usize, members: usize) -> &mut [T] {
            let len = slab.len() / members;
            &mut slab[member * len..][..len]
        }
        Solved {
            payload: self
                .payload
                .each_mut()
                .map(|slab| part(slab, member, members)),
            rows: self.rows,
            real: part(self.real, member, members),
        }
    }
}

/// `op` on coupled-sector blocks of a member-major stack, as one executor
/// batch of one input per block: block `i`, of extents `shapes[i]` at
/// `sources[i]`, of all `members` is one strided batch input whose batch
/// stride is `member_len`, solved into item `i` of `solved` and brought to `gauge`
/// where it was solved. `outputs[i]` is [`destination_outputs`] of block `i`.
/// The input must already be admitted.
///
/// `failed` receives each failing block's index and error, in block order,
/// and stops the batch by returning an error. The solver reports one status
/// per batch input, so a failure names no member, and that block's outputs
/// are unspecified.
///
/// Why slabs, not destinations in a member-major output: there the sectors'
/// blocks interleave, which disjoint mutable views cannot express.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn factor_stack_into<'a, E, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    (op, gauge): (DenseFactorization, FactorGauge),
    storage: &[D],
    (member_len, members): (usize, usize),
    shapes: &[[usize; 2]],
    sources: &[MemberBlock],
    outputs: &[[Option<DestinationOutput>; 3]],
    solved: impl Iterator<Item = Solved<'a, D>>,
    mut failed: impl FnMut(usize, OperationError) -> Result<(), OperationError>,
) -> Result<(), OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
{
    // Shape and strides of each view, the member axis last. A spectrum's
    // third extent is unused.
    let layouts = shapes
        .iter()
        .zip(sources)
        .zip(outputs)
        .map(|((&[rows, cols], source), outputs)| {
            let [row, column] = source.strides;
            let read = ([rows, cols, members], [row, column, member_len]);
            let writes = outputs.map(|output| match output {
                None => ([0; 3], [0; 3]),
                Some(DestinationOutput::Spectrum(len)) => ([len, members, 0], [1, len, 0]),
                Some(DestinationOutput::Factor([rows, cols])) => {
                    ([rows, cols, members], [1, rows, rows * cols])
                }
            });
            (read, writes)
        })
        .collect::<Vec<_>>();
    let inputs = sources
        .iter()
        .zip(&layouts)
        .map(|(source, ((shape, strides), _))| {
            DenseView::new(storage, shape, strides, source.offset).map(D::dense_read)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(OperationError::Dense)?;
    let mut dests = solved
        .zip(outputs)
        .zip(&layouts)
        .map(|((solved, outputs), (_, writes))| {
            let mut factors = solved.payload.into_iter();
            let mut spectrum = Some(solved.real);
            let mut views = [None, None, None];
            for ((view, output), (shape, strides)) in views.iter_mut().zip(outputs).zip(writes) {
                *view = match output {
                    Some(DestinationOutput::Spectrum(_)) => spectrum
                        .take()
                        .map(|slab| {
                            DenseViewMut::new(slab, &shape[..2], &strides[..2], 0)
                                .map(<D::Real as DenseBlockScalar>::dense_write)
                        })
                        .transpose()?,
                    Some(DestinationOutput::Factor(_)) => factors
                        .next()
                        .map(|slab| DenseViewMut::new(slab, shape, strides, 0).map(D::dense_write))
                        .transpose()?,
                    None => None,
                };
            }
            Ok(FactorDest::new(views, FactorPlacement::AsComputed).with_gauge(gauge))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(OperationError::Dense)?;
    factorize_batch_into_staged(
        engine,
        dense,
        op,
        &inputs,
        &mut dests,
        |block, _, outcome| match outcome {
            Ok(()) => Ok(()),
            Err(failure) => failed(block, OperationError::Dense(failure.into_error())),
        },
    )
}
