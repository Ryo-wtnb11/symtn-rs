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

/// One operand of a stacked solve: the payload of consecutive members, each
/// `member_len` elements, and each solved block's place in a member.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct StackSource<'a, D> {
    pub storage: &'a [D],
    pub member_len: usize,
    pub blocks: &'a [MemberBlock],
}

impl<'a, D> StackSource<'a, D> {
    /// Block `block` of every member through `layout`, the shape and strides of
    /// its view.
    fn read(
        &self,
        block: usize,
        (shape, strides): &'a ([usize; 3], [usize; 3]),
    ) -> Result<DenseRead<'a>, OperationError>
    where
        D: FactorScalar,
    {
        DenseView::new(self.storage, shape, strides, self.blocks[block].offset)
            .map(D::dense_read)
            .map_err(OperationError::Dense)
    }

    /// Block `block` of the members from `member` on.
    ///
    /// # Panics
    ///
    /// If the operand has no such block or member.
    pub fn at(&self, member: usize, block: usize) -> Self {
        Self {
            storage: &self.storage[member * self.member_len..],
            member_len: self.member_len,
            blocks: &self.blocks[block..=block],
        }
    }
}

/// What a solver writes for one block of consecutive members: its factors in
/// [`FactorDest`]'s output order, of scalar `F`, and its spectrum, of scalar
/// `V`. Each slice holds the members' compact column-major outputs one after
/// the other, and is empty for an absent output.
#[doc(hidden)]
pub struct Solved<'a, F, V> {
    pub payload: [&'a mut [F]; 2],
    /// The `[rows, cols]` of one member's factors, zero for an absent one.
    pub shapes: [[usize; 2]; 2],
    pub spectra: &'a mut [V],
    /// The length of one member's spectrum.
    pub spectrum: usize,
}

impl<'a, F, V> Solved<'a, F, V> {
    /// The `outputs` of one block of `members` members, cut off the front of
    /// the slabs `payload` and `spectra`.
    ///
    /// # Panics
    ///
    /// If a slab is shorter than the block's outputs: the caller sizes both
    /// from the same `outputs`.
    #[inline]
    pub fn cut(
        outputs: &[Option<DestinationOutput>; 3],
        members: usize,
        payload: &mut &'a mut [F],
        spectra: &mut &'a mut [V],
    ) -> Self {
        fn front<'a, T>(slab: &mut &'a mut [T], len: usize) -> &'a mut [T] {
            let (front, rest) = std::mem::take(slab).split_at_mut(len);
            *slab = rest;
            front
        }
        let mut solved = Self {
            payload: [&mut [], &mut []],
            shapes: [[0; 2]; 2],
            spectra: &mut [],
            spectrum: 0,
        };
        let mut factors = solved.payload.iter_mut().zip(&mut solved.shapes);
        for output in outputs.iter().flatten() {
            match *output {
                DestinationOutput::Spectrum(len) => {
                    solved.spectra = front(spectra, len * members);
                    solved.spectrum = len;
                }
                DestinationOutput::Factor(shape) => {
                    if let Some((slab, slot)) = factors.next() {
                        *slab = front(payload, shape[0] * shape[1] * members);
                        *slot = shape;
                    }
                }
            }
        }
        solved
    }

    /// The outputs of member `member`.
    ///
    /// # Panics
    ///
    /// If the block has no such member.
    #[inline]
    pub fn member(&mut self, member: usize) -> Solved<'_, F, V> {
        fn part<T>(slab: &mut [T], member: usize, len: usize) -> &mut [T] {
            &mut slab[member * len..][..len]
        }
        let [first, second] = &mut self.payload;
        let [a, b] = self.shapes;
        Solved {
            payload: [
                part(first, member, a[0] * a[1]),
                part(second, member, b[0] * b[1]),
            ],
            shapes: self.shapes,
            spectra: part(self.spectra, member, self.spectrum),
            spectrum: self.spectrum,
        }
    }
}

/// `op` on coupled-sector blocks of a member-major stack, as one executor
/// batch of one input per block: block `i` of `source`, of extents
/// `shapes[i]`, of all `members` is one strided batch input whose batch
/// stride is the member length, solved into item `i` of `solved` and brought
/// to `gauge` where it was solved. A [`DenseFactorization::Solve`] reads its
/// square divisors from `divisor` in the same way. `outputs[i]` is [`destination_outputs`] of block `i`.
/// `F` and `V` are the scalars `op` writes for an input of `D`. The input
/// must already be admitted.
///
/// The operands' blocks, `outputs` and `solved` must have one entry per shape, else the
/// call is an [`OperationError::ElementCountMismatch`] before any solve.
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
pub fn factor_stack_into<'a, E, D, F, V>(
    engine: &mut dyn Engine,
    dense: &mut E,
    (op, gauge): (DenseFactorization, FactorGauge),
    members: usize,
    source: StackSource<'_, D>,
    divisor: Option<StackSource<'_, D>>,
    shapes: &[[usize; 2]],
    outputs: &[[Option<DestinationOutput>; 3]],
    mut solved: impl Iterator<Item = Solved<'a, F, V>>,
    mut failed: impl FnMut(usize, OperationError) -> Result<(), OperationError>,
) -> Result<(), OperationError>
where
    E: DenseExecutor + ?Sized,
    D: FactorScalar,
    F: FactorScalar,
    V: FactorScalar,
{
    let same_count = |actual: usize| {
        if actual == shapes.len() {
            return Ok(());
        }
        Err(OperationError::ElementCountMismatch {
            expected: shapes.len(),
            actual,
        })
    };
    same_count(source.blocks.len())?;
    same_count(divisor.map_or(shapes.len(), |divisor| divisor.blocks.len()))?;
    same_count(outputs.len())?;
    // Shape and strides of each view, the member axis last: per block its
    // input, its divisor if there is one, then its outputs, of which every
    // block has as many. A spectrum uses two of the three axes.
    let arity = outputs
        .first()
        .map_or(0, |outputs| outputs.iter().flatten().count());
    let mut layouts = Vec::with_capacity(shapes.len() * (2 + arity));
    let placed = |operand: &StackSource<'_, D>, block: usize, [rows, cols]: [usize; 2]| {
        let [row, column] = operand.blocks[block].strides;
        ([rows, cols, members], [row, column, operand.member_len])
    };
    for (block, (&shape, outputs)) in shapes.iter().zip(outputs).enumerate() {
        layouts.push(placed(&source, block, shape));
        layouts.extend(divisor.map(|divisor| placed(&divisor, block, [shape[0]; 2])));
        layouts.extend(outputs.iter().flatten().map(|output| match *output {
            DestinationOutput::Spectrum(len) => ([len, members, 0], [1, len, 0]),
            DestinationOutput::Factor([rows, cols]) => {
                ([rows, cols, members], [1, rows, rows * cols])
            }
        }));
    }
    let mut views = layouts.iter();
    let mut inputs = Vec::with_capacity(shapes.len());
    let mut dests = Vec::with_capacity(shapes.len());
    for (block, (outputs, solved)) in outputs.iter().zip(solved.by_ref()).enumerate() {
        let mut next = || {
            views.next().ok_or(OperationError::Internal {
                message: "a stacked factorization block has a view without a layout",
            })
        };
        inputs.push(source.read(block, next()?)?);
        let divisor = match divisor {
            Some(divisor) => Some(divisor.read(block, next()?)?),
            None => None,
        };
        let mut factors = solved.payload.into_iter();
        let mut spectrum = Some(solved.spectra);
        let mut writes = [None, None, None];
        for (write, output) in writes.iter_mut().zip(outputs) {
            let Some(output) = output else { continue };
            let (shape, strides) = next()?;
            *write = match output {
                DestinationOutput::Spectrum(_) => spectrum.take().map(|slab| {
                    DenseViewMut::new(slab, &shape[..2], &strides[..2], 0).map(V::dense_write)
                }),
                DestinationOutput::Factor(_) => factors
                    .next()
                    .map(|slab| DenseViewMut::new(slab, shape, strides, 0).map(F::dense_write)),
            }
            .transpose()
            .map_err(OperationError::Dense)?;
        }
        let dest = FactorDest::new(writes, FactorPlacement::AsComputed).with_gauge(gauge);
        dests.push(match divisor {
            Some(divisor) => dest.with_divisor(divisor),
            None => dest,
        });
    }
    same_count(dests.len() + solved.count())?;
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
