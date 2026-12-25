//! Batch inputs cut along a batch axis into pieces, each a block of its own.

use super::*;

/// The batch axis `job` is cut along: its outermost of more than one entry,
/// the one whose sub-ranges are compact in every destination; `None` for a
/// job that is one item or runs no solve.
pub(super) fn axis<F: FactorInto>(job: &IntoJob<'_, '_, '_>) -> Option<usize> {
    let shape = job.input.shape();
    let batch = shape.get(2..)?;
    let axis = 2 + batch.iter().rposition(|&extent| extent > 1)?;
    (job.sizing.is_none() && solvable::<F>(shape).is_some()).then_some(axis)
}

/// Runs `jobs` with job `j` cut along its [`axis`] into `pieces[j]`
/// ranges, the longer ones first: each a job of its own over a sub-view of
/// the input (and the divisor) and the matching chunk of every compact destination. A cut
/// job's outcome is its lowest failing piece's, whatever the thread order.
pub(super) fn run<F: FactorInto>(
    exec: &mut Exec<'_>,
    jobs: &mut [IntoJob<'_, '_, '_>],
    pieces: &[usize],
    tables: &mut LaneTables,
) -> tenferro_tensor::Result<lanes::Outcome<DenseError>> {
    /// A cut job's axis, and the shapes of its input, of its divisor if it has
    /// one and of each destination view for a longer and a shorter piece.
    struct CutJob {
        axis: usize,
        shapes: [Vec<ShapeVec>; 2],
    }
    let cut: Vec<Option<CutJob>> = jobs
        .iter()
        .zip(pieces)
        .map(|(job, &count)| {
            let axis = axis::<F>(job).filter(|_| count > 1)?;
            let shape = job.input.shape();
            // Every destination view ends in the input's batch extents.
            let from_end = shape.len() - axis;
            let short = shape[axis] / count;
            let shapes = [short + 1, short].map(|extent| {
                std::iter::once(shape)
                    .chain(job.dest.divisor().as_ref().map(DenseRead::shape))
                    .chain(job.dest.views().map(DenseWrite::shape))
                    .map(|shape| {
                        let mut shape: ShapeVec = shape.iter().copied().collect();
                        let axis = shape.len() - from_end;
                        shape[axis] = extent;
                        shape
                    })
                    .collect()
            });
            Some(CutJob { axis, shapes })
        })
        .collect();
    let count = pieces.iter().sum();
    let mut dests = Vec::with_capacity(count);
    let mut heads = Vec::with_capacity(count);
    for ((job, cut), &count) in jobs.iter_mut().zip(&cut).zip(pieces) {
        let mut rest = job.dest.reborrow();
        let head = |input| (input, job.strides.clone(), job.plans.clone(), job.gauge);
        let Some(CutJob { axis, shapes }) = cut else {
            heads.push((head(job.input), job.sizing.take()));
            dests.push(rest);
            continue;
        };
        let longer = job.input.shape()[*axis] % count;
        let mut start = 0;
        for piece in 0..count {
            let [input, others @ ..] = &shapes[usize::from(piece >= longer)][..] else {
                unreachable!("the input's shape comes first")
            };
            heads.push((head(job.input.narrow(*axis, start, input)), None));
            let (divisor, outputs) = others.split_at(usize::from(rest.divisor().is_some()));
            let divisor = rest.divisor().zip(divisor.first());
            let mut dest = rest.split_front(outputs);
            if let Some((divisor, shape)) = divisor {
                dest = dest.with_divisor(divisor.narrow(*axis, start, shape));
            }
            dests.push(dest);
            start += input[*axis];
        }
    }
    let mut parts: Vec<_> = heads
        .into_iter()
        .zip(&mut dests)
        .map(|(((input, strides, plans, gauge), sizing), dest)| IntoJob {
            input,
            strides,
            dest,
            plans,
            sizing,
            gauge,
            outcome: None,
            #[cfg(test)]
            lane_seen: None,
        })
        .collect();
    let run = driver::on_lanes(
        exec,
        &IntoBlocks::<F>(PhantomData),
        &mut parts,
        tables,
        false,
    );
    #[cfg(test)]
    let seen: Vec<_> = parts.iter().map(|part| part.lane_seen).collect();
    let outcomes: Vec<_> = parts.into_iter().map(|part| part.outcome).collect();
    let mut rest = &outcomes[..];
    for (job, &count) in jobs.iter_mut().zip(pieces) {
        let (own, after) = rest.split_at(count);
        #[cfg(test)]
        {
            job.lane_seen = seen[outcomes.len() - rest.len()];
        }
        let failed = own.iter().find(|outcome| matches!(outcome, Some(Err(_))));
        job.outcome = failed.unwrap_or(&own[0]).clone();
        rest = after;
    }
    run
}
