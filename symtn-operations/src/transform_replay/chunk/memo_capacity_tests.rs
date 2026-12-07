use super::*;

/// Purpose: evicting a same-sized structure reuses every decision buffer
/// without allocating, freeing buffers, or growing its capacity charge.
#[test]
fn movement_eviction_reuses_chunk_buffer_capacities() {
    let _serial = crate::counting_alloc::serial();
    let identities: Vec<_> = (0..=16).map(|_| Arc::new(())).collect();
    let key = movement_width::DecisionKey {
        budget: 2,
        carries_team: true,
        generation: 0,
        strategy: tenferro_cpu::CpuBatchStrategy::Auto,
        bytes: core::mem::size_of::<f64>(),
        reads_destination: false,
        replays_plans: false,
        destination_len: 0,
        destination_capacity: 0,
        members: 1,
    };
    let build = |widths: &mut Vec<usize>, chunks: &mut Vec<ChunkMovement>| {
        widths.extend([1, 2, 3]);
        if chunks.is_empty() {
            chunks.push(ChunkMovement::default());
        }
        let chunk = &mut chunks[0];
        chunk.groups.clear();
        chunk.groups.extend([0, 1]);
        chunk.runs.clear();
        chunk.runs.extend([0, 1]);
        chunk.prefix.clear();
        chunk
            .prefix
            .extend([crate::movement_counts::Job::default(); 2]);
        Ok(())
    };
    let mut memo = movement_width::WidthMemo::default();
    for identity in &identities[..identities.len() - 1] {
        memo.update(
            key,
            Arc::downgrade(identity),
            core::iter::once(std::time::Duration::ZERO),
            false,
            build,
        )
        .unwrap();
    }
    let retained = memo.retained_bytes();
    let ((), allocations) = crate::counting_alloc::measure(|| {
        memo.update(
            key,
            Arc::downgrade(identities.last().unwrap()),
            core::iter::once(std::time::Duration::ZERO),
            false,
            build,
        )
        .unwrap();
    });
    assert_eq!(allocations.calls, 0);
    assert_eq!(allocations.frees, 0);
    assert_eq!(memo.retained_bytes(), retained);
}
