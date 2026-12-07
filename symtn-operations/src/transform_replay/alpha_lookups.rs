use std::sync::{Mutex, MutexGuard, PoisonError};

static WATCHED: Mutex<Option<(usize, usize)>> = Mutex::new(None);
static WATCHERS: Mutex<()> = Mutex::new(());

pub(super) fn add(table: usize) {
    let mut watched = WATCHED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((watched, count)) = watched.as_mut() {
        if *watched == table {
            *count += 1;
        }
    }
}

/// Counts the lookups in `table` (its address) until the watch drops.
pub(crate) struct Watch {
    _one_at_a_time: MutexGuard<'static, ()>,
}

pub(crate) fn watch(table: usize) -> Watch {
    let guard = WATCHERS.lock().unwrap_or_else(PoisonError::into_inner);
    *WATCHED.lock().unwrap_or_else(PoisonError::into_inner) = Some((table, 0));
    Watch {
        _one_at_a_time: guard,
    }
}

impl Watch {
    /// The lookups counted so far.
    pub(crate) fn take(self) -> usize {
        WATCHED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .map_or(0, |(_, count)| count)
    }
}
