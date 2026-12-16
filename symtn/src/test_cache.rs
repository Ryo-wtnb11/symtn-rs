//! Test support for the process-global structure caches.

use crate::cache::{StructureCacheInfo, StructureCacheKind};

/// The process-global completed-transformer cache.
pub(crate) fn completed() -> StructureCacheInfo {
    crate::cache::stats()
        .into_iter()
        .find(|info| info.kind() == StructureCacheKind::CompletedTreeTransformer)
        .expect("every structure cache kind reports")
}

#[path = "../../tests/support/isolation.rs"]
mod isolation;
pub(crate) use isolation::run_isolated_or_return;

#[cfg(test)]
mod tests {
    /// Stands in for an `#[ignore]` device test that isolates itself.
    #[test]
    #[ignore = "run through ignored_isolated_tests_execute_in_their_child"]
    fn ignored_isolated_probe() {
        if super::run_isolated_or_return(
            "SYMTN_TEST_CACHE_IGNORED_PROBE",
            "test_cache::tests::ignored_isolated_probe",
        ) {
            return;
        }
        assert!(std::env::var_os("SYMTN_TEST_CACHE_IGNORED_PROBE").is_some());
    }

    #[test]
    fn ignored_isolated_tests_execute_in_their_child() {
        // What: an ignored test run with `--ignored` re-runs its body in the
        // isolated child exactly once instead of failing the helper's
        // "exactly once" check because the child skipped it.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "test_cache::tests::ignored_isolated_probe",
                "--ignored",
            ])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed; 0 failed;"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
