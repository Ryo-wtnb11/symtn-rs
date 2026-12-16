//! The one child-process isolation helper for tests.
//!
//! Test targets include this file with
//! `#[path = ".../tests/support/isolation.rs"] mod isolation;`.

/// Re-executes exactly one test, alone, in a child process: for assertions
/// on absolute process-global state (structure caches, intern tables,
/// allocator counters) that any concurrently running sibling test moves.
/// Call first in the test with a name-unique env var and the test's full
/// libtest path; when it returns `true` the child ran the body and the caller
/// returns.
///
/// The child always runs with `--include-ignored`: the parent runs only when
/// libtest selected it, so an `#[ignore]` device test the parent reached
/// with `--ignored` must run in the child too, not be skipped by it.
///
/// Why the libtest summary is checked and not only the exit status: with
/// `--exact`, a test path that matches nothing exits 0, so a renamed test
/// would pass without running.
pub(crate) fn run_isolated_or_return(isolated_env: &str, test_path: &str) -> bool {
    if std::env::var_os(isolated_env).is_some() {
        return false;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_path, "--include-ignored"])
        .env(isolated_env, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("test result: ok. 1 passed; 0 failed;"),
        "isolated test did not execute exactly once: {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    true
}
