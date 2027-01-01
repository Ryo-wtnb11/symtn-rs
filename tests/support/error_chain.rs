//! What every crate's table of wrapper errors uses: a cause that has a cause
//! of its own, and the chain a reporter prints.

use std::error::Error;
use std::fmt;

/// Prints `middle`; its `source` prints `root`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Layered;

#[derive(Debug)]
struct Root;

impl fmt::Display for Layered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("middle")
    }
}

impl fmt::Display for Root {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("root")
    }
}

impl Error for Root {}

impl Error for Layered {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&Root)
    }
}

/// `error` and every `source()` below it, joined as a reporter prints them.
pub fn chain(error: &(dyn Error + 'static)) -> String {
    std::iter::successors(Some(error), |&error| error.source())
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" / ")
}
