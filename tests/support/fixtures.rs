//! Fixtures several symtn test targets share verbatim.
//!
//! Test targets include this file with
//! `#[path = ".../tests/support/fixtures.rs"] mod fixtures;`. Leg fixtures
//! live in `legs.rs`; the `cuda` helpers serve the Host + CUDA (`Mixed`)
//! device suites.

#![allow(dead_code)]

use symtn::sector::U1FusionRule;
use symtn::typed::{CpuEngine, FactorScalar, FactorizationScalar, Runtime, TensorMap};

/// A host Runtime with one dense thread, so results and allocation counts do
/// not depend on the machine's core count.
pub fn host_runtime() -> Runtime {
    Runtime::new()
}

/// The receiver's own split as leg roles: `rows = 0..nout`.
pub fn codomain_axes<R, D, S>(t: &TensorMap<R, D, S>) -> Vec<usize> {
    (0..t.codomain_rank()).collect()
}

/// The receiver's own split as leg roles: `cols = nout..rank`.
pub fn domain_axes<R, D, S>(t: &TensorMap<R, D, S>) -> Vec<usize> {
    (t.codomain_rank()..t.rank()).collect()
}

/// A payload dtype, with its real spectrum factors brought back to it for a
/// product with the vectors: [`TensorMap::convert`] for a complex payload,
/// and the factor itself for a real one, which has no conversion to itself.
pub trait SpectrumPayload: FactorizationScalar {
    fn from_spectrum<R>(s: &TensorMap<R, <Self as FactorScalar>::Real>) -> TensorMap<R, Self>;
}

macro_rules! spectrum_payload {
    ($($dtype:ty, |$s:ident| $at_payload:expr;)*) => {$(
        impl SpectrumPayload for $dtype {
            fn from_spectrum<R>(
                $s: &TensorMap<R, <Self as FactorScalar>::Real>,
            ) -> TensorMap<R, Self> {
                $at_payload
            }
        }
    )*};
}

spectrum_payload! {
    f32, |s| s.clone();
    f64, |s| s.clone();
    symtn::typed::Complex32, |s| s.convert(&mut CpuEngine::serial()).unwrap();
    symtn::typed::Complex64, |s| s.convert(&mut CpuEngine::serial()).unwrap();
}

/// [`SpectrumPayload::from_spectrum`], the payload dtype from the context.
pub fn at_payload<R, D: SpectrumPayload>(
    s: &TensorMap<R, <D as FactorScalar>::Real>,
) -> TensorMap<R, D> {
    D::from_spectrum(s)
}

/// TensorKit's argument-free `transpose(t)` as leg roles: the full planar
/// rotation, which carries every codomain leg across the boundary and every
/// domain leg back.
pub fn full_rotation<R, D, S>(t: &TensorMap<R, D, S>) -> (Vec<usize>, Vec<usize>) {
    let codomain_rank = t.codomain_rank();
    (
        (codomain_rank..t.rank()).rev().collect(),
        (0..codomain_rank).rev().collect(),
    )
}

/// `got` equals the oracle `want`, both on the Host: spaces exactly and
/// the payload to its dtype's tolerance over `terms` terms, against an
/// oracle that is not all zero.
#[track_caller]
pub fn assert_same<R, D>(what: &str, got: &TensorMap<R, D>, want: &TensorMap<R, D>, terms: usize)
where
    R: symtn::sector::TypedSectorAdmission + std::fmt::Debug,
    D: crate::numerics::Numeric,
{
    assert_eq!(got.codomain(), want.codomain(), "{what}: codomain");
    assert_eq!(got.domain(), want.domain(), "{what}: domain");
    let want = want.dense_data().unwrap();
    assert!(
        want.iter().any(|value| value.wide().norm() > 1e-3),
        "{what}: nonzero oracle"
    );
    crate::numerics::assert_slices_close(what, got.dense_data().unwrap(), want, terms);
}

/// Bytes of each block, in block order, from the block shapes.
pub fn block_bytes(tensor: &TensorMap<U1FusionRule, f64>) -> Vec<u64> {
    tensor
        .blocks()
        .unwrap()
        .map(|(_, block)| (block.rows() * block.cols() * std::mem::size_of::<f64>()) as u64)
        .collect()
}

/// `$got` equals `$want`, both on the Host, to within `1e-12` of `$want`'s
/// norm (a macro: the operations' bounds name crate-private dispatch
/// traits).
#[allow(unused_macros)]
macro_rules! assert_tensors_close {
    ($cpu:expr, $got:expr, $want:expr $(,)?) => {{
        let (got, want) = (&$got, &$want);
        let error = got
            .axpby($cpu, 1.0.into(), want, (-1.0).into())
            .unwrap()
            .norm($cpu)
            .unwrap();
        let scale = want.norm($cpu).unwrap().max(1.0);
        assert!(error <= 1e-12 * scale, "{error}");
    }};
}
#[allow(unused_imports)]
pub(crate) use assert_tensors_close;

/// Orders process-global cache clears against provider-query and
/// cache-count windows across every file of one test binary: a test that
/// clears holds [`cache_exclusive`] for its whole body, a test that counts
/// holds [`cache_shared`], so a sibling's clear cannot land between a
/// warm-up and a measured call. Cooperative, and poison-tolerant so one
/// failing test does not cascade.
static CACHE_TEST_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

pub fn cache_shared() -> std::sync::RwLockReadGuard<'static, ()> {
    CACHE_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

pub fn cache_exclusive() -> std::sync::RwLockWriteGuard<'static, ()> {
    CACHE_TEST_LOCK.write().unwrap_or_else(|e| e.into_inner())
}

#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub use cuda::*;

#[cfg(feature = "cuda")]
mod cuda {
    use std::collections::BTreeSet;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use symtn::expert::{cuda_transfer_stats, CudaTransferStats, Device};
    use symtn::sector::TypedSectorAdmission;
    use symtn::typed::{
        BlockShape, CpuEngine, CudaDeviceId, CudaEngine, CudaPayload, CudaStorage, FactorScalar,
        HeteroEngine, TensorMap,
    };

    use super::{at_payload, SpectrumPayload};

    /// [`at_payload`] of a device spectrum, by way of the Host.
    pub fn device_at_payload<R: TypedSectorAdmission, D: SpectrumPayload + CudaPayload>(
        cuda: &mut CudaEngine,
        s: &TensorMap<R, <D as FactorScalar>::Real, CudaStorage<<D as FactorScalar>::Real>>,
    ) -> TensorMap<R, D, CudaStorage<D>> {
        let host: TensorMap<R, D> = at_payload(&s.place(&mut CpuEngine::serial()).unwrap());
        host.place(cuda).unwrap()
    }

    pub const H: Device = Device::Host;
    pub const G: Device = Device::Cuda(0);

    /// A serial CPU engine beside device 0's engine.
    pub fn hetero() -> HeteroEngine {
        let cuda = CudaEngine::open(CudaDeviceId::from_ordinal(0))
            .expect("CUDA device 0 must be available for the device suite");
        HeteroEngine::new(CpuEngine::serial(), [cuda]).unwrap()
    }

    /// Odd blocks on device 0, even blocks on the Host.
    pub fn alternating(block: BlockShape) -> Device {
        if block.index % 2 == 1 {
            G
        } else {
            H
        }
    }

    /// Block `i` on `devices[i]`.
    pub fn at<const N: usize>(devices: [Device; N]) -> impl Fn(BlockShape) -> Device {
        move |block| devices[block.index]
    }

    /// The device parts of a residency: its distinct devices other than the
    /// Host.
    pub fn device_parts(devices: impl IntoIterator<Item = Device>) -> u64 {
        let parts: BTreeSet<Device> = devices.into_iter().filter(|&d| d != H).collect();
        parts.len() as u64
    }

    /// Counters accrued while `run` runs.
    pub fn counted(run: impl FnOnce()) -> CudaTransferStats {
        let before = cuda_transfer_stats();
        run();
        delta(cuda_transfer_stats(), before)
    }

    /// `body`'s value with the counters accrued while it runs.
    pub fn counted_with<T>(body: impl FnOnce() -> T) -> (T, CudaTransferStats) {
        let before = cuda_transfer_stats();
        let value = body();
        (value, delta(cuda_transfer_stats(), before))
    }

    /// `body`'s value, asserting it downloads nothing: the device op did
    /// not round-trip through the Host.
    pub fn on_device<T>(what: &str, body: impl FnOnce() -> T) -> T {
        let (value, stats) = counted_with(body);
        assert_eq!(stats.d2h_calls, 0, "{what}: no download");
        value
    }

    /// `(H2D, D2H)` bytes moved while `run` runs.
    pub fn moved(run: impl FnOnce()) -> (u64, u64) {
        let stats = counted(run);
        (stats.h2d_bytes, stats.d2h_bytes)
    }

    static SERIAL: Mutex<()> = Mutex::new(());

    /// Serializes the device tests of one binary, whose counters are
    /// process-wide; a failing test does not poison the rest.
    pub fn serial() -> MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Transfer and kernel counters accrued between `before` and `after`.
    pub fn delta(after: CudaTransferStats, before: CudaTransferStats) -> CudaTransferStats {
        CudaTransferStats {
            h2d_calls: after.h2d_calls - before.h2d_calls,
            h2d_bytes: after.h2d_bytes - before.h2d_bytes,
            d2h_calls: after.d2h_calls - before.d2h_calls,
            d2h_bytes: after.d2h_bytes - before.d2h_bytes,
            device_allocs: after.device_allocs - before.device_allocs,
            gemm_calls: after.gemm_calls - before.gemm_calls,
            solver_calls: after.solver_calls - before.solver_calls,
            copy_calls: after.copy_calls - before.copy_calls,
            elementwise_calls: after.elementwise_calls - before.elementwise_calls,
            gauge_ops: after.gauge_ops - before.gauge_ops,
            move_launches: after.move_launches - before.move_launches,
            grouped_gemm_launches: after.grouped_gemm_launches - before.grouped_gemm_launches,
            small_factor_launches: after.small_factor_launches - before.small_factor_launches,
        }
    }
}
