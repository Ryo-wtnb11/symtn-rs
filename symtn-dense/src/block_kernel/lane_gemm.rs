//! The block GEMM at token level: one prepared product that a Host region's
//! lane runs on its own serial token.
//!
//! The batch entry ([`gemm_batch_into`](super::gemm)) places its jobs on the
//! engine's lanes itself, so a caller already inside a region cannot use it:
//! that would re-enter the engine. A lane-sliced replay instead prepares the
//! plan of each product before the region and runs it from inside, on the
//! lane's token. The plan, the geometry family and its cache entries are the
//! batch path's own ([`Geometry`], [`erased_plan`], [`execute_erased`]).

use std::sync::Arc;

use num_complex::{Complex32, Complex64};

use super::gemm::{erased_plan, execute_erased, ErasedPlan, Geometry};
use crate::lanes::Exec;
use crate::{DenseDType, DenseError, DenseGemmBatchJob, DenseRead, DenseWrite, MatrixOp};

/// A prepared column-major product `d[m x n] = a[m x k] · b[k x n]` that a
/// Host region runs on one lane's token. No prior value of `d` is read.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct LaneGemm {
    plan: Arc<ErasedPlan>,
    dtype: DenseDType,
    mkn: [usize; 3],
}

impl LaneGemm {
    /// Before the lane fork, on the caller thread: the plan of
    /// `(rows, contracted, cols)` at
    /// `dtype` from the process-global `StructureCacheKind::GemmPlans`
    /// cache, built on a miss. Only `F32`, `F64`, `C32` and `C64` are
    /// products.
    pub fn prepare(
        dtype: DenseDType,
        rows: usize,
        contracted: usize,
        cols: usize,
    ) -> Result<Self, DenseError> {
        let job = DenseGemmBatchJob {
            dst_offset: 0,
            lhs_offset: 0,
            rhs_offset: 0,
            rows,
            contracted,
            cols,
        };
        let geometry = Geometry::new(&job, [MatrixOp::Identity; 2])?;
        let plan = match dtype {
            DenseDType::F32 => erased_plan::<f32>(geometry)?,
            DenseDType::F64 => erased_plan::<f64>(geometry)?,
            DenseDType::C32 => erased_plan::<Complex32>(geometry)?,
            DenseDType::C64 => erased_plan::<Complex64>(geometry)?,
            DenseDType::I32 | DenseDType::I64 | DenseDType::Bool => return Err(unsupported(dtype)),
        };
        Ok(Self {
            plan,
            dtype,
            mkn: [rows, contracted, cols],
        })
    }

    /// The scratch bytes one lane's tile of products may hold: half this
    /// host's L1 data cache (the performance cores' on a heterogeneous
    /// part), as tcontract's kernel probes it once per process for its own
    /// blocking (sysfs, then `CPUID`, then `sysctl`), or half of the
    /// kernel's conservative 32 KiB default when no probe answers.
    ///
    /// Why half the L1d: a tile's scratch is written and read once while its
    /// source and destination streams pass through, so it must leave L1d
    /// room for their lines; why this host's and not the smallest in use: a
    /// tile pays a fixed cost per kernel call, so a tile smaller than the
    /// host allows spreads that cost over fewer rows.
    pub fn tile_bytes() -> usize {
        tcontract_kernel::blocking::hierarchy().l1d.size / 2
    }

    /// The bytes this handle keeps alive: itself and its plan, as the plan
    /// counts its own allocations. A plan shared by several handles, or also
    /// held by the `GemmPlans` cache, is counted by each.
    pub fn retained_bytes(&self) -> usize {
        fn plan<T: tcontract::api::Scalar>(plan: &ErasedPlan) -> usize {
            plan.downcast_ref::<tcontract::Plan<T>>()
                .map_or(0, tcontract::Plan::retained_bytes)
        }
        core::mem::size_of::<Self>()
            + match self.dtype {
                DenseDType::F32 => plan::<f32>(&*self.plan),
                DenseDType::F64 => plan::<f64>(&*self.plan),
                DenseDType::C32 => plan::<Complex32>(&*self.plan),
                DenseDType::C64 => plan::<Complex64>(&*self.plan),
                DenseDType::I32 | DenseDType::I64 | DenseDType::Bool => 0,
            }
    }

    /// The product's rows `m`.
    pub fn rows(&self) -> usize {
        self.mkn[0]
    }

    /// The estimated serial time in nanoseconds of a `rows x contracted x
    /// cols` product at `dtype`: tcontract's `ns_per_flop` over two flops a
    /// multiply-add, four multiply-adds a complex one, as the batch
    /// scheduler prices a GEMM block.
    pub fn estimate_ns(dtype: DenseDType, rows: usize, contracted: usize, cols: usize) -> f64 {
        let complex = if matches!(dtype, DenseDType::C32 | DenseDType::C64) {
            4.0
        } else {
            1.0
        };
        2.0 * rows as f64 * contracted as f64 * cols as f64 * complex * tcontract::ns_per_flop()
    }

    /// Inside a region, on the lane's token. `a`, `b` and `d` are flat
    /// views (one axis of unit stride) of exactly `m·k`, `k·n` and `m·n`
    /// elements of the prepared dtype; anything else is refused before any
    /// write.
    pub fn run(
        &self,
        exec: &mut Exec<'_>,
        d: DenseWrite<'_>,
        a: DenseRead<'_>,
        b: DenseRead<'_>,
    ) -> Result<(), DenseError> {
        match (d, a, b) {
            (DenseWrite::F32(mut d), DenseRead::F32(a), DenseRead::F32(b)) => self.typed(
                DenseDType::F32,
                1.0,
                exec,
                flat_mut(&mut d),
                flat(&a),
                flat(&b),
            ),
            (DenseWrite::F64(mut d), DenseRead::F64(a), DenseRead::F64(b)) => self.typed(
                DenseDType::F64,
                1.0,
                exec,
                flat_mut(&mut d),
                flat(&a),
                flat(&b),
            ),
            (DenseWrite::C32(mut d), DenseRead::C32(a), DenseRead::C32(b)) => self.typed(
                DenseDType::C32,
                Complex32::ONE,
                exec,
                flat_mut(&mut d),
                flat(&a),
                flat(&b),
            ),
            (DenseWrite::C64(mut d), DenseRead::C64(a), DenseRead::C64(b)) => self.typed(
                DenseDType::C64,
                Complex64::ONE,
                exec,
                flat_mut(&mut d),
                flat(&a),
                flat(&b),
            ),
            (d, _, _) => Err(unsupported(d.dtype())),
        }
    }

    fn typed<T: tcontract::api::Scalar + Default>(
        &self,
        dtype: DenseDType,
        one: T,
        exec: &mut Exec<'_>,
        d: &mut [T],
        a: &[T],
        b: &[T],
    ) -> Result<(), DenseError> {
        let [m, k, n] = self.mkn;
        if dtype != self.dtype || a.len() != m * k || b.len() != k * n || d.len() != m * n {
            return Err(DenseError::Unsupported {
                op: "lane_gemm",
                message: format!(
                    "a {m}x{k}x{n} product at {:?} needs flat {dtype:?} views of {}, {} and {} elements",
                    self.dtype,
                    m * k,
                    k * n,
                    m * n
                ),
            });
        }
        execute_erased::<T>(&*self.plan, exec, one, a, b, d)
    }
}

/// A flat view's elements: one axis of unit stride from its offset, or
/// none for any other view, which the length check then refuses.
fn flat<'a, T>(view: &crate::DenseView<'a, T>) -> &'a [T] {
    match (view.shape(), view.strides()) {
        (&[len], &[1]) => view
            .data()
            .get(view.offset()..)
            .and_then(|data| data.get(..len))
            .unwrap_or_default(),
        _ => &[],
    }
}

fn flat_mut<'b, T>(view: &'b mut crate::DenseViewMut<'_, T>) -> &'b mut [T] {
    let (shape, strides, offset) = (view.shape(), view.strides(), view.offset());
    match (shape, strides) {
        (&[len], &[1]) => view
            .data_mut()
            .get_mut(offset..)
            .and_then(|data| data.get_mut(..len))
            .unwrap_or_default(),
        _ => &mut [],
    }
}

fn unsupported(dtype: DenseDType) -> DenseError {
    DenseError::Unsupported {
        op: "lane_gemm",
        message: format!("{dtype:?} is not a product dtype"),
    }
}

#[cfg(test)]
mod tests;
