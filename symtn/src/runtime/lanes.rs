use super::*;

pub(crate) type CoefficientCtx<D, C> = TensorContractFusionExecutionContext<
    D,
    DenseTreeTransformOperations,
    DenseTreeTransformOperations,
    C,
>;
pub type Ctx<D> = CoefficientCtx<D, f64>;

mod coefficient_lane_private {
    pub trait Sealed<C> {}

    impl<T: crate::typed::ScalarOps> Sealed<f64> for T {}
    impl Sealed<num_complex::Complex64> for num_complex::Complex64 {}
}

/// Selects one of the three payload/coefficient pairs of an execution context.
///
/// This stays private to the crate: provider scalar compatibility is a static
/// execution detail, not another public context type.
pub(crate) trait MultiplicityFreeCoefficientLane<C: symtn_tensors::DenseBlockScalar>:
    ScalarOps + symtn_tensors::RecouplingCoefficientAction<C> + coefficient_lane_private::Sealed<C>
{
    fn lane(context: &mut TensorExecutionContext) -> Result<&mut CoefficientCtx<Self, C>, Error>;
}
/// The supported payload/coefficient execution contexts for one rule lane
/// (multiplicity-free or Generic). Existing operations dispatch on the stored dtype to the
/// real-coefficient lanes. A lane is built on first use: an operation runs on
/// one payload dtype, so building every lane would charge each call for lanes
/// it never names. A lane holds descriptors and scratch only; every operation
/// runs on the caller's engine.
///
/// The first lane a context names is stored inline, so a standalone
/// operation, which names one, allocates no lane. Later lanes of other dtypes
/// are boxed, so moving the context copies at most one lane per `Ctxs`.
#[derive(Default)]
pub struct Ctxs {
    first: Option<FirstLane>,
    f64: Option<Box<Ctx<f64>>>,
    c64: Option<Box<Ctx<Complex64>>>,
    f32: Option<Box<Ctx<f32>>>,
    c32: Option<Box<Ctx<Complex32>>>,
}

enum FirstLane {
    F64(Ctx<f64>),
    C64(Ctx<Complex64>),
    F32(Ctx<f32>),
    C32(Ctx<Complex32>),
}

fn built<T: Default>(lane: &mut Option<Box<T>>) -> &mut T {
    lane.get_or_insert_with(Box::default)
}

macro_rules! lane_accessor {
    ($name:ident, $field:ident, $variant:ident, $ty:ty) => {
        pub(crate) fn $name(&mut self) -> &mut Ctx<$ty> {
            let first = self
                .first
                .get_or_insert_with(|| FirstLane::$variant(Ctx::default()));
            match first {
                FirstLane::$variant(lane) => lane,
                _ => built(&mut self.$field),
            }
        }
    };
}

/// The dense executors' kept call scratch of one lane: its tree-transform
/// and its contraction executor.
fn dense_scratch_bytes<D, C>(lane: &CoefficientCtx<D, C>) -> usize
where
    D: symtn_tensors::DenseBlockScalar + symtn_tensors::RecouplingCoefficientAction<C>,
    C: symtn_tensors::DenseBlockScalar,
    DenseTreeTransformOperations:
        symtn_tensors::TreeTransformBackend<D, C> + symtn_tensors::TensorContractBackend<D, C>,
{
    lane.tree_context()
        .backend()
        .dense()
        .retained_bytes()
        .saturating_add(lane.contract_backend().dense().retained_bytes())
}

/// The whole retained ledger of one lane: its own buffers and both dense
/// executors' staging.
fn lane_retained_bytes<D, C>(lane: &CoefficientCtx<D, C>) -> usize
where
    D: symtn_tensors::DenseBlockScalar + symtn_tensors::RecouplingCoefficientAction<C>,
    C: symtn_tensors::DenseBlockScalar,
    DenseTreeTransformOperations: symtn_tensors::TreeTransformBackend<
        D,
        C,
        Workspace = symtn_tensors::TreeTransformWorkspace<D>,
    >,
{
    lane.retained_bytes()
        .saturating_add(dense_scratch_bytes(lane))
}

/// Offers one lane's payload-sized buffers to `shed`
/// (`TensorContractFusionExecutionContext::shed_payload_buffers`); the dense
/// executors' staging holds GEMM geometry and plans, not payload, and is kept.
fn shed_lane<D, C>(lane: &mut CoefficientCtx<D, C>, shed: &mut dyn FnMut(usize) -> bool)
where
    D: symtn_tensors::DenseBlockScalar + symtn_tensors::RecouplingCoefficientAction<C>,
    C: symtn_tensors::DenseBlockScalar,
    DenseTreeTransformOperations: symtn_tensors::TreeTransformBackend<
        D,
        C,
        Workspace = symtn_tensors::TreeTransformWorkspace<D>,
    >,
{
    lane.shed_payload_buffers(shed);
}

/// [`lane_retained_bytes`] of a boxed lane, plus its box.
fn boxed_lane_retained_bytes<T>(lane: &Option<Box<T>>, bytes: impl Fn(&T) -> usize) -> usize {
    lane.as_deref().map_or(0, |lane| {
        bytes(lane).saturating_add(std::mem::size_of::<T>())
    })
}

impl Ctxs {
    /// The retained ledger of every built lane, the boxes of later lanes
    /// included (the first lane is stored inline).
    pub(crate) fn retained_bytes(&self) -> usize {
        let first = match &self.first {
            None => 0,
            Some(FirstLane::F64(lane)) => lane_retained_bytes(lane),
            Some(FirstLane::C64(lane)) => lane_retained_bytes(lane),
            Some(FirstLane::F32(lane)) => lane_retained_bytes(lane),
            Some(FirstLane::C32(lane)) => lane_retained_bytes(lane),
        };
        [
            first,
            boxed_lane_retained_bytes(&self.f64, lane_retained_bytes),
            boxed_lane_retained_bytes(&self.c64, lane_retained_bytes),
            boxed_lane_retained_bytes(&self.f32, lane_retained_bytes),
            boxed_lane_retained_bytes(&self.c32, lane_retained_bytes),
        ]
        .into_iter()
        .fold(0, usize::saturating_add)
    }

    /// The dense executors' kept call scratch of every built lane.
    pub(crate) fn dense_scratch_bytes(&self) -> usize {
        let first = match &self.first {
            None => 0,
            Some(FirstLane::F64(lane)) => dense_scratch_bytes(lane),
            Some(FirstLane::C64(lane)) => dense_scratch_bytes(lane),
            Some(FirstLane::F32(lane)) => dense_scratch_bytes(lane),
            Some(FirstLane::C32(lane)) => dense_scratch_bytes(lane),
        };
        [
            first,
            self.f64.as_deref().map_or(0, dense_scratch_bytes),
            self.c64.as_deref().map_or(0, dense_scratch_bytes),
            self.f32.as_deref().map_or(0, dense_scratch_bytes),
            self.c32.as_deref().map_or(0, dense_scratch_bytes),
        ]
        .into_iter()
        .fold(0, usize::saturating_add)
    }

    /// Offers the payload-sized buffers of every built lane to `shed`.
    pub(crate) fn shed_payload_buffers(&mut self, shed: &mut dyn FnMut(usize) -> bool) {
        match &mut self.first {
            None => {}
            Some(FirstLane::F64(lane)) => shed_lane(lane, shed),
            Some(FirstLane::C64(lane)) => shed_lane(lane, shed),
            Some(FirstLane::F32(lane)) => shed_lane(lane, shed),
            Some(FirstLane::C32(lane)) => shed_lane(lane, shed),
        }
        if let Some(lane) = self.f64.as_deref_mut() {
            shed_lane(lane, shed);
        }
        if let Some(lane) = self.c64.as_deref_mut() {
            shed_lane(lane, shed);
        }
        if let Some(lane) = self.f32.as_deref_mut() {
            shed_lane(lane, shed);
        }
        if let Some(lane) = self.c32.as_deref_mut() {
            shed_lane(lane, shed);
        }
    }

    lane_accessor!(f64_lane, f64, F64, f64);
    lane_accessor!(c64_lane, c64, C64, Complex64);
    lane_accessor!(f32_lane, f32, F32, f32);
    lane_accessor!(c32_lane, c32, C32, Complex32);
}

macro_rules! rule_lanes {
    ($callback:ident) => {
        $callback! {
            mf,
            generic,
        }
    };
}

macro_rules! define_tensor_execution_context {
    ($( $field:ident ),+ $(,)?) => {
        /// Host tensor execution scratch of one operation or prepared workspace.
        pub(crate) struct TensorExecutionContext {
            $(pub(crate) $field: Ctxs,)+
            mf_c64_coeff_c64: Option<Box<CoefficientCtx<Complex64, Complex64>>>,
        }

        impl TensorExecutionContext {
            pub(crate) fn new() -> Self {
                Self {
                    $($field: Ctxs::default(),)+
                    mf_c64_coeff_c64: None,
                }
            }

            /// Returns the multiplicity-free lane matching scalar `D`.
            ///
            /// Only this lane is exposed to the typed facade; Generic-fusion
            /// execution remains behind its provider-specific boundary.
            pub(crate) fn multiplicity_free_lane<D: ScalarOps>(
                &mut self,
            ) -> Result<&mut Ctx<D>, Error> {
                D::ctx_of(&mut self.mf)
            }

            /// Returns the statically compatible complex-payload,
            /// complex-coefficient multiplicity-free lane.
            #[allow(
                dead_code,
                reason = "runtime foundation for a typed-facade complex lane"
            )]
            pub(crate) fn complex_multiplicity_free_lane(
                &mut self,
            ) -> &mut CoefficientCtx<Complex64, Complex64> {
                built(&mut self.mf_c64_coeff_c64)
            }

            /// Bytes of call scratch the context's dense executors keep
            /// between calls (the GEMM kernel's staging), over every built
            /// lane.
            pub(crate) fn dense_scratch_bytes(&self) -> usize {
                [$(self.$field.dense_scratch_bytes(),)+
                    self.mf_c64_coeff_c64.as_deref().map_or(0, dense_scratch_bytes)]
                .into_iter()
                .fold(0, usize::saturating_add)
            }

            /// The retained ledger of every built lane, with the boxes of
            /// boxed lanes. The context itself lives wherever its owner
            /// keeps it, and is charged there.
            pub(crate) fn retained_bytes(&self) -> usize {
                [$(self.$field.retained_bytes(),)+
                    boxed_lane_retained_bytes(&self.mf_c64_coeff_c64, lane_retained_bytes)]
                .into_iter()
                .fold(0, usize::saturating_add)
            }

            /// Offers the payload-sized buffers of every built lane to
            /// `shed`, which releases the ones it accepts.
            pub(crate) fn shed_payload_buffers(&mut self, shed: &mut dyn FnMut(usize) -> bool) {
                $(self.$field.shed_payload_buffers(shed);)+
                if let Some(lane) = self.mf_c64_coeff_c64.as_deref_mut() {
                    shed_lane(lane, shed);
                }
            }

            pub(crate) fn generic_lane<D: ScalarOps>(
                &mut self,
            ) -> Result<&mut Ctx<D>, Error> {
                D::ctx_of(&mut self.generic)
            }
        }
    };
}

impl<D: ScalarOps> MultiplicityFreeCoefficientLane<f64> for D {
    fn lane(context: &mut TensorExecutionContext) -> Result<&mut CoefficientCtx<Self, f64>, Error> {
        #[cfg(test)]
        crate::typed::probe::hit(crate::typed::probe::Event::LaneLookup);
        context.multiplicity_free_lane::<Self>()
    }
}

impl MultiplicityFreeCoefficientLane<Complex64> for Complex64 {
    fn lane(
        context: &mut TensorExecutionContext,
    ) -> Result<&mut CoefficientCtx<Self, Complex64>, Error> {
        #[cfg(test)]
        crate::typed::probe::hit(crate::typed::probe::Event::LaneLookup);
        Ok(context.complex_multiplicity_free_lane())
    }
}

rule_lanes!(define_tensor_execution_context);
