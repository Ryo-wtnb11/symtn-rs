use super::*;
use symtn::typed::ExecContext;

mod network_operand_sealed {
    pub trait Sealed {}
}

/// A tensor type [`Network::contract`] accepts: the typed Host tensor and,
/// with the `cuda` feature, the typed CUDA tensor and the typed `Mixed`
/// tensor; with the `autodiff` feature, the tracked tensor in its
/// `AdSession`, whose network derivative is the composition of the pairwise
/// tracked `contract` rules. Every operand of one call has the same
/// provider, scalar and storage, which Rust checks.
pub trait NetworkOperand: network_operand_sealed::Sealed + Sized {
    /// The error [`Network::contract`] returns for this operand type.
    type Error;

    #[doc(hidden)]
    fn contract_network(
        engines: &mut symtn::typed::Engines<'_>,
        network: &Network,
        tensors: &[&Self],
    ) -> Result<Self, Self::Error>;

    /// [`contract!`](crate::contract)'s operand: method auto-deref takes
    /// both a tensor and a reference to one (`(w.get(0)?)[i; j]`) to
    /// `&Self`, which `&(expr)` cannot.
    #[doc(hidden)]
    fn __contract_operand(&self) -> &Self {
        self
    }
}

impl Network {
    /// Contracts `tensors` eagerly through the Runtime's plan cache.
    ///
    /// The plan is looked up by the network's topology — labels, `conj`
    /// markers, written `;` splits, output, the operands' codomain ranks —
    /// and the optimizer of the operands' Runtime
    /// ([`PlanCacheConfig::optimizer`](crate::PlanCacheConfig)), so a repeated
    /// call reuses the plan and a pooled workspace. Leg dimensions are not
    /// part of the key: [`ReplanPolicy`](crate::ReplanPolicy) decides when a
    /// dimension change replans. The cache's statistics, persistence and
    /// configuration are [`plan_cache_stats`](crate::plan_cache_stats),
    /// [`save_plan_cache`](crate::save_plan_cache) /
    /// [`load_plan_cache`](crate::load_plan_cache) and
    /// [`configure_plan_cache`](crate::configure_plan_cache).
    ///
    /// Use [`Network::plan`] and [`PlannedNetwork::execute`] instead to pick
    /// the optimizer per call or to own the plan and workspace.
    ///
    /// Each step is an eager contraction on the caller's engine, so its Host
    /// execution scratch is kept in a CPU engine between calls
    /// ([`symtn::scratch`]).
    ///
    /// Every metadata rejection — operand count, labels against ranks and
    /// `;` splits, contracted spaces, Runtime and rule identity, braiding,
    /// and on a device the placement and dense payloads — is decided before
    /// the plan lookup, so a rejected call leaves the cache untouched.
    ///
    /// # Errors
    ///
    /// The typed error of the operands' mode (`FacadeError<R>`), on Host and
    /// device alike, as [`PlannedNetwork::execute`] returns it.
    pub fn contract<T: NetworkOperand>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        tensors: &[&T],
    ) -> Result<T, T::Error> {
        T::contract_network(&mut cx.engines(), self, tensors)
    }

    pub(super) fn validate_operand_count(&self, operands: usize) -> Result<(), Error> {
        if operands != self.inputs.len() {
            return Err(invalid(format!(
                "network has {} operands but {} tensors were given",
                self.inputs.len(),
                operands
            )));
        }
        Ok(())
    }

    pub(super) fn contract_preflight<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
    ) -> Result<(), FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        network_operand_preflight(
            tensors,
            &self.inputs,
            &self.conj,
            &self.codomain_splits,
            &self.contracted,
        )
    }
}

fn runtime_optimizer<R, D, S>(tensors: &[&TensorMap<R, D, S>]) -> crate::Optimizer
where
    S: TensorStorage<D>,
{
    tensors
        .first()
        .map(|tensor| crate::plan_cache_config(tensor.runtime()).optimizer)
        .unwrap_or_default()
}

/// The storage half of [`NetworkOperand`] and [`PlannedNetwork::execute`]:
/// the operand admission decided before any plan lookup or step. Host
/// checks braiding; the device adds the CUDA engine, placement and
/// dense-payload admission (`cuda_operand_admission`). Its kernel supertraits
/// are what every step of `PlannedNetwork::execute` runs on.
#[doc(hidden)]
pub trait NetworkOperandStorage<R, D>:
    NetworkPayloadStorage<D> + TransformExec<R, D> + ContractExec<R, D> + Send + Sync + Sized
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
{
    fn admit_operands(
        engines: &mut symtn::typed::Engines<'_>,
        tensors: &[&TensorMap<R, D, Self>],
        contracts: bool,
    ) -> Result<(), FacadeError<R>>;

    /// Whether a workspace may keep this storage's step results to
    /// overwrite them on a later call; a storage that cannot runs every
    /// call with nothing kept, as a compact operand does.
    const KEEPS_STEP_RESULTS: bool = true;

    /// [`PlannedNetwork::execute`] of a sliced plan.
    #[expect(
        clippy::type_complexity,
        reason = "sliced execution returns its tensor and measured statistics together"
    )]
    fn execute_sliced(
        engines: &mut symtn::typed::Engines<'_>,
        planned: &PlannedNetwork,
        tensors: &[&TensorMap<R, D, Self>],
        payload_ceiling: usize,
    ) -> Result<(TensorMap<R, D, Self>, SymmetricSliceStats), FacadeError<R>>;
}

impl<R, D> NetworkOperandStorage<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar + Send + Sync + 'static,
{
    fn admit_operands(
        _engines: &mut symtn::typed::Engines<'_>,
        tensors: &[&TensorMap<R, D>],
        contracts: bool,
    ) -> Result<(), FacadeError<R>> {
        admit_network_braiding(tensors, contracts)
    }

    fn execute_sliced(
        engines: &mut symtn::typed::Engines<'_>,
        planned: &PlannedNetwork,
        tensors: &[&TensorMap<R, D>],
        payload_ceiling: usize,
    ) -> Result<(TensorMap<R, D>, SymmetricSliceStats), FacadeError<R>> {
        let sliced = planned.sliced_execution();
        sliced
            .network
            .execute_symmetric_sliced(engines, tensors, &sliced.plan, payload_ceiling)
    }
}

#[cfg(feature = "cuda")]
impl<R, D> NetworkOperandStorage<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: CudaPayload,
    Self: TransformExec<R, D> + ContractExec<R, D>,
{
    fn admit_operands(
        engines: &mut symtn::typed::Engines<'_>,
        tensors: &[&TensorMap<R, D, Self>],
        contracts: bool,
    ) -> Result<(), FacadeError<R>> {
        cuda_operand_admission(engines, tensors, contracts)
    }

    fn execute_sliced(
        _engines: &mut symtn::typed::Engines<'_>,
        _planned: &PlannedNetwork,
        _tensors: &[&TensorMap<R, D, Self>],
        _payload_ceiling: usize,
    ) -> Result<(TensorMap<R, D, Self>, SymmetricSliceStats), FacadeError<R>> {
        Err(Error::UnsupportedOnDevice(
            "sliced network execution has no device implementation".to_string(),
        )
        .into())
    }
}

/// Each step runs where the eager contraction places it, and a kept step
/// destination is reused only for operands on the residencies it was made
/// from, so every intermediate's residency follows from the operands' alone.
#[cfg(feature = "cuda")]
impl<R, D> NetworkOperandStorage<R, D> for Mixed<D>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: CudaPayload,
    Self: TransformExec<R, D> + ContractExec<R, D>,
{
    fn admit_operands(
        engines: &mut symtn::typed::Engines<'_>,
        tensors: &[&TensorMap<R, D, Self>],
        contracts: bool,
    ) -> Result<(), FacadeError<R>> {
        __network::admit_mixed_tensors(engines, tensors)?;
        device_preflight(tensors, contracts)
    }

    fn execute_sliced(
        _engines: &mut symtn::typed::Engines<'_>,
        _planned: &PlannedNetwork,
        _tensors: &[&TensorMap<R, D, Self>],
        _payload_ceiling: usize,
    ) -> Result<(TensorMap<R, D, Self>, SymmetricSliceStats), FacadeError<R>> {
        Err(Error::UnsupportedOnDevice(
            "sliced network execution has no Mixed implementation".to_string(),
        )
        .into())
    }
}

/// A tracked step is the tracked pairwise `contract` (an operand's `conj`
/// the tracked `adjoint`, a zero-step network's output order the tracked
/// `permute`), so the network's derivative is the composition of their
/// rules. A workspace keeps nothing of it: an eager value is immutable, so
/// a kept step result could never be overwritten, only dropped. Sliced
/// execution, which accumulates slices into one output in place, is
/// refused.
#[cfg(feature = "autodiff")]
impl<R, D> NetworkOperandStorage<R, D> for Tracked
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    Self: TransformExec<R, D> + ContractExec<R, D>,
{
    fn admit_operands(
        engines: &mut symtn::typed::Engines<'_>,
        tensors: &[&TensorMap<R, D, Self>],
        contracts: bool,
    ) -> Result<(), FacadeError<R>> {
        __network::admit_tracked_engine(engines)?;
        admit_network_braiding(tensors, contracts)
    }

    const KEEPS_STEP_RESULTS: bool = false;

    fn execute_sliced(
        _engines: &mut symtn::typed::Engines<'_>,
        _planned: &PlannedNetwork,
        _tensors: &[&TensorMap<R, D, Self>],
        _payload_ceiling: usize,
    ) -> Result<(TensorMap<R, D, Self>, SymmetricSliceStats), FacadeError<R>> {
        Err(Error::UnsupportedAutodiff {
            operation: "sliced PlannedNetwork::execute",
        }
        .into())
    }
}

impl<R, D, S> network_operand_sealed::Sealed for TensorMap<R, D, S>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar + Send + Sync + 'static,
    S: NetworkOperandStorage<R, D>,
{
}

impl<R, D, S> NetworkOperand for TensorMap<R, D, S>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar + Send + Sync + 'static,
    S: NetworkOperandStorage<R, D>,
{
    type Error = FacadeError<R>;

    fn contract_network(
        engines: &mut symtn::typed::Engines<'_>,
        network: &Network,
        tensors: &[&Self],
    ) -> Result<Self, Self::Error> {
        network.validate_operand_count(tensors.len())?;
        S::admit_operands(engines, tensors, tensors.len() > 1)?;
        network.contract_preflight(tensors)?;
        crate::plancache::get_or_plan_network(network, tensors, &runtime_optimizer(tensors))?
            .execute(engines, tensors)
    }
}
