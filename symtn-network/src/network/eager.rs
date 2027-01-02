use super::*;
use symtn::{Dest, ExecContext};

mod network_operand_sealed {
    use super::*;

    /// The operand types and their implementation of [`Network::contract`].
    ///
    /// Why a restricted trait rather than a sealed public one: a method of a
    /// public supertrait resolves through any `T: NetworkOperand`, a second
    /// entry beside [`Network::contract`]. A method of this one is private:
    ///
    /// ```compile_fail,E0624
    /// use symtn_network::{Network, NetworkOperand};
    /// fn call<T: NetworkOperand>(engines: &mut symtn::Engines<'_>, network: &Network, t: &T) {
    ///     let _ = T::contract_network(engines, network, &[t]);
    /// }
    /// ```
    pub(super) trait Sealed: Sized {
        fn contract_network(
            engines: &mut symtn::Engines<'_>,
            network: &Network,
            tensors: &[&Self],
        ) -> Result<Self, Self::Error>
        where
            Self: NetworkOperand;

        fn contract_network_into(
            engines: &mut symtn::Engines<'_>,
            network: &Network,
            tensors: &[&Self],
            destination: Dest<'_, Self, <Self as Payload>::Scalar>,
        ) -> Result<(), Self::Error>
        where
            Self: NetworkOperand + Payload;
    }

    /// The scalar of a tensor type.
    ///
    /// Why not an associated type of [`NetworkOperand`]: a function generic
    /// over `R, D, S` under `Tensor<R, D, S>: NetworkOperand<Error = Error>`
    /// would have to name it in that bound too.
    pub(super) trait Payload {
        type Scalar;
    }

    impl<R, D, S> Payload for Tensor<R, D, S> {
        type Scalar = D;
    }
}

/// A tensor type [`Network::contract`] accepts: the typed Host tensor and,
/// with the `cuda` feature, the typed CUDA tensor and the typed `Mixed`
/// tensor; with the `autodiff` feature, the tracked tensor in its
/// `AdSession`, whose network derivative is the composition of the pairwise
/// tracked `contract` rules. Every operand of one call has the same
/// provider, scalar and storage, which Rust checks.
#[allow(private_bounds)]
pub trait NetworkOperand:
    network_operand_sealed::Sealed + crate::__macros::Operand + Sized
{
    /// The error [`Network::contract`] returns for this operand type.
    type Error;
}

impl Network {
    /// Contracts `tensors` eagerly through the process's plan cache.
    ///
    /// The plan is looked up by the network's topology — labels, `conj`
    /// markers, written `;` splits, output, the operands' codomain ranks —
    /// and the configured optimizer
    /// ([`PlanCacheConfig::optimizer`](crate::PlanCacheConfig)), so a repeated
    /// call reuses the plan, from any thread or engine. Leg dimensions are not
    /// part of the key: [`ReplanPolicy`](crate::ReplanPolicy) decides when a
    /// dimension change replans. The step results are kept in a workspace
    /// that the engine running its Host payloads keeps between calls, so a
    /// repeated call on the same engine overwrites them instead of
    /// allocating. The cache's control is [`plan_cache`](crate::plan_cache).
    ///
    /// Use [`Network::plan`] and [`PlannedNetwork::execute`] instead to pick
    /// the optimizer per call or to own the plan and workspace.
    ///
    /// Each step is an eager contraction on the caller's engine, so its Host
    /// execution scratch is kept in a CPU engine between calls
    /// ([`symtn::scratch`]).
    ///
    /// Every metadata rejection — operand count, labels against ranks and
    /// `;` splits, contracted spaces, rule identity, braiding,
    /// and on a device the placement and dense payloads — is decided before
    /// the plan lookup, so a rejected call leaves the cache untouched.
    ///
    /// # Errors
    ///
    /// The typed error of the operands' mode (`Error`), on Host and
    /// device alike, as [`PlannedNetwork::execute`] returns it.
    pub fn contract<T: NetworkOperand>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        tensors: &[&T],
    ) -> Result<T, T::Error> {
        T::contract_network(&mut cx.engines(), self, tensors)
    }

    /// [`Self::contract`] into an existing tensor:
    /// `destination = alpha * result + beta * destination`, with the
    /// coefficients of [`Dest`].
    ///
    /// The last contraction writes into the destination
    /// ([`Tensor::contract_into`]; a network of one operand writes that operand
    /// in the output's order), so no tensor is made for the result. Everything else,
    /// the cached plan and the kept step results included, is that of
    /// [`Self::contract`]. The destination needs the space of the result:
    /// the output labels, split at the output's `;`.
    ///
    /// A generic caller is written over `R, D, S` with the bound
    /// `Tensor<R, D, S>: NetworkOperand<Error = Error>`, as in the table of
    /// [`TensorStore`](symtn::bounds::TensorStore); one over
    /// `T: NetworkOperand` can only use [`Self::contract`], which is `:=` in
    /// [`contract!`](crate::contract).
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{CpuEngine, Dest, GradedSpace, Tensor};
    /// use symtn_network::network;
    ///
    /// # fn main() -> Result<(), symtn::Error> {
    /// let mut engine = CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
    /// let a = Tensor::<_, f64>::rand_with_seed(&mut engine, [&v], [&v], 1)?;
    /// let b = Tensor::<_, f64>::rand_with_seed(&mut engine, [&v], [&v], 2)?;
    /// let mut c = a.zeros_like(&mut engine)?;
    /// let (network, operands) = network!([i; k] := a[i; j] * b[j; k]);
    /// network.contract_into(&mut engine, &operands, Dest::overwrite(&mut c))?; // c = a b
    /// network.contract_into(&mut engine, &operands, Dest::scaled(&mut c, 2.0, 1.0))?; // c += 2 a b
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Before the plan lookup, as for [`Self::contract`]; then also a
    /// destination whose rank or `;` split is not the output's
    /// ([`Error::InvalidArgument`]), and tracked operands
    /// (`Error::UnsupportedAutodiff`: a tracked value is immutable).
    ///
    /// By the last contraction, after the earlier ones ran: a destination of
    /// another space, one that is a lazy adjoint or a compact diagonal, one
    /// that shares its storage with a clone, or one on another device, with
    /// the errors of [`Tensor::contract_into`]. The plan is already cached
    /// then.
    ///
    /// # Failure
    ///
    /// All of these errors leave the destination bit-identical. After a
    /// backend failure inside the last contraction its contents are
    /// unspecified, while its space and block structure stay intact.
    pub fn contract_into<R, D, S>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        tensors: &[&Tensor<R, D, S>],
        destination: Dest<'_, Tensor<R, D, S>, D>,
    ) -> Result<(), Error>
    where
        Tensor<R, D, S>: NetworkOperand<Error = Error>,
    {
        network_operand_sealed::Sealed::contract_network_into(
            &mut cx.engines(),
            self,
            tensors,
            destination,
        )
    }

    /// The body of [`Self::contract`] and [`Self::contract_into`]; `None`
    /// when the result went into `destination`.
    fn contract_typed<R, D, S>(
        &self,
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, S>],
        destination: Option<Dest<'_, Tensor<R, D, S>, D>>,
    ) -> Result<Option<Tensor<R, D, S>>, Error>
    where
        R: TypedSectorAdmission + Send + Sync,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar + Send + Sync + 'static,
        S: NetworkOperandStorage<R, D>,
    {
        self.validate_operand_count(tensors.len())?;
        S::admit_operands(engines, tensors, tensors.len() > 1)?;
        if let Some(destination) = &destination {
            self.admit_destination(destination)?;
        }
        self.contract_preflight(tensors)?;
        crate::plancache::get_or_plan_network(self, tensors)?.execute(engines, tensors, destination)
    }

    /// What can be decided of a destination before the plan lookup.
    fn admit_destination<R, D, S>(
        &self,
        destination: &Dest<'_, Tensor<R, D, S>, D>,
    ) -> Result<(), Error>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: NetworkOperandStorage<R, D>,
    {
        #[cfg(feature = "autodiff")]
        if !S::KEEPS_STEP_RESULTS {
            return Err(Error::UnsupportedAutodiff {
                operation: "Network::contract_into",
            });
        }
        let labels = self.output.len();
        let split = self.output_codomain_rank.unwrap_or(labels);
        check_written_legs(
            "the destination",
            __network::destination(destination),
            (split, labels),
        )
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
        tensors: &[&Tensor<R, D, S>],
    ) -> Result<(), Error>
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
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, Self>],
        contracts: bool,
    ) -> Result<(), Error>;

    /// Whether a workspace may keep this storage's step results to
    /// overwrite them on a later call; a storage that cannot runs every
    /// call with nothing kept, as a compact operand does.
    const KEEPS_STEP_RESULTS: bool = true;

    /// [`PlannedNetwork::execute`] of a sliced plan.
    fn execute_sliced(
        engines: &mut symtn::Engines<'_>,
        planned: &PlannedNetwork,
        tensors: &[&Tensor<R, D, Self>],
        payload_ceiling: usize,
    ) -> Result<(Tensor<R, D, Self>, SymmetricSliceStats), Error>;
}

impl<R, D> NetworkOperandStorage<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar + Send + Sync + 'static,
{
    fn admit_operands(
        _engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D>],
        contracts: bool,
    ) -> Result<(), Error> {
        admit_network_braiding(tensors, contracts)
    }

    fn execute_sliced(
        engines: &mut symtn::Engines<'_>,
        planned: &PlannedNetwork,
        tensors: &[&Tensor<R, D>],
        payload_ceiling: usize,
    ) -> Result<(Tensor<R, D>, SymmetricSliceStats), Error> {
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
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, Self>],
        contracts: bool,
    ) -> Result<(), Error> {
        cuda_operand_admission(engines, tensors, contracts)
    }

    fn execute_sliced(
        _engines: &mut symtn::Engines<'_>,
        _planned: &PlannedNetwork,
        _tensors: &[&Tensor<R, D, Self>],
        _payload_ceiling: usize,
    ) -> Result<(Tensor<R, D, Self>, SymmetricSliceStats), Error> {
        Err(Error::UnsupportedOnDevice(
            "sliced network execution has no device implementation".to_string(),
        ))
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
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, Self>],
        contracts: bool,
    ) -> Result<(), Error> {
        __network::admit_mixed_tensors(engines, tensors)?;
        device_preflight(tensors, contracts)
    }

    fn execute_sliced(
        _engines: &mut symtn::Engines<'_>,
        _planned: &PlannedNetwork,
        _tensors: &[&Tensor<R, D, Self>],
        _payload_ceiling: usize,
    ) -> Result<(Tensor<R, D, Self>, SymmetricSliceStats), Error> {
        Err(Error::UnsupportedOnDevice(
            "sliced network execution has no Mixed implementation".to_string(),
        ))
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
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, Self>],
        contracts: bool,
    ) -> Result<(), Error> {
        __network::admit_tracked_engine(engines)?;
        admit_network_braiding(tensors, contracts)
    }

    const KEEPS_STEP_RESULTS: bool = false;

    fn execute_sliced(
        _engines: &mut symtn::Engines<'_>,
        _planned: &PlannedNetwork,
        _tensors: &[&Tensor<R, D, Self>],
        _payload_ceiling: usize,
    ) -> Result<(Tensor<R, D, Self>, SymmetricSliceStats), Error> {
        Err(Error::UnsupportedAutodiff {
            operation: "sliced PlannedNetwork::execute",
        })
    }
}

impl<R, D, S> network_operand_sealed::Sealed for Tensor<R, D, S>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar + Send + Sync + 'static,
    S: NetworkOperandStorage<R, D>,
{
    fn contract_network(
        engines: &mut symtn::Engines<'_>,
        network: &Network,
        tensors: &[&Self],
    ) -> Result<Self, <Self as NetworkOperand>::Error> {
        network
            .contract_typed(engines, tensors, None)
            .map(owned_output)
    }

    fn contract_network_into(
        engines: &mut symtn::Engines<'_>,
        network: &Network,
        tensors: &[&Self],
        destination: Dest<'_, Self, <Self as network_operand_sealed::Payload>::Scalar>,
    ) -> Result<(), <Self as NetworkOperand>::Error> {
        network
            .contract_typed(engines, tensors, Some(destination))
            .map(drop)
    }
}

impl<R, D, S> NetworkOperand for Tensor<R, D, S>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar + Send + Sync + 'static,
    S: NetworkOperandStorage<R, D>,
{
    type Error = Error;
}
