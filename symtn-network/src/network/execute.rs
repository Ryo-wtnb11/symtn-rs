use super::*;
use symtn::{Dest, ExecContext};

/// A [`Network`] with a resolved contraction order for concrete operand
/// shapes. Inspect the order via [`Self::plan`] and its slicing via
/// [`Self::slices`] and [`Self::slice_plan`], run it via [`Self::execute`].
pub struct PlannedNetwork {
    pub(super) owner_token: u64,
    pub(super) plan: ContractionPlan,
    pub(super) conj: Vec<bool>,
    pub(super) input_codomain_ranks: Vec<usize>,
    pub(super) schedule: CompiledSchedule,
    pub(super) sliced: Option<Box<SlicedExecution>>,
}

impl std::fmt::Debug for PlannedNetwork {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PlannedNetwork")
            .field("plan", &self.plan)
            .field("sliced", &self.sliced.is_some())
            .finish_non_exhaustive()
    }
}

/// A sliced plan's unbound slices and the network that binds them against
/// every execution's tensors.
pub(super) struct SlicedExecution {
    pub(super) network: Network,
    pub(super) plan: SymmetricSlicedPlan,
    pub(super) slice: SlicePlan,
}

pub(super) struct CompiledSchedule {
    pub(super) slot_count: usize,
    pub(super) input_ranks: Vec<usize>,
    pub(super) contracted_input_pairs: Vec<InputLegPair>,
    pub(super) steps: Vec<CompiledStep>,
    pub(super) final_slot: usize,
    /// Only a zero-step schedule carries one: every contraction step writes
    /// its own output orientation.
    pub(super) final_permutation: Option<(Vec<usize>, Vec<usize>)>,
}

/// A contracted label and its earlier and later `(operand, lowered axis)`.
pub(super) type InputLegPair = (TemporaryLabel, (usize, usize), (usize, usize));

pub(super) struct CompiledStep {
    pub(super) lhs_slot: usize,
    pub(super) rhs_slot: usize,
    pub(super) result_slot: usize,
    pub(super) lhs_contract_axes: Vec<usize>,
    pub(super) rhs_contract_axes: Vec<usize>,
    /// The step's `ContractSpec` output orientation (TensorOperations `pAB`).
    pub(super) codomain: Vec<usize>,
    pub(super) domain: Vec<usize>,
    pub(super) authority_input_slot: usize,
}

/// Caller-owned replay state for one planned network at a time.
///
/// The stored payload destinations are private implementation details. Host
/// replay in both modes overwrites compatible intermediate buffers through
/// `contract_into`; under [`Network::contract`] the engine keeps the workspace
/// between calls. The
/// final tensor leaves the workspace in both modes.
///
/// `S` is the operand payload storage and defaults to Host `Vec<D>`. A device
/// storage uses the same ownership, parking, quarantine, reuse and byte
/// accounting.
///
/// A sliced plan ([`PlannedNetwork::slices`]) is metered against the
/// workspace's payload ceiling ([`Self::with_payload_ceiling`], unbounded by
/// default), and its measured payload is read back with
/// [`Self::last_slice_stats`]. An unsliced plan is not metered.
pub struct NetworkExecutionWorkspace<R, D, S = Vec<D>>
where
    S: NetworkPayloadStorage<D>,
{
    payload_ceiling: usize,
    last_slice_stats: Option<SymmetricSliceStats>,
    pub(super) slots: Vec<Option<Tensor<R, D, S>>>,
    pub(super) producers: Vec<Option<usize>>,
    pub(super) intermediates: Vec<TypedIntermediateBuffers<R, D, S>>,
    pub(super) owner_token: Option<u64>,
    rule_identity: Option<RuleIdentity>,
    input_snapshot: Vec<TypedInputSnapshot>,
}

impl<R, D, S> std::fmt::Debug for NetworkExecutionWorkspace<R, D, S>
where
    S: NetworkPayloadStorage<D>,
{
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NetworkExecutionWorkspace")
            .field("payload_ceiling", &self.payload_ceiling)
            .field("last_slice_stats", &self.last_slice_stats)
            .finish_non_exhaustive()
    }
}

struct TypedInputSnapshot {
    spaces: Vec<SectorLeg>,
    reuse_class: NetworkReuseClass,
}

pub(super) struct TypedIntermediateBuffers<R, D, S = Vec<D>>
where
    S: NetworkPayloadStorage<D>,
{
    pub(super) output: Option<Tensor<R, D, S>>,
    pub(super) parked: Option<ProviderDetachedTensor<D, S>>,
    /// The block residencies of the operands `output` was last made from.
    pub(super) operands: Option<OperandResidencies<D, S>>,
}

type OperandResidencies<D, S> = (
    Option<<S as NetworkPayloadStorage<D>>::BlockResidency>,
    Option<<S as NetworkPayloadStorage<D>>::BlockResidency>,
);

/// A step's first act: keeps `destination` only when the step's operand
/// residencies equal the `recorded` ones, then records them.
///
/// An owned step's output residency is a function of the step, the input
/// spaces and the operand residencies, and the workspace already holds the
/// first two fixed for a kept destination. So a kept destination always has
/// the residency an owned step would give, and overwriting it reproduces
/// that step's placement: no intermediate's residency depends on what the
/// workspace kept. Why not recompute the output residency instead: the route
/// is planned inside the contraction and not cached, so that would plan
/// every reused step twice.
pub(super) fn follow_operands<K: Eq, T>(
    recorded: &mut Option<K>,
    destination: &mut Option<T>,
    operands: K,
) {
    if recorded.as_ref() != Some(&operands) {
        *destination = None;
    }
    *recorded = Some(operands);
}

pub(super) struct PayloadMeter {
    limit: usize,
    destination: (usize, usize),
    peak_workspace: usize,
    peak_total: usize,
    base: Vec<(usize, usize)>,
}

/// `required` saturates at `usize::MAX` when the byte count overflows.
#[derive(Debug)]
pub(super) struct PayloadMeterError {
    limit: usize,
    required: usize,
}

impl PayloadMeterError {
    fn overflow(limit: usize) -> Self {
        Self {
            limit,
            required: usize::MAX,
        }
    }
}

impl PayloadMeter {
    pub(super) fn new<R, D: TensorScalar, S: NetworkPayloadStorage<D>>(
        limit: usize,
        destination: &Tensor<R, D, S>,
    ) -> std::result::Result<Self, PayloadMeterError> {
        let destination = __network::network_owned_payload(destination)
            .ok_or(PayloadMeterError::overflow(limit))?;
        Ok(Self {
            limit,
            destination,
            peak_workspace: 0,
            peak_total: 0,
            base: Vec::new(),
        })
    }

    pub(super) fn stats(&self) -> SymmetricSliceStats {
        SymmetricSliceStats {
            destination_bytes: self.destination.1,
            peak_workspace_bytes: self.peak_workspace,
            peak_total_bytes: self.peak_total,
        }
    }

    pub(super) fn set_base<'a, R: 'a, D: TensorScalar + 'a, S: NetworkPayloadStorage<D> + 'a>(
        &mut self,
        tensors: impl IntoIterator<Item = &'a Tensor<R, D, S>>,
    ) {
        self.base.clear();
        self.base.extend(
            tensors
                .into_iter()
                .filter_map(__network::network_owned_payload),
        );
    }

    pub(super) fn observe<R, D: TensorScalar, S: NetworkPayloadStorage<D>>(
        &mut self,
        slots: &[Option<Tensor<R, D, S>>],
        producers: &[Option<usize>],
        extra: &[Option<(usize, usize)>],
    ) -> std::result::Result<(), PayloadMeterError> {
        let limit = self.limit;
        let mut seen = HashSet::from([self.destination.0]);
        let mut workspace = 0usize;
        let mut charge = |payload: Option<(usize, usize)>| {
            let Some((identity, bytes)) = payload else {
                return Ok(());
            };
            if seen.insert(identity) {
                workspace = workspace
                    .checked_add(bytes)
                    .ok_or(PayloadMeterError::overflow(limit))?;
            }
            Ok(())
        };
        for &(identity, bytes) in &self.base {
            charge(Some((identity, bytes)))?;
        }
        for (slot, producer) in slots.iter().zip(producers) {
            if producer.is_some() {
                charge(slot.as_ref().and_then(__network::network_owned_payload))?;
            }
        }
        for &payload in extra {
            charge(payload)?;
        }
        let total = self
            .destination
            .1
            .checked_add(workspace)
            .ok_or(PayloadMeterError::overflow(limit))?;
        self.peak_workspace = self.peak_workspace.max(workspace);
        self.peak_total = self.peak_total.max(total);
        if total > self.limit {
            return Err(PayloadMeterError {
                limit,
                required: total,
            });
        }
        Ok(())
    }
}

pub(super) fn intermediate_payloads<R, D: TensorScalar, S: NetworkPayloadStorage<D>>(
    intermediates: &[TypedIntermediateBuffers<R, D, S>],
) -> Vec<Option<(usize, usize)>> {
    #[cfg(test)]
    crate::probe::hit(crate::probe::Event::IntermediatePayloadSnapshot);
    intermediates
        .iter()
        .filter_map(|buffers| buffers.output.as_ref())
        .map(__network::network_owned_payload)
        .collect()
}

pub(super) enum MeteredNetworkError<E> {
    Tensor(E),
    Payload(PayloadMeterError),
}

impl<E> From<E> for MeteredNetworkError<E> {
    fn from(error: E) -> Self {
        Self::Tensor(error)
    }
}

pub(super) fn map_payload_error<E: From<Error>>(error: PayloadMeterError) -> E {
    Error::WorkspaceLimitExceeded {
        limit: error.limit,
        required: error.required,
    }
    .into()
}

pub(super) fn map_metered_network_error<E: From<Error>>(error: MeteredNetworkError<E>) -> E {
    match error {
        MeteredNetworkError::Tensor(error) => error,
        MeteredNetworkError::Payload(error) => map_payload_error(error),
    }
}

impl<R, D, S> Default for TypedIntermediateBuffers<R, D, S>
where
    S: NetworkPayloadStorage<D>,
{
    fn default() -> Self {
        Self {
            output: None,
            parked: None,
            operands: None,
        }
    }
}

impl<R, D, S> Default for NetworkExecutionWorkspace<R, D, S>
where
    S: NetworkPayloadStorage<D>,
{
    fn default() -> Self {
        Self {
            payload_ceiling: usize::MAX,
            last_slice_stats: None,
            slots: Vec::new(),
            producers: Vec::new(),
            intermediates: Vec::new(),
            owner_token: None,
            rule_identity: None,
            input_snapshot: Vec::new(),
        }
    }
}

impl<R, D, S> NetworkExecutionWorkspace<R, D, S>
where
    S: NetworkPayloadStorage<D>,
{
    /// An empty workspace whose sliced executions fail with
    /// [`Error::WorkspaceLimitExceeded`] once their network-owned payload
    /// exceeds `bytes`.
    ///
    /// Counted payloads are compact sliced inputs, live planned contraction
    /// and permutation destinations, the current partial, the private
    /// accumulator, and path-owned dense buffers. Small metadata, external
    /// backend scratch, and the eager contraction scratch the caller's CPU
    /// engine keeps ([`symtn::scratch`]) are excluded. The latter includes
    /// the output-sized `copyC` temporary used by split-moving and in-split
    /// reorder contractions, so [`SymmetricSliceStats::peak_total_bytes`] can
    /// be below the process peak by that temporary's capacity. The ceiling
    /// is checked against observed payloads after each tensor kernel returns
    /// and before publication, as the full destination bytes plus
    /// non-destination workspace bytes; it is not an allocator reservation
    /// or an out-of-memory prevention guarantee. A successful execution
    /// proves that [`SymmetricSliceStats::peak_total_bytes`] did not exceed
    /// the ceiling.
    pub fn with_payload_ceiling(bytes: usize) -> Self {
        Self {
            payload_ceiling: bytes,
            ..Self::default()
        }
    }

    /// The payload measured by the last successful [`PlannedNetwork::execute`]
    /// of a sliced plan on this workspace; `None` after any other call.
    pub fn last_slice_stats(&self) -> Option<SymmetricSliceStats> {
        self.last_slice_stats
    }

    fn clear_replay_state(&mut self) {
        self.slots.clear();
        self.producers.clear();
        self.intermediates.clear();
        self.owner_token = None;
        self.rule_identity = None;
        self.input_snapshot.clear();
    }

    /// Drops every retained device tensor (step destinations and leftover
    /// slots) that the caller's engine does not own, decided per buffer by the
    /// admission the operands pass. Runs before any fallible check of a call,
    /// so a failed call on a new engine keeps nothing of the old one, and
    /// again after parked destinations are re-attached. A Host workspace
    /// keeps everything (a CPU engine owns every Host buffer).
    fn drop_foreign_device_state(&mut self, engines: &mut symtn::Engines<'_>)
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: NetworkOperandStorage<R, D>,
    {
        let mut foreign = |tensor: &Tensor<R, D, S>| {
            S::admit_operands(engines, std::slice::from_ref(&tensor), false).is_err()
        };
        for buffers in &mut self.intermediates {
            if buffers.output.as_ref().is_some_and(&mut foreign) {
                buffers.output = None;
            }
        }
        for (slot, producer) in self.slots.iter_mut().zip(&mut self.producers) {
            if slot.as_ref().is_some_and(&mut foreign) {
                *slot = None;
                *producer = None;
            }
        }
    }

    pub(crate) fn slot_capacity(&self) -> usize {
        self.slots.capacity()
    }

    pub(crate) fn clear_slots(&mut self) {
        self.slots.clear();
        self.producers.clear();
    }

    /// Bytes retained solely to make this idle workspace reusable.
    ///
    /// This charges dense destination allocation capacities and every
    /// workspace-owned Vec backing. Each parked destination also charges its
    /// complete provider-neutral validated layout conservatively; the engine
    /// store's limit therefore remains a ceiling even if that workspace is the last
    /// owner of a shared layout descendant. The operand residencies each step
    /// recorded are charged the same way, block layouts included.
    /// Provider owners are detached while idle; the provider-neutral
    /// rule identity is charged.
    pub(crate) fn retained_idle_bytes(&self) -> usize {
        let mut bytes = self
            .slots
            .capacity()
            .saturating_mul(std::mem::size_of::<Option<Tensor<R, D, S>>>())
            .saturating_add(
                self.producers
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Option<usize>>()),
            )
            .saturating_add(
                self.intermediates
                    .capacity()
                    .saturating_mul(std::mem::size_of::<TypedIntermediateBuffers<R, D, S>>()),
            )
            .saturating_add(
                self.input_snapshot
                    .capacity()
                    .saturating_mul(std::mem::size_of::<TypedInputSnapshot>()),
            )
            .saturating_add(
                self.rule_identity
                    .as_ref()
                    .map_or(0, RuleIdentity::charged_retained_bytes),
            );
        for snapshot in &self.input_snapshot {
            bytes = bytes.saturating_add(
                snapshot
                    .spaces
                    .capacity()
                    .saturating_mul(std::mem::size_of::<SectorLeg>()),
            );
            bytes = snapshot.spaces.iter().fold(bytes, |bytes, leg| {
                bytes.saturating_add(leg.charged_retained_bytes())
            });
        }
        for parked in self
            .intermediates
            .iter()
            .filter_map(|buffers| buffers.parked.as_ref())
        {
            bytes = bytes.saturating_add(parked.retained_dense_capacity_bytes());
        }
        // Each record is charged whole: an idle workspace may be the last
        // owner of an input's residency and its layout.
        for residency in self
            .intermediates
            .iter()
            .filter_map(|buffers| buffers.operands.as_ref())
            .flat_map(|(lhs, rhs)| [lhs, rhs])
            .flatten()
        {
            bytes = bytes.saturating_add(S::block_residency_bytes(residency));
        }
        bytes
    }

    pub(crate) fn park_provider_owners(&mut self) {
        for buffers in &mut self.intermediates {
            debug_assert!(buffers.parked.is_none());
            buffers.parked = buffers.output.take().and_then(__network::detach_provider);
        }
    }

    pub(super) fn activate_parked(
        &mut self,
        tensors: &[&Tensor<R, D, S>],
        steps: &[CompiledStep],
    ) -> Result<(), Error> {
        // Validate the complete idle set before consuming any payload. A
        // layout drift makes the old destinations ineligible, but is
        // not an execution error: discard them and let replay allocate against
        // the current authorities.
        let reusable = self.intermediates.iter().zip(steps).all(|(buffers, step)| {
            let authority = tensors[step.authority_input_slot];
            buffers
                .parked
                .as_ref()
                .is_none_or(|tensor| tensor.can_attach(authority).is_ok())
        });
        if !reusable {
            for buffers in &mut self.intermediates {
                buffers.parked = None;
            }
            return Ok(());
        }
        for (buffers, step) in self.intermediates.iter_mut().zip(steps) {
            let authority = tensors[step.authority_input_slot];
            if let Some(tensor) = buffers.parked.take() {
                buffers.output = Some(tensor.attach_provider(authority)?);
            }
        }
        Ok(())
    }
}

impl PlannedNetwork {
    /// The resolved pairwise contraction order with its cost estimates.
    pub fn plan(&self) -> &ContractionPlan {
        &self.plan
    }

    /// The symmetric slices a sliced plan executes, or `None` for an
    /// unsliced plan.
    pub fn slices(&self) -> Option<&SymmetricSlicePlan> {
        self.sliced.as_ref().map(|sliced| sliced.plan.slices())
    }

    /// The dense slicing decision behind [`Self::slices`] (labels, widths
    /// and per-slice cost in the dense cost model), or `None` for an
    /// unsliced plan. Save it with [`crate::SlicedPlan::new`] and
    /// [`crate::SlicedPlan::to_text`].
    pub fn slice_plan(&self) -> Option<&SlicePlan> {
        self.sliced.as_ref().map(|sliced| &sliced.slice)
    }
}

/// The device network preflight [`PlannedNetwork::execute`] and
/// [`Network::contract`] run through `NetworkOperandStorage::admit_operands`:
/// the caller's CUDA engine, every operand on its device, then
/// [`device_operand_admission`]. These are every rejection class a device
/// step could raise that the storage-generic body would not already raise
/// before its first step, decided from operand metadata alone — no
/// allocation, no lock, no device work. The device contraction's remaining
/// boundaries are unreachable from a compiled schedule: every step passes
/// `alpha = 1`, every retained destination is a canonical device result of
/// the same step, and schedules are produced only by `compile_schedule`.
#[cfg(feature = "cuda")]
pub(super) fn cuda_operand_admission<R, D>(
    engines: &mut symtn::Engines<'_>,
    tensors: &[&Tensor<R, D, CudaStorage<D>>],
    contracts: bool,
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: CudaPayload,
{
    __network::cuda_engine_device(engines, tensors)?;
    device_preflight(tensors, contracts)
}

/// The metadata half of a device storage's network admission, after its
/// engine ownership check.
#[cfg(feature = "cuda")]
pub(super) fn device_preflight<R, D, S>(
    tensors: &[&Tensor<R, D, S>],
    contracts: bool,
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: NetworkPayloadStorage<D>,
{
    if tensors.is_empty() {
        return Err(invalid("network execution requires at least one operand"));
    }
    let braiding = <R::Mode as NetworkModeDispatch<R, D>>::braiding_style(tensors[0].rule());
    device_operand_admission(
        contracts,
        braiding,
        tensors
            .iter()
            .map(|tensor| __network::network_reuse_class(tensor, false)),
    )
}

/// Representation and category checks of the device network preflight,
/// written over metadata only so they are testable without a device.
///
/// A compact (diagonal) operand has no device payload form (`place`
/// densifies), so no device contraction or permute accepts one. A schedule
/// with a contraction step on a non-symmetric (anyonic or unbraided) provider
/// is the typed `contract`'s own boundary, checked by the same owner in
/// either admission mode (TensorKit `blas_contract!` requires symmetric
/// braiding);
/// deciding it here, not at the step, keeps earlier steps from allocating.
#[cfg(any(feature = "cuda", test))]
pub(super) fn device_operand_admission(
    contracts: bool,
    braiding: symtn::sector::BraidingStyleKind,
    representations: impl IntoIterator<Item = NetworkReuseClass>,
) -> Result<(), Error> {
    if representations
        .into_iter()
        .any(|class| class == NetworkReuseClass::Compact)
    {
        return Err(Error::UnsupportedOnDevice(
            "typed CUDA network execution requires dense device operands".to_string(),
        ));
    }
    if contracts {
        symtn::__network::admit_braiding(symtn::error::BraidingOp::Contraction, braiding)?;
    }
    Ok(())
}

impl PlannedNetwork {
    /// Executes this plan on Host or device tensors with reusable private
    /// replay state.
    ///
    /// The operand count and the storage's operand admission — the one
    /// [`Network::contract`] decides before its plan lookup — run first:
    /// non-symmetric braiding for a schedule with steps and, on a device, an
    /// operand on another placement
    /// ([`Error::PlacementMismatch`]) or a compact (diagonal) operand. Every
    /// rejection is decided before any allocation or kernel, and nothing
    /// falls back to Host or transfers. Pass the same `workspace` to repeated
    /// calls to reuse its intermediates; each step's Host execution scratch
    /// is kept in the caller's CPU engine ([`symtn::scratch`]).
    ///
    /// A sliced plan ([`Self::slices`]) binds its slices against `tensors`,
    /// runs one slice at a time and accumulates each partial into the
    /// output, metered against the workspace's payload ceiling
    /// ([`NetworkExecutionWorkspace::with_payload_ceiling`]); the measured
    /// payload is [`NetworkExecutionWorkspace::last_slice_stats`]. It needs
    /// dense Host operands: a compact (diagonal) operand returns
    /// [`Error::Unsupported`], a device operand [`Error::UnsupportedOnDevice`].
    /// A slicing that does not bind to `tensors` is an invalid argument.
    ///
    /// This does not accept or preserve a caller-owned output destination;
    /// successful execution returns a new owned tensor.
    ///
    /// Tracked operands (feature `autodiff`) run the same tracked steps as
    /// [`Network::contract`], with nothing kept in `workspace` (a tracked
    /// value is immutable, so a kept step result could not be overwritten);
    /// a sliced plan refuses them with `Error::UnsupportedAutodiff`.
    pub fn execute<R, D, S>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        tensors: &[&Tensor<R, D, S>],
        workspace: &mut NetworkExecutionWorkspace<R, D, S>,
    ) -> Result<Tensor<R, D, S>, Error>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: NetworkOperandStorage<R, D>,
    {
        let engines = &mut cx.engines();
        workspace.drop_foreign_device_state(engines);
        workspace.last_slice_stats = None;
        if self.sliced.is_some() {
            let (result, stats) =
                S::execute_sliced(engines, self, tensors, workspace.payload_ceiling)?;
            workspace.last_slice_stats = Some(stats);
            return Ok(result);
        }
        self.execute_impl(engines, tensors, workspace)
    }

    pub(super) fn sliced_execution(&self) -> &SlicedExecution {
        self.sliced
            .as_ref()
            .expect("only a sliced plan dispatches sliced execution")
    }

    fn execute_impl<R, D, S>(
        &self,
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, S>],
        workspace: &mut NetworkExecutionWorkspace<R, D, S>,
    ) -> Result<Tensor<R, D, S>, Error>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: NetworkOperandStorage<R, D>,
    {
        if tensors.len() != self.schedule.input_ranks.len() {
            return Err(invalid(format!(
                "plan has {} operands but {} tensors were given",
                self.schedule.input_ranks.len(),
                tensors.len()
            )));
        }
        S::admit_operands(engines, tensors, !self.schedule.steps.is_empty())?;
        self.execute_unmetered(engines, tensors, workspace, None, false)
            .map(owned_output)
    }

    /// [`Self::execute`] after its operand count, admission and the
    /// network's operand preflight, for [`Network::contract`], which ran all
    /// three against the network this plan was looked up for.
    pub(crate) fn execute_admitted<R, D, S>(
        &self,
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, S>],
        workspace: &mut NetworkExecutionWorkspace<R, D, S>,
        destination: Option<Dest<'_, Tensor<R, D, S>, D>>,
    ) -> Result<Option<Tensor<R, D, S>>, Error>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: NetworkOperandStorage<R, D>,
    {
        self.execute_unmetered(engines, tensors, workspace, destination, true)
    }

    fn execute_unmetered<R, D, S>(
        &self,
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, S>],
        workspace: &mut NetworkExecutionWorkspace<R, D, S>,
        destination: Option<Dest<'_, Tensor<R, D, S>, D>>,
        preflighted: bool,
    ) -> Result<Option<Tensor<R, D, S>>, Error>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: NetworkOperandStorage<R, D>,
    {
        match self.execute_with_workspace_meter(
            engines,
            tensors,
            workspace,
            destination,
            None,
            preflighted,
        ) {
            Ok(result) => Ok(result),
            Err(MeteredNetworkError::Tensor(error)) => Err(error),
            Err(MeteredNetworkError::Payload(_)) => {
                unreachable!("ordinary execution has no payload meter")
            }
        }
    }

    /// Runs the schedule; the last operation writes into `destination` when
    /// there is one, and the result is then `None`.
    pub(super) fn execute_with_workspace_meter<R, D, S>(
        &self,
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, S>],
        workspace: &mut NetworkExecutionWorkspace<R, D, S>,
        mut destination: Option<Dest<'_, Tensor<R, D, S>, D>>,
        mut meter: Option<&mut PayloadMeter>,
        preflighted: bool,
    ) -> std::result::Result<Option<Tensor<R, D, S>>, MeteredNetworkError<Error>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: NetworkOperandStorage<R, D>,
    {
        debug_assert_eq!(tensors.len(), self.schedule.input_ranks.len());
        let prepared: Result<_, Error> = (|| {
            let first = tensors
                .first()
                .ok_or_else(|| invalid("network execution requires at least one operand"))?;
            let rule_identity = TypedSectorAdmission::typed_rule_identity(first.rule());
            // `preflighted`: the network preflight checked these identities,
            // ranks and splits, and the cache lookup matched this plan's
            // ranks and splits to that network's labels.
            if !preflighted {
                for (index, &tensor) in tensors.iter().enumerate() {
                    match_operand_identity(&rule_identity, tensor)?;
                    if tensor.rank() != self.schedule.input_ranks[index]
                        || tensor.codomain_rank() != self.input_codomain_ranks[index]
                    {
                        return Err(invalid(format!(
                            "operand {index} topology drifted: planned rank/split {}/{}, got {}/{}",
                            self.schedule.input_ranks[index],
                            self.input_codomain_ranks[index],
                            tensor.rank(),
                            tensor.codomain_rank()
                        )));
                    }
                }
            }
            let snapshot_matches = workspace.owner_token == Some(self.owner_token)
                && workspace.rule_identity == Some(rule_identity.clone())
                && workspace.input_snapshot.len() == tensors.len()
                && tensors.iter().enumerate().all(|(index, tensor)| {
                    __network::network_input_metadata_matches(
                        tensor,
                        self.conj[index],
                        &workspace.input_snapshot[index].spaces,
                        workspace.input_snapshot[index].reuse_class,
                    )
                });
            let lowered = tensors
                .iter()
                .enumerate()
                .map(|(index, tensor)| {
                    if self.conj[index] {
                        tensor.adjoint(engines)
                    } else {
                        Ok((*tensor).clone())
                    }
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let new_snapshot = if snapshot_matches {
                None
            } else {
                if !preflighted {
                    validate_typed_contracted_pairs(
                        tensors,
                        &self.conj,
                        &self.schedule.contracted_input_pairs,
                        &rule_identity,
                    )?;
                }
                Some(
                    lowered
                        .iter()
                        .map(|tensor| {
                            let spaces = tensor
                                .codomain()
                                .into_iter()
                                .chain(tensor.domain())
                                .map(|space| __network::network_sector_leg(&space).clone())
                                .collect();
                            TypedInputSnapshot {
                                spaces,
                                reuse_class: __network::network_reuse_class(tensor, false),
                            }
                        })
                        .collect::<Vec<_>>(),
                )
            };
            let reuse_enabled = S::KEEPS_STEP_RESULTS
                && new_snapshot
                    .as_ref()
                    .unwrap_or(&workspace.input_snapshot)
                    .iter()
                    .all(|snapshot| snapshot.reuse_class != NetworkReuseClass::Compact);
            Ok((rule_identity, lowered, new_snapshot, reuse_enabled))
        })();
        let (rule_identity, lowered, new_snapshot, reuse_enabled) = prepared?;
        if new_snapshot.is_none() && reuse_enabled {
            workspace.activate_parked(tensors, &self.schedule.steps)?;
        }
        if let Some(snapshot) = new_snapshot {
            workspace.clear_replay_state();
            workspace.owner_token = Some(self.owner_token);
            workspace.rule_identity = Some(rule_identity);
            workspace.input_snapshot = snapshot;
        } else if !reuse_enabled {
            workspace.slots.clear();
            workspace.producers.clear();
            workspace.intermediates.clear();
        }
        workspace
            .slots
            .resize_with(self.schedule.slot_count, || None);
        workspace.producers.resize(self.schedule.slot_count, None);
        workspace
            .intermediates
            .resize_with(self.schedule.steps.len(), TypedIntermediateBuffers::default);
        if reuse_enabled {
            for index in 0..workspace.slots.len() {
                if let Some(tensor) = workspace.slots[index].take() {
                    let producer = workspace.producers[index].take();
                    return_typed_intermediate(&mut workspace.intermediates, tensor, producer, true);
                }
            }
        }
        for (step, buffers) in self.schedule.steps.iter().zip(&mut workspace.intermediates) {
            let provider = tensors[step.authority_input_slot].rule();
            if buffers
                .output
                .as_ref()
                .is_some_and(|tensor| !std::ptr::eq(tensor.rule(), provider))
            {
                buffers.output = None;
            }
        }
        // Re-attached parked destinations get the same engine purge.
        workspace.drop_foreign_device_state(engines);
        workspace.slots.fill(None);
        workspace.producers.fill(None);
        for (index, lowered) in lowered.into_iter().enumerate() {
            workspace.slots[index] = Some(lowered);
        }
        if let Some(meter) = meter.as_deref_mut() {
            let payloads = intermediate_payloads(&workspace.intermediates);
            meter
                .observe(&workspace.slots, &workspace.producers, &payloads)
                .map_err(MeteredNetworkError::Payload)?;
        }
        let slots = &mut workspace.slots;
        let producers = &mut workspace.producers;
        let intermediates = &mut workspace.intermediates;
        for (step_index, step) in self.schedule.steps.iter().enumerate() {
            let lhs = scheduled(slots[step.lhs_slot].as_ref());
            let rhs = scheduled(slots[step.rhs_slot].as_ref());
            let buffers = &mut intermediates[step_index];
            follow_operands(
                &mut buffers.operands,
                &mut buffers.output,
                (
                    __network::network_block_residency(lhs),
                    __network::network_block_residency(rhs),
                ),
            );
            let retained_payloads = meter.as_ref().map(|_| intermediate_payloads(intermediates));
            let buffer = &mut intermediates[step_index].output;
            let spec = ContractSpec::new(
                &step.lhs_contract_axes,
                &step.rhs_contract_axes,
                &step.codomain,
                &step.domain,
            );
            let last = step_index + 1 == self.schedule.steps.len();
            let given = destination.take_if(|_| last);
            let target = given.or_else(|| buffer.as_mut().map(Dest::overwrite));
            let result = contract_step(engines, lhs, rhs, target, spec)?.or_else(|| buffer.take());
            if let Some(meter) = meter.as_deref_mut() {
                let mut payloads =
                    retained_payloads.expect("meter requires retained payload snapshot");
                payloads.push(result.as_ref().and_then(__network::network_owned_payload));
                meter
                    .observe(slots, producers, &payloads)
                    .map_err(MeteredNetworkError::Payload)?;
            }
            let lhs = scheduled(slots[step.lhs_slot].take());
            let lhs_producer = producers[step.lhs_slot].take();
            let rhs = scheduled(slots[step.rhs_slot].take());
            let rhs_producer = producers[step.rhs_slot].take();
            return_typed_intermediate(intermediates, lhs, lhs_producer, reuse_enabled);
            return_typed_intermediate(intermediates, rhs, rhs_producer, reuse_enabled);
            if result.is_none() {
                return Ok(None); // in the caller's destination
            }
            slots[step.result_slot] = result;
            producers[step.result_slot] = Some(step_index);
            if let Some(meter) = meter.as_deref_mut() {
                let payloads = intermediate_payloads(intermediates);
                meter
                    .observe(slots, producers, &payloads)
                    .map_err(MeteredNetworkError::Payload)?;
            }
        }
        let result = scheduled(slots[self.schedule.final_slot].as_ref());
        // No step took it: the network is one operand.
        if let Some(destination) = destination {
            match &self.schedule.final_permutation {
                Some((codomain, domain)) => {
                    result.permute_into(engines, codomain, domain, destination)?
                }
                // Needs no braiding, as the operand returned unchanged below.
                None => result.repartition_into(engines, destination)?,
            }
            return Ok(None);
        }
        if let Some((codomain, domain)) = &self.schedule.final_permutation {
            let output = result.permute(engines, codomain, domain)?;
            if let Some(meter) = meter {
                let mut payloads = intermediate_payloads(intermediates);
                payloads.push(__network::network_owned_payload(&output));
                meter
                    .observe(slots, producers, &payloads)
                    .map_err(MeteredNetworkError::Payload)?;
            }
            let input = scheduled(slots[self.schedule.final_slot].take());
            let producer = producers[self.schedule.final_slot].take();
            return_typed_intermediate(intermediates, input, producer, reuse_enabled);
            Ok(Some(output))
        } else {
            Ok(Some(scheduled(slots[self.schedule.final_slot].take())))
        }
    }
}

/// Unwraps a slot that a compiled step or the final read names.
///
/// `compile_schedule` consumes a slot's labels exactly when a step consumes
/// the slot and fails on a missing or reused one, the operand count is
/// checked before execution, and a step only takes its operands after it
/// succeeds; so every scheduled slot holds a tensor when it is read.
fn scheduled<T>(slot: Option<T>) -> T {
    slot.expect("compile_schedule proves every scheduled slot is live")
}

/// The output of an execution without a destination, which always returns one.
pub(super) fn owned_output<T>(output: Option<T>) -> T {
    output.expect("only a destination takes the output")
}

fn return_typed_intermediate<R, D, S>(
    intermediates: &mut [TypedIntermediateBuffers<R, D, S>],
    tensor: Tensor<R, D, S>,
    producer: Option<usize>,
    reuse_enabled: bool,
) where
    S: NetworkPayloadStorage<D>,
{
    if reuse_enabled {
        if let Some(step) = producer {
            intermediates[step].output = Some(tensor);
        }
    }
}
