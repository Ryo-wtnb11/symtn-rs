use super::*;
use crate::ContractError;

struct LoweredTypedNetwork<R> {
    ir: NetworkIR,
    infos: Vec<DenseTensorInfo>,
    spaces: Vec<Vec<GradedSpace<R>>>,
    rule_identity: RuleIdentity,
}

pub(crate) struct BoundSymmetricSlicedPlan<R> {
    plan: SymmetricSlicedPlan,
    occurrences: Vec<Vec<BoundSliceOccurrence>>,
    output_effective: Vec<GradedSpace<R>>,
    output_codomain_rank: usize,
}

#[derive(Clone, Copy)]
struct BoundSliceOccurrence {
    slice_index: usize,
    effective_axis: usize,
    partner: bool,
}

impl Network {
    /// Build and validate a network from written label lists.
    ///
    /// `inputs[i]` are operand `i`'s labels in flat leg order (codomain
    /// then domain of the tensor as passed, i.e. *before* any conj
    /// lowering), `conj[i]` marks adjoint operands, and `codomain_splits[i]`
    /// is the written `;` position, which every contraction and plan checks
    /// against the tensor's codomain rank before any plan lookup.
    /// `output_codomain_rank` is the output's `;` position (`None` for an
    /// all-codomain output). Labels are anything converting into
    /// [`TemporaryLabel`], such as `&str`, `char` or `TemporaryLabel`.
    /// Label structure (each label open-once or contracted-twice, output
    /// labels present and unique) is validated here.
    ///
    /// # Errors
    ///
    /// Returns [`ContractError::MarkerCountMismatch`] for inconsistent operand
    /// marker counts, or [`ContractError::OutputCodomainRankOutOfRange`] when
    /// the output split exceeds its rank. Label validation returns
    /// [`ContractError::EmptyInput`], [`ContractError::DuplicateOutputLabel`],
    /// [`ContractError::UnknownOutputLabel`], [`ContractError::UnsupportedDiagonal`],
    /// [`ContractError::UnsupportedHyperedge`], [`ContractError::UnsupportedBatchLabel`],
    /// or [`ContractError::UnsupportedReduction`] unchanged.
    pub fn new<I, L>(
        inputs: I,
        conj: impl IntoIterator<Item = bool>,
        codomain_splits: impl IntoIterator<Item = usize>,
        output: impl IntoIterator<Item = L>,
        output_codomain_rank: Option<usize>,
    ) -> Result<Self, ContractError>
    where
        I: IntoIterator,
        I::Item: IntoIterator<Item = L>,
        L: Into<TemporaryLabel>,
    {
        let inputs: Vec<Vec<TemporaryLabel>> = inputs
            .into_iter()
            .map(|labels| labels.into_iter().map(Into::into).collect())
            .collect();
        let conj: Vec<bool> = conj.into_iter().collect();
        let codomain_splits: Vec<usize> = codomain_splits.into_iter().collect();
        let output: Vec<TemporaryLabel> = output.into_iter().map(Into::into).collect();
        if conj.len() != inputs.len() || codomain_splits.len() != inputs.len() {
            return Err(ContractError::MarkerCountMismatch {
                operands: inputs.len(),
                conj: conj.len(),
                codomain_splits: codomain_splits.len(),
            });
        }
        if let Some(k) = output_codomain_rank {
            if k > output.len() {
                return Err(ContractError::OutputCodomainRankOutOfRange {
                    codomain_rank: k,
                    output_rank: output.len(),
                });
            }
        }
        // Validates hyperedge structure (diagonal / hyperedge / batch /
        // reduction rejection) on the WRITTEN labels; conj rotation is a
        // cyclic per-operand relabeling that does not change the structure.
        NetworkIR::from_labels(inputs.clone(), output.clone())?;
        let mut first = HashMap::new();
        let contracted = inputs
            .iter()
            .enumerate()
            .map(|(operand, labels)| {
                labels
                    .iter()
                    .enumerate()
                    .map(|(axis, label)| match first.get(label) {
                        Some(&pair) => Some(pair),
                        None => {
                            first.insert(label, (operand, axis));
                            None
                        }
                    })
                    .collect()
            })
            .collect();
        let topology_hash = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            (
                &inputs,
                &conj,
                &codomain_splits,
                &output,
                output_codomain_rank,
            )
                .hash(&mut hasher);
            hasher.finish()
        };
        Ok(Self {
            inputs,
            conj,
            codomain_splits,
            output,
            output_codomain_rank,
            contracted,
            topology_hash,
        })
    }

    /// Plans from storage-independent metadata of homogeneous typed Host
    /// tensors; payload storage is never read or transferred.
    ///
    /// `optimizer` searches the order; a [`ContractionPlan`] passed here is
    /// an already chosen order and is checked against the network instead.
    /// A [`SlicedPlan`] is a chosen order with a slicing decision: its labels
    /// are lowered against these tensors' sector legs into the symmetric
    /// slices [`PlannedNetwork::execute`] runs one at a time
    /// ([`PlannedNetwork::slices`]). When `optimizer` reports a
    /// [`DenseContractionOptimizer::sliced_plan`], that plan's order is the
    /// planned order and `optimize` is not called.
    ///
    /// # Errors
    ///
    /// An invalid-argument error when a given [`ContractionPlan`] does not
    /// describe this network (its tensor count, output labels, or step
    /// result labels differ from the lowered inputs), or when a
    /// [`SlicedPlan`]'s slicing does not lower against these tensors.
    pub fn plan<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
        optimizer: &(impl DenseContractionOptimizer + ?Sized),
    ) -> Result<PlannedNetwork, FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        self.admit_typed(tensors)?;
        self.plan_admitted(tensors, optimizer)
    }

    /// [`Self::plan`] for operands that passed [`Self::admit_typed`], as
    /// [`Network::contract`]'s preflight does before a cache miss plans.
    pub(crate) fn plan_admitted<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
        optimizer: &(impl DenseContractionOptimizer + ?Sized),
    ) -> Result<PlannedNetwork, FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        let sliced = optimizer.sliced_plan();
        let mut planned = self.plan_searched(tensors, |ir, cost| {
            let steps = match sliced {
                Some(sliced) => sliced.plan().optimize(ir, cost)?,
                None => optimizer.optimize(ir, cost)?,
            };
            ContractionPlan::from_steps(ir, steps)
        })?;
        if let Some(sliced) = sliced {
            let plan = self
                .lower_symmetric_sliced_plan(tensors, sliced.clone())
                .map_err(fold_lower_error)?;
            planned.sliced = Some(Box::new(SlicedExecution {
                network: self.copy_topology(),
                plan,
            }));
        }
        Ok(planned)
    }

    pub(super) fn copy_topology(&self) -> Self {
        Self {
            inputs: self.inputs.clone(),
            conj: self.conj.clone(),
            codomain_splits: self.codomain_splits.clone(),
            output: self.output.clone(),
            output_codomain_rank: self.output_codomain_rank,
            contracted: self.contracted.clone(),
            topology_hash: self.topology_hash,
        }
    }

    /// Lowers `tensors` and runs `search`. A single operand has the empty
    /// order, but `search` still runs so a supplied [`ContractionPlan`] is
    /// checked against the network; searching optimizers answer
    /// [`ContractError::NotEnoughTensors`] for it.
    fn plan_searched<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
        search: impl FnOnce(&NetworkIR, &DenseCostModel) -> crate::Result<ContractionPlan>,
    ) -> Result<PlannedNetwork, FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        let LoweredTypedNetwork { ir, infos, .. } = self.lower_typed(tensors)?;
        let cost = DenseCostModel::from_network(&ir, &infos).map_err(invalid)?;
        let plan = match search(&ir, &cost) {
            Err(ContractError::NotEnoughTensors) if ir.tensors().len() == 1 => {
                ContractionPlan::from_steps(&ir, Vec::new()).map_err(invalid)?
            }
            plan => plan.map_err(invalid)?,
        };
        self.finish_typed_plan(tensors, ir, plan)
    }

    /// Wraps an already searched structural order for typed execution, for
    /// operands that passed [`Self::admit_typed`].
    pub(crate) fn plan_with<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
        plan: ContractionPlan,
    ) -> Result<PlannedNetwork, FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        let LoweredTypedNetwork { ir, .. } = self.lower_typed(tensors)?;
        // The schedule compiler trusts its plan: an order for fewer tensors
        // would silently drop a closed scalar subnetwork.
        validate_contraction_plan_for_ir(&ir, &plan).map_err(invalid)?;
        self.finish_typed_plan(tensors, ir, plan)
    }

    /// Lowers planner-selected labels into a coefficient-free plan. The result
    /// records self-consistent authority-leg snapshots but does not prove
    /// tensor provenance: every sliced execution binds it again.
    fn lower_symmetric_sliced_plan<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
        sliced: SlicedPlan,
    ) -> std::result::Result<SymmetricSlicedPlan, SymmetricSliceLowerError<FacadeError<R>>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        let lowered = self
            .lower_typed(tensors)
            .map_err(SymmetricSliceLowerError::Tensor)?;
        let legs = lowered
            .spaces
            .iter()
            .map(|spaces| {
                spaces
                    .iter()
                    .map(|space| __network::network_sector_leg(space).clone())
                    .collect()
            })
            .collect::<Vec<_>>();
        lower_symmetric_sliced_plan(&lowered.ir, lowered.rule_identity, &legs, sliced)
    }

    pub(crate) fn bind_symmetric_sliced_plan<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
        plan: SymmetricSlicedPlan,
    ) -> std::result::Result<BoundSymmetricSlicedPlan<R>, SymmetricSliceLowerError<FacadeError<R>>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        self.admit_typed(tensors)
            .map_err(SymmetricSliceLowerError::Tensor)?;
        let lowered = self
            .lower_typed(tensors)
            .map_err(SymmetricSliceLowerError::Tensor)?;
        validate_contraction_plan_for_ir(&lowered.ir, plan.plan())
            .map_err(SymmetricSliceLowerError::InvalidPlan)?;
        let expected = plan.slices().rule_identity().clone();
        if expected != lowered.rule_identity {
            return Err(SymmetricSliceLowerError::RuleMismatch {
                expected,
                actual: lowered.rule_identity,
            });
        }

        let mut specs = Vec::with_capacity(plan.slices().indices().len());
        for index in plan.slices().indices() {
            let edge = lowered.ir.edge(index.label()).ok_or_else(|| {
                SymmetricSliceLowerError::InvalidSlice(SliceError::UnknownLabel(
                    index.label().clone(),
                ))
            })?;
            let authority = index.authority();
            let expected_authority = edge.occurrences()[0];
            if authority != expected_authority {
                return Err(SymmetricSliceLowerError::InvalidSlice(
                    SliceError::InvalidAuthority {
                        label: index.label().clone(),
                        expected: expected_authority,
                        actual: authority,
                    },
                ));
            }
            let actual_leg = lowered
                .spaces
                .get(authority.tensor().index())
                .and_then(|spaces| spaces.get(authority.axis()))
                .map(|space| __network::network_sector_leg(space).clone())
                .ok_or_else(|| SymmetricSliceLowerError::MissingAuthority {
                    label: index.label().clone(),
                    authority,
                })?;
            if index.authority_leg() != &actual_leg {
                return Err(SymmetricSliceLowerError::AuthorityLegMismatch {
                    label: index.label().clone(),
                    authority,
                    expected: actual_leg,
                    actual: index.authority_leg().clone(),
                });
            }
            specs.push(SymmetricSliceSpec::new(
                index.label().clone(),
                authority,
                actual_leg,
                index.pieces().to_vec(),
            ));
        }
        let rebound = SymmetricSlicePlan::try_new(&lowered.ir, lowered.rule_identity, specs)
            .map_err(SymmetricSliceLowerError::InvalidSlice)?;
        debug_assert_eq!(&rebound, plan.slices());
        let mut occurrences = vec![Vec::new(); tensors.len()];
        for (slice_index, index) in rebound.indices().iter().enumerate() {
            let edge = lowered
                .ir
                .edge(index.label())
                .expect("rebound label exists");
            for (occurrence_index, occurrence) in edge.occurrences().iter().enumerate() {
                occurrences[occurrence.tensor().index()].push(BoundSliceOccurrence {
                    slice_index,
                    effective_axis: occurrence.axis(),
                    partner: occurrence_index != 0,
                });
            }
        }
        let output_effective = self
            .output
            .iter()
            .map(|label| {
                let occurrence = lowered
                    .ir
                    .edge(label)
                    .expect("validated output label exists")
                    .occurrences()[0];
                lowered.spaces[occurrence.tensor().index()][occurrence.axis()].clone()
            })
            .collect();
        let output_codomain_rank = self.output_codomain_rank.unwrap_or(self.output.len());
        let plan = SymmetricSlicedPlan::new(plan.plan().clone(), rebound);
        Ok(BoundSymmetricSlicedPlan {
            plan,
            occurrences,
            output_effective,
            output_codomain_rank,
        })
    }

    /// The sliced half of [`PlannedNetwork::execute`] on dense Host payloads.
    pub(crate) fn execute_symmetric_sliced<R, D>(
        &self,
        engines: &mut symtn::typed::Engines<'_>,
        tensors: &[&TensorMap<R, D>],
        plan: &SymmetricSlicedPlan,
        measured_payload_ceiling: usize,
    ) -> Result<(TensorMap<R, D>, SymmetricSliceStats), FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
    {
        // Slicing reads each input once per slice; a compact diagonal would be
        // densified operation-locally on every one of those reads. Reject it
        // before restriction/provider work until that copy is accounted for
        // once per execution.
        if tensors
            .iter()
            .any(|tensor| __network::network_has_compact_payload(tensor))
        {
            return Err(Error::Unsupported {
                operation: "sliced network execution",
                alternative: symtn::typed::Alternative::Materialize,
            }
            .into());
        }
        admit_network_braiding(tensors, self.inputs.len() > 1)?;

        let bound = self
            .bind_symmetric_sliced_plan(tensors, plan.clone())
            .map_err(fold_lower_error)?;
        let planned = self.plan_with(tensors, bound.plan.plan().clone())?;
        let mut workspace = NetworkExecutionWorkspace::default();
        let (codomain, domain) = bound.output_effective.split_at(bound.output_codomain_rank);
        let authority_input_slot = planned
            .schedule
            .steps
            .last()
            .map_or(0, |step| step.authority_input_slot);
        let mut accumulator = __network::network_zeros_from_effective_legs(
            tensors[authority_input_slot],
            codomain,
            domain,
        )?;
        let mut meter = PayloadMeter::new(measured_payload_ceiling, &accumulator)
            .map_err(map_payload_error::<FacadeError<R>>)?;
        if bound.plan.slices().nslices() == 0 {
            meter
                .observe::<R, D, Vec<D>>(&[], &[], &[])
                .map_err(map_payload_error::<FacadeError<R>>)?;
            return Ok((accumulator, meter.stats()));
        }

        for ordinal in 0..bound.plan.slices().nslices() {
            let selected = bound
                .plan
                .slices()
                .combination(ordinal)
                .expect("ordinal is bounded by semantic nslices");
            let mut scatter_ranges = vec![None; bound.output_effective.len()];
            for (index, piece) in bound.plan.slices().indices().iter().zip(&selected) {
                if let Some(output_position) = index.output_position() {
                    let range = piece.range();
                    scatter_ranges[output_position] = Some(range.start()..range.end());
                }
            }
            let mut owned = Vec::with_capacity(tensors.len());
            let mut compact_flags = Vec::with_capacity(tensors.len());
            for (operand, tensor) in tensors.iter().enumerate() {
                let occurrences = &bound.occurrences[operand];
                compact_flags.push(!occurrences.is_empty());
                if occurrences.is_empty() {
                    owned.push((*tensor).clone());
                    continue;
                }
                let restrictions = occurrences
                    .iter()
                    .map(|occurrence| {
                        let piece = selected[occurrence.slice_index];
                        let range = piece.range();
                        NetworkDegeneracyRestriction {
                            effective_axis: occurrence.effective_axis,
                            authority_sector: piece.sector(),
                            range: range.start()..range.end(),
                            partner: occurrence.partner,
                        }
                    })
                    .collect::<Vec<_>>();
                owned.push(__network::network_restrict_degeneracies(
                    tensor,
                    self.conj[operand],
                    &restrictions,
                )?);
            }
            let compact_inputs = owned
                .iter()
                .zip(&compact_flags)
                .filter_map(|(tensor, &compact)| compact.then_some(tensor));
            meter.set_base(compact_inputs);
            let payloads = intermediate_payloads(&workspace.intermediates);
            meter
                .observe(&workspace.slots, &workspace.producers, &payloads)
                .map_err(map_payload_error::<FacadeError<R>>)?;

            let refs = owned.iter().collect::<Vec<_>>();
            let partial = planned
                .execute_with_workspace_meter(
                    engines,
                    &refs,
                    &mut workspace,
                    Some(&mut meter),
                    false,
                )
                .map_err(map_metered_network_error)?;
            #[cfg(test)]
            crate::probe::hit(crate::probe::Event::SliceJobCompleted);

            let compact_inputs = owned
                .iter()
                .zip(&compact_flags)
                .filter_map(|(tensor, &compact)| compact.then_some(tensor));
            meter.set_base(compact_inputs.chain(std::iter::once(&partial)));
            let payloads = intermediate_payloads(&workspace.intermediates);
            meter
                .observe(&workspace.slots, &workspace.producers, &payloads)
                .map_err(map_payload_error::<FacadeError<R>>)?;

            __network::network_scatter_add_assign(
                engines,
                &mut accumulator,
                &partial,
                &scatter_ranges,
            )
            .map_err(FacadeError::<R>::from)?;
        }
        Ok((accumulator, meter.stats()))
    }

    fn finish_typed_plan<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
        ir: NetworkIR,
        plan: ContractionPlan,
    ) -> Result<PlannedNetwork, FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        let input_codomain_ranks = tensors
            .iter()
            .map(|tensor| tensor.codomain_rank())
            .collect();
        let lowered_codomain_ranks = tensors
            .iter()
            .enumerate()
            .map(|(i, tensor)| {
                if self.conj[i] {
                    tensor.domain_rank()
                } else {
                    tensor.codomain_rank()
                }
            })
            .collect::<Vec<_>>();
        self.finish_plan(input_codomain_ranks, lowered_codomain_ranks, ir, plan)
            .map_err(Into::into)
    }

    fn finish_plan(
        &self,
        input_codomain_ranks: Vec<usize>,
        lowered_codomain_ranks: Vec<usize>,
        ir: NetworkIR,
        plan: ContractionPlan,
    ) -> Result<PlannedNetwork, Error> {
        let schedule = compile_schedule(
            &ir,
            &plan,
            self.output_codomain_rank,
            &lowered_codomain_ranks,
        )?;
        Ok(PlannedNetwork {
            owner_token: NEXT_PLAN_OWNER_TOKEN.fetch_add(1, Ordering::Relaxed),
            plan,
            conj: self.conj.clone(),
            input_codomain_ranks,
            schedule,
            sliced: None,
        })
    }

    /// The operand checks of every typed entry: count, then
    /// [`network_operand_preflight`].
    pub(super) fn admit_typed<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
    ) -> Result<(), FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        self.validate_operand_count(tensors.len())?;
        self.contract_preflight(tensors)
    }

    /// Lowers operands that passed [`Self::admit_typed`].
    fn lower_typed<R, D, S>(
        &self,
        tensors: &[&TensorMap<R, D, S>],
    ) -> Result<LoweredTypedNetwork<R>, FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar,
        S: TensorStorage<D>,
    {
        debug_assert_eq!(tensors.len(), self.inputs.len());
        let rule_identity = TypedSectorAdmission::typed_rule_identity(tensors[0].provider());
        let mut lowered_labels = Vec::with_capacity(tensors.len());
        let mut infos = Vec::with_capacity(tensors.len());
        let mut lowered_spaces = Vec::with_capacity(tensors.len());
        for ((&tensor, labels), &conj) in tensors.iter().zip(&self.inputs).zip(&self.conj) {
            let dims = <R::Mode as NetworkModeDispatch<R, D>>::leg_dims(tensor)?;
            let split = tensor.codomain_rank();
            if conj {
                lowered_labels.push(rotate(labels, split));
                infos.push(DenseTensorInfo::new(rotate(&dims, split)));
            } else {
                lowered_labels.push(labels.clone());
                infos.push(DenseTensorInfo::new(dims));
            }
            lowered_spaces.push(typed_effective_spaces(tensor, conj)?);
        }
        let ir = NetworkIR::from_labels(lowered_labels, self.output.clone())
            .map_err(|error| FacadeError::<R>::from(invalid(error)))?;
        Ok(LoweredTypedNetwork {
            ir,
            infos,
            spaces: lowered_spaces,
            rule_identity,
        })
    }
}
