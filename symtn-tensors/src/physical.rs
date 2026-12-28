#[cfg(test)]
use crate::su2::{su2_rule, Su2Rule};
use core::fmt;
use std::collections::HashMap;

#[cfg(test)]
use symtn_core::RuleIdentity;
use symtn_core::{
    BlockKey, CategoricalScalar, CoreError, FusionTreeKey, MultiplicityFreeRigidSymbols,
    PhysicalFusionBasis, SectorId, SectorLeg,
};

use crate::{
    BoundDynamicFusionMapSpace, BoundDynamicTensorRef, OperationError, RecouplingCoefficientAction,
    TreeTransformScalar,
};

/// Failure from the internal Host physical-basis conversion seam.
#[doc(hidden)]
#[derive(Debug)]
pub enum PhysicalConversionError<E> {
    Operation(OperationError),
    Provider(E),
}

impl<E: fmt::Display> fmt::Display for PhysicalConversionError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Operation(_) => formatter.write_str("tensor operation failed"),
            Self::Provider(_) => formatter.write_str("fusion provider failed"),
        }
    }
}

impl<E> std::error::Error for PhysicalConversionError<E>
where
    E: std::error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Operation(error) => Some(error),
            Self::Provider(error) => Some(error),
        }
    }
}

impl<E> From<CoreError> for PhysicalConversionError<E> {
    fn from(error: CoreError) -> Self {
        Self::Operation(OperationError::from_core_preserving_context(error))
    }
}

impl<E> From<OperationError> for PhysicalConversionError<E> {
    fn from(error: OperationError) -> Self {
        Self::Operation(error)
    }
}

/// Owned runtime-rank Host data returned by the internal expansion kernel.
#[doc(hidden)]
pub type PhysicalHostBuffer<D> = (Vec<usize>, Vec<D>);

/// Reduced data and, where data can be lost, its expansion; see
/// [`project_physical_host`].
#[doc(hidden)]
pub type PhysicalProjection<D> = (Vec<D>, Option<Vec<D>>);

/// Immutable provider-bound plan for repeated physical-basis expansion.
///
/// Provider answers and layout arithmetic are staged once at construction;
/// replay only reads the staged embeddings and the input data.
pub struct PhysicalExpansionPlan<R, C> {
    space: BoundDynamicFusionMapSpace<R>,
    stage: PhysicalStage<C>,
}

impl<R, C> PhysicalExpansionPlan<R, C>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C> + PhysicalFusionBasis<Scalar = C>,
    C: CategoricalScalar,
{
    /// Builds a plan from a validated provider-bound dynamic space.
    pub fn compile(
        space: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<Self, PhysicalConversionError<R::Error>> {
        Ok(Self {
            space: space.clone(),
            stage: stage_physical(space)?,
        })
    }

    #[cfg(test)]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.stage.shape
    }

    #[cfg(test)]
    /// Stable semantic identity of the provider used to compile this plan.
    pub fn provider_identity(&self) -> RuleIdentity {
        self.space.provider().rule_identity()
    }

    /// Expands a tensor bound to the same space/provider allocation.
    pub fn expand_host<D>(
        &self,
        source: BoundDynamicTensorRef<'_, R, D>,
    ) -> Result<PhysicalHostBuffer<D>, PhysicalConversionError<R::Error>>
    where
        D: TreeTransformScalar + RecouplingCoefficientAction<C>,
    {
        if source.space().space() != self.space.space()
            || !std::sync::Arc::ptr_eq(source.space().provider_arc(), self.space.provider_arc())
        {
            return Err(OperationError::StructureMismatch {
                tensor: "physical expansion plan",
            }
            .into());
        }
        expand_physical_stage(&self.stage, source)
    }
}

#[derive(Clone)]
struct LocalTensor<C> {
    left_dim: usize,
    right_dim: usize,
    coupled_dim: usize,
    values: Vec<C>,
}

impl<C> LocalTensor<C> {
    #[inline]
    fn get(&self, left: usize, right: usize, coupled: usize) -> &C {
        &self.values[left + self.left_dim * (right + self.right_dim * coupled)]
    }
}

#[derive(Clone)]
struct DualMap<C> {
    output_dim: usize,
    input_dim: usize,
    values: Vec<C>,
}

impl<C> DualMap<C> {
    #[inline]
    fn get(&self, output: usize, input: usize) -> &C {
        &self.values[output + self.output_dim * input]
    }
}

#[derive(Clone)]
struct TreeEmbedding<C> {
    physical_dims: Vec<usize>,
    physical_len: usize,
    coupled_dim: usize,
    values: Vec<C>,
}

impl<C> TreeEmbedding<C> {
    #[inline]
    fn get(&self, physical: usize, coupled: usize) -> &C {
        &self.values[physical + self.physical_len * coupled]
    }
}

#[derive(Clone, Copy)]
struct SectorSlice {
    offset: usize,
    degeneracy: usize,
    carrier_dim: usize,
}

struct LegLayout {
    dimension: usize,
    sectors: HashMap<SectorId, SectorSlice>,
}

struct StagedBlock<C> {
    codomain_embedding: usize,
    domain_embedding: usize,
    normalization: C,
    slices: Vec<SectorSlice>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
}

struct PhysicalStage<C> {
    shape: Vec<usize>,
    dense_strides: Vec<usize>,
    dense_len: usize,
    required_len: usize,
    embeddings: Vec<TreeEmbedding<C>>,
    blocks: Vec<StagedBlock<C>>,
}

struct BasisStage<'a, R, C> {
    rule: &'a R,
    carrier_dims: HashMap<SectorId, usize>,
    locals: HashMap<(SectorId, SectorId, SectorId, usize), LocalTensor<C>>,
    duals: HashMap<SectorId, DualMap<C>>,
}

impl<'a, R, C> BasisStage<'a, R, C>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C> + PhysicalFusionBasis<Scalar = C>,
    C: CategoricalScalar,
{
    fn new(rule: &'a R) -> Self {
        Self {
            rule,
            carrier_dims: HashMap::new(),
            locals: HashMap::new(),
            duals: HashMap::new(),
        }
    }

    fn carrier_dim(
        &mut self,
        sector: SectorId,
    ) -> Result<usize, PhysicalConversionError<R::Error>> {
        if let Some(&dimension) = self.carrier_dims.get(&sector) {
            return Ok(dimension);
        }
        let dimension = self
            .rule
            .try_carrier_dimension(sector)
            .map_err(PhysicalConversionError::Provider)?;
        self.carrier_dims.insert(sector, dimension);
        Ok(dimension)
    }

    fn local(
        &mut self,
        left: SectorId,
        right: SectorId,
        coupled: SectorId,
        multiplicity: usize,
    ) -> Result<&LocalTensor<C>, PhysicalConversionError<R::Error>> {
        let key = (left, right, coupled, multiplicity);
        if !self.locals.contains_key(&key) {
            let left_dim = self.carrier_dim(left)?;
            let right_dim = self.carrier_dim(right)?;
            let coupled_dim = self.carrier_dim(coupled)?;
            let len = checked_product([left_dim, right_dim, coupled_dim])?;
            let mut values = Vec::with_capacity(len);
            for coupled_basis in 0..coupled_dim {
                for right_basis in 0..right_dim {
                    for left_basis in 0..left_dim {
                        values.push(
                            self.rule
                                .try_fusion_tensor_element(
                                    left,
                                    right,
                                    coupled,
                                    left_basis,
                                    right_basis,
                                    coupled_basis,
                                    multiplicity,
                                )
                                .map_err(PhysicalConversionError::Provider)?,
                        );
                    }
                }
            }
            self.locals.insert(
                key,
                LocalTensor {
                    left_dim,
                    right_dim,
                    coupled_dim,
                    values,
                },
            );
        }
        Ok(self.locals.get(&key).expect("local tensor was just staged"))
    }

    fn dual_map(
        &mut self,
        sector: SectorId,
    ) -> Result<&DualMap<C>, PhysicalConversionError<R::Error>> {
        if !self.duals.contains_key(&sector) {
            let dual = self.rule.dual(sector);
            let vacuum = self.rule.vacuum();
            let local = self.local(dual, sector, vacuum, 0)?.clone();
            if local.coupled_dim != 1 {
                return Err(OperationError::InvalidArgument {
                    message: "physical tensor unit must have a one-dimensional carrier basis",
                }
                .into());
            }
            let output_dim = local.left_dim;
            let input_dim = local.right_dim;
            let sqrt_dim = self.rule.sqrt_dim_scalar(sector);
            let mut values = Vec::with_capacity(checked_product([output_dim, input_dim])?);
            for input in 0..input_dim {
                for output in 0..output_dim {
                    values.push((sqrt_dim.clone() * local.get(output, input, 0).clone()).conj());
                }
            }
            self.duals.insert(
                sector,
                DualMap {
                    output_dim,
                    input_dim,
                    values,
                },
            );
        }
        Ok(self.duals.get(&sector).expect("dual map was just staged"))
    }

    fn tree(
        &mut self,
        tree: &FusionTreeKey,
    ) -> Result<TreeEmbedding<C>, PhysicalConversionError<R::Error>> {
        let rank = tree.uncoupled().len();
        if tree.is_dual().len() != rank
            || tree.innerlines().len() != rank.saturating_sub(2)
            || tree.vertices().len() != rank.saturating_sub(1)
        {
            return Err(OperationError::InvalidArgument {
                message: "malformed fusion-tree shape at physical conversion boundary",
            }
            .into());
        }
        match rank {
            0 => self.rank_zero_tree(tree),
            1 => self.rank_one_tree(tree),
            _ => self.multi_leg_tree(tree),
        }
    }

    fn rank_zero_tree(
        &mut self,
        tree: &FusionTreeKey,
    ) -> Result<TreeEmbedding<C>, PhysicalConversionError<R::Error>> {
        let vacuum = self.rule.vacuum();
        let local = self.local(vacuum, vacuum, tree.coupled(), 0)?;
        if local.left_dim != 1 || local.right_dim != 1 {
            return Err(OperationError::InvalidArgument {
                message: "physical tensor unit must have a one-dimensional carrier basis",
            }
            .into());
        }
        Ok(TreeEmbedding {
            physical_dims: Vec::new(),
            physical_len: 1,
            coupled_dim: local.coupled_dim,
            values: (0..local.coupled_dim)
                .map(|coupled| local.get(0, 0, coupled).clone())
                .collect(),
        })
    }

    fn rank_one_tree(
        &mut self,
        tree: &FusionTreeKey,
    ) -> Result<TreeEmbedding<C>, PhysicalConversionError<R::Error>> {
        let sector = tree.uncoupled()[0];
        if tree.is_dual()[0] {
            let dual = self.dual_map(sector)?.clone();
            if dual.input_dim != self.carrier_dim(tree.coupled())? {
                return Err(OperationError::InvalidArgument {
                    message: "dual carrier map does not match the coupled carrier dimension",
                }
                .into());
            }
            return Ok(TreeEmbedding {
                physical_dims: vec![dual.output_dim],
                physical_len: dual.output_dim,
                coupled_dim: dual.input_dim,
                values: dual.values.clone(),
            });
        }

        let vacuum = self.rule.vacuum();
        let local = self.local(sector, vacuum, tree.coupled(), 0)?;
        if local.right_dim != 1 {
            return Err(OperationError::InvalidArgument {
                message: "physical tensor unit must have a one-dimensional carrier basis",
            }
            .into());
        }
        Ok(TreeEmbedding {
            physical_dims: vec![local.left_dim],
            physical_len: local.left_dim,
            coupled_dim: local.coupled_dim,
            values: (0..local.coupled_dim)
                .flat_map(|coupled| {
                    (0..local.left_dim).map(move |left| local.get(left, 0, coupled).clone())
                })
                .collect(),
        })
    }

    fn multi_leg_tree(
        &mut self,
        tree: &FusionTreeKey,
    ) -> Result<TreeEmbedding<C>, PhysicalConversionError<R::Error>> {
        let rank = tree.uncoupled().len();
        let first_coupled = if rank == 2 {
            tree.coupled()
        } else {
            tree.innerlines()[0]
        };
        let first = self
            .local(
                tree.uncoupled()[0],
                tree.uncoupled()[1],
                first_coupled,
                tree.vertices()[0].get() - 1,
            )?
            .clone();
        let mut embedding = self.apply_external_duality(
            first,
            tree.uncoupled()[0],
            tree.is_dual()[0],
            tree.uncoupled()[1],
            tree.is_dual()[1],
        )?;

        for axis in 2..rank {
            let next_coupled = if axis + 1 == rank {
                tree.coupled()
            } else {
                tree.innerlines()[axis - 1]
            };
            let local = self
                .local(
                    if axis == 2 {
                        tree.innerlines()[0]
                    } else {
                        tree.innerlines()[axis - 2]
                    },
                    tree.uncoupled()[axis],
                    next_coupled,
                    tree.vertices()[axis - 1].get() - 1,
                )?
                .clone();
            embedding = self.append_leg(
                embedding,
                local,
                tree.uncoupled()[axis],
                tree.is_dual()[axis],
            )?;
        }
        Ok(embedding)
    }

    fn apply_external_duality(
        &mut self,
        local: LocalTensor<C>,
        left_sector: SectorId,
        left_dual: bool,
        right_sector: SectorId,
        right_dual: bool,
    ) -> Result<TreeEmbedding<C>, PhysicalConversionError<R::Error>> {
        let left_map = left_dual
            .then(|| self.dual_map(left_sector).cloned())
            .transpose()?;
        let right_map = right_dual
            .then(|| self.dual_map(right_sector).cloned())
            .transpose()?;
        let left_dim = left_map
            .as_ref()
            .map_or(local.left_dim, |map| map.output_dim);
        let right_dim = right_map
            .as_ref()
            .map_or(local.right_dim, |map| map.output_dim);
        if left_map
            .as_ref()
            .is_some_and(|map| map.input_dim != local.left_dim)
            || right_map
                .as_ref()
                .is_some_and(|map| map.input_dim != local.right_dim)
        {
            return Err(OperationError::InvalidArgument {
                message: "dual carrier map does not match a local fusion tensor",
            }
            .into());
        }
        let physical_len = checked_product([left_dim, right_dim])?;
        let mut values = Vec::with_capacity(checked_product([physical_len, local.coupled_dim])?);
        for coupled in 0..local.coupled_dim {
            for right_out in 0..right_dim {
                for left_out in 0..left_dim {
                    let mut value = C::zero();
                    for right_in in 0..local.right_dim {
                        let right_factor = right_map.as_ref().map_or_else(
                            || (right_out == right_in).then(C::one).unwrap_or_else(C::zero),
                            |map| map.get(right_out, right_in).clone(),
                        );
                        for left_in in 0..local.left_dim {
                            let left_factor = left_map.as_ref().map_or_else(
                                || (left_out == left_in).then(C::one).unwrap_or_else(C::zero),
                                |map| map.get(left_out, left_in).clone(),
                            );
                            value = value
                                + left_factor.clone()
                                    * right_factor.clone()
                                    * local.get(left_in, right_in, coupled).clone();
                        }
                    }
                    values.push(value);
                }
            }
        }
        Ok(TreeEmbedding {
            physical_dims: vec![left_dim, right_dim],
            physical_len,
            coupled_dim: local.coupled_dim,
            values,
        })
    }

    fn append_leg(
        &mut self,
        embedding: TreeEmbedding<C>,
        local: LocalTensor<C>,
        sector: SectorId,
        is_dual: bool,
    ) -> Result<TreeEmbedding<C>, PhysicalConversionError<R::Error>> {
        if embedding.coupled_dim != local.left_dim {
            return Err(OperationError::InvalidArgument {
                message: "recursive physical fusion tensor has mismatched inner carrier dimensions",
            }
            .into());
        }
        let map = is_dual
            .then(|| self.dual_map(sector).cloned())
            .transpose()?;
        let external_dim = map.as_ref().map_or(local.right_dim, |map| map.output_dim);
        if map
            .as_ref()
            .is_some_and(|map| map.input_dim != local.right_dim)
        {
            return Err(OperationError::InvalidArgument {
                message: "dual carrier map does not match a local fusion tensor",
            }
            .into());
        }
        let physical_len = embedding
            .physical_len
            .checked_mul(external_dim)
            .ok_or(OperationError::ElementCountOverflow)?;
        let mut values = Vec::with_capacity(checked_product([physical_len, local.coupled_dim])?);
        for coupled in 0..local.coupled_dim {
            for external_out in 0..external_dim {
                for old_physical in 0..embedding.physical_len {
                    let mut value = C::zero();
                    for external_in in 0..local.right_dim {
                        let external_factor = map.as_ref().map_or_else(
                            || {
                                (external_out == external_in)
                                    .then(C::one)
                                    .unwrap_or_else(C::zero)
                            },
                            |map| map.get(external_out, external_in).clone(),
                        );
                        for inner in 0..embedding.coupled_dim {
                            value = value
                                + embedding.get(old_physical, inner).clone()
                                    * external_factor.clone()
                                    * local.get(inner, external_in, coupled).clone();
                        }
                    }
                    values.push(value);
                }
            }
        }
        let mut physical_dims = embedding.physical_dims;
        physical_dims.push(external_dim);
        Ok(TreeEmbedding {
            physical_dims,
            physical_len,
            coupled_dim: local.coupled_dim,
            values,
        })
    }
}

fn checked_product<I, E>(factors: I) -> Result<usize, PhysicalConversionError<E>>
where
    I: IntoIterator<Item = usize>,
{
    factors.into_iter().try_fold(1usize, |product, factor| {
        product
            .checked_mul(factor)
            .ok_or_else(|| OperationError::ElementCountOverflow.into())
    })
}

fn leg_layout<R, C>(
    basis: &mut BasisStage<'_, R, C>,
    leg: &SectorLeg,
) -> Result<LegLayout, PhysicalConversionError<R::Error>>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C> + PhysicalFusionBasis<Scalar = C>,
    C: CategoricalScalar,
{
    // TensorKit `axes(V::GradedSpace, c)` walks `sectors(V)`, which for
    // `V'` yields `dual(c)` for `c` in `V`'s order; `SectorId` order would
    // make bending a leg reorder its dense axis.
    let rule = basis.rule;
    let mut ordered = leg.iter().collect::<Vec<_>>();
    ordered.sort_by_cached_key(|&(sector, _)| {
        rule.sector_order_key(if leg.is_dual() {
            rule.dual(sector)
        } else {
            sector
        })
    });
    let mut dimension = 0usize;
    let mut sectors = HashMap::with_capacity(ordered.len());
    for (sector, degeneracy) in ordered {
        let carrier_dim = basis.carrier_dim(sector)?;
        let width = degeneracy
            .checked_mul(carrier_dim)
            .ok_or(OperationError::ElementCountOverflow)?;
        sectors.insert(
            sector,
            SectorSlice {
                offset: dimension,
                degeneracy,
                carrier_dim,
            },
        );
        dimension = dimension
            .checked_add(width)
            .ok_or(OperationError::ElementCountOverflow)?;
    }
    Ok(LegLayout { dimension, sectors })
}

fn stage_physical<R, C>(
    space: &BoundDynamicFusionMapSpace<R>,
) -> Result<PhysicalStage<C>, PhysicalConversionError<R::Error>>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C> + PhysicalFusionBasis<Scalar = C>,
    C: CategoricalScalar,
{
    let raw = space.space();
    let rule = space.provider();
    let mut basis = BasisStage::new(rule);
    let leg_layouts = raw
        .homspace()
        .codomain()
        .legs()
        .iter()
        .chain(raw.homspace().domain().legs())
        .map(|leg| leg_layout(&mut basis, leg))
        .collect::<Result<Vec<_>, _>>()?;
    let shape = leg_layouts
        .iter()
        .map(|leg| leg.dimension)
        .collect::<Vec<_>>();
    let dense_len = checked_product(shape.iter().copied())?;
    let mut dense_strides = Vec::with_capacity(shape.len());
    let mut stride = 1usize;
    for &dimension in &shape {
        dense_strides.push(stride);
        stride = stride
            .checked_mul(dimension)
            .ok_or(OperationError::ElementCountOverflow)?;
    }

    let required_len = raw.required_len();
    let structure = raw.structure();
    let mut embedding_indices = HashMap::<FusionTreeKey, usize>::new();
    let mut embeddings = Vec::new();
    let mut blocks = Vec::with_capacity(structure.block_count());
    for block_index in 0..structure.block_count() {
        let block = structure.block(block_index)?;
        let BlockKey::FusionTree(key) = block.key() else {
            return Err(OperationError::ExpectedFusionTreeBlock {
                tensor: "physical conversion",
                index: block_index,
            }
            .into());
        };
        let codomain_embedding = ensure_embedding(
            &mut basis,
            &mut embedding_indices,
            &mut embeddings,
            key.codomain_tree(),
        )?;
        let domain_embedding = ensure_embedding(
            &mut basis,
            &mut embedding_indices,
            &mut embeddings,
            key.domain_tree(),
        )?;
        if embeddings[codomain_embedding].coupled_dim != embeddings[domain_embedding].coupled_dim {
            return Err(OperationError::InvalidArgument {
                message: "fusion-tree pair has mismatched coupled carrier dimensions",
            }
            .into());
        }
        let sectors = key
            .codomain_tree()
            .uncoupled()
            .iter()
            .chain(key.domain_tree().uncoupled());
        let slices = leg_layouts
            .iter()
            .zip(sectors)
            .enumerate()
            .map(|(axis, (leg, sector))| {
                leg.sectors
                    .get(sector)
                    .copied()
                    .ok_or_else(|| OperationError::StructureMismatch {
                        tensor: if axis < raw.nout() {
                            "physical codomain leg"
                        } else {
                            "physical domain leg"
                        },
                    })
                    .map_err(Into::into)
            })
            .collect::<Result<Vec<_>, PhysicalConversionError<R::Error>>>()?;
        if block.shape().len() != slices.len()
            || block
                .shape()
                .iter()
                .zip(&slices)
                .any(|(&actual, slice)| actual != slice.degeneracy)
        {
            return Err(OperationError::StructureMismatch {
                tensor: "physical conversion reduced block",
            }
            .into());
        }
        if embeddings[codomain_embedding].physical_dims
            != slices[..raw.nout()]
                .iter()
                .map(|slice| slice.carrier_dim)
                .collect::<Vec<_>>()
            || embeddings[domain_embedding].physical_dims
                != slices[raw.nout()..]
                    .iter()
                    .map(|slice| slice.carrier_dim)
                    .collect::<Vec<_>>()
        {
            return Err(OperationError::StructureMismatch {
                tensor: "physical carrier dimensions",
            }
            .into());
        }
        if block.storage_end_exclusive()? > required_len {
            return Err(OperationError::StructureMismatch {
                tensor: "physical conversion reduced storage",
            }
            .into());
        }
        blocks.push(StagedBlock {
            codomain_embedding,
            domain_embedding,
            normalization: rule.inv_dim_scalar(key.coupled()),
            slices,
            shape: block.shape().to_vec(),
            strides: block.strides().to_vec(),
            offset: block.offset(),
        });
    }
    Ok(PhysicalStage {
        shape,
        dense_strides,
        dense_len,
        required_len,
        embeddings,
        blocks,
    })
}

fn ensure_embedding<R, C>(
    basis: &mut BasisStage<'_, R, C>,
    indices: &mut HashMap<FusionTreeKey, usize>,
    embeddings: &mut Vec<TreeEmbedding<C>>,
    tree: &FusionTreeKey,
) -> Result<usize, PhysicalConversionError<R::Error>>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C> + PhysicalFusionBasis<Scalar = C>,
    C: CategoricalScalar,
{
    if let Some(&index) = indices.get(tree) {
        return Ok(index);
    }
    let embedding = basis.tree(tree)?;
    let index = embeddings.len();
    embeddings.push(embedding);
    indices.insert(tree.clone(), index);
    Ok(index)
}

fn for_each_index(shape: &[usize], mut visit: impl FnMut(&[usize])) {
    if shape.is_empty() {
        visit(&[]);
        return;
    }
    if shape.contains(&0) {
        return;
    }
    let rank = shape.len();
    let mut index = vec![0usize; rank];
    loop {
        visit(&index);
        let mut axis = 0;
        loop {
            index[axis] += 1;
            if index[axis] < shape[axis] {
                break;
            }
            index[axis] = 0;
            axis += 1;
            if axis == rank {
                return;
            }
        }
    }
}

fn reduced_position<C>(block: &StagedBlock<C>, index: &[usize]) -> usize {
    // `stage_physical` checked this block's exact storage end through the
    // validated BlockStructure before execution, so these products and sums
    // are bounded by `required_len`.
    block.offset
        + index
            .iter()
            .zip(&block.strides)
            .map(|(&index, &stride)| index * stride)
            .sum::<usize>()
}

fn dense_position(
    stage: &PhysicalStage<impl Clone>,
    block: &StagedBlock<impl Clone>,
    degeneracy: &[usize],
    carrier: &[usize],
) -> usize {
    // The staged physical shape product bounds every coordinate/stride term by
    // `dense_len`; execution cannot overflow after that checked preflight.
    block
        .slices
        .iter()
        .zip(degeneracy)
        .zip(carrier)
        .zip(&stage.dense_strides)
        .map(|(((slice, &degeneracy), &carrier), &stride)| {
            (slice.offset + degeneracy * slice.carrier_dim + carrier) * stride
        })
        .sum()
}

fn embedding_physical_index(dims: &[usize], carrier: &[usize]) -> usize {
    carrier
        .iter()
        .zip(dims)
        .fold((0usize, 1usize), |(index, stride), (&value, &dimension)| {
            (index + value * stride, stride * dimension)
        })
        .0
}

fn pair_coefficient<C: CategoricalScalar>(
    codomain: &TreeEmbedding<C>,
    domain: &TreeEmbedding<C>,
    carrier: &[usize],
    nout: usize,
) -> C {
    let codomain_physical = embedding_physical_index(&codomain.physical_dims, &carrier[..nout]);
    let domain_physical = embedding_physical_index(&domain.physical_dims, &carrier[nout..]);
    (0..codomain.coupled_dim).fold(C::zero(), |value, coupled| {
        value
            + codomain.get(codomain_physical, coupled).clone()
                * domain.get(domain_physical, coupled).conj()
    })
}

/// Expands one complete reduced dynamic tensor into owned column-major Host data.
#[doc(hidden)]
pub fn expand_physical_host<R, D, C>(
    source: BoundDynamicTensorRef<'_, R, D>,
) -> Result<PhysicalHostBuffer<D>, PhysicalConversionError<R::Error>>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C> + PhysicalFusionBasis<Scalar = C>,
    C: CategoricalScalar,
    D: TreeTransformScalar + RecouplingCoefficientAction<C>,
{
    let plan = PhysicalExpansionPlan::<R, C>::compile(source.space())?;
    plan.expand_host(source)
}

fn expand_physical_stage<R, D, C>(
    stage: &PhysicalStage<C>,
    source: BoundDynamicTensorRef<'_, R, D>,
) -> Result<PhysicalHostBuffer<D>, PhysicalConversionError<R::Error>>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C> + PhysicalFusionBasis<Scalar = C>,
    C: CategoricalScalar,
    D: TreeTransformScalar + RecouplingCoefficientAction<C>,
{
    if source.data().len() != stage.required_len {
        return Err(OperationError::ElementCountMismatch {
            expected: stage.required_len,
            actual: source.data().len(),
        }
        .into());
    }
    let mut output = vec![D::zero(); stage.dense_len];
    for block in &stage.blocks {
        let codomain = &stage.embeddings[block.codomain_embedding];
        let domain = &stage.embeddings[block.domain_embedding];
        let carrier_shape = block
            .slices
            .iter()
            .map(|slice| slice.carrier_dim)
            .collect::<Vec<_>>();
        for_each_index(&block.shape, |degeneracy| {
            let source_value = source.data()[reduced_position(block, degeneracy)];
            for_each_index(&carrier_shape, |carrier| {
                let coefficient =
                    pair_coefficient(codomain, domain, carrier, source.space().space().nout());
                let position = dense_position(stage, block, degeneracy, carrier);
                output[position] =
                    output[position] + source_value.scale_by_coefficient(coefficient);
            });
        });
    }
    Ok((stage.shape.clone(), output))
}

/// Projects column-major Host data orthogonally onto one exact dynamic layout.
///
/// Returns the reduced data and its expansion, the part of `data` that fits
/// the symmetry. The expansion is `None` where every array fits.
#[doc(hidden)]
pub fn project_physical_host<R, D, C>(
    destination: &BoundDynamicFusionMapSpace<R>,
    data: &[D],
) -> Result<PhysicalProjection<D>, PhysicalConversionError<R::Error>>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C> + PhysicalFusionBasis<Scalar = C>,
    C: CategoricalScalar,
    D: TreeTransformScalar + RecouplingCoefficientAction<C>,
{
    // Stage every provider answer and checked offset before allocating reduced output.
    let stage = stage_physical(destination)?;
    if data.len() != stage.dense_len {
        return Err(OperationError::ElementCountMismatch {
            expected: stage.dense_len,
            actual: data.len(),
        }
        .into());
    }
    let mut output = vec![D::zero(); stage.required_len];
    for block in &stage.blocks {
        let codomain = &stage.embeddings[block.codomain_embedding];
        let domain = &stage.embeddings[block.domain_embedding];
        let carrier_shape = block
            .slices
            .iter()
            .map(|slice| slice.carrier_dim)
            .collect::<Vec<_>>();
        for_each_index(&block.shape, |degeneracy| {
            let mut value = D::zero();
            for_each_index(&carrier_shape, |carrier| {
                let coefficient =
                    pair_coefficient(codomain, domain, carrier, destination.space().nout()).conj();
                value = value
                    + data[dense_position(&stage, block, degeneracy, carrier)]
                        .scale_by_coefficient(coefficient);
            });
            output[reduced_position(block, degeneracy)] =
                value.scale_by_coefficient(block.normalization.clone());
        });
    }
    // Every array fits when the symmetric tensors span the whole physical
    // space. Tree pairs are linearly independent, so that needs as many
    // independent reduced elements as physical entries. Why not `required_len`
    // alone: it is the storage extent and counts gaps too; with the tiling
    // proof each offset holds exactly one block element.
    let tiled = destination.space().structure().storage_tiling_proven();
    if tiled && stage.required_len == stage.dense_len {
        return Ok((output, None));
    }
    let source = BoundDynamicTensorRef::try_new(destination, &output)?;
    let (_, fitting) = expand_physical_stage(&stage, source)?;
    Ok((output, Some(fitting)))
}

#[cfg(test)]
mod tests;
