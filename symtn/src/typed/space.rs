use super::*;
use symtn_core::{TrivialFusionRule, TrivialIrrep};

/// A symmetry-graded vector space bound to one fusion-rule provider.
///
/// Each sector has a degeneracy, and the space owns this complete map even when
/// a tensor uses only some of its fusion trees. A dual space stores dual sector
/// labels and reports `true` from [`Self::is_dual`].
///
/// If a provider query fails, the returned error keeps the provider error as
/// its source. No partial result is returned.
///
/// ```
/// use symtn::sector::{charge, U1FusionRule};
/// use symtn::{Error, GradedSpace};
///
/// # fn main() -> Result<(), Error> {
/// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2), (charge(1), 1)])?;
/// let w = GradedSpace::new(U1FusionRule, [(charge(-1), 1)])?;
///
/// let fused = v.fuse(&w)?;
/// assert_eq!(fused.degeneracy(charge(-1))?, 2);
/// assert_eq!(fused.degeneracy(charge(0))?, 1);
/// assert_eq!(v.dual()?.degeneracy(charge(-1))?, 1);
/// # Ok(())
/// # }
/// ```
pub struct GradedSpace<R> {
    pub(super) provider: Arc<R>,
    pub(super) leg: SectorLeg,
}

// Why hand-written instead of derived: the derives would demand `R: Clone` and
// `R: Debug`, neither of which a provider needs to satisfy — the provider is
// shared behind an `Arc` and its labels, not the rule itself, are what a
// diagnostic wants to show.
impl<R> Clone for GradedSpace<R> {
    fn clone(&self) -> Self {
        Self {
            provider: Arc::clone(&self.provider),
            leg: self.leg.clone(),
        }
    }
}

impl<R> PartialEq for GradedSpace<R>
where
    R: TypedSectorAdmission,
{
    fn eq(&self, other: &Self) -> bool {
        TypedSectorAdmission::typed_rule_identity(self.rule())
            == TypedSectorAdmission::typed_rule_identity(other.rule())
            && self.leg == other.leg
    }
}

impl<R> Eq for GradedSpace<R> where R: TypedSectorAdmission {}

/// The rule and the `label: degeneracy` map, TensorKit's
/// `Rep[U₁](0=>2, 1=>1)`. A label the rule cannot decode prints its id.
impl<R> core::fmt::Debug for GradedSpace<R>
where
    R: TypedSectorAdmission + core::fmt::Debug,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("GradedSpace")
            .field("rule", self.rule())
            .field("sectors", &SectorMap(self))
            .field("dual", &self.is_dual())
            .finish()
    }
}

struct SectorMap<'a, R>(&'a GradedSpace<R>);

impl<R: TypedSectorAdmission> core::fmt::Debug for SectorMap<'_, R> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut map = formatter.debug_map();
        for (&id, degeneracy) in self.0.leg.sectors().iter().zip(self.0.degeneracies()) {
            match TypedSectorAdmission::try_decode_label(self.0.rule(), id) {
                Ok(label) => map.entry(&label, degeneracy),
                Err(_) => map.entry(&id, degeneracy),
            };
        }
        map.finish()
    }
}

impl<R> GradedSpace<R>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    /// Creates a nondual space from `(sector label, degeneracy)` pairs, or
    /// from its dimension alone when the rule is [`TrivialFusionRule`].
    ///
    /// Each pair reads label first, degeneracy second: `(charge(1), 3)` is
    /// three copies of the charge-1 sector. A label is any value the rule
    /// accepts as one ([`IntoSector`]): its own label type, `charge(q)` for
    /// U(1) and Z_N ([`crate::sector::charge`]), `spin(1) / 2` for an SU(2)
    /// spin ([`crate::sector::spin`]), `(spin(1) / 2, 2)` for CU(1), Dynkin
    /// labels, or a pair of these for a product rule. A bare integer is not
    /// a label: write `[(charge(0), 2)]`, not `[(0, 2)]`, which fails to
    /// compile with a type mismatch naming the rule's label type. Input order
    /// does not affect the result: sectors are stored in the rule's
    /// [`crate::sector::SectorId`] order, and zero-degeneracy entries are
    /// omitted. Call [`Self::dual`] to construct the dual space.
    ///
    /// The trivial rule has one sector, so the dimension `n` alone gives
    /// `ℂ^n`, the same space as the pair `[(TrivialIrrep, n)]`:
    ///
    /// ```
    /// use symtn::sector::TrivialFusionRule;
    /// use symtn::{Error, GradedSpace};
    ///
    /// let c3 = GradedSpace::new(TrivialFusionRule, 3)?;
    /// assert_eq!(c3.degeneracies(), [3]);
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// Under any other rule a dimension does not say which sectors it counts,
    /// and does not compile:
    ///
    /// ```compile_fail,E0277
    /// use symtn::sector::U1FusionRule;
    /// use symtn::GradedSpace;
    ///
    /// let _ = GradedSpace::new(U1FusionRule, 3);
    /// ```
    ///
    /// The space retains `rule`, given by value or as an [`Arc`]. For a
    /// rule that carries tables, clone one [`Arc`] into several independently
    /// constructed spaces to share one allocation (and its performance
    /// cache); spaces derived from an existing space ([`Self::dual`],
    /// [`Self::fuse`], [`Self::unitspace`]) already share its rule.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{Error, GradedSpace};
    ///
    /// let rule = Arc::new(U1FusionRule);
    /// let physical = GradedSpace::new(Arc::clone(&rule), [(charge(0), 2)])?;
    /// let bond = GradedSpace::new(rule, [(charge(1), 3)])?;
    /// assert_eq!(physical.fuse(&bond)?.dim()?, 6.0);
    /// let alone = GradedSpace::new(U1FusionRule, [(charge(0), 1)])?;
    /// assert_eq!(alone.dim()?, 1.0);
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// # Complexity
    ///
    /// `O(k log k)` for `k` input pairs.
    ///
    /// # Errors
    ///
    /// Returns the rule's label error for a value that names no label, and
    /// an error for duplicate labels or two labels with the same encoded id.
    pub fn new<M>(
        rule: impl IntoRuleArc<R>,
        degeneracies: impl IntoDegeneracies<R, M>,
    ) -> Result<Self, Error> {
        let rule = rule.into_rule_arc();
        let pairs = degeneracies
            .into_degeneracies(rule.as_ref())
            .map_err(|error| {
                <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
            })?;
        // Why duplicate detection precedes `SectorLeg::try_new`: the leg only
        // ever sees encoded ids, so its own duplicate error can only name a
        // `SectorId`. Diagnosing here lets the caller see the label it wrote,
        // and separates a caller duplicate from a rule whose codec aliases
        // two labels onto one id — the leg cannot tell those apart at all.
        let mut sorted: Vec<&R::Sector> = pairs.iter().map(|(label, _)| label).collect();
        sorted.sort_unstable();
        if let Some(window) = sorted.windows(2).find(|window| window[0] == window[1]) {
            return Err(Error::InvalidArgument(format!(
                "sector label {:?} is declared more than once",
                window[0]
            )));
        }

        let mut encoded = Vec::with_capacity(pairs.len());
        for (label, degeneracy) in &pairs {
            encoded.push((
                TypedSectorAdmission::try_encode_label(rule.as_ref(), label).map_err(|error| {
                    <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                })?,
                label,
                *degeneracy,
            ));
        }
        let mut by_id: Vec<_> = encoded.iter().collect();
        by_id.sort_unstable_by_key(|(id, _, _)| *id);
        if let Some(window) = by_id.windows(2).find(|window| window[0].0 == window[1].0) {
            return Err(Error::InvalidArgument(format!(
                "SectorCodec law violation: labels {:?} and {:?} both encode to {:?}",
                window[0].1, window[1].1, window[0].0
            )));
        }

        let leg = SectorLeg::try_new(
            encoded.iter().map(|(id, _, degeneracy)| (*id, *degeneracy)),
            false,
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        Ok(Self {
            provider: rule,
            leg,
        })
    }

    /// Returns sector labels parallel to [`Self::degeneracies`] in stored id
    /// order, or the provider's decode error.
    pub fn sectors(&self) -> Result<Vec<R::Sector>, Error> {
        self.leg
            .sectors()
            .iter()
            .map(|&id| {
                TypedSectorAdmission::try_decode_label(self.provider.as_ref(), id).map_err(
                    |error| {
                        <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                    },
                )
            })
            .collect()
    }

    /// Returns a sector's degeneracy, or zero when the provider can encode the
    /// label but the space does not contain it.
    pub fn degeneracy<M>(&self, sector: impl IntoSector<R, M>) -> Result<usize, Error> {
        let sector = sector_of(self.rule(), sector)?;
        let id = TypedSectorAdmission::try_encode_label(self.provider.as_ref(), &sector).map_err(
            |error| <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error),
        )?;
        Ok(self.leg.degeneracy(id).unwrap_or(0))
    }

    /// Returns the dual space with every sector replaced by its provider dual,
    /// the same degeneracies, and the dual flag reversed.
    ///
    /// For a valid provider, applying this operation twice returns the original
    /// space. It takes `O(k log k)` for `k` stored sectors and retains the same
    /// provider instance.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when two sectors have the same dual.
    pub fn dual(&self) -> Result<Self, Error> {
        let sectors = self
            .leg
            .sectors()
            .iter()
            .copied()
            .zip(self.leg.degeneracies().iter().copied())
            .map(|(sector, degeneracy)| {
                TypedSectorAdmission::try_dual_id(self.provider.as_ref(), sector)
                    .map_err(|error| {
                        <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                    })
                    .map(|dual| (dual, degeneracy))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut duals: Vec<_> = sectors.iter().map(|(sector, _)| *sector).collect();
        duals.sort_unstable();
        if let Some(duplicate) = duals.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::InvalidArgument(format!(
                "dual map is not injective: sector {:?} appears multiple times",
                duplicate[0]
            )));
        }
        let leg = SectorLeg::try_new(sectors, !self.leg.is_dual())
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        Ok(Self {
            provider: Arc::clone(&self.provider),
            leg,
        })
    }

    /// This leg read as a fixed truncation target: TensorKit `truncspace(V)`.
    ///
    /// The resulting [`Truncation::space`] policy keeps exactly this leg's
    /// degeneracy for every coupled sector it carries, and drops any sector it
    /// does not — TensorKit reads the same `dim(V, c)`, which is zero for an
    /// absent sector. A request longer than the spectrum offers is clamped to
    /// it. The dual flag is ignored: a truncation target names sector content,
    /// not orientation.
    ///
    /// The profile records this leg's provider identity, so handing it to a
    /// factorization of a tensor built on a different rule returns an error
    /// rather than silently truncating to nothing.
    ///
    /// # Complexity
    ///
    /// `O(k log k)` in the number of sectors (one `BTreeMap` build); no
    /// spectrum or payload is touched.
    pub fn truncspace(&self) -> TruncationSpace {
        TruncationSpace::new(
            TypedSectorAdmission::typed_rule_identity(self.provider.as_ref()),
            self.leg
                .sectors()
                .iter()
                .copied()
                .zip(self.leg.degeneracies().iter().copied()),
        )
    }
}

impl<R> GradedSpace<R>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
{
    /// Returns the quantum-dimension-weighted total dimension
    /// `sum_c degeneracy(c) * quantum_dimension(c)` without integer rounding.
    ///
    /// # Errors
    ///
    /// A checked provider's dimension error, or, for a multiplicity-free
    /// provider whose `Complex64` quantum dimension has a nonzero imaginary
    /// part, [`Error::Operation`] wrapping
    /// [`OperationError::InvalidArgument`].
    pub fn dim(&self) -> Result<f64, Error> {
        let mut total = 0.0;
        for (&sector, &degeneracy) in self.leg.sectors().iter().zip(self.leg.degeneracies()) {
            total += degeneracy as f64
                * <R::Mode as TypedSpaceModeDispatch<R>>::dim(EXEC, self.rule(), sector)?;
        }
        Ok(total)
    }

    /// Returns the non-dual unit space: the provider's vacuum sector with
    /// degeneracy one and the same provider instance as this space.
    pub fn unitspace(&self) -> Result<Self, Error> {
        let vacuum = <R::Mode as TypedSpaceModeDispatch<R>>::vacuum(EXEC, self.rule());
        TypedSectorAdmission::try_decode_label(self.rule(), vacuum).map_err(|error| {
            <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
        })?;
        let leg = SectorLeg::try_new([(vacuum, 1)], false)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        Ok(Self {
            provider: Arc::clone(self.provider_arc()),
            leg,
        })
    }

    /// Fuses the two spaces and returns a non-dual space using the same
    /// provider instance as this space.
    ///
    /// If `d_a` and `d_b` are input degeneracies, the result has
    /// `d_c = sum_(a,b) d_a d_b N_ab^c`, including fusion multiplicities.
    /// The provider identities must match; this is checked before any fusion
    /// query.
    ///
    /// Returns [`Error::RuleMismatch`] when the provider identities differ,
    /// the provider's error when a fusion query fails, or
    /// [`Error::InvalidArgument`] if a degeneracy overflows.
    pub fn fuse(&self, other: &Self) -> Result<Self, Error> {
        self.require_same_identity(other)?;
        let product = FusionProductSpace::new([self.leg.clone(), other.leg.clone()]);
        let fused = <R::Mode as TypedTensorModeDispatch<R>>::coupled_block_dimensions_structure(
            EXEC,
            self.rule(),
            &product,
        )
        .map_err(|error| match error {
            CheckedGenericStructureError::Provider(error) => {
                <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
            }
            CheckedGenericStructureError::Core(error) => {
                Error::InvalidArgument(format!("fuse: degeneracy overflow: {error}"))
            }
        })?;
        for &sector in fused.keys() {
            TypedSectorAdmission::try_decode_label(self.rule(), sector).map_err(|error| {
                <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
            })?;
        }
        let leg = SectorLeg::try_new(fused, false)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        Ok(Self {
            provider: Arc::clone(self.provider_arc()),
            leg,
        })
    }

    /// Returns the direct sum, adding degeneracies of matching sectors and
    /// retaining the same provider instance and dual flag as this space.
    ///
    /// Returns [`Error::RuleMismatch`] when the provider identities differ, or
    /// `SpaceMismatch` when the dual flags differ, or
    /// [`Error::InvalidArgument`] when a degeneracy overflows.
    pub fn oplus(&self, other: &Self) -> Result<Self, Error> {
        self.require_same_identity(other)?;
        let leg = oplus_sector_legs(&self.leg, &other.leg)?;
        Ok(Self {
            provider: Arc::clone(self.provider_arc()),
            leg,
        })
    }

    fn require_same_identity(&self, other: &Self) -> Result<(), Error> {
        if TypedSectorAdmission::typed_rule_identity(self.rule())
            != TypedSectorAdmission::typed_rule_identity(other.rule())
        {
            return Err(Error::RuleMismatch);
        }
        Ok(())
    }
}

impl<R> GradedSpace<R>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTruncationDispatch<R>,
{
    /// Pads a spectrum to this whole leg with zeros: each sector of the leg
    /// gets the magnitudes `spectra` gives it, followed by zeros up to its
    /// degeneracy, and a sector `spectra` omits is all zeros.
    ///
    /// This is TensorKit's `extended_S` in
    /// `MAK.truncate(::typeof(left_null!), (U, S), strategy)`
    /// (`src/factorizations/truncation.jl`): the diagonal of a full SVD's
    /// rectangular `s` ([`TensorMap::diagview`]) covers only the leading
    /// `min(m_c, n_c)` states of `u`'s bond `W_out`, and the remaining
    /// `m_c - n_c` states, as well as every sector absent from the domain, are
    /// the rectangular zeros. The result is a complete spectrum for
    /// [`Self::find_truncated`] on that bond.
    ///
    /// Why a separate step instead of a lenient [`Self::find_truncated`]: the
    /// selection keeps its complete-spectrum check, so a short or missing
    /// spectrum is padded only where the caller says the zeros are
    /// structural.
    ///
    /// The rank-revealing null space (TensorKit
    /// `left_null(t; alg = :svd, trunc)`) is this padding composed with a
    /// keep-below selection, as [`TensorMap::left_null`] shows.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when a sector is repeated, absent from this
    /// leg, or carries more values than its degeneracy. Provider
    /// label-encoding failures are returned unchanged.
    ///
    /// # Complexity
    ///
    /// `O(K + G log G)` for `K` states in `G` sectors of this leg.
    pub fn extend_spectrum<V>(
        &self,
        spectra: &[SectorSpectrum<R::Sector, V>],
    ) -> Result<Vec<SectorSpectrum<R::Sector, f64>>, Error>
    where
        V: SpectrumMagnitude,
    {
        let mut given = std::collections::BTreeMap::new();
        for entry in spectra {
            let sector = TypedSectorAdmission::try_encode_label(self.rule(), &entry.sector)
                .map_err(|error| {
                    <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                })?;
            let degeneracy = self.leg.degeneracy(sector).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "sector {:?} is absent from the extended leg",
                    entry.sector
                ))
            })?;
            if entry.values.len() > degeneracy {
                return Err(Error::InvalidArgument(format!(
                    "spectrum for sector {:?} has {} values, more than the leg degeneracy {degeneracy}",
                    entry.sector,
                    entry.values.len()
                )));
            }
            if given.insert(sector, &entry.values).is_some() {
                return Err(Error::InvalidArgument(format!(
                    "sector {:?} carries more than one spectrum",
                    entry.sector
                )));
            }
        }
        self.leg
            .sectors()
            .iter()
            .zip(self.sectors()?)
            .zip(self.leg.degeneracies())
            .map(|((sector, label), &degeneracy)| {
                let mut values: Vec<f64> = given.get(sector).map_or_else(Vec::new, |values| {
                    values.iter().map(|value| value.magnitude()).collect()
                });
                values.resize(degeneracy, 0.0);
                Ok(SectorSpectrum {
                    sector: label,
                    values,
                })
            })
            .collect()
    }

    /// Decides which states of this leg a [`Truncation`] keeps, and how much
    /// weight it discards.
    ///
    /// This is TensorKit's `findtruncated` over a `SectorVector` plus
    /// `truncation_error` in one call: `spectra` are per-sector values in the
    /// order a symtn `*_compact` / `*_full` factorization publishes them, and
    /// the result names the surviving bond states by their stored positions. A truncated factorization is
    /// this decision composed with an untruncated one: apply it with
    /// [`TensorMap::restrict_leg`]: on the bond leg of each isometric factor,
    /// and on both legs of the spectrum factor, which keeps a compact one
    /// compact. The same
    /// recipe truncates the `d` and `v` of `eigh_full` and `eig_full`.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, Svd, TensorMap, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 3), (charge(1), 2)])?;
    /// let t: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, [&v, &v], [&v], 6)?;
    ///
    /// let Svd { u, s, vh } = t.svd_compact(engine, &[0, 1], &[2])?;
    /// let found = s.domain()[0].find_truncated(&s.diagview(engine)?, &Truncation::rank(2))?;
    /// let u = u.restrict_leg(engine, &[(u.codomain_rank(), &found.selection)])?;
    /// let s = s.restrict_leg(engine, &[(0, &found.selection), (1, &found.selection)])?;
    /// let vh = vh.restrict_leg(engine, &[(0, &found.selection)])?;
    ///
    /// // The best rank-2 approximation, and the weight it discards.
    /// let approximation = u.compose(engine, &s)?.compose(engine, &vh)?;
    /// let residual = t.axpby(engine, 1.0, &approximation, -1.0)?.norm(engine)?;
    /// assert!((residual - found.error).abs() < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Naming deviation
    ///
    /// MatrixAlgebraKit's `findtruncated` is a free function over a
    /// `SectorVector`, which carries the sector structure with the values.
    /// symtn's `&[SectorSpectrum]` carries neither the fusion rule (needed for
    /// the quantum-dimension weight and for rejecting a foreign
    /// [`TruncationSpace`]) nor the degeneracies (needed to validate the input
    /// and to build the selection's parent), so the leg is the receiver: it is
    /// the Rust equivalent of the `SectorVector`'s structure.
    ///
    /// # Input contract
    ///
    /// `spectra` must name every sector of this leg exactly once, each with
    /// `values.len()` equal to that sector's degeneracy. Input order does not
    /// matter: the decision is taken in TensorKit's sector order (the
    /// provider's `sector_order_key`), so at an exact cross-sector tie the
    /// kept sector is the one TensorKit keeps.
    ///
    /// Values are selected by magnitude (`|v|`), so signed `eigh` eigenvalues
    /// and complex `eig` eigenvalues can be passed as published, in any order
    /// within a sector; non-finite values are rejected. The kept set is
    /// TensorKit's: ties in magnitude go to the earlier sector in TensorKit's
    /// order, then to the earlier position, which [`Truncation::rank`] keeps
    /// first and [`Truncation::relative_error`] discards first. Kept states
    /// stay in stored order (see [`Truncation::space`] for the one policy
    /// where TensorKit reorders them).
    ///
    /// # Complexity
    ///
    /// Spectrum-sized only, never payload-sized, for `K = sum_c n_c` values
    /// in `G` sectors: `O(K)` to copy and validate; for [`Truncation::rank`],
    /// [`Truncation::rank_smallest`], [`Truncation::relative_error`] and
    /// [`Truncation::space`] each sector's positions in magnitude order,
    /// `O(n_c)` when that sector is monotone in magnitude in either
    /// direction, ties included (an SVD spectrum, padded or not, or a
    /// spectrum stored by ascending magnitude), and `O(n_c log n_c)`
    /// otherwise (signed `eigh` eigenvalues stored ascending are two
    /// monotone runs in magnitude; the stable sort merges them), then
    /// `O(G + k log G)` to merge `k` kept (`Rank`, `RankSmallest`) or
    /// discarded (`DiscardWeight`) values; `O(K)` for the threshold policies
    /// ([`Truncation::relative_cutoff`], [`Truncation::relative_inf_cutoff`],
    /// [`Truncation::below`]: one norm and one pass) and for the
    /// error; and `O(K + G log G)` to build the selection.
    /// [`Truncation::rank_max_weight`] adds its knapsack over the same keep
    /// orders; `select_truncation` states its cost, which for `rtol = 0` and
    /// non-integer quantum dimensions can be exponential in their number.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when a sector is missing, repeated, unknown
    /// to this leg, or carries a spectrum of the wrong length, and for a
    /// malformed policy or an invalid spectrum; [`Error::RuleMismatch`]
    /// (through the operation error) for a
    /// [`TruncationSpace`] built against another rule. Provider label-encoding
    /// failures are returned unchanged.
    pub fn find_truncated<V>(
        &self,
        spectra: &[SectorSpectrum<R::Sector, V>],
        truncation: &Truncation,
    ) -> Result<TruncatedSelection<R>, Error>
    where
        V: SpectrumMagnitude,
    {
        let (spectra, decision) = self.decide_truncation(spectra, 1, truncation)?;
        Ok(TruncatedSelection {
            selection: self.masked(&spectra, &decision.kept)?,
            error: decision.errors[0],
        })
    }

    /// The decision of [`Self::find_truncated`] for a stack: each spectrum
    /// holds its sector's values of `members >= 1` members one after another.
    /// Returns the spectrum of each mask of the decision, by ascending sector.
    #[allow(clippy::type_complexity)]
    pub(super) fn decide_truncation<V>(
        &self,
        spectra: &[SectorSpectrum<R::Sector, V>],
        members: usize,
        truncation: &Truncation,
    ) -> Result<
        (
            Vec<symtn_matrixalgebra::SectorSpectrum<V>>,
            symtn_matrixalgebra::seam::BondTruncation,
        ),
        Error,
    >
    where
        V: SpectrumMagnitude,
    {
        let expected = self.leg.sectors().len();
        if spectra.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "find_truncated needs one spectrum per leg sector, got {} for {expected}",
                spectra.len()
            )));
        }
        let mut encoded = Vec::with_capacity(spectra.len());
        for entry in spectra {
            let sector = TypedSectorAdmission::try_encode_label(self.rule(), &entry.sector)
                .map_err(|error| {
                    <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                })?;
            let degeneracy = self.leg.degeneracy(sector).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "sector {:?} is absent from the truncated leg",
                    entry.sector
                ))
            })?;
            if entry.values.len() != degeneracy * members {
                return Err(Error::InvalidArgument(format!(
                    "spectrum for sector {:?} has {} values, expected the leg degeneracy {degeneracy}",
                    entry.sector,
                    entry.values.len()
                )));
            }
            encoded.push(symtn_matrixalgebra::SectorSpectrum {
                sector,
                values: entry.values.clone(),
            });
        }
        encoded.sort_unstable_by_key(|entry| entry.sector);
        if let Some(pair) = encoded
            .windows(2)
            .find(|pair| pair[0].sector == pair[1].sector)
        {
            return Err(Error::InvalidArgument(format!(
                "sector {:?} carries more than one spectrum",
                pair[0].sector
            )));
        }
        let decision = <R::Mode as TypedTruncationDispatch<R>>::decide_bond_truncation(
            EXEC,
            self.rule(),
            &encoded,
            members,
            truncation,
        )?;
        Ok((encoded, decision))
    }

    /// The states `kept` of the `spectra` of this leg, by ascending sector.
    pub(super) fn masked<V>(
        &self,
        spectra: &[symtn_matrixalgebra::SectorSpectrum<V>],
        kept: &[Vec<bool>],
    ) -> Result<LegSelection<R>, Error> {
        // An all-discarded sector is omitted; a decision that discards
        // everything is the ordinary bond leg with no sectors.
        LegSelection::from_runs(
            self,
            spectra
                .iter()
                .zip(kept)
                .filter_map(|(entry, mask)| {
                    let runs = kept_runs(mask);
                    (!runs.is_empty()).then_some((entry.sector, runs))
                })
                .collect(),
        )
    }
}

/// A rule given by value or already shared as an [`Arc`]: the rule
/// argument of [`GradedSpace::new`].
///
/// Why not `Into<Arc<R>>`: for an `Arc<R>` argument it is satisfied with
/// both `R` and `Arc<R>` as the rule (`From<T> for Arc<T>` and the reflexive
/// `From<T> for T`), so a call whose labels do not pin the rule cannot be
/// inferred. Bounding both impls by [`TypedSectorAdmission`] leaves one.
pub trait IntoRuleArc<R> {
    /// The rule behind a shared pointer.
    fn into_rule_arc(self) -> Arc<R>;
}

impl<R: TypedSectorAdmission> IntoRuleArc<R> for R {
    fn into_rule_arc(self) -> Arc<R> {
        Arc::new(self)
    }
}

impl<R: TypedSectorAdmission> IntoRuleArc<R> for Arc<R> {
    fn into_rule_arc(self) -> Arc<R> {
        self
    }
}

/// What fixes the sectors of a space over rule `R`: the second argument of
/// [`GradedSpace::new`].
///
/// Every rule accepts an iterator of `(label, degeneracy)` pairs, each label
/// a value the rule accepts as one ([`IntoSector`]).
/// [`TrivialFusionRule`], which has one sector, also accepts that sector's
/// degeneracy as a `usize`.
///
/// `M` only lets inference tell the impls apart; callers never name it.
// Why the marker parameter: `usize` may gain an `IntoIterator` impl upstream,
// so without distinct markers the two impls overlap (E0119).
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not give the sectors of a space over `{R}`",
    label = "expected `(label, degeneracy)` pairs",
    note = "write the pairs, as in `GradedSpace::new(U1FusionRule, [(charge(0), 3)])`",
    note = "only `TrivialFusionRule`, which has one sector, accepts a `usize` dimension alone"
)]
pub trait IntoDegeneracies<R: TypedSectorAdmission, M> {
    /// The `(label, degeneracy)` pairs this value names under `rule`.
    ///
    /// # Errors
    ///
    /// The rule's label error when a value names no label of `rule`.
    fn into_degeneracies(self, rule: &R) -> Result<Vec<(R::Sector, usize)>, R::Error>;
}

impl<R, I, L, M> IntoDegeneracies<R, (M,)> for I
where
    R: TypedSectorAdmission,
    I: IntoIterator<Item = (L, usize)>,
    L: IntoSector<R, M>,
{
    fn into_degeneracies(self, rule: &R) -> Result<Vec<(R::Sector, usize)>, R::Error> {
        self.into_iter()
            .map(|(label, degeneracy)| Ok((label.into_sector(rule)?, degeneracy)))
            .collect()
    }
}

impl IntoDegeneracies<TrivialFusionRule, ()> for usize {
    fn into_degeneracies(
        self,
        _: &TrivialFusionRule,
    ) -> Result<Vec<(TrivialIrrep, usize)>, <TrivialFusionRule as TypedSectorAdmission>::Error>
    {
        Ok(vec![(TrivialIrrep, self)])
    }
}

/// `label` converted by `provider`, its error mapped as every label error of
/// the facade is.
pub(super) fn sector_of<R, M>(
    provider: &R,
    label: impl IntoSector<R, M>,
) -> Result<R::Sector, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    label
        .into_sector(provider)
        .map_err(|error| <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error))
}

/// The canonical maximal runs of the `true` positions of `mask`, in `O(n)`.
pub(super) fn kept_runs(mask: &[bool]) -> symtn_tensors::SelectedRuns {
    let mut runs = symtn_tensors::SelectedRuns::new();
    for (position, &kept) in mask.iter().enumerate() {
        if !kept {
            continue;
        }
        match runs.last_mut() {
            Some(run) if run.end == position => run.end += 1,
            _ => runs.push(position..position + 1),
        }
    }
    runs
}

impl<R> GradedSpace<R> {
    /// Returns per-sector degeneracies parallel to [`Self::sectors`].
    #[inline]
    pub fn degeneracies(&self) -> &[usize] {
        self.leg.degeneracies()
    }

    /// Returns whether this is the dual space.
    #[inline]
    pub fn is_dual(&self) -> bool {
        self.leg.is_dual()
    }

    /// Returns the rule bound to this space.
    #[inline]
    pub fn rule(&self) -> &R {
        self.provider.as_ref()
    }

    // Bound-free so the crate-internal accessors stay usable wherever the leg
    // travels, independently of what the caller has to certify.
    pub(crate) fn leg(&self) -> &SectorLeg {
        &self.leg
    }

    /// Raw logical leg snapshot used by typed network replay admission.
    pub(crate) fn network_sector_leg(&self) -> &SectorLeg {
        &self.leg
    }

    pub(crate) fn provider_arc(&self) -> &Arc<R> {
        &self.provider
    }
}

/// A subspace of one graded leg, given as a set of kept degeneracy positions
/// per sector.
///
/// For a leg `V = ⊕_c ℂ^{n_c} ⊗ R_c`, a selection
/// `σ = { c ↦ P_c }` with `P_c = {p_0 < … < p_{k_c − 1}} ⊆ [0, n_c)` nonempty
/// names the subspace `W = ⊕_{c ∈ σ} ℂ^{k_c} ⊗ R_c` and the inclusion
/// isometry `ι_σ : W → V`, which is the identity on every irrep and the
/// order-preserving coordinate inclusion `e_j ↦ e_{p_j}` on the degeneracy
/// spaces. Positions therefore never cut into a multiplet: for a
/// non-Abelian sector they select whole copies of `R_c`, exactly as
/// TensorKit's `dim(V, c)` counts degeneracy and its truncation keeps or
/// drops whole multiplets.
///
/// Sectors are named in the leg's **own** labels, as [`GradedSpace::sectors`]
/// reports them. For a dual leg those are already the dualised labels; a
/// caller never dualises a label itself.
///
/// A selection is validated once, against its parent leg, and then reused:
/// [`TensorMap::restrict_leg`] requires the tensor's leg to equal
/// [`Self::parent`], [`TensorMap::embed_leg`] requires it to equal
/// [`Self::subspace`].
///
/// # TensorKit correspondence
///
/// TensorKit has no per-leg selection primitive. Its production route for a
/// bond is `truncate_domain!`/`truncate_codomain!`/`truncate_diagonal!`
/// (`src/factorizations/truncation.jl`), a per-sector `view(b, :, I)` with
/// `I` a Bool mask, an ascending index vector or a range; for an arbitrary
/// leg it is a contraction with `isometry(W ← V)`, which realises only
/// leading-index selections. A `LegSelection` is the set such an `I` names,
/// stored as sorted maximal runs of positions per sector rather than as a
/// mask or index list: the same set, and the kernels copy each run as one
/// strided piece. A selection carries no order of its own, so an `I` that
/// would permute columns has no counterpart (see [`Self::new`]).
pub struct LegSelection<R> {
    parent: GradedSpace<R>,
    subspace: GradedSpace<R>,
    // Sorted by `SectorId`, parallel to `subspace`'s stored sectors: the
    // kernels look the runs up by the id they read from a block's own key,
    // and borrow this table instead of building one per call and axis.
    // Runs are canonical (maximal, sorted, nonempty), so equal tables are
    // equal sets.
    pub(super) entries: Vec<(SectorId, symtn_tensors::SelectedRuns)>,
}

// Why hand-written: both fields clone through an `Arc`, exactly as
// `GradedSpace` does, so the derive's `R: Clone` bound would be a provider
// requirement that nothing here actually needs.
impl<R> Clone for LegSelection<R> {
    fn clone(&self) -> Self {
        Self {
            parent: self.parent.clone(),
            subspace: self.subspace.clone(),
            entries: self.entries.clone(),
        }
    }
}

impl<R> core::fmt::Debug for LegSelection<R>
where
    R: TypedSectorAdmission + core::fmt::Debug,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("LegSelection")
            .field("parent", &self.parent)
            .field("entries", &self.entries)
            .finish()
    }
}

impl<R> LegSelection<R>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    /// Validates `pairs` against `parent` and records the resulting subspace.
    ///
    /// Each pair names a sector and its kept degeneracy positions, strictly
    /// increasing: a range `a..b` (a contiguous selection) or any list such
    /// as `[0, 3]` or a `Vec<usize>`. Input order of the pairs does not
    /// matter; entries are stored in the provider's
    /// [`crate::sector::SectorId`] order, as the leg itself stores them.
    ///
    /// Stricter than TensorKit: `view(b, :, I)` accepts an unsorted or
    /// repeated `I` and then permutes or duplicates columns, which is not a
    /// subspace; such positions are an error here.
    ///
    /// # Complexity
    ///
    /// `O(s log s + K)` for `s` pairs naming `K` positions in total; no
    /// payload is touched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when `pairs` is empty, a label is
    /// repeated, two labels encode to the same id, a sector names no
    /// position, its positions are not strictly increasing, a sector is
    /// absent from `parent`, or a position is not below that sector's
    /// degeneracy.
    pub fn new<L, M, P>(
        parent: &GradedSpace<R>,
        pairs: impl IntoIterator<Item = (L, P)>,
    ) -> Result<Self, Error>
    where
        L: IntoSector<R, M>,
        P: IntoIterator<Item = usize>,
    {
        let pairs = pairs
            .into_iter()
            .map(|(label, positions)| Ok((sector_of(parent.rule(), label)?, positions)))
            .collect::<Result<Vec<_>, Error>>()?;
        if pairs.is_empty() {
            return Err(Error::InvalidArgument(
                "leg selection must name at least one sector".to_string(),
            ));
        }
        // Diagnose duplicates on the label, not on the encoded id: the leg can
        // only ever name a `SectorId`, which would not tell a caller's repeat
        // apart from a codec that aliases two labels onto one id.
        let mut sorted: Vec<&R::Sector> = pairs.iter().map(|(label, _)| label).collect();
        sorted.sort_unstable();
        if let Some(window) = sorted.windows(2).find(|window| window[0] == window[1]) {
            return Err(Error::InvalidArgument(format!(
                "sector label {:?} is selected more than once",
                window[0]
            )));
        }

        let mut entries = Vec::with_capacity(pairs.len());
        for (label, positions) in pairs {
            let id =
                TypedSectorAdmission::try_encode_label(parent.rule(), &label).map_err(|error| {
                    <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                })?;
            let degeneracy = parent.leg().degeneracy(id).ok_or_else(|| {
                Error::InvalidArgument(format!("sector {label:?} is absent from the selected leg"))
            })?;
            let mut runs = symtn_tensors::SelectedRuns::new();
            for position in positions {
                if position >= degeneracy {
                    return Err(Error::InvalidArgument(format!(
                        "leg selection position {position} for sector {label:?} exceeds its \
                         degeneracy {degeneracy}"
                    )));
                }
                match runs.last_mut() {
                    Some(run) if position == run.end => run.end += 1,
                    Some(run) if position < run.end => {
                        return Err(Error::InvalidArgument(format!(
                            "leg selection positions for sector {label:?} must be strictly \
                             increasing, got {position} after {}",
                            run.end - 1
                        )));
                    }
                    _ => runs.push(position..position + 1),
                }
            }
            if runs.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "leg selection for sector {label:?} must name at least one position"
                )));
            }
            entries.push((id, runs));
        }
        entries.sort_unstable_by_key(|(id, _)| *id);
        if let Some(window) = entries.windows(2).find(|window| window[0].0 == window[1].0) {
            return Err(Error::InvalidArgument(format!(
                "SectorCodec law violation: two selected labels both encode to {:?}",
                window[0].0
            )));
        }
        Self::from_runs(parent, entries)
    }

    /// Records a selection whose `entries` are already valid for `parent`:
    /// ascending by [`SectorId`], each sector of `parent`, each with
    /// canonical runs inside its degeneracy, which [`Self::new`] and
    /// [`GradedSpace::find_truncated`] have established.
    ///
    /// Why `entries` may be empty here but not in `new`: a decision that
    /// discards everything leaves no sector to name, and that outcome is an
    /// ordinary bond leg with no sectors. An empty list from a *caller* is
    /// almost always a bug, so `new` keeps rejecting it.
    pub(super) fn from_runs(
        parent: &GradedSpace<R>,
        entries: Vec<(SectorId, symtn_tensors::SelectedRuns)>,
    ) -> Result<Self, Error> {
        // The subspace is built on the parent's own dual flag and stored ids:
        // going through `GradedSpace::new` + `dual` would dualise the
        // labels and name a different leg.
        let leg = SectorLeg::try_new(
            entries
                .iter()
                .map(|(id, runs)| (*id, runs.iter().map(ExactSizeIterator::len).sum())),
            parent.is_dual(),
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        Ok(Self {
            parent: parent.clone(),
            subspace: GradedSpace {
                provider: Arc::clone(parent.provider_arc()),
                leg,
            },
            entries,
        })
    }

    /// The kept degeneracy positions of `sector`, ascending: empty for a
    /// sector of the parent leg that is not selected.
    ///
    /// This is the index set TensorKit's `findtruncated` returns as `ind`,
    /// in stored order, for mapping the kept states back to the parent leg
    /// (for example, which eigenvalues survived a truncation).
    ///
    /// # Complexity
    ///
    /// `O(k + log s)` for `k` kept positions of `sector` and `s` selected
    /// sectors.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `sector` is absent from the parent
    /// leg; provider label-encoding failures are returned unchanged.
    pub fn positions<M>(&self, sector: impl IntoSector<R, M>) -> Result<Vec<usize>, Error> {
        let sector = sector_of(self.parent.rule(), sector)?;
        let id = TypedSectorAdmission::try_encode_label(self.parent.rule(), &sector).map_err(
            |error| <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error),
        )?;
        if self.parent.leg().degeneracy(id).is_none() {
            return Err(Error::InvalidArgument(format!(
                "sector {sector:?} is absent from the selection's parent leg"
            )));
        }
        Ok(self
            .entries
            .binary_search_by_key(&id, |(candidate, _)| *candidate)
            .map(|index| self.entries[index].1.iter().cloned().flatten().collect())
            .unwrap_or_default())
    }
}

/// Checks that leg `axis` of `space` can be exchanged for `expected`: the
/// axis exists, the rules agree, and the leg is `expected`. Shared by the
/// eager and the stacked restriction, so both reject with the same errors.
pub(super) fn require_selected_leg_of<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    axis: usize,
    expected: &GradedSpace<R>,
    operation: &str,
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    let homspace = space.space().homspace();
    let codomain_rank = homspace.codomain().len();
    let rank = codomain_rank + homspace.domain().len();
    if axis >= rank {
        return Err(Error::InvalidArgument(format!(
            "{operation}: axis {axis} is out of range for rank {rank}"
        )));
    }
    if TypedSectorAdmission::typed_rule_identity(space.provider())
        != TypedSectorAdmission::typed_rule_identity(expected.rule())
    {
        return Err(Error::RuleMismatch);
    }
    let leg = if axis < codomain_rank {
        &homspace.codomain().legs()[axis]
    } else {
        &homspace.domain().legs()[axis - codomain_rank]
    };
    if leg != expected.leg() {
        return Err(Error::InvalidArgument(format!(
            "{operation}: axis {axis} is not the leg this selection was built from"
        )));
    }
    Ok(())
}

/// `space`'s hom-space with leg `axis` replaced by `replacement(axis)` where
/// that is `Some`, built into a root layout of the same provider.
pub(super) fn space_with_replaced_legs<'a, R>(
    space: &BoundDynamicFusionMapSpace<R>,
    replacement: impl Fn(usize) -> Option<&'a SectorLeg>,
) -> Result<BoundDynamicFusionMapSpace<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    let homspace = space.space().homspace();
    let codomain_rank = homspace.codomain().len();
    let replaced = |product: &FusionProductSpace, base: usize| {
        FusionProductSpace::new(
            product
                .legs()
                .iter()
                .enumerate()
                .map(|(offset, leg)| replacement(base + offset).unwrap_or(leg).clone())
                .collect::<Vec<_>>(),
        )
    };
    let homspace = FusionTreeHomSpace::new(
        replaced(homspace.codomain(), 0),
        replaced(homspace.domain(), codomain_rank),
    );
    <R::Mode as TypedTensorRootDispatch<R>>::build_root(
        EXEC,
        Arc::clone(space.provider_arc()),
        homspace,
    )
}

/// The kernel's per-axis run tables for a restriction set on a tensor of
/// rank `rank`, borrowed from the selections.
pub(super) fn restriction_runs<'a, R>(
    rank: usize,
    legs: &[(usize, &'a LegSelection<R>)],
) -> Vec<symtn_tensors::SectorRunTable<'a>> {
    let mut runs = vec![None; rank];
    for &(axis, selection) in legs {
        runs[axis] = Some(selection.entries.as_slice());
    }
    runs
}

/// Checks a `restrict_leg` set against `space`. Shared by the eager, the
/// stacked and the tracked restriction, so all reject with the same errors;
/// each pair is checked exactly as a single-axis restriction is.
pub(super) fn require_restriction_set<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    legs: &[(usize, &LegSelection<R>)],
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    require_leg_set(space, legs, LegSelection::parent, "restrict_leg")
}

/// Checks an `embed_leg` set against `space`: the [`require_restriction_set`]
/// rules with each axis matched against its selection's subspace.
pub(super) fn require_embedding_set<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    legs: &[(usize, &LegSelection<R>)],
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    require_leg_set(space, legs, LegSelection::subspace, "embed_leg")
}

fn require_leg_set<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    legs: &[(usize, &LegSelection<R>)],
    expected: fn(&LegSelection<R>) -> &GradedSpace<R>,
    operation: &str,
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    // Why not accept an empty set as the identity: it would be a second
    // spelling of `materialize`.
    if legs.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "{operation} needs at least one (axis, selection) pair"
        )));
    }
    for (index, &(axis, selection)) in legs.iter().enumerate() {
        require_selected_leg_of(space, axis, expected(selection), operation)?;
        if legs[..index].iter().any(|&(seen, _)| seen == axis) {
            return Err(Error::InvalidArgument(format!(
                "{operation}: axis {axis} appears twice"
            )));
        }
    }
    Ok(())
}

/// `space` with every leg of a checked `restrict_leg` set replaced by its
/// selection's subspace.
pub(super) fn restricted_space<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    legs: &[(usize, &LegSelection<R>)],
) -> Result<BoundDynamicFusionMapSpace<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    replaced_space(space, legs, LegSelection::subspace)
}

/// `space` with every leg of a checked `embed_leg` set replaced by its
/// selection's parent.
pub(super) fn embedded_space<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    legs: &[(usize, &LegSelection<R>)],
) -> Result<BoundDynamicFusionMapSpace<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    replaced_space(space, legs, LegSelection::parent)
}

fn replaced_space<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    legs: &[(usize, &LegSelection<R>)],
    replacement: fn(&LegSelection<R>) -> &GradedSpace<R>,
) -> Result<BoundDynamicFusionMapSpace<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    space_with_replaced_legs(space, |axis| {
        legs.iter()
            .find(|&&(candidate, _)| candidate == axis)
            .map(|&(_, selection)| replacement(selection).leg())
    })
}

/// The outcome of [`GradedSpace::find_truncated`]: what survives, and the norm
/// of what does not.
///
/// MatrixAlgebraKit returns the same pair as `ind` from `findtruncated` plus
/// `truncation_error!`; symtn names the index set a [`LegSelection`] so that
/// [`TensorMap::restrict_leg`] can apply it to the three factors of one
/// decomposition.
pub struct TruncatedSelection<R> {
    /// The kept bond subspace. It is empty exactly when the policy discarded
    /// every state, as `Rank(0)` does.
    pub selection: LegSelection<R>,
    /// MatrixAlgebraKit `truncation_error`: `sqrt(sum_c dim(c) sum_discarded v^2)`.
    pub error: f64,
}

// Hand-written for the reason `LegSelection`'s are: the derives would demand
// `R: Clone`/`R: Debug`, and the provider lives behind an `Arc`.
impl<R> Clone for TruncatedSelection<R> {
    fn clone(&self) -> Self {
        Self {
            selection: self.selection.clone(),
            error: self.error,
        }
    }
}

impl<R> core::fmt::Debug for TruncatedSelection<R>
where
    R: TypedSectorAdmission + core::fmt::Debug,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("TruncatedSelection")
            .field("selection", &self.selection)
            .field("error", &self.error)
            .finish()
    }
}

impl<R> LegSelection<R> {
    /// The leg this selection was validated against.
    #[inline]
    pub fn parent(&self) -> &GradedSpace<R> {
        &self.parent
    }

    /// The selected subspace: the selected sectors with degeneracy equal to
    /// their number of kept positions, the parent's dual flag, and the
    /// parent's provider.
    #[inline]
    pub fn subspace(&self) -> &GradedSpace<R> {
        &self.subspace
    }

    /// Whether this selection is the whole parent leg, so that restricting
    /// with it would only copy.
    ///
    /// True exactly when every parent sector keeps all of its degeneracy
    /// positions — including the degenerate case of a parent with no sectors,
    /// where the only selection is also the whole leg.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.subspace.leg == self.parent.leg
    }
}
