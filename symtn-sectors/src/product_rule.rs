use core::marker::PhantomData;
use core::ops::Mul;

use fusion_symbols::category::FusionCategory;
use fusion_symbols::product::Product;

use crate::category_rule::{forward, require_braiding_or_panic, violated, AdapterAccess};
use crate::{
    BraidingStyleKind, CanonicalUnitFusionRule, CategoricalScalar, CategoryCodec, CategoryFailure,
    CategoryProvider, CheckedCanonicalUnitFusionRule, CheckedFusionAlgebra,
    CheckedGenericAdmissionMode, CheckedGenericFusion, CheckedGenericPivotal,
    CheckedGenericRigidSymbols, FusionAlgebraError, FusionRule, FusionStyleKind, GenericFArray,
    GenericRMatrix, MultiplicityFreeAdmissionMode, MultiplicityFreeFusionRule,
    MultiplicityFreeFusionSymbols, MultiplicityFreeRigidSymbols, ProductSector,
    ProductSectorCodecError, RuleIdentity, SectorCodec, SectorId, SectorOrderKey, SectorVec,
    TensorKitProductCodec, TypedSectorAdmission,
};

mod sealed {
    pub struct Token;
}

/// Selects a product's admission mode and error from its factors' modes.
///
/// Implemented for the four pairs of [`MultiplicityFreeAdmissionMode`] and
/// [`CheckedGenericAdmissionMode`]; sealed.
pub trait ProductAdmission<LeftError, RightError> {
    /// The product's admission mode.
    type Mode;
    /// The product's error.
    type Error: std::error::Error + Send + Sync + 'static;
    #[doc(hidden)]
    fn __sealed(_: sealed::Token);
    #[doc(hidden)]
    fn left(error: LeftError) -> Self::Error;
    #[doc(hidden)]
    fn right(error: RightError) -> Self::Error;
    #[doc(hidden)]
    fn codec(error: ProductSectorCodecError) -> Self::Error;
    #[doc(hidden)]
    fn adapter<E: std::error::Error + Send + Sync + 'static>(
        error: crate::CategoryAdapterError<E>,
    ) -> Self::Error;
}

type MF = MultiplicityFreeAdmissionMode;
type CG = CheckedGenericAdmissionMode;

impl ProductAdmission<FusionAlgebraError, FusionAlgebraError> for (MF, MF) {
    type Mode = MF;
    type Error = FusionAlgebraError;
    fn __sealed(_: sealed::Token) {}
    fn left(error: FusionAlgebraError) -> FusionAlgebraError {
        error
    }
    fn right(error: FusionAlgebraError) -> FusionAlgebraError {
        error
    }
    fn codec(error: ProductSectorCodecError) -> FusionAlgebraError {
        FusionAlgebraError::ProductCodec(error)
    }
    fn adapter<E: std::error::Error + Send + Sync + 'static>(
        error: crate::CategoryAdapterError<E>,
    ) -> FusionAlgebraError {
        crate::category_rule::fusion_algebra_error(error)
    }
}

macro_rules! generic_pair {
    ($($pair:ty),+) => {$(
        impl<L, R> ProductAdmission<L, R> for $pair
        where
            L: std::error::Error + Send + Sync + 'static,
            R: std::error::Error + Send + Sync + 'static,
        {
            type Mode = CG;
            type Error = ProductFusionRuleError<L, R>;
            fn __sealed(_: sealed::Token) {}
            fn left(error: L) -> Self::Error { ProductFusionRuleError::Left(error) }
            fn right(error: R) -> Self::Error { ProductFusionRuleError::Right(error) }
            fn codec(error: ProductSectorCodecError) -> Self::Error { ProductFusionRuleError::Codec(error) }
            fn adapter<E: std::error::Error + Send + Sync + 'static>(
                error: crate::CategoryAdapterError<E>,
            ) -> Self::Error {
                use crate::CategoryAdapterError as A;
                match error {
                    A::DimensionNotRepresentable { sector } => {
                        ProductFusionRuleError::DimensionNotRepresentable { sector }
                    }
                    A::Provider(error) => ProductFusionRuleError::Category(CategoryFailure::new(error)),
                    other => ProductFusionRuleError::Category(CategoryFailure::new(other)),
                }
            }
        }
    )+};
}
generic_pair!((MF, CG), (CG, MF), (CG, CG));

/// The error of a product with a checked-Generic factor.
///
/// Holds the factors' own errors, product id packing, and representability of
/// `f64` dimensions. Product-category failures retain their original source.
#[derive(Debug)]
#[non_exhaustive]
pub enum ProductFusionRuleError<LeftError, RightError> {
    /// The left factor rejected its component.
    Left(LeftError),
    /// The right factor rejected its component.
    Right(RightError),
    /// The product id cannot be packed or unpacked.
    Codec(ProductSectorCodecError),
    /// The product dimension of `sector` is not a finite positive `f64`.
    DimensionNotRepresentable { sector: SectorId },
    /// The category or adapter failed; the original failure is retained as the source.
    Category(CategoryFailure),
}

impl<L: std::error::Error, R: std::error::Error> core::fmt::Display
    for ProductFusionRuleError<L, R>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Left(_) => f.write_str("the left factor rejected its component"),
            Self::Right(_) => f.write_str("the right factor rejected its component"),
            Self::Codec(_) => f.write_str("the product sector id cannot be packed"),
            Self::DimensionNotRepresentable { sector } => {
                write!(
                    f,
                    "the dimension of {sector:?} is not a finite positive f64"
                )
            }
            Self::Category(_) => f.write_str("the product category failed"),
        }
    }
}

impl<L, R> std::error::Error for ProductFusionRuleError<L, R>
where
    L: std::error::Error + 'static,
    R: std::error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Left(error) => Some(error),
            Self::Right(error) => Some(error),
            Self::Codec(error) => Some(error),
            Self::DimensionNotRepresentable { .. } => None,
            Self::Category(error) => Some(error),
        }
    }
}

type ModeOf<L, R> = <(
    <L as TypedSectorAdmission>::Mode,
    <R as TypedSectorAdmission>::Mode,
) as ProductAdmission<
    <L as TypedSectorAdmission>::Error,
    <R as TypedSectorAdmission>::Error,
>>::Mode;
type ErrorOf<L, R> = <(
    <L as TypedSectorAdmission>::Mode,
    <R as TypedSectorAdmission>::Mode,
) as ProductAdmission<
    <L as TypedSectorAdmission>::Error,
    <R as TypedSectorAdmission>::Error,
>>::Error;
pub(crate) type CatObj<T> = <<T as CategoryProvider>::Category as FusionCategory>::Object;
pub(crate) type CatErr<T> = <<T as CategoryProvider>::Category as FusionCategory>::Error;
type Pair<L, R> = (
    <L as TypedSectorAdmission>::Mode,
    <R as TypedSectorAdmission>::Mode,
);
pub(crate) type ProductCategory<L, R> = Product<(
    <L as CategoryProvider>::Category,
    <R as CategoryProvider>::Category,
)>;

/// Private: the product codec over the factors' providers.
#[derive(Clone, Debug)]
pub(crate) struct ProductCodec<L, R, P> {
    left: L,
    right: R,
    packing: PhantomData<P>,
}

impl<L, R, P> ProductCodec<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    P: crate::ProductSectorCodec,
{
    fn decode_ids<const N: usize>(
        &self,
        ids: [SectorId; N],
    ) -> Result<([SectorId; N], [SectorId; N]), ErrorOf<L, R>> {
        let mut left = [SectorId::new(0); N];
        let mut right = [SectorId::new(0); N];
        for (k, id) in ids.into_iter().enumerate() {
            (left[k], right[k]) = P::decode_checked(id)
                .map_err(<Pair<L, R> as ProductAdmission<L::Error, R::Error>>::codec)?;
        }
        Ok((left, right))
    }
}

impl<L, R, P> CategoryCodec<ProductCategory<L, R>> for ProductCodec<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    type Sector = ProductSector<L::Sector, R::Sector>;
    type Error = ErrorOf<L, R>;
    type Mode = ModeOf<L, R>;
    type Unit = crate::CanonicalUnitAdmission;
    fn encode_label<'a>(
        &self,
        _category: impl Fn() -> &'a ProductCategory<L, R> + Copy,
        _rule: &crate::RuleIdentity,
        label: &Self::Sector,
    ) -> Result<SectorId, Self::Error> {
        type A<L, R> = Pair<L, R>;
        let l = self
            .left
            .try_encode_label(label.left())
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::left)?;
        let r = self
            .right
            .try_encode_label(label.right())
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::right)?;
        P::encode_checked(l, r).map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::codec)
    }
    fn decode_label<'a>(
        &self,
        _category: impl Fn() -> &'a ProductCategory<L, R> + Copy,
        id: SectorId,
    ) -> Result<Self::Sector, Self::Error> {
        type A<L, R> = Pair<L, R>;
        let (l, r) = P::decode_checked(id)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::codec)?;
        let left = self
            .left
            .try_decode_label(l)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::left)?;
        let right = self
            .right
            .try_decode_label(r)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::right)?;
        Ok(ProductSector::new(left, right))
    }
    fn object<'a>(
        &self,
        _category: impl Fn() -> &'a ProductCategory<L, R> + Copy,
        id: SectorId,
    ) -> Result<<ProductCategory<L, R> as FusionCategory>::Object, Self::Error> {
        type A<L, R> = Pair<L, R>;
        let (l, r) = P::decode_checked(id)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::codec)?;
        let left = self
            .left
            .object(l)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::left)?;
        let right = self
            .right
            .object(r)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::right)?;
        Ok((left, right))
    }
    fn sector_id<'a>(
        &self,
        _category: impl Fn() -> &'a ProductCategory<L, R> + Copy,
        _rule: &crate::RuleIdentity,
        object: &<ProductCategory<L, R> as FusionCategory>::Object,
    ) -> Result<SectorId, Self::Error> {
        type A<L, R> = Pair<L, R>;
        let l = self
            .left
            .sector_id(&object.0)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::left)?;
        let r = self
            .right
            .sector_id(&object.1)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::right)?;
        P::encode_checked(l, r).map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::codec)
    }
    fn admit<'a, const N: usize>(
        &self,
        _category: impl Fn() -> &'a ProductCategory<L, R> + Copy,
        _rule: &crate::RuleIdentity,
        operation: crate::CategoryOperation,
        ids: [SectorId; N],
    ) -> Result<[<ProductCategory<L, R> as FusionCategory>::Object; N], Self::Error> {
        type A<L, R> = Pair<L, R>;
        let (left_ids, right_ids) = self.decode_ids(ids)?;
        let left = self
            .left
            .admit(operation, left_ids)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::left)?;
        let right = self
            .right
            .admit(operation, right_ids)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::right)?;
        let mut right = right.into_iter();
        Ok(left.map(|l| (l, right.next().expect("same length"))))
    }
    fn admit_r<'a>(
        &self,
        _category: impl Fn() -> &'a ProductCategory<L, R> + Copy,
        _rule: &crate::RuleIdentity,
        ids: [SectorId; 3],
    ) -> Result<Option<[<ProductCategory<L, R> as FusionCategory>::Object; 3]>, Self::Error> {
        type A<L, R> = Pair<L, R>;
        let mut left_ids = [SectorId::new(0); 3];
        let mut right_ids = [SectorId::new(0); 3];
        for (k, id) in ids.into_iter().enumerate() {
            let (l, r) = P::decode_checked(id)
                .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::codec)?;
            left_ids[k] = l;
            right_ids[k] = r;
        }
        let left = self
            .left
            .admit_r(left_ids)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::left)?;
        let right = self
            .right
            .admit_r(right_ids)
            .map_err(<A<L, R> as ProductAdmission<L::Error, R::Error>>::right)?;
        let (Some(left), Some(right)) = (left, right) else {
            return Ok(None);
        };
        let mut right = right.into_iter();
        Ok(Some(left.map(|l| (l, right.next().expect("same length")))))
    }
    fn sector_order_key(&self, id: SectorId) -> crate::SectorOrderKey {
        let (l, r) =
            P::decode_checked(id).expect("product fusion rule received an invalid product sector");
        crate::SectorOrderKey::product(
            self.left.sector_order_key(l),
            self.right.sector_order_key(r),
        )
    }
    fn map_error(
        &self,
        inputs: &[SectorId],
        error: crate::CategoryAdapterError<<ProductCategory<L, R> as FusionCategory>::Error>,
    ) -> Self::Error {
        use crate::CategoryAdapterError as E;
        use fusion_symbols::product::ProductError as PE;
        type A<L, R> = Pair<L, R>;
        match error {
            E::Provider(PE::Factor0(e)) => <A<L, R> as ProductAdmission<L::Error, R::Error>>::left(
                self.left
                    .map_error(&components::<P>(inputs, 0), E::Provider(e)),
            ),
            E::Provider(PE::Factor1(e)) => {
                <A<L, R> as ProductAdmission<L::Error, R::Error>>::right(
                    self.right
                        .map_error(&components::<P>(inputs, 1), E::Provider(e)),
                )
            }
            other => <A<L, R> as ProductAdmission<L::Error, R::Error>>::adapter(other),
        }
    }
}

/// The `factor` components of product ids that unpack; the error context only.
fn components<P: crate::ProductSectorCodec>(inputs: &[SectorId], factor: usize) -> Vec<SectorId> {
    inputs
        .iter()
        .filter_map(|&id| P::decode_checked(id).ok())
        .map(|(l, r)| if factor == 0 { l } else { r })
        .collect()
}

/// Deligne product of two category-backed providers, composed by
/// [`fusion_symbols::product::Product`].
///
/// Two multiplicity-free factors admit a multiplicity-free product; any
/// checked-Generic factor selects checked-Generic admission. Products can nest.
/// Fusion channels vary the first factor fastest. F/R/A/B multiplicity axes
/// vary the last factor fastest in row-major storage. Scalar promotion,
/// fermionic signs, and category errors follow `fusion_symbols::product`.
/// Tensor operations order sectors by the factors' TensorKit order keys,
/// independently of the product id codec and channel enumeration.
///
/// The default [`TensorKitProductCodec`] encodes component ids. A different
/// [`crate::ProductSectorCodec`] changes the rule identity, not its mathematics.
/// Factor order and nesting remain explicit in the Rust type and rule identity.
#[derive(Clone)]
pub struct ProductFusionRule<L, R, P = TensorKitProductCodec>
where
    L: CategoryProvider,
    R: CategoryProvider,
{
    category: std::sync::Arc<ProductCategory<L, R>>,
    codec: ProductCodec<L, R, P>,
    identity: crate::RuleIdentity,
    vacuum: SectorId,
}

impl<L, R, P> ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    P: crate::ProductSectorCodec + 'static,
{
    /// The left factor provider.
    pub const fn left_rule(&self) -> &L {
        &self.codec.left
    }

    /// The right factor provider.
    pub const fn right_rule(&self) -> &R {
        &self.codec.right
    }

    /// Encodes component ids, panicking when the codec cannot represent them.
    pub fn encode_component_ids(&self, left: SectorId, right: SectorId) -> SectorId {
        P::encode(left, right)
    }

    /// Encodes component ids with the product admission error.
    pub fn try_encode_component_ids(
        &self,
        left: SectorId,
        right: SectorId,
    ) -> Result<SectorId, ErrorOf<L, R>> {
        P::encode_checked(left, right)
            .map_err(<Pair<L, R> as ProductAdmission<L::Error, R::Error>>::codec)
    }

    #[cfg(test)]
    /// Decodes component ids, or returns `None` for an invalid product id.
    pub(crate) fn decode_component_ids(&self, sector: SectorId) -> Option<(SectorId, SectorId)> {
        P::decode(sector)
    }
}

impl<L, R, P> ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    /// The Deligne product of `left` and `right` under the sector-id codec
    /// `codec`; [`ProductFusionRule::new`] is the default-codec form.
    ///
    /// Fails as [`ProductFusionRule::new`] does, and with `Codec` when
    /// `codec` cannot encode the product's unit.
    pub fn with_codec(
        left: L,
        right: R,
        // Why a value nobody reads: a codec is a type-level sector-id map;
        // taking it as an argument spares the caller a turbofish.
        _codec: P,
    ) -> Result<Self, crate::CategoryAdmissionError<ErrorOf<L, R>>> {
        Self::under_codec(left, right)
    }

    /// [`Self::with_codec`] for a caller that names `P` only as a type (a
    /// persisted rule key).
    pub(crate) fn under_codec(
        left: L,
        right: R,
    ) -> Result<Self, crate::CategoryAdmissionError<ErrorOf<L, R>>> {
        let category = std::sync::Arc::new(Product::new((
            left.category().clone(),
            right.category().clone(),
        )));
        crate::category_rule::admit_styles(
            category.fusion_style(),
            category.braiding_style(),
            false,
        )?;
        if !category.has_canonical_unit() {
            return Err(crate::CategoryAdmissionError::MissingCanonicalUnit);
        }
        let identity = crate::RuleIdentity::compose_with_codec::<P>(
            left.typed_rule_identity(),
            right.typed_rule_identity(),
        );
        let codec = ProductCodec {
            left,
            right,
            packing: PhantomData,
        };
        let vacuum = codec
            .sector_id(|| &*category, &identity, &category.unit())
            .map_err(crate::CategoryAdmissionError::Codec)?;
        Ok(Self {
            category,
            codec,
            identity,
            vacuum,
        })
    }
}

impl<L, R> ProductFusionRule<L, R>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
{
    /// The Deligne product of `left` and `right` under the default
    /// [`TensorKitProductCodec`].
    ///
    /// Fails with `MissingCanonicalUnit` when a factor's category does not
    /// certify a canonical unit, and with `IncompatibleFusionStyle` or
    /// `UnsupportedBraidingStyle` when the product reports a style symtn does
    /// not know. Products of multiplicity-free factors are multiplicity-free,
    /// so admitted factors already fix the mode's multiplicity check.
    pub fn new(left: L, right: R) -> Result<Self, crate::CategoryAdmissionError<ErrorOf<L, R>>> {
        Self::with_codec(left, right, TensorKitProductCodec)
    }
}

impl<L, R, P> crate::seal::Provider for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
}

// Private adapter access; braiding and associator gauge come from fs Product.
impl<L, R, P> AdapterAccess for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    type Category = ProductCategory<L, R>;
    type Codec = ProductCodec<L, R, P>;
    fn category(&self) -> &Self::Category {
        &self.category
    }
    fn codec(&self) -> &Self::Codec {
        &self.codec
    }
    fn identity(&self) -> &crate::RuleIdentity {
        &self.identity
    }
    fn vacuum_id(&self) -> SectorId {
        self.vacuum
    }

    fn admit_vertex_move(
        &self,
        operation: crate::CategoryOperation,
        ids: [SectorId; 3],
    ) -> Result<
        crate::category_rule::AdmittedObjects<<Self::Category as FusionCategory>::Object, 3>,
        ErrorOf<L, R>,
    > {
        let (left_ids, right_ids) = self.codec.decode_ids(ids)?;
        let (left, left_dual) = crate::category_rule::VertexMoveAdmission::admit_vertex_move(
            &self.codec.left,
            operation,
            left_ids,
        )
        .map_err(<Pair<L, R> as ProductAdmission<L::Error, R::Error>>::left)?;
        let (right, right_dual) = crate::category_rule::VertexMoveAdmission::admit_vertex_move(
            &self.codec.right,
            operation,
            right_ids,
        )
        .map_err(<Pair<L, R> as ProductAdmission<L::Error, R::Error>>::right)?;
        let mut right = right.into_iter();
        Ok((
            left.map(|l| (l, right.next().expect("same length"))),
            left_dual.zip(right_dual),
        ))
    }
}

impl<L, R, P> core::fmt::Debug for ProductFusionRule<L, R, P>
where
    L: CategoryProvider + core::fmt::Debug,
    R: CategoryProvider + core::fmt::Debug,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ProductFusionRule")
            .field("left", &self.codec.left)
            .field("right", &self.codec.right)
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

impl<L, R, P> TypedSectorAdmission for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    type Sector = ProductSector<L::Sector, R::Sector>;
    type Error = ErrorOf<L, R>;
    type Mode = ModeOf<L, R>;

    fn typed_rule_identity(&self) -> RuleIdentity {
        self.identity().clone()
    }

    fn try_encode_label(&self, sector: &Self::Sector) -> Result<SectorId, Self::Error> {
        self.codec()
            .encode_label(|| &*self.category, self.identity(), sector)
    }

    fn try_decode_label(&self, sector: SectorId) -> Result<Self::Sector, Self::Error> {
        self.codec().decode_label(|| &*self.category, sector)
    }

    fn try_dual_id(&self, sector: SectorId) -> Result<SectorId, Self::Error> {
        forward::dual(self, sector)
    }
}

/// A product label written as the pair of its factors' inputs, nesting for a
/// product of products.
impl<L, R, P, X, Y, MX, MY> crate::IntoSector<ProductFusionRule<L, R, P>, (MX, MY)> for (X, Y)
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
    X: crate::IntoSector<L, MX>,
    Y: crate::IntoSector<R, MY>,
{
    fn into_sector(
        self,
        rule: &ProductFusionRule<L, R, P>,
    ) -> Result<ProductSector<L::Sector, R::Sector>, ErrorOf<L, R>> {
        let (left, right) = self;
        Ok(ProductSector::new(
            left.into_sector(&rule.codec.left)
                .map_err(<Pair<L, R> as ProductAdmission<L::Error, R::Error>>::left)?,
            right
                .into_sector(&rule.codec.right)
                .map_err(<Pair<L, R> as ProductAdmission<L::Error, R::Error>>::right)?,
        ))
    }
}

impl<L, R, P> FusionRule for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = MF, Error = FusionAlgebraError>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    fn rule_identity(&self) -> RuleIdentity {
        self.identity().clone()
    }

    fn fusion_style(&self) -> FusionStyleKind {
        forward::multiplicity_free_style(self)
    }

    fn braiding_style(&self) -> BraidingStyleKind {
        forward::braiding_style_kind(AdapterAccess::category(self).braiding_style())
    }

    fn vacuum(&self) -> SectorId {
        self.vacuum_id()
    }

    fn dual(&self, sector: SectorId) -> SectorId {
        self.dual_or_panic(sector)
    }

    fn fusion_channels(&self, left: SectorId, right: SectorId) -> SectorVec {
        self.fusion_channels_or_panic(left, right)
    }

    fn nsymbol(&self, left: SectorId, right: SectorId, coupled: SectorId) -> usize {
        self.nsymbol_or_panic(left, right, coupled)
    }

    fn sector_order_key(&self, sector: SectorId) -> SectorOrderKey {
        self.codec().sector_order_key(sector)
    }
}

impl<L, R, P> CheckedFusionAlgebra for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = MF, Error = FusionAlgebraError>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    fn try_dual_sector(&self, sector: SectorId) -> Result<SectorId, FusionAlgebraError> {
        forward::dual(self, sector)
    }

    fn try_fusion_channels(
        &self,
        left: SectorId,
        right: SectorId,
    ) -> Result<SectorVec, FusionAlgebraError> {
        forward::fusion_channels(self, left, right)
    }

    fn try_nsymbol(
        &self,
        left: SectorId,
        right: SectorId,
        coupled: SectorId,
    ) -> Result<usize, FusionAlgebraError> {
        forward::nsymbol(self, left, right, coupled)
    }
}

impl<L, R, P> SectorCodec for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = MF, Error = FusionAlgebraError>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    type Sector = ProductSector<L::Sector, R::Sector>;

    fn encode_sector(&self, value: &Self::Sector) -> Result<SectorId, FusionAlgebraError> {
        self.try_encode_label(value)
    }

    fn decode_sector(&self, id: SectorId) -> Result<Self::Sector, FusionAlgebraError> {
        self.try_decode_label(id)
    }
}

impl<L, R, P> MultiplicityFreeFusionRule for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = MF, Error = FusionAlgebraError>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
}

impl<L, R, P> MultiplicityFreeFusionSymbols for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = MF, Error = FusionAlgebraError>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
    <ProductCategory<L, R> as FusionCategory>::Scalar: CategoricalScalar + Send + Sync,
{
    type Scalar = <ProductCategory<L, R> as FusionCategory>::Scalar;

    fn has_trivial_associator_gauge(&self) -> bool {
        AdapterAccess::category(self).has_trivial_associator_gauge()
    }

    fn f_symbol_scalar(
        &self,
        left: SectorId,
        middle: SectorId,
        right: SectorId,
        coupled: SectorId,
        left_coupled: SectorId,
        right_coupled: SectorId,
    ) -> Self::Scalar {
        violated(
            "MultiplicityFreeFusionSymbols::f_symbol_scalar",
            forward::f_scalar(
                self,
                [left, middle, right, coupled, left_coupled, right_coupled],
            ),
        )
    }

    fn r_symbol_scalar(&self, left: SectorId, right: SectorId, coupled: SectorId) -> Self::Scalar {
        require_braiding_or_panic(self, "r_symbol");
        violated(
            "MultiplicityFreeFusionSymbols::r_symbol_scalar",
            forward::r_scalar(self, [left, right, coupled]),
        )
    }
}

impl<L, R, P> MultiplicityFreeRigidSymbols for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = MF, Error = FusionAlgebraError>,
    ProductCategory<L, R>: FusionCategory<
            Object = (CatObj<L>, CatObj<R>),
            Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
        > + Send
        + Sync,
    P: crate::ProductSectorCodec + 'static + Sync,
    <ProductCategory<L, R> as FusionCategory>::Scalar: CategoricalScalar + Send + Sync,
    L: Sync,
    R: Sync,
{
    fn dim_scalar(&self, sector: SectorId) -> Self::Scalar {
        violated(
            "MultiplicityFreeRigidSymbols::dim_scalar",
            forward::dimension(self, sector, FusionCategory::dim),
        )
    }

    fn inv_dim_scalar(&self, sector: SectorId) -> Self::Scalar {
        violated(
            "MultiplicityFreeRigidSymbols::inv_dim_scalar",
            forward::dimension(self, sector, FusionCategory::inv_dim),
        )
    }

    fn sqrt_dim_scalar(&self, sector: SectorId) -> Self::Scalar {
        violated(
            "MultiplicityFreeRigidSymbols::sqrt_dim_scalar",
            forward::dimension(self, sector, FusionCategory::sqrt_dim),
        )
    }

    fn inv_sqrt_dim_scalar(&self, sector: SectorId) -> Self::Scalar {
        violated(
            "MultiplicityFreeRigidSymbols::inv_sqrt_dim_scalar",
            forward::dimension(self, sector, FusionCategory::inv_sqrt_dim),
        )
    }

    fn twist_scalar(&self, sector: SectorId) -> Self::Scalar {
        require_braiding_or_panic(self, "twist");
        violated(
            "MultiplicityFreeRigidSymbols::twist_scalar",
            forward::twist(self, sector),
        )
    }

    fn frobenius_schur_phase_scalar(&self, sector: SectorId) -> Self::Scalar {
        violated(
            "MultiplicityFreeRigidSymbols::frobenius_schur_phase_scalar",
            forward::frobenius_schur_phase(self, sector),
        )
    }

    fn a_symbol_scalar(&self, left: SectorId, right: SectorId, coupled: SectorId) -> Self::Scalar
    where
        Self::Scalar: Mul<Output = Self::Scalar>,
    {
        violated(
            "MultiplicityFreeRigidSymbols::a_symbol_scalar",
            forward::a_scalar(self, [left, right, coupled]),
        )
    }

    fn b_symbol_scalar(&self, left: SectorId, right: SectorId, coupled: SectorId) -> Self::Scalar
    where
        Self::Scalar: Mul<Output = Self::Scalar>,
    {
        violated(
            "MultiplicityFreeRigidSymbols::b_symbol_scalar",
            forward::b_scalar(self, [left, right, coupled]),
        )
    }
}

impl<L, R, P> CanonicalUnitFusionRule for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = MF, Error = FusionAlgebraError>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
}

impl<L, R, P> CheckedGenericFusion for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = CG>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    type Error = ErrorOf<L, R>;

    fn rule_identity(&self) -> RuleIdentity {
        self.identity().clone()
    }

    /// Always `Generic`: checked Generic admission executes every category on
    /// the multiplicity path, whatever its own fusion style.
    fn fusion_style(&self) -> FusionStyleKind {
        FusionStyleKind::Generic
    }

    fn braiding_style(&self) -> BraidingStyleKind {
        forward::braiding_style_kind(AdapterAccess::category(self).braiding_style())
    }

    fn vacuum(&self) -> SectorId {
        self.vacuum_id()
    }

    fn try_dual(&self, sector: SectorId) -> Result<SectorId, Self::Error> {
        forward::dual(self, sector)
    }

    fn try_fusion_channels(
        &self,
        left: SectorId,
        right: SectorId,
    ) -> Result<SectorVec, Self::Error> {
        forward::fusion_channels(self, left, right)
    }

    /// The complete channels: a category is unbounded, and an output its
    /// codec cannot represent is an error rather than a filtered channel.
    fn try_fusion_channels_in_table(
        &self,
        left: SectorId,
        right: SectorId,
    ) -> Result<SectorVec, Self::Error> {
        forward::fusion_channels(self, left, right)
    }

    fn try_nsymbol(
        &self,
        left: SectorId,
        right: SectorId,
        coupled: SectorId,
    ) -> Result<usize, Self::Error> {
        forward::nsymbol(self, left, right, coupled)
    }

    fn sector_order_key(&self, sector: SectorId) -> SectorOrderKey {
        self.codec().sector_order_key(sector)
    }
}

impl<L, R, P> CheckedGenericRigidSymbols for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = CG>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
    <ProductCategory<L, R> as FusionCategory>::Scalar: CategoricalScalar + Send + Sync,
{
    type Scalar = <ProductCategory<L, R> as FusionCategory>::Scalar;

    fn try_dim_scalar(&self, sector: SectorId) -> Result<Self::Scalar, Self::Error> {
        forward::dimension(self, sector, FusionCategory::dim)
    }

    fn try_sqrt_dim_scalar(&self, sector: SectorId) -> Result<Self::Scalar, Self::Error> {
        forward::dimension(self, sector, FusionCategory::sqrt_dim)
    }

    fn try_inv_sqrt_dim_scalar(&self, sector: SectorId) -> Result<Self::Scalar, Self::Error> {
        forward::dimension(self, sector, FusionCategory::inv_sqrt_dim)
    }

    fn try_frobenius_schur_phase_scalar(
        &self,
        sector: SectorId,
    ) -> Result<Self::Scalar, Self::Error> {
        forward::frobenius_schur_phase(self, sector)
    }

    fn try_f_symbol_generic(
        &self,
        a: SectorId,
        b: SectorId,
        c: SectorId,
        d: SectorId,
        e: SectorId,
        f: SectorId,
    ) -> Result<GenericFArray<Self::Scalar>, Self::Error> {
        forward::f_block(self, [a, b, c, d, e, f])
    }

    fn try_r_symbol_generic(
        &self,
        a: SectorId,
        b: SectorId,
        c: SectorId,
    ) -> Result<GenericRMatrix<Self::Scalar>, Self::Error> {
        forward::r_block(self, [a, b, c])
    }

    fn try_a_symbol_generic(
        &self,
        a: SectorId,
        b: SectorId,
        c: SectorId,
    ) -> Result<GenericRMatrix<Self::Scalar>, Self::Error> {
        forward::a_block(self, [a, b, c])
    }

    fn try_b_symbol_generic(
        &self,
        a: SectorId,
        b: SectorId,
        c: SectorId,
    ) -> Result<GenericRMatrix<Self::Scalar>, Self::Error> {
        forward::b_block(self, [a, b, c])
    }
}

impl<L, R, P> CheckedGenericPivotal for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = CG>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
    <ProductCategory<L, R> as FusionCategory>::Scalar: CategoricalScalar + Send + Sync,
{
    fn try_twist_scalar(&self, sector: SectorId) -> Result<Self::Scalar, Self::Error> {
        forward::twist(self, sector)
    }
}

impl<L, R, P> CheckedCanonicalUnitFusionRule for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error, Mode = CG>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
}

// Nesting: a product is itself category-backed.
impl<L, R, P> CategoryProvider for ProductFusionRule<L, R, P>
where
    L: CategoryProvider,
    R: CategoryProvider,
    (L::Mode, R::Mode): ProductAdmission<L::Error, R::Error>,
    ProductCategory<L, R>: FusionCategory<
        Object = (CatObj<L>, CatObj<R>),
        Error = fusion_symbols::product::ProductError<CatErr<L>, CatErr<R>>,
    >,
    P: crate::ProductSectorCodec + 'static,
{
    type Category = ProductCategory<L, R>;
    fn category(&self) -> &Self::Category {
        &self.category
    }
    fn object(
        &self,
        id: SectorId,
    ) -> Result<<Self::Category as FusionCategory>::Object, Self::Error> {
        self.codec.object(|| &*self.category, id)
    }
    fn sector_id(
        &self,
        object: &<Self::Category as FusionCategory>::Object,
    ) -> Result<SectorId, Self::Error> {
        self.codec
            .sector_id(|| &*self.category, &self.identity, object)
    }
    fn admit<const N: usize>(
        &self,
        operation: crate::CategoryOperation,
        ids: [SectorId; N],
    ) -> Result<[<Self::Category as FusionCategory>::Object; N], Self::Error> {
        self.codec
            .admit(|| &*self.category, &self.identity, operation, ids)
    }
    fn admit_r(
        &self,
        ids: [SectorId; 3],
    ) -> Result<Option<[<Self::Category as FusionCategory>::Object; 3]>, Self::Error> {
        self.codec.admit_r(|| &*self.category, &self.identity, ids)
    }
    fn map_error(
        &self,
        inputs: &[SectorId],
        error: crate::CategoryAdapterError<<Self::Category as FusionCategory>::Error>,
    ) -> Self::Error {
        self.codec.map_error(inputs, error)
    }
    fn sector_order_key(&self, id: SectorId) -> crate::SectorOrderKey {
        self.codec.sector_order_key(id)
    }
}

#[cfg(test)]
mod tests;
