//! The built-in persistence format (`docs/persistence.md`): golden bytes are
//! the format's authority; round trips cover every built-in rule family.

use std::sync::Arc;

use symtn::sector::{
    CU1FusionRule, CU1Irrep, FermionParityFusionRule, FermionParityIrrep, GroupId,
    LieGroupFusionRule, MultiplicityFreeAdmissionMode, ProductFusionRule, ProductSector,
    TrivialFusionRule, TrivialIrrep, TypedSectorAdmission, U1FusionRule, U1Irrep, ZNFusionRule,
    ZNIrrep,
};
use symtn::typed::{DecodeError, DecodeLimits, GradedSpace, PersistedRuleError, TensorMap};

use crate::fixtures::host_runtime;

/// Offset of the rule-key bytes: magic, version, kind, scalar, key length.
const KEY: usize = 8 + 2 + 1 + 1 + 8;

/// `t : V ← V`, `V = SU2(0 => 1, 1/2 => 2)`, with `t[j = 0] = 0.5` and
/// `t[j = 1/2][a, b] = 1 + a / 2 + b / 4`, over the rule `$rule`.
macro_rules! su2_tensor {
    ($rule:expr) => {{
        let rule = Arc::new($rule);
        let irrep = |dj: i64| rule.category().irrep(&[dj]).unwrap();
        let space = GradedSpace::new(Arc::clone(&rule), [(irrep(0), 1), (irrep(1), 2)]).unwrap();
        TensorMap::<_, f64>::from_subblock_fn(
            &mut symtn::typed::CpuEngine::serial(),
            &host_runtime(),
            [&space],
            [&space],
            |trees, indices| {
                let dj = trees.coupled().dynkin().next().unwrap() as f64;
                0.5 + 0.5 * dj + 0.5 * indices[0] as f64 + 0.25 * indices[1] as f64
            },
        )
        .unwrap()
    }};
}

#[test]
fn u1_space_golden_bytes() {
    #[rustfmt::skip]
    let golden: [u8; 95] = [
        0x53, 0x59, 0x4D, 0x54, 0x4E, 0x54, 0x53, 0x00, // "SYMTNTS\0"
        0x01, 0x00,                                     // version 1
        0x01,                                           // kind: space
        0x00,                                           // scalar: none
        0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // rule-key length 6
        0x53, 0x59, 0x52, 0x31, 0x02, 0x01,             // "SYR1", U(1), convention 1
        0x00,                                           // not dual
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 3 sectors
        0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // charge 0
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,                         // degeneracy 2
        0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, // charge +1
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,                         // degeneracy 1
        0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, // charge -1
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,                         // degeneracy 1
    ];
    let engine = &mut symtn::typed::CpuEngine::serial();
    let space = GradedSpace::new(
        U1FusionRule,
        [(0, 2), (1, 1), (-1, 1)].map(|(q, d)| (U1Irrep::new(q).unwrap(), d)),
    )
    .unwrap();

    assert_eq!(space.to_bytes().unwrap(), golden);
    let restored =
        GradedSpace::<U1FusionRule>::from_bytes(engine, &golden, DecodeLimits::default()).unwrap();
    assert!(!restored.is_dual());
    assert_eq!(restored.sectors().unwrap(), space.sectors().unwrap());
    assert_eq!(restored.degeneracies(), space.degeneracies());
}

#[test]
fn su2_tensor_golden_bytes() {
    #[rustfmt::skip]
    let golden: [u8; 526] = [
        0x53, 0x59, 0x4D, 0x54, 0x4E, 0x54, 0x53, 0x00, // "SYMTNTS\0"
        0x01, 0x00, 0x02, 0x01,                         // version 1, tensor, f64
        0x17, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // rule-key length 23
        0x53, 0x59, 0x52, 0x31,                         // "SYR1"
        0x06, 0x01,                                     // Lie group, convention 1
        0x01, 0x00, 0x00, 0x00,                         // 1 root system
        0x01, 0x01, 0x00, 0x00, 0x00,                   // A, rank 1
        0x00, 0x00, 0x00, 0x00,                         // torus rank 0
        0x00, 0x00, 0x00, 0x00,                         // 0 lattice entries
        0x01,                                           // dense
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // codomain rank 1
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // domain rank 1
        // codomain leg: not dual, 2 sectors, (j = 0, 1), (j = 1/2, 2)
        0x00,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // domain leg: the same
        0x00,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 2 blocks
        // block j = 0
        0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // block-key length 112
        // codomain tree: coupled, 1 uncoupled, 0 inner lines, 0 vertices
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // domain tree
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // rank 2
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // shape 1
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, //     × 1
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 1 value
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xE0, 0x3F, // 0.5
        // block j = 1/2
        0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // rank 2
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // shape 2
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, //     × 2
        0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 4 values, first axis fastest
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x3F, // t[0, 0] = 1.0
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF8, 0x3F, // t[1, 0] = 1.5
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF4, 0x3F, // t[0, 1] = 1.25
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x3F, // t[1, 1] = 1.75
    ];
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = host_runtime();
    let tensor = su2_tensor!(LieGroupFusionRule::generic(GroupId::su(2).unwrap()).unwrap());

    assert_eq!(tensor.to_bytes().unwrap(), golden);
    let restored = TensorMap::<LieGroupFusionRule, f64>::from_bytes(
        engine,
        &runtime,
        &golden,
        DecodeLimits::default(),
    )
    .unwrap();
    assert_eq!(
        restored.provider().typed_rule_identity(),
        tensor.provider().typed_rule_identity()
    );
    assert_eq!(restored.to_bytes().unwrap(), golden);
}

/// Round-trips a space `V` and a tensor `V ⊗ V* ← V` over `rule`, whose
/// labels `labels` may borrow as `$r`; returns the space bytes.
macro_rules! round_trip {
    ($ty:ty, $rule:expr, |$r:ident| [$($label:expr),+ $(,)?]) => {{
        let engine = &mut symtn::typed::CpuEngine::serial();
        let runtime = host_runtime();
        let rule: Arc<$ty> = Arc::new($rule);
        let labels = {
            let $r = rule.as_ref();
            [$($label),+]
        };
        let space = GradedSpace::new(Arc::clone(&rule), labels.map(|label| (label, 2))).unwrap();
        let space_bytes = space.to_bytes().unwrap();
        let restored =
            GradedSpace::<$ty>::from_bytes(engine, &space_bytes, DecodeLimits::default()).unwrap();
        assert_eq!(
            restored.provider().typed_rule_identity(),
            rule.typed_rule_identity()
        );
        assert_eq!(restored.sectors().unwrap(), space.sectors().unwrap());
        assert_eq!(restored.to_bytes().unwrap(), space_bytes);

        let dual = space.dual().unwrap();
        let tensor = TensorMap::<$ty, f64>::from_subblock_fn(
            engine,
            &runtime,
            [&space, &dual],
            [&space],
            |_, indices| 1.0 + indices.iter().sum::<usize>() as f64,
        )
        .unwrap();
        assert!(tensor.subblock_count() > 0);
        let bytes = tensor.to_bytes().unwrap();
        let restored =
            TensorMap::<$ty, f64>::from_bytes(engine, &runtime, &bytes, DecodeLimits::default())
                .unwrap();
        assert_eq!(restored.to_bytes().unwrap(), bytes);
        space_bytes
    }};
}

fn rule_key(bytes: &[u8]) -> &[u8] {
    let len = u64::from_le_bytes(bytes[KEY - 8..KEY].try_into().unwrap()) as usize;
    &bytes[KEY..KEY + len]
}

type Su2Mf = LieGroupFusionRule<MultiplicityFreeAdmissionMode>;

#[test]
fn every_builtin_rule_round_trips() {
    round_trip!(TrivialFusionRule, TrivialFusionRule, |_r| [TrivialIrrep]);
    round_trip!(U1FusionRule, U1FusionRule, |_r| [
        U1Irrep::new(0).unwrap(),
        U1Irrep::new(-2).unwrap(),
    ]);
    let z3 = round_trip!(ZNFusionRule, ZNFusionRule::new(3).unwrap(), |_r| [
        ZNIrrep::new(0, 3).unwrap(),
        ZNIrrep::new(2, 3).unwrap(),
    ]);
    assert_eq!(
        rule_key(&z3),
        [0x53, 0x59, 0x52, 0x31, 0x03, 0x01, 0x03, 0x00, 0x00, 0x00]
    );
    round_trip!(FermionParityFusionRule, FermionParityFusionRule, |_r| [
        FermionParityIrrep::EVEN,
        FermionParityIrrep::ODD,
    ]);
    round_trip!(CU1FusionRule, CU1FusionRule, |_r| [
        CU1Irrep::new(symtn::sector::HalfInt::from_doubled(0), 1).unwrap(),
        CU1Irrep::new(symtn::sector::HalfInt::from_doubled(3), 2).unwrap(),
    ]);
    round_trip!(
        LieGroupFusionRule,
        LieGroupFusionRule::generic(GroupId::su(2).unwrap()).unwrap(),
        |r| [
            r.category().irrep(&[0]).unwrap(),
            r.category().irrep(&[1]).unwrap()
        ]
    );
    round_trip!(
        Su2Mf,
        LieGroupFusionRule::multiplicity_free(GroupId::su(2).unwrap()).unwrap(),
        |r| [
            r.category().irrep(&[1]).unwrap(),
            r.category().irrep(&[2]).unwrap()
        ]
    );
    // U(2) is not simply connected: its key carries lattice entries.
    let u2 = round_trip!(
        LieGroupFusionRule,
        LieGroupFusionRule::generic(GroupId::u(2).unwrap()).unwrap(),
        |r| [
            r.category().irrep_with_charges(&[1], &[1]).unwrap(),
            r.category().irrep_with_charges(&[0], &[2]).unwrap(),
        ]
    );
    #[rustfmt::skip]
    assert_eq!(rule_key(&u2), [
        0x53, 0x59, 0x52, 0x31, 0x06, 0x01,
        0x01, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, // [A(1)]
        0x01, 0x00, 0x00, 0x00,                               // torus rank 1
        0x02, 0x00, 0x00, 0x00,                               // 2 entries
        0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // H[0,1] = 1
        0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // H[1,1] = 2
    ]);
}

type FermionU1 = ProductFusionRule<FermionParityFusionRule, U1FusionRule>;
type Mixed = ProductFusionRule<ProductFusionRule<ZNFusionRule, U1FusionRule>, LieGroupFusionRule>;

#[test]
fn products_round_trip_with_concatenated_labels() {
    let label = |odd: bool, q| {
        let parity = [FermionParityIrrep::EVEN, FermionParityIrrep::ODD][usize::from(odd)];
        ProductSector::new(parity, U1Irrep::new(q).unwrap())
    };
    let bytes = round_trip!(
        FermionU1,
        ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap(),
        |_r| [label(false, 0), label(true, -1)]
    );
    assert_eq!(
        rule_key(&bytes),
        [0x53, 0x59, 0x52, 0x31, 0x07, 0x04, 0x01, 0x02, 0x01]
    );
    let odd = GradedSpace::new(
        ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap(),
        [(label(true, -1), 1)],
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    // The one label blob after the leg's dual flag and sector count.
    let at = KEY + 9 + 1 + 8;
    assert_eq!(odd[at..at + 8], 5u64.to_le_bytes());
    assert_eq!(odd[at + 8..at + 13], [0x01, 0xFF, 0xFF, 0xFF, 0xFF]);

    // Nested, with a checked-Generic factor.
    let mixed = |rule: &Mixed, z, q, dj| {
        ProductSector::new(
            ProductSector::new(ZNIrrep::new(z, 2).unwrap(), U1Irrep::new(q).unwrap()),
            rule.right_rule().category().irrep(&[dj]).unwrap(),
        )
    };
    round_trip!(
        Mixed,
        ProductFusionRule::new(
            ProductFusionRule::new(ZNFusionRule::new(2).unwrap(), U1FusionRule).unwrap(),
            LieGroupFusionRule::generic(GroupId::su(2).unwrap()).unwrap(),
        )
        .unwrap(),
        |r| [mixed(r, 0, 0, 0), mixed(r, 1, 3, 1)]
    );
}

/// `V ⊗ V ⊗ V ← V` over SU(2) under `$rule`: trees with inner lines and vertices.
macro_rules! su2_three_legs {
    ($rule:expr) => {{
        let rule = Arc::new($rule);
        let irrep = |dj: i64| rule.category().irrep(&[dj]).unwrap();
        let space = GradedSpace::new(Arc::clone(&rule), [(irrep(0), 1), (irrep(1), 2)]).unwrap();
        TensorMap::<_, f64>::from_subblock_fn(
            &mut symtn::typed::CpuEngine::serial(),
            &host_runtime(),
            [&space, &space, &space],
            [&space],
            |trees, indices| {
                let dj = trees.coupled().dynkin().next().unwrap() as f64;
                dj + indices.iter().sum::<usize>() as f64
            },
        )
        .unwrap()
    }};
}

#[test]
fn admission_mode_is_not_in_the_file() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = host_runtime();
    let su2 = || GroupId::su(2).unwrap();
    let mf = su2_three_legs!(LieGroupFusionRule::multiplicity_free(su2()).unwrap()).to_bytes();
    let generic = su2_three_legs!(LieGroupFusionRule::generic(su2()).unwrap()).to_bytes();
    let (mf, generic) = (mf.unwrap(), generic.unwrap());
    assert_eq!(mf, generic);
    let read = TensorMap::<LieGroupFusionRule, f64>::from_bytes(
        engine,
        &runtime,
        &mf,
        DecodeLimits::default(),
    )
    .unwrap();
    assert_eq!(read.to_bytes().unwrap(), mf);
}

fn codec_error<T, F>(result: Result<T, DecodeError<PersistedRuleError, F>>) -> PersistedRuleError {
    match result {
        Err(DecodeError::Codec(error)) => error,
        Err(_) => panic!("expected a codec error"),
        Ok(_) => panic!("expected a decode failure"),
    }
}

#[test]
fn rejects_another_rule_gauge_label_or_truncation() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let limits = DecodeLimits::default();
    let u1 = GradedSpace::new(U1FusionRule, [(U1Irrep::new(1).unwrap(), 1)])
        .unwrap()
        .to_bytes()
        .unwrap();

    let error = codec_error(GradedSpace::<FermionParityFusionRule>::from_bytes(
        engine, &u1, limits,
    ));
    assert_eq!(
        error,
        PersistedRuleError::RuleMismatch {
            expected: 4,
            actual: 2
        }
    );

    let mut foreign = u1.clone();
    foreign[KEY] = b'X';
    let error = codec_error(GradedSpace::<U1FusionRule>::from_bytes(
        engine, &foreign, limits,
    ));
    assert_eq!(error, PersistedRuleError::NotBuiltin);

    let mut regauged = u1.clone();
    regauged[KEY + 5] = 2;
    let error = codec_error(GradedSpace::<U1FusionRule>::from_bytes(
        engine, &regauged, limits,
    ));
    assert_eq!(
        error,
        PersistedRuleError::UnknownConvention { tag: 2, actual: 2 }
    );

    let truncated = &u1[..u1.len() - 1];
    assert!(matches!(
        GradedSpace::<U1FusionRule>::from_bytes(engine, truncated, limits),
        Err(DecodeError::InvalidFormat(_))
    ));

    // Z_3 with one sector: key "SYR1" 03 01 03000000, then the leg.
    let z3 = GradedSpace::new(
        ZNFusionRule::new(3).unwrap(),
        [(ZNIrrep::new(2, 3).unwrap(), 1)],
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let label = KEY + 10 + 1 + 8 + 8;
    assert_eq!(z3[label..label + 4], [2, 0, 0, 0]);
    let mut out_of_range = z3.clone();
    out_of_range[label] = 3;
    let error = codec_error(GradedSpace::<ZNFusionRule>::from_bytes(
        engine,
        &out_of_range,
        limits,
    ));
    assert!(
        matches!(error, PersistedRuleError::MalformedLabel(_)),
        "{error}"
    );

    let mut zero_modulus = z3.clone();
    zero_modulus[KEY + 6] = 0;
    let error = codec_error(GradedSpace::<ZNFusionRule>::from_bytes(
        engine,
        &zero_modulus,
        limits,
    ));
    assert!(
        matches!(error, PersistedRuleError::Unbuildable(_)),
        "{error}"
    );

    // The key cut inside its modulus, with the key length adjusted.
    let mut short_key = z3[..KEY - 8].to_vec();
    short_key.extend_from_slice(&8u64.to_le_bytes());
    short_key.extend_from_slice(&z3[KEY..KEY + 8]);
    short_key.extend_from_slice(&z3[KEY + 10..]);
    let error = codec_error(GradedSpace::<ZNFusionRule>::from_bytes(
        engine, &short_key, limits,
    ));
    assert_eq!(
        error,
        PersistedRuleError::MalformedKey("truncated rule key")
    );

    // A product factor of another family.
    let product = GradedSpace::new(
        ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap(),
        [(
            ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
            1,
        )],
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let error = codec_error(GradedSpace::<
        ProductFusionRule<FermionParityFusionRule, ZNFusionRule>,
    >::from_bytes(engine, &product, limits));
    assert_eq!(
        error,
        PersistedRuleError::RuleMismatch {
            expected: 3,
            actual: 2
        }
    );
}
