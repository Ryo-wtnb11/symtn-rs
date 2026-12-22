//! Checked-Generic Lie group legs for the device suites: one small leg per
//! group, each holding a non-self-dual pair and, where the group has outer
//! multiplicity, an irrep whose square holds a sector twice.
//!
//! Kept apart from `legs.rs` because the groups beyond SU(2) need `cgc-gen`.

#![allow(dead_code)]

use std::sync::Arc;

use symtn::sector::{GroupId, LieGroupFusionRule};
use symtn::typed::GradedSpace;

pub struct LieLeg {
    pub name: &'static str,
    pub leg: GradedSpace<LieGroupFusionRule>,
    /// Whether the group has an outer multiplicity the leg reaches, so a
    /// fixture built from it must hold a μ = 2 vertex.
    pub multiplicity: bool,
}

fn lie_leg(
    name: &'static str,
    group: GroupId,
    multiplicity: bool,
    irreps: &[(&[i64], &[i64], usize)],
) -> LieLeg {
    let rule = Arc::new(LieGroupFusionRule::generic(group).unwrap());
    let sectors: Vec<_> = irreps
        .iter()
        .map(|&(dynkin, charges, degeneracy)| {
            let irrep = rule.category().irrep_with_charges(dynkin, charges);
            (irrep.unwrap(), degeneracy)
        })
        .collect();
    LieLeg {
        name,
        leg: GradedSpace::try_new(rule, sectors).unwrap(),
        multiplicity,
    }
}

/// `G × U(1)`: the simply connected cover with one torus factor.
fn times_u1(group: GroupId) -> GroupId {
    GroupId::cover(group.root_systems(), 1).unwrap()
}

/// SU(3) `{1:1, 3:2, 3̄:1, 8:2}`: `8 ⊗ 8 → 8` twice.
pub fn su3() -> LieLeg {
    lie_leg(
        "SU(3)",
        GroupId::su(3).unwrap(),
        true,
        &[
            (&[0, 0], &[], 1),
            (&[1, 0], &[], 2),
            (&[0, 1], &[], 1),
            (&[1, 1], &[], 2),
        ],
    )
}

/// Every group of the device matrix. Beside SU(3): SU(4) `{1:1, 4:2, 4̄:1,
/// 15:2}` (`15 ⊗ 15 → 15` twice); Sp(4) `{1:1, 4:2, 5:1, 10:2, 16:1}`
/// (`16 ⊗ 16` holds a sector twice); G2 `{1:1, 7:2, 14:1, 27:1}` (`27 ⊗ 27`
/// holds a sector twice); SU(2)×U(1) `{(0, 0):1, (½, +1):2, (½, −1):1,
/// (1, 0):2}`, multiplicity free; SU(3)×U(1) `{(1, 0):1, (3, +1):2,
/// (3̄, −1):1, (8, 0):2}`.
pub fn device_matrix() -> Vec<LieLeg> {
    vec![
        su3(),
        lie_leg(
            "SU(4)",
            GroupId::su(4).unwrap(),
            true,
            &[
                (&[0, 0, 0], &[], 1),
                (&[1, 0, 0], &[], 2),
                (&[0, 0, 1], &[], 1),
                (&[1, 0, 1], &[], 2),
            ],
        ),
        lie_leg(
            "Sp(4)",
            GroupId::sp(4).unwrap(),
            true,
            &[
                (&[0, 0], &[], 1),
                (&[1, 0], &[], 2),
                (&[0, 1], &[], 1),
                (&[2, 0], &[], 2),
                (&[1, 1], &[], 1),
            ],
        ),
        lie_leg(
            "G2",
            GroupId::g2(),
            true,
            &[
                (&[0, 0], &[], 1),
                (&[1, 0], &[], 2),
                (&[0, 1], &[], 1),
                (&[2, 0], &[], 1),
            ],
        ),
        lie_leg(
            "SU(2)xU(1)",
            times_u1(GroupId::su(2).unwrap()),
            false,
            &[
                (&[0], &[0], 1),
                (&[1], &[1], 2),
                (&[1], &[-1], 1),
                (&[2], &[0], 2),
            ],
        ),
        lie_leg(
            "SU(3)xU(1)",
            times_u1(GroupId::su(3).unwrap()),
            true,
            &[
                (&[0, 0], &[0], 1),
                (&[1, 0], &[1], 2),
                (&[0, 1], &[-1], 1),
                (&[1, 1], &[0], 2),
            ],
        ),
    ]
}
