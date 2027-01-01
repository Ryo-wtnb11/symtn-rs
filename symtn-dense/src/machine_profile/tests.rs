use super::*;
use crate::cost::CudaSmallFactorCosts;

/// An A100's identity as [`gpu_key`] writes it.
fn a100() -> Vec<(&'static str, String)> {
    gpu_key("NVIDIA A100-SXM4-40GB", (8, 0), 108, 167_936, 12_040)
}

/// The file text of one entry.
fn entry_text(
    table: &str,
    model: u32,
    key: &[(&str, String)],
    values: &[(&str, String)],
) -> String {
    let mut text = format!("[entry]\ntable = {table}\nmodel = {model}\n");
    for (name, value) in key {
        text += &format!("key {name} = {value}\n");
    }
    for (name, value) in values {
        text += &format!("value {name} = {value}\n");
    }
    text
}

/// The value of one payload's small-factor constants: the 13 fields in
/// declaration order.
fn costs_text(costs: &CudaSmallFactorCosts) -> String {
    [
        costs.launch_ns,
        costs.job_ns,
        costs.step_ns,
        costs.task_ns,
        costs.chunk_ns,
        costs.ctas_per_sm as f64,
        costs.block_ns,
        costs.column_ns,
        costs.flop_ns,
        costs.sweeps,
        costs.sweeps_per_doubling,
        costs.tail_ns,
        costs.rect_column_ns,
    ]
    .map(|x| x.to_string())
    .join(" ")
}

/// The file text of an SVD entry holding `f64_costs` as the `f64` payload.
pub(crate) fn svd_text(
    model: u32,
    key: &[(&str, String)],
    f64_costs: &CudaSmallFactorCosts,
) -> String {
    entry_text(
        SMALL_FACTOR_TABLES[2],
        model,
        key,
        &[("f64", costs_text(f64_costs))],
    )
}

/// Constants unlike every built-in entry, with fractional and negative
/// prices.
fn fitted() -> CudaSmallFactorCosts {
    CudaSmallFactorCosts {
        launch_ns: -1234.5,
        ctas_per_sm: 4,
        sweeps: 0.125,
        ..CudaSmallFactorCosts::SM80_SVD[1]
    }
}

fn movement(budget: usize) -> MovementEntry {
    MovementEntry {
        a: [7.5, 0.0],
        run: [[1.5, 1.25, 0.75], [0.0, 2.0, 3.0]],
        element: [[0.09, 0.08, 0.1], [0.2, 0.25, 0.3]],
        bandwidth: vec![4.5; budget + 1],
        bandwidth_bytes: 8_388_608.0,
        item_dispatch: (0..=budget)
            .map(|q| if q < 2 { f64::NAN } else { 100.0 * q as f64 })
            .collect(),
    }
}

fn movement_text(budget: usize, values: &MovementEntry) -> String {
    let join = |numbers: &[f64]| {
        numbers
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    };
    entry_text(
        MOVEMENT_TABLE,
        MOVEMENT_MODEL,
        &cpu_key(budget),
        &[
            ("a", join(&values.a)),
            ("run", join(values.run.as_flattened())),
            ("element", join(values.element.as_flattened())),
            ("bandwidth", join(&values.bandwidth)),
            ("bandwidth_bytes", values.bandwidth_bytes.to_string()),
            ("item_dispatch", join(&values.item_dispatch)),
        ],
    )
}

fn movement_profile(path: &str, budget: usize, values: &MovementEntry) -> MachineProfile {
    MachineProfile::parse(path, &movement_text(budget, values))
}

/// A profile file's entries decode from disk, NaN and fractional prices
/// included.
#[test]
fn file_read() {
    let directory = std::env::temp_dir().join(format!("symtn-profile-{}", std::process::id()));
    let path = directory.join("machine-profile");
    std::fs::create_dir_all(&directory).unwrap();
    let text =
        movement_text(2, &movement(2)) + &svd_text(SMALL_FACTOR_MODELS[2], &a100(), &fitted());
    std::fs::write(&path, text).unwrap();
    let read = MachineProfile::read(&path);
    std::fs::remove_dir_all(&directory).unwrap();

    let tables = small_factor_tables(&read, &a100());
    assert_eq!(tables[2][1].1, Some(fitted()));
    let (_, constants) = movement_entry(&read, 2);
    let constants = constants.unwrap();
    assert_eq!(constants.a, movement(2).a);
    assert_eq!(constants.bandwidth, movement(2).bandwidth);
    assert!(constants.item_dispatch[0].is_nan());
    assert_eq!(constants.item_dispatch[2], 200.0);
}

/// A malformed line ignores its entry with the line's reason; the other
/// entries still match.
#[test]
fn malformed_entry_ignored() {
    let svd = costs_text(&fitted());
    let key: String = a100()
        .iter()
        .map(|(name, value)| format!("key {name} = {value}\n"))
        .collect();
    let text = format!(
        "[entry]\ntable = small-factor-qr\nmodel = 1\n{key}sms 108\nvalue f64 = {svd}\n\
         [entry]\ntable = small-factor-svd\nmodel = 1\n{key}value f64 = {svd}\n"
    );
    let profile = MachineProfile::parse("profile", &text);
    let tables = small_factor_tables(&profile, &a100());
    match &tables[0][1].0 {
        MachineProfileStatus::Ignored { reason } => {
            assert!(reason.contains("profile:1: line 9:"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(tables[2][1].1, Some(fitted()));
}

/// An entry measured on another device is ignored, and the reason names
/// the differing key field.
#[test]
fn key_mismatch_reasons() {
    let here = a100();
    for field in 0..here.len() {
        let mut there = here.clone();
        there[field].1.push('9');
        let profile =
            MachineProfile::parse("", &svd_text(SMALL_FACTOR_MODELS[2], &there, &fitted()));
        let (status, costs) = &small_factor_tables(&profile, &here)[2][1];
        assert_eq!(costs, &None);
        let expected = format!("`{}` is `{}` there", there[field].0, there[field].1);
        assert!(
            matches!(status, MachineProfileStatus::Ignored { reason } if reason.contains(&expected)),
            "{status:?}"
        );
    }
}

/// The identity is not built when no well-formed entry of the table and
/// model version could match it, so a process without one reads no host
/// files for it.
#[test]
fn key_unused_without_candidate() {
    let other_table = svd_text(SMALL_FACTOR_MODELS[2], &a100(), &fitted());
    let other_model = entry_text(MOVEMENT_TABLE, MOVEMENT_MODEL + 1, &[], &[]);
    let malformed = entry_text(MOVEMENT_TABLE, MOVEMENT_MODEL, &[], &[]) + "no equals sign\n";
    for text in [String::new(), other_table, other_model, malformed] {
        let found = MachineProfile::parse("", &text)
            .find(MOVEMENT_TABLE, MOVEMENT_MODEL, || {
                panic!("key built for {text}")
            })
            .is_ok();
        assert!(!found);
    }
}

/// An entry of another model version is ignored: a model change makes
/// every stored entry stale.
#[test]
fn model_version_bump_invalidates() {
    let profile = MachineProfile::parse(
        "",
        &svd_text(SMALL_FACTOR_MODELS[2] + 1, &a100(), &fitted()),
    );
    let (status, costs) = &small_factor_tables(&profile, &a100())[2][1];
    assert_eq!(costs, &None);
    assert!(
        matches!(status, MachineProfileStatus::Ignored { reason } if reason.contains("model version")),
        "{status:?}"
    );
}

/// A matching entry supplies the payloads it holds; every other payload
/// and table stays on the built-in prices.
#[test]
fn entry_replaces_builtin_slot() {
    let profile = MachineProfile::parse(
        "profile",
        &svd_text(SMALL_FACTOR_MODELS[2], &a100(), &fitted()),
    );
    let tables = small_factor_tables(&profile, &a100());
    assert_eq!(
        tables[2][1],
        (
            MachineProfileStatus::Profile {
                path: PathBuf::from("profile")
            },
            Some(fitted())
        )
    );
    assert_eq!(tables[2][0], (MachineProfileStatus::BuiltIn, None));
    assert_eq!(tables[0][1], (MachineProfileStatus::BuiltIn, None));
}

/// Past [`MAX_ENTRIES`] the oldest entry of the file is dropped.
#[test]
fn oldest_entry_dropped_past_cap() {
    let key = |device: usize| gpu_key(&format!("gpu {device}"), (8, 0), 108, 167_936, 12_040);
    let text: String = (0..=MAX_ENTRIES)
        .map(|device| svd_text(1, &key(device), &fitted()))
        .collect();
    let profile = MachineProfile::parse("", &text);
    assert_eq!(profile.entries().count(), MAX_ENTRIES);
    assert!(profile.find(SMALL_FACTOR_TABLES[2], 1, || key(0)).is_err());
    assert!(profile.find(SMALL_FACTOR_TABLES[2], 1, || key(1)).is_ok());
}

/// `SYMTN_MACHINE_PROFILE=off` disables the profile even where a config
/// directory exists.
#[test]
fn off_disables_profile() {
    let path = profile_path(|name| match name {
        PROFILE_VAR => Some("off".into()),
        _ => Some("/home/user".into()),
    });
    assert_eq!(path, None);
}

/// The variable's path wins, then an absolute `XDG_CONFIG_HOME`, then
/// `HOME`'s `.config`.
#[cfg(not(windows))]
#[test]
fn profile_path_order() {
    let resolve = |profile: Option<&str>, xdg: Option<&str>| {
        profile_path(|name| {
            match name {
                PROFILE_VAR => profile,
                "XDG_CONFIG_HOME" => xdg,
                "HOME" => Some("/home/user"),
                _ => None,
            }
            .map(OsString::from)
        })
    };
    let path = |text: &str| Some(PathBuf::from(text));
    assert_eq!(resolve(Some("/p"), Some("/x")), path("/p"));
    assert_eq!(resolve(None, Some("/x")), path("/x/symtn/machine-profile"));
    assert_eq!(
        resolve(None, Some("relative")),
        path("/home/user/.config/symtn/machine-profile")
    );
}

/// The status names the movement table's source on a team engine: a
/// matching entry's file, the online measurement without one, and the
/// reason for an entry of another budget.
#[test]
fn movement_status() {
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    let cases = [
        (Some(2), MachineProfileStatus::Profile { path: "p".into() }),
        (None, MachineProfileStatus::Online),
    ];
    for (budget, expected) in cases {
        let profile = budget.map_or_else(MachineProfile::default, |budget| {
            movement_profile("p", budget, &movement(budget))
        });
        set_machine_profile(&mut engine, Some(profile));
        assert_eq!(
            machine_profile_status(&mut engine),
            vec![(MachineProfileTable::Movement, expected)]
        );
    }
    set_machine_profile(&mut engine, Some(movement_profile("p", 3, &movement(3))));
    let status = machine_profile_status(&mut engine);
    assert!(
        matches!(&status[0].1, MachineProfileStatus::Ignored { reason } if reason.contains("`budget` is `3` there")),
        "{status:?}"
    );
}

/// A table's `Display` form is the profile file's vocabulary.
#[test]
fn table_display_is_file_name() {
    assert_eq!(MachineProfileTable::Movement.to_string(), MOVEMENT_TABLE);
    let svd = MachineProfileTable::SmallFactor {
        op: SmallFactorOp::Svd,
        dtype: DenseDType::C32,
    };
    assert_eq!(svd.to_string(), "small-factor-svd c32");
}

/// An entry whose CTAs per SM lie outside the fitted range is ignored
/// with the reason, so the route rule never sizes by it.
#[test]
fn out_of_range_ctas_ignored() {
    for ctas in [0, MAX_CTAS_PER_SM + 1, usize::MAX] {
        let costs = CudaSmallFactorCosts {
            ctas_per_sm: ctas,
            ..fitted()
        };
        let profile = MachineProfile::parse("", &svd_text(SMALL_FACTOR_MODELS[2], &a100(), &costs));
        let (status, costs) = &small_factor_tables(&profile, &a100())[2][1];
        assert_eq!(costs, &None);
        assert!(
            matches!(status, MachineProfileStatus::Ignored { reason } if reason.contains("CTAs per SM")),
            "{status:?}"
        );
    }
}
