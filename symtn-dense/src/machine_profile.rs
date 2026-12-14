//! The machine profile: per-machine constants that replace a built-in cost
//! table (GPU) or an online measurement (CPU movement) on the machine they
//! were measured on.
//!
//! One user-scoped text file ([`profile_path`]), parsed once per process and
//! immutable after that. Each engine resolves its own entries against its
//! device identity and keeps the result in its extension store. An entry
//! whose identity or model version does not match, or which does not parse,
//! is ignored, never an error: these tables change only speed and rounding,
//! never which values are computed. [`machine_profile_status`] says which
//! source each table uses and why an entry was ignored.
//!
//! The format is line-based. `#` starts a comment line. Each entry starts
//! with an `[entry]` line, followed by `table = <name>`, `model = <version>`,
//! the identity lines `key <field> = <value>` and the constants
//! `value <field> = <value>`. An entry matches when its table and model
//! version equal the reader's and its key fields are exactly the reader's
//! identity. Lines before the first `[entry]` belong to no entry and are
//! skipped.
//!
//! Internal and unstable despite being public, except
//! [`machine_profile_status`] and [`MachineProfileStatus`]: the calibration
//! command in `symtn` writes entries through it.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use tenferro_tensor::Engine;

use crate::DenseDType;

/// The environment variable that names the profile file; the value `off`
/// disables loading.
pub const PROFILE_VAR: &str = "SYMTN_MACHINE_PROFILE";

/// The most entries a profile keeps; past it the oldest are dropped.
pub const MAX_ENTRIES: usize = 64;

/// The CPU movement table's name and model version. The version is bumped
/// whenever the movement formula, its fixtures or an entry field changes,
/// which invalidates every stored entry.
pub const MOVEMENT_TABLE: &str = "movement";
pub const MOVEMENT_MODEL: u32 = 1;

/// The small-factor tables' names and model versions, indexed by
/// [`op_index`]; bumped as [`MOVEMENT_MODEL`].
pub const SMALL_FACTOR_TABLES: [&str; 3] =
    ["small-factor-qr", "small-factor-eigh", "small-factor-svd"];
pub const SMALL_FACTOR_MODELS: [u32; 3] = [1, 1, 1];

/// The value field of each payload slot (`CudaScalar::OPERAND_SLOT`).
pub const DTYPES: [&str; 4] = ["f32", "f64", "c32", "c64"];

/// The payload of each slot ([`DTYPES`]).
pub const SLOT_DTYPES: [DenseDType; 4] = [
    DenseDType::F32,
    DenseDType::F64,
    DenseDType::C32,
    DenseDType::C64,
];

/// A factorization with its own small-factor price table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SmallFactorOp {
    Qr,
    Eigh,
    Svd,
}

/// One per-machine table an engine reads. Its `Display` form is the
/// profile file's vocabulary: `movement`, or the `table` name and the
/// payload's `value` field (`small-factor-svd f64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MachineProfileTable {
    /// The CPU movement model of a team engine.
    Movement,
    /// A GPU small-factor price table, for one payload dtype (`F32`, `F64`,
    /// `C32` or `C64`).
    SmallFactor {
        op: SmallFactorOp,
        dtype: DenseDType,
    },
}

impl std::fmt::Display for MachineProfileTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Movement => f.write_str(MOVEMENT_TABLE),
            Self::SmallFactor { op, dtype } => {
                let slot = SLOT_DTYPES.iter().position(|&known| known == dtype);
                let dtype = slot.map_or("?", |slot| DTYPES[slot]);
                write!(f, "{} {dtype}", SMALL_FACTOR_TABLES[op as usize])
            }
        }
    }
}

/// Where one table's constants come from on an engine.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MachineProfileStatus {
    /// A matching entry of the profile file at `path`.
    Profile { path: PathBuf },
    /// No entry: the built-in table (the GPU small-factor prices, fitted on
    /// an A100).
    BuiltIn,
    /// No entry: measured online, once per engine (the CPU movement model).
    Online,
    /// The profile has entries for this table but none matches this engine,
    /// or the file cannot be read; `reason` names each entry's mismatch. The
    /// table then falls back as for [`Self::BuiltIn`] or [`Self::Online`].
    Ignored { reason: String },
}

/// One entry: a table's constants for one device identity.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Entry {
    pub table: String,
    /// Versions start at 1; 0 means the entry has no `model` line.
    pub model: u32,
    pub key: Vec<(String, String)>,
    pub values: Vec<(String, String)>,
}

impl Entry {
    /// The value field `name`.
    pub fn value(&self, name: &str) -> Option<&str> {
        field(&self.values, name)
    }

    fn read_line(&mut self, line: &str) -> Result<(), String> {
        let (name, value) = line
            .split_once('=')
            .ok_or_else(|| format!("`{line}` has no `=`"))?;
        let value = value.trim().to_string();
        let words: Vec<&str> = name.split_whitespace().collect();
        let push = |fields: &mut Vec<(String, String)>, field: &str| {
            if fields.iter().any(|(known, _)| known == field) {
                return Err(format!("`{name}` repeats"));
            }
            fields.push((field.to_string(), value.clone()));
            Ok(())
        };
        match words.as_slice() {
            ["table"] => self.table = value,
            ["model"] => {
                self.model = value
                    .parse()
                    .map_err(|_| format!("model `{value}` is not a version"))?;
            }
            ["key", field] => push(&mut self.key, field)?,
            ["value", field] => push(&mut self.values, field)?,
            _ => {
                return Err(format!(
                    "`{}` is not `table`, `model`, `key <field>` or `value <field>`",
                    name.trim()
                ))
            }
        }
        Ok(())
    }

    fn same_key(&self, key: &[(&str, String)]) -> bool {
        self.key.len() == key.len()
            && key
                .iter()
                .all(|(name, value)| field(&self.key, name) == Some(value.as_str()))
    }
}

fn field<'a>(fields: &'a [(String, String)], name: &str) -> Option<&'a str> {
    fields
        .iter()
        .find(|(known, _)| known == name)
        .map(|(_, value)| value.as_str())
}

#[derive(Clone, Debug)]
struct Parsed {
    /// The line of its `[entry]` header; 0 for an inserted entry.
    line: usize,
    entry: Entry,
    malformed: Option<String>,
}

/// A parsed profile file: its well-formed and malformed entries, oldest
/// first.
#[derive(Clone, Debug, Default)]
pub struct MachineProfile {
    path: PathBuf,
    entries: Vec<Parsed>,
    unreadable: Option<String>,
}

impl MachineProfile {
    /// The process's profile: the file at [`profile_path`] of the process
    /// environment, read at the first call. Empty when the path is `off` or
    /// unset, or the file does not exist.
    pub fn process() -> &'static Self {
        static PROFILE: OnceLock<MachineProfile> = OnceLock::new();
        PROFILE.get_or_init(|| {
            profile_path(|name| std::env::var_os(name))
                .map_or_else(Self::default, |path| Self::read(&path))
        })
    }

    /// The file at `path`; empty when it does not exist, and every lookup
    /// ignored with the error when it cannot be read.
    pub fn read(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => Self::parse(path, &text),
            Err(error) => Self {
                path: path.to_path_buf(),
                entries: Vec::new(),
                unreadable: (error.kind() != std::io::ErrorKind::NotFound)
                    .then(|| format!("{}: {error}", path.display())),
            },
        }
    }

    /// The profile `text`, read from `path`. A malformed line marks its
    /// entry malformed with the line's reason; the newest [`MAX_ENTRIES`]
    /// entries are kept.
    pub fn parse(path: impl Into<PathBuf>, text: &str) -> Self {
        let mut entries: Vec<Parsed> = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line == "[entry]" {
                entries.push(Parsed {
                    line: index + 1,
                    entry: Entry::default(),
                    malformed: None,
                });
                continue;
            }
            let Some(current) = entries.last_mut() else {
                continue;
            };
            if let Err(reason) = current.entry.read_line(line) {
                current
                    .malformed
                    .get_or_insert_with(|| format!("line {}: {reason}", index + 1));
            }
        }
        for parsed in &mut entries {
            if parsed.entry.model == 0 {
                parsed
                    .malformed
                    .get_or_insert_with(|| "no `model` line".to_string());
            }
        }
        let excess = entries.len().saturating_sub(MAX_ENTRIES);
        entries.drain(..excess);
        Self {
            path: path.into(),
            entries,
            unreadable: None,
        }
    }

    /// The well-formed entries, oldest first.
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.entries
            .iter()
            .filter(|parsed| parsed.malformed.is_none())
            .map(|parsed| &parsed.entry)
    }

    /// Adds `entry` as the newest, replacing an entry of the same table and
    /// key and dropping malformed entries and the oldest past
    /// [`MAX_ENTRIES`].
    pub fn insert(&mut self, entry: Entry) {
        let key: Vec<(&str, String)> = entry
            .key
            .iter()
            .map(|(name, value)| (name.as_str(), value.clone()))
            .collect();
        self.entries.retain(|parsed| {
            parsed.malformed.is_none()
                && !(parsed.entry.table == entry.table && parsed.entry.same_key(&key))
        });
        self.entries.push(Parsed {
            line: 0,
            entry,
            malformed: None,
        });
        let excess = self.entries.len().saturating_sub(MAX_ENTRIES);
        self.entries.drain(..excess);
    }

    /// The file text of the well-formed entries.
    pub fn render(&self) -> String {
        let mut text = String::from("# symtn machine profile, written by symtn-calibrate\n");
        for entry in self.entries() {
            let _ = write!(
                text,
                "\n[entry]\ntable = {}\nmodel = {}\n",
                entry.table, entry.model
            );
            for (name, value) in &entry.key {
                let _ = writeln!(text, "key {name} = {value}");
            }
            for (name, value) in &entry.values {
                let _ = writeln!(text, "value {name} = {value}");
            }
        }
        text
    }

    /// Writes [`Self::render`] to `path` through a temporary file and a
    /// rename, so a concurrent reader sees the old file or the new one.
    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        if let Some(directory) = path.parent() {
            std::fs::create_dir_all(directory)?;
        }
        let temporary = path.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&temporary, self.render())?;
        std::fs::rename(&temporary, path).inspect_err(|_| {
            let _ = std::fs::remove_file(&temporary);
        })
    }

    /// The newest well-formed entry of `table` at `model` whose key is
    /// exactly `key`. `Err(None)` when the profile has no entry of `table`;
    /// `Err(Some(reason))` when it has some but none matches, or the file
    /// cannot be read.
    pub fn find(
        &self,
        table: &str,
        model: u32,
        key: &[(&str, String)],
    ) -> Result<&Entry, Option<String>> {
        if let Some(reason) = &self.unreadable {
            return Err(Some(reason.clone()));
        }
        let mut reasons = Vec::new();
        for parsed in self.entries.iter().rev() {
            if parsed.entry.table != table {
                continue;
            }
            match self.mismatch(parsed, model, key) {
                None => return Ok(&parsed.entry),
                Some(reason) => reasons.push(reason),
            }
        }
        Err((!reasons.is_empty()).then(|| reasons.join("; ")))
    }

    fn mismatch(&self, parsed: &Parsed, model: u32, key: &[(&str, String)]) -> Option<String> {
        let entry = &parsed.entry;
        let reason = if let Some(reason) = &parsed.malformed {
            reason.clone()
        } else if entry.model != model {
            format!("model version {} there, {model} here", entry.model)
        } else if let Some((name, value)) = key
            .iter()
            .find(|(name, value)| field(&entry.key, name) != Some(value.as_str()))
        {
            match field(&entry.key, name) {
                Some(there) => format!("`{name}` is `{there}` there, `{value}` here"),
                None => format!("no `{name}` (`{value}` here)"),
            }
        } else if let Some((name, _)) = entry
            .key
            .iter()
            .find(|(name, _)| !key.iter().any(|(known, _)| known == name))
        {
            format!("`{name}` is not a key of this table")
        } else {
            return None;
        };
        Some(format!("{}:{}: {reason}", self.path.display(), parsed.line))
    }

    fn status(&self) -> MachineProfileStatus {
        MachineProfileStatus::Profile {
            path: self.path.clone(),
        }
    }
}

/// The profile file: `$SYMTN_MACHINE_PROFILE` when set (`off`: none), else
/// `$XDG_CONFIG_HOME/symtn/machine-profile` (an absolute
/// `XDG_CONFIG_HOME`), else `$HOME/.config/symtn/machine-profile`; on
/// Windows `%APPDATA%\symtn\machine-profile`. `var` reads one environment
/// variable; an empty value counts as unset.
pub fn profile_path(var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let set = |name: &str| var(name).filter(|value| !value.is_empty());
    if let Some(path) = set(PROFILE_VAR) {
        return (path != "off").then(|| PathBuf::from(path));
    }
    let config = if cfg!(windows) {
        set("APPDATA").map(PathBuf::from)
    } else {
        set("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .or_else(|| set("HOME").map(|home| PathBuf::from(home).join(".config")))
    };
    config.map(|directory| directory.join("symtn").join("machine-profile"))
}

/// Runs `f` on the profile `engine` reads: the one
/// `set_machine_profile` (testing only) installed on it, else the process's.
pub fn with_profile<R>(engine: &mut dyn Engine, f: impl FnOnce(&MachineProfile) -> R) -> R {
    #[cfg(any(test, feature = "testing"))]
    if let Some(installed) = crate::engine_slot::checkout::<ProfileOverride>(engine) {
        let result = f(&installed.0);
        crate::engine_slot::checkin(engine, installed, |_| 0);
        return result;
    }
    #[cfg(not(any(test, feature = "testing")))]
    let _ = engine;
    f(MachineProfile::process())
}

/// A profile an engine reads in place of the process's.
#[cfg(any(test, feature = "testing"))]
struct ProfileOverride(MachineProfile);

/// Makes `engine` read `profile` in place of the process's machine profile
/// (`None`: the process's again), so a test never reads the user's file.
/// Set it before the engine's first call that reads a table: an engine
/// keeps what it resolved until its extension store is cleared.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub fn set_machine_profile(engine: &mut dyn Engine, profile: Option<MachineProfile>) {
    let _ = crate::engine_slot::checkout::<ProfileOverride>(engine);
    #[cfg(feature = "cuda")]
    let _ = crate::engine_slot::checkout::<SmallFactorProfile>(engine);
    if let Some(profile) = profile {
        crate::engine_slot::checkin(engine, ProfileOverride(profile), |_| 0);
    }
}

/// Where each machine-profile table `engine` reads comes from: the
/// movement table on a CPU engine the movement model prices (a working
/// engine of more than one thread under the `Auto` batch policy), and the twelve
/// small-factor tables (QR, EIGH, SVD in f32, f64, c32, c64) on a CUDA
/// engine. Empty on any other engine.
///
/// Resolves what the engine has not resolved yet (on a CUDA engine it reads
/// the device's identity), and measures nothing.
pub fn machine_profile_status(
    engine: &mut dyn Engine,
) -> Vec<(MachineProfileTable, MachineProfileStatus)> {
    #[cfg(feature = "tenferro")]
    if let Some(modeled) = tenferro_cpu::with_cpu_engine(engine, |cpu| {
        movement_modeled(cpu).then(|| cpu.num_threads())
    }) {
        let Some(threads) = modeled else {
            return Vec::new();
        };
        let status = with_profile(engine, |profile| movement_entry(profile, threads).0);
        return vec![(MachineProfileTable::Movement, status)];
    }
    #[cfg(feature = "cuda")]
    if let Some(rows) = crate::cuda_adapter::small_factor_profile_status(engine) {
        return rows;
    }
    let _ = engine;
    Vec::new()
}

/// The numbers of `text`, separated by whitespace.
fn numbers(text: &str) -> Result<Vec<f64>, String> {
    text.split_whitespace()
        .map(|word| {
            word.parse::<f64>()
                .map_err(|_| format!("`{word}` is not a number"))
        })
        .collect()
}

fn join(numbers: impl IntoIterator<Item = f64>) -> String {
    numbers
        .into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(feature = "tenferro")]
pub use tables::*;

#[cfg(feature = "tenferro")]
mod tables {
    use super::*;
    use crate::cost::CudaSmallFactorCosts;
    use crate::CudaSmallFactorOp;

    /// The index of `op` in [`SMALL_FACTOR_TABLES`].
    pub fn op_index(op: CudaSmallFactorOp) -> usize {
        match op {
            CudaSmallFactorOp::Qr => 0,
            CudaSmallFactorOp::Eigh => 1,
            CudaSmallFactorOp::Svd => 2,
        }
    }

    /// A GPU's identity: its name, compute capability, SM count, shared
    /// memory per SM and the driver's CUDA version. Why no cuSOLVER version:
    /// tenferro does not expose it, so a toolkit upgrade under one driver
    /// keeps the entry (the user reruns the calibration).
    pub fn gpu_key(
        name: &str,
        capability: (u32, u32),
        sms: usize,
        shared_per_sm: usize,
        driver: i32,
    ) -> Vec<(&'static str, String)> {
        vec![
            ("name", name.to_string()),
            ("capability", format!("{}.{}", capability.0, capability.1)),
            ("sms", sms.to_string()),
            ("shared_per_sm", shared_per_sm.to_string()),
            ("driver", driver.to_string()),
        ]
    }

    /// The small-factor tables of one device, `[op_index][slot]`: each
    /// slot's source and, from a matching entry, its constants.
    pub type SmallFactorTables = [[(MachineProfileStatus, Option<CudaSmallFactorCosts>); 4]; 3];

    /// A CUDA engine's resolved [`SmallFactorTables`], kept in its extension
    /// store.
    #[cfg(feature = "cuda")]
    pub(crate) struct SmallFactorProfile(pub(crate) SmallFactorTables);

    #[cfg(feature = "cuda")]
    impl SmallFactorProfile {
        pub(crate) fn retained_bytes(&self) -> usize {
            self.0
                .iter()
                .flatten()
                .map(|(status, _)| match status {
                    MachineProfileStatus::Profile { path } => path.capacity(),
                    MachineProfileStatus::Ignored { reason } => reason.capacity(),
                    _ => 0,
                })
                .sum()
        }
    }

    /// The small-factor tables of the device with identity `key`
    /// ([`gpu_key`]) from `profile`. A matching entry without a payload's
    /// value leaves that payload on the built-in table.
    pub fn small_factor_tables(
        profile: &MachineProfile,
        key: &[(&str, String)],
    ) -> SmallFactorTables {
        core::array::from_fn(|op| {
            let found = profile.find(SMALL_FACTOR_TABLES[op], SMALL_FACTOR_MODELS[op], key);
            core::array::from_fn(|slot| match &found {
                Ok(entry) => match entry.value(DTYPES[slot]).map(decode_small_factor) {
                    Some(Ok(costs)) => (profile.status(), Some(costs)),
                    Some(Err(reason)) => (
                        MachineProfileStatus::Ignored {
                            reason: format!("value {}: {reason}", DTYPES[slot]),
                        },
                        None,
                    ),
                    None => (MachineProfileStatus::BuiltIn, None),
                },
                Err(None) => (MachineProfileStatus::BuiltIn, None),
                Err(Some(reason)) => (
                    MachineProfileStatus::Ignored {
                        reason: reason.clone(),
                    },
                    None,
                ),
            })
        })
    }

    /// The most CTAs per SM an entry may price: the calibration fits
    /// 1..=8, and the route rule allocates per resident count.
    pub const MAX_CTAS_PER_SM: usize = 8;

    /// Whether the movement model prices `cpu`'s regions: a working engine
    /// of more than one thread under the `Auto` batch policy. Only such an
    /// engine reads the movement table.
    pub fn movement_modeled(cpu: &tenferro_cpu::CpuEngine) -> bool {
        !cpu.is_broken()
            && cpu.num_threads() > 1
            && cpu.batch_policy().strategy == tenferro_cpu::CpuBatchStrategy::Auto
    }

    /// The value of one payload's small-factor constants: the 13 fields in
    /// declaration order.
    pub fn small_factor_value(costs: &CudaSmallFactorCosts) -> String {
        join([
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
        ])
    }

    fn decode_small_factor(text: &str) -> Result<CudaSmallFactorCosts, String> {
        let values: [f64; 13] = numbers(text)?
            .try_into()
            .map_err(|values: Vec<f64>| format!("{} numbers, not 13", values.len()))?;
        if !values.iter().all(|value| value.is_finite()) {
            return Err("a price is not finite".to_string());
        }
        let ctas = values[5];
        if !(1.0..=MAX_CTAS_PER_SM as f64).contains(&ctas) || ctas.fract() != 0.0 {
            return Err(format!(
                "{ctas} CTAs per SM, not an integer in 1..={MAX_CTAS_PER_SM}"
            ));
        }
        let [launch_ns, job_ns, step_ns, task_ns, chunk_ns, _, block_ns, column_ns, flop_ns, sweeps, sweeps_per_doubling, tail_ns, rect_column_ns] =
            values;
        Ok(CudaSmallFactorCosts {
            launch_ns,
            job_ns,
            step_ns,
            task_ns,
            chunk_ns,
            ctas_per_sm: ctas as usize,
            block_ns,
            column_ns,
            flop_ns,
            sweeps,
            sweeps_per_doubling,
            tail_ns,
            rect_column_ns,
        })
    }

    /// The host's identity at a thread budget: its kernel class, its CPU
    /// brand (Linux `/proc/cpuinfo` `model name`; absent on Linux systems
    /// whose cpuinfo has no such line, as on most ARM ones, and elsewhere,
    /// where reading it needs a platform call symtn does not link), its
    /// logical CPU count and the budget. Thread pinning is not part of it:
    /// an entry measured under another pin strategy only prices widths less
    /// well.
    pub fn cpu_key(budget: usize) -> Vec<(&'static str, String)> {
        static HOST: OnceLock<(Option<String>, usize)> = OnceLock::new();
        let (brand, cpus) = HOST.get_or_init(|| {
            let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
            let fields = || {
                info.lines()
                    .filter_map(|line| line.split_once(':'))
                    .map(|(name, value)| (name.trim(), value.trim()))
            };
            let brand = fields()
                .find(|(name, _)| *name == "model name")
                .map(|(_, value)| value.to_string());
            let cpus = match fields().filter(|(name, _)| *name == "processor").count() {
                0 => std::thread::available_parallelism().map_or(1, usize::from),
                cpus => cpus,
            };
            (brand, cpus)
        });
        let host = tenferro_cpu::threadteam::HostClass::detect().name();
        let mut key = vec![("host", host.to_string())];
        key.extend(brand.clone().map(|brand| ("brand", brand)));
        key.push(("cpus", cpus.to_string()));
        key.push(("budget", budget.to_string()));
        key
    }

    /// The stored movement constants of one budget `p`: per inner stride
    /// (contiguous, strided) the setup `a`, the per-run and per-element
    /// prices at the online working sets, then the bandwidth, `D_item` and
    /// `D_plan` rows over widths `0..=p` and the bandwidth's working set.
    #[derive(Clone, Debug, PartialEq)]
    pub struct MovementEntry {
        pub a: [f64; 2],
        pub run: [[f64; 3]; 2],
        pub element: [[f64; 3]; 2],
        pub bandwidth: Vec<f64>,
        pub bandwidth_bytes: f64,
        pub item_dispatch: Vec<f64>,
        pub plan_dispatch: Vec<f64>,
    }

    impl MovementEntry {
        /// The entry's value fields.
        pub fn values(&self) -> Vec<(String, String)> {
            let fields = [
                ("a", join(self.a)),
                ("run", join(self.run.into_iter().flatten())),
                ("element", join(self.element.into_iter().flatten())),
                ("bandwidth", join(self.bandwidth.iter().copied())),
                ("bandwidth_bytes", self.bandwidth_bytes.to_string()),
                ("item_dispatch", join(self.item_dispatch.iter().copied())),
                ("plan_dispatch", join(self.plan_dispatch.iter().copied())),
            ];
            fields
                .into_iter()
                .map(|(name, value)| (name.to_string(), value))
                .collect()
        }

        /// The physical row checks of the online fit (`a >= 0`, `r >= 0`,
        /// `e > 0`, all finite), rows of `budget + 1` widths, prices that
        /// are not negative (NaN: unmeasured) and positive bandwidths.
        fn decode(entry: &Entry, budget: usize) -> Result<Self, String> {
            let read = |name: &str, len: usize| -> Result<Vec<f64>, String> {
                let values = numbers(
                    entry
                        .value(name)
                        .ok_or_else(|| format!("no value `{name}`"))?,
                )?;
                if values.len() != len {
                    return Err(format!(
                        "value `{name}` has {} numbers, not {len}",
                        values.len()
                    ));
                }
                Ok(values)
            };
            let check = |name: &str, values: &[f64], ok: fn(f64) -> bool| {
                if values.iter().all(|&value| ok(value)) {
                    Ok(())
                } else {
                    Err(format!("value `{name}` is out of range"))
                }
            };
            let pairs = |values: Vec<f64>| -> [[f64; 3]; 2] {
                core::array::from_fn(|inner| core::array::from_fn(|i| values[3 * inner + i]))
            };
            let a = read("a", 2)?;
            check("a", &a, |x| x.is_finite() && x >= 0.0)?;
            let run = read("run", 6)?;
            check("run", &run, |x| x.is_finite() && x >= 0.0)?;
            let element = read("element", 6)?;
            check("element", &element, |x| x.is_finite() && x > 0.0)?;
            let bandwidth = read("bandwidth", budget + 1)?;
            check("bandwidth", &bandwidth, |x| x > 0.0)?;
            let bandwidth_bytes = read("bandwidth_bytes", 1)?[0];
            check("bandwidth_bytes", &[bandwidth_bytes], |x| x > 0.0)?;
            let item_dispatch = read("item_dispatch", budget + 1)?;
            check("item_dispatch", &item_dispatch, |x| x.is_nan() || x >= 0.0)?;
            let plan_dispatch = read("plan_dispatch", budget + 1)?;
            check("plan_dispatch", &plan_dispatch, |x| x.is_nan() || x >= 0.0)?;
            Ok(Self {
                a: [a[0], a[1]],
                run: pairs(run),
                element: pairs(element),
                bandwidth,
                bandwidth_bytes,
                item_dispatch,
                plan_dispatch,
            })
        }
    }

    /// The movement table of this host at `budget` from `profile`: its
    /// source and, from a matching entry, its constants.
    pub fn movement_entry(
        profile: &MachineProfile,
        budget: usize,
    ) -> (MachineProfileStatus, Option<MovementEntry>) {
        let ignored = |reason| (MachineProfileStatus::Ignored { reason }, None);
        match profile.find(MOVEMENT_TABLE, MOVEMENT_MODEL, &cpu_key(budget)) {
            Ok(entry) => match MovementEntry::decode(entry, budget) {
                Ok(constants) => (profile.status(), Some(constants)),
                Err(reason) => ignored(reason),
            },
            Err(None) => (MachineProfileStatus::Online, None),
            Err(Some(reason)) => ignored(reason),
        }
    }
}

#[cfg(test)]
mod tests;
