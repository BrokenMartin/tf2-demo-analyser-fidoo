//! Learned tickbase manipulation detection (`fidoo/ml_tickbase`). See `docs/ml_tickbase.md`.
//!
//! Detects tickbase manipulation exploits (Warp/Dash movement bursts, Active & Passive Tick
//! Charging, and Doubletap rapid firing) while distinguishing cheaters from genuinely lagging
//! legitimate players and pure fakelag.
//!
//! Evaluates three candidate event streams (Warp bursts, Charge freezes, Doubletap shot bursts)
//! with embedded per-event LightGBM models (`warp`, `charge`, `dt`), aggregates per-player
//! distributions, multi-scale unpaid distance surpluses, cluster/periodicity/combat-timing
//! statistics, and lag-contrast metrics across the whole demo, and scores the player with an
//! embedded player LightGBM model (`unit`) stored in `assets/ml_tickbase_model.json`.
//!
//! `examples/dump_ml_tickbase_features.rs` dumps the features for model training and exploration.
//!
//! Nearly every update of a player is a tick or two of time and movement after the previous one. Those
//! take the short way through `on_tick` (`Track::regular_update`); anything else, or an open warp or
//! charge candidate, goes through `Track::irregular_update`.

use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gameevent_gen::GameEvent;
use tf_demo_parser::demo::message::gameevent::GameEventMessage;
use tf_demo_parser::demo::message::packetentities::{EntityId, UpdateType};
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Class, Player, PlayerState};
use crate::fast::entities::MAX_ENTITIES;
use crate::fast::{
    BoosterJson, ClassMap, Compare, Entity, Forest, Frame, PropCodes, PropInterest, PropPattern, PropValue, TempFrame,
    NO_PID,
};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{handle_to_entid, resolve_recorder_sid, FxHashMap};

const ALGORITHM_NAME: &str = "fidoo/ml_tickbase";
const MAX_WARP_DIST_3D: f32 = 230.0;
const MOVEMENT_COND_GRACE_TICKS: u32 = 18;
const WARP_LOOKAHEAD_TICKS: u32 = 12;
const CHARGE_LOOKAHEAD_TICKS: u32 = 12;
const HISTORY_WINDOW_TICKS: u32 = 80;
const POST_COMBAT_WINDOW_TICKS: u32 = 200;
const MINIGUN_FIRING_STATE: i64 = 2;
const MINIGUN_EVENTS_PER_TICK: f32 = 1.2;
const MINIGUN_WINDOW_TICKS: u32 = 20;
/// Players aren't judged for this long after a spawn, resupply or teleport
const SPAWN_GRACE_TICKS: u32 = 60;
/// Shortest jump (2D, in one update) that counts as a possible warp
const MIN_WARP_STEP: f32 = 14.0;

const PROPS: &[PropPattern] = &[
    PropPattern::id("DT_TEFireBullets", "m_iPlayer"),
    PropPattern::id("DT_TEPlayerAnimEvent", "m_hPlayer"),
    PropPattern::id("DT_TEPlayerAnimEvent", "m_iEvent"),
    PropPattern::id("DT_BaseEntity", "m_ubInterpolationFrame"),
    PropPattern::id("DT_WeaponMinigun", "m_iWeaponState"),
    PropPattern::id("DT_BaseGrenade", "m_hThrower"),
    PropPattern::id("DT_BaseEntity", "m_hOwnerEntity"),
    PropPattern::id("DT_TFProjectile_Pipebomb", "m_iType"),
    PropPattern::id("DT_TFProjectile_Pipebomb", "m_bTouched"),
    PropPattern::id("DT_TFBaseRocket", "m_vecOrigin"),
    PropPattern::id("DT_TFWeaponBaseGrenadeProj", "m_vecOrigin"),
    PropPattern::id("DT_BaseEntity", "m_vecOrigin"),
    PropPattern::id("DT_TFBaseRocket", "m_iDeflected"),
    PropPattern::id("DT_TFWeaponBaseGrenadeProj", "m_iDeflected"),
];
const BULLETS_PLAYER: u8 = 1;
const ANIM_PLAYER: u8 = 2;
const ANIM_EVENT: u8 = 3;
const INTERP_FRAME: u8 = 4;
const MINIGUN_STATE: u8 = 5;
const THROWER: u8 = 6;
const OWNER: u8 = 7;
const PIPE_TYPE: u8 = 8;
const PIPE_TOUCHED: u8 = 9;
const ROCKET_ORIGIN: u8 = 10;
const GRENADE_ORIGIN: u8 = 11;
const BASE_ORIGIN: u8 = 12;
const ROCKET_DEFLECTED: u8 = 13;
const GRENADE_DEFLECTED: u8 = 14;

const FIRE_PROPS: &[PropPattern] = &[PROPS[0], PROPS[1], PROPS[2]];
const PLAYER_PROPS: &[PropPattern] = &[PROPS[3]];
const MINIGUN_PROPS: &[PropPattern] = &[PROPS[4]];
const PROJECTILE_PROPS: &[PropPattern] =
    &[PROPS[5], PROPS[6], PROPS[7], PROPS[8], PROPS[9], PROPS[10], PROPS[11], PROPS[12], PROPS[13]];

/// Server classes of the entities and temp entities the algorithm reads
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Kind {
    #[default]
    Other,
    Player,
    Minigun,
    Pipebomb,
    Projectile,
    FireBullets,
    AnimEvent,
}

impl Kind {
    fn new(class_name: &str) -> Self {
        match class_name {
            "CTFPlayer" => Kind::Player,
            "CTFMinigun" => Kind::Minigun,
            "CTFGrenadePipebombProjectile" => Kind::Pipebomb,
            "CTFProjectile_Rocket" | "CTFProjectile_Flare" | "CTFProjectile_Syringe" | "CTFProjectile_HealingBolt" => {
                Kind::Projectile
            }
            "CTEFireBullets" => Kind::FireBullets,
            "CTEPlayerAnimEvent" => Kind::AnimEvent,
            _ => Kind::Other,
        }
    }
}

/// Bits of conditions (TF_COND, from tf_shareddefs.h) in `cond`, `cond_ex`, `cond_ex2` and `cond_ex3`
const fn cond_bits(conds: &[u32]) -> [u32; 4] {
    let mut bits = [0; 4];
    let mut i = 0;
    while i < conds.len() {
        bits[(conds[i] / 32) as usize] |= 1 << (conds[i] % 32);
        i += 1;
    }
    bits
}

/// Conditions in which players move faster or further than their class allows
const MOVEMENT_CONDS: [u32; 4] = cond_bits(&[
    6,  // teleported
    7,  // taunting
    17, // shield charge
    53, 54, // Halloween bomb head, thriller
    75, 77, // tiny (infinite jumps), ghost (flight)
    80, 122, // parachute
    81, // blast jumping
    82, 83, 88, // kart
    91, 95, 96, // runes: haste, precision, agility
    97, 98, 99, 120, 121, // grappling hook
    115, // knocked into the air
    127, // rocket pack
]);

/// Halloween speed boost halves the refire interval (OnAddHalloweenSpeedBoost).
/// Haste, knockout, king and the king's buff also change fire rate.
const FIRERATE_CONDS: [u32; 4] = cond_bits(&[72, 91, 103, 109, 113]);

#[inline(always)]
fn has_cond(player: &Player, [cond, cond_ex, cond_ex2, cond_ex3]: [u32; 4]) -> bool {
    (player.cond & cond) | (player.cond_ex & cond_ex) | (player.cond_ex2 & cond_ex2) | (player.cond_ex3 & cond_ex3) != 0
}

const EMBEDDED_MODEL_JSON: &str = include_str!("../../../assets/ml_tickbase_model.json");
static MODEL: OnceLock<Option<Model>> = OnceLock::new();

#[derive(Deserialize)]
struct ModelJson {
    unit: BoosterJson,
    warp: BoosterJson,
    charge: BoosterJson,
    dt: BoosterJson,
}

struct Model {
    unit: Forest,
    warp: Forest,
    charge: Forest,
    dt: Forest,
}

impl Model {
    /// `None` when the features aren't the ones of this version.
    fn new(json: &str) -> Option<Self> {
        let model: ModelJson = serde_json::from_str(json).ok()?;
        let forest = |booster: &BoosterJson, names: Vec<String>| {
            (booster.features == names).then(|| Forest::new(&booster.trees, names.len(), Compare::F32))?
        };
        Some(Model {
            unit: forest(&model.unit, unit_feature_names())?,
            warp: forest(&model.warp, warp_feature_names())?,
            charge: forest(&model.charge, charge_feature_names())?,
            dt: forest(&model.dt, dt_feature_names())?,
        })
    }
}

fn model() -> Option<&'static Model> {
    MODEL.get_or_init(|| Model::new(EMBEDDED_MODEL_JSON)).as_ref()
}

pub const WARP_FEATURES: [&str; 30] = [
    "d2d_rel",
    "hu_per_sim_rel",
    "hu_per_srv_rel",
    "burst_ticks",
    "dsim",
    "dsrv",
    "sim_rollback",
    "offset_before",
    "offset_after",
    "offset_delta",
    "prev_hu_rel",
    "after_hu_rel",
    "spike_ratio",
    "surplus_20",
    "surplus_40",
    "surplus_60",
    "pre_freeze_ticks_12",
    "pre_freeze_ticks_30",
    "pre_freeze_explained",
    "pre_drift_frac_30",
    "pre_neg_offset_30",
    "post_drift_frac_12",
    "post_max_dsrv_12",
    "post_neg_offset_12",
    "rubberband_cos_1",
    "rubberband_cos_4",
    "bounce_count_30",
    "zero_offset_frac_12",
    "dz_ratio",
    "on_ground",
];

pub fn warp_feature_names() -> Vec<String> {
    WARP_FEATURES.iter().map(|s| s.to_string()).collect()
}

pub const CHARGE_FEATURES: [&str; 19] = [
    "frozen_ticks",
    "frozen_snaps",
    "dsim_snap",
    "snap_ratio",
    "clock_corrected",
    "correction_delay",
    "offset_before",
    "offset_after",
    "move_ratio",
    "resume_hu_rel",
    "v_before_rel",
    "v_after_rel",
    "max_after_hu_rel",
    "after_dist_ratio",
    "pre_drift_frac_30",
    "post_drift_frac_12",
    "post_max_dsrv_12",
    "pre_isolated_ticks",
    "others_frozen_frac",
];

pub fn charge_feature_names() -> Vec<String> {
    CHARGE_FEATURES.iter().map(|s| s.to_string()).collect()
}

pub const DT_FEATURES: [&str; 14] = [
    "deficit_ticks",
    "deficit_ratio",
    "effective_gap",
    "srv_gap",
    "sim_gap",
    "same_tick",
    "sim_rollback_at_shot",
    "max_sim_step_30",
    "lag_excuse_ratio",
    "pre_drift_frac_20",
    "pre_max_dsrv_10",
    "offset_at_shot",
    "is_projectile",
    "is_minigun",
];

pub fn dt_feature_names() -> Vec<String> {
    DT_FEATURES.iter().map(|s| s.to_string()).collect()
}

pub const UNIT_FEATURES: [&str; 56] = [
    // Warp (14)
    "warp_es_max",
    "warp_es_top3",
    "warp_es_p90",
    "warp_es_med",
    "warp_hi_count",
    "warp_hi_rate",
    "warp_clean_count",
    "warp_clean_rate",
    "warp_rollback_count",
    "warp_surplus40_max",
    "warp_surplus40_top3",
    "warp_surplus60_max",
    "warp_spike_max",
    "warp_d2d_rel_max",
    // Charge (13)
    "charge_es_max",
    "charge_es_top3",
    "charge_es_p90",
    "charge_hi_count",
    "charge_clean_count",
    "charge_clean_rate",
    "charge_cluster_max",
    "charge_cluster_len",
    "charge_cluster_in_20_25",
    "charge_cluster_conc",
    "charge_periodic_frac",
    "charge_post_combat_ratio",
    "charge_post_combat_diff",
    // Passive recharge (3)
    "passive_snap_count",
    "passive_snap_rate",
    "passive_snap_clean_ratio",
    // Doubletap (8)
    "dt_es_max",
    "dt_es_top3",
    "dt_hi_count",
    "dt_clean_count",
    "dt_clean_rate",
    "dt_max_deficit",
    "dt_episodes",
    "dt_same_tick_clean",
    // Cross-signal coupling (3)
    "active_signal_types",
    "charge_warp_coupled",
    "charge_warp_couple_frac",
    // Lag contrast & suppression (7)
    "clean_to_lag_ratio",
    "lag_catchup_rate",
    "long_freeze_frac",
    "freeze_len_entropy",
    "bg_drift_rate",
    "bg_neg_offset_rate",
    "bg_bounce_rate",
    // Diagnostic-only (8, excluded from model in Python)
    "observed_ticks",
    "single_step_share",
    "ping_med",
    "n_warp_raw",
    "n_charge_raw",
    "n_dt_raw",
    "total_freezes",
    "has_candidates",
];

pub fn unit_feature_names() -> Vec<String> {
    UNIT_FEATURES.iter().map(|s| s.to_string()).collect()
}

#[derive(Clone, Debug)]
pub struct WarpRecord {
    pub demo_tick: u32,
    pub srv_tick: u32,
    pub player: u64,
    pub class_name: &'static str,
    pub weapon_name: String,
    pub is_clean: bool,
    pub score: f32,
    pub features: [f32; WARP_FEATURES.len()],
}

#[derive(Clone, Debug)]
pub struct ChargeRecord {
    pub demo_tick: u32,
    pub srv_tick: u32,
    pub player: u64,
    pub class_name: &'static str,
    pub weapon_name: String,
    pub frozen_ticks: i64,
    pub after_own_combat: bool,
    pub is_clean: bool,
    pub score: f32,
    pub features: [f32; CHARGE_FEATURES.len()],
}

#[derive(Clone, Debug)]
pub struct DtRecord {
    pub demo_tick: u32,
    pub srv_tick: u32,
    pub player: u64,
    pub class_name: &'static str,
    pub weapon_name: String,
    pub stream: &'static str,
    pub is_clean: bool,
    pub score: f32,
    pub features: [f32; DT_FEATURES.len()],
}

#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub player: u64,
    pub observed_ticks: u32,
    pub has_candidates: bool,
    pub score: f32,
    pub features: [f32; UNIT_FEATURES.len()],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FireStream {
    FireBullets,
    AnimAttack,
    Projectile,
}

#[derive(Clone, Copy, Debug)]
struct PendingShot {
    entity: EntityId,
    stream: FireStream,
    origin: Option<Vector>,
    proj_subtype: Option<i64>,
}

#[derive(Clone, Copy, Debug)]
struct ShotRecord {
    srv_tick: u32,
    sim_before: i64,
    sim_after: i64,
    dsrv_at_shot: u32,
    dsim_at_shot: i64,
    weapon_ent: EntityId,
    item_def: Option<u16>,
    pvs_updates_at_shot: u32,
    clean_history: bool,
}

/// One update of a player: how far he moved and how his clock advanced
#[derive(Clone, Copy, Debug, Default)]
struct HistEntry {
    srv: u32,
    dx: f32,
    dy: f32,
    d2d: f32,
    dsrv: u32,
    dsim: i32,
    offset: i32,
}

impl HistEntry {
    #[inline(always)]
    fn is_clock_drift(&self) -> bool {
        self.dsim as i64 != self.dsrv as i64 || self.dsim <= 0 || !(0..7).contains(&self.offset)
    }

    #[inline(always)]
    fn is_unit_tick(&self) -> bool {
        self.dsrv == 1 && self.dsim == 1
    }

    /// The movement reverses from one tick to the next (`next` is the later update).
    #[inline(always)]
    fn bounces_into(&self, next: &HistEntry) -> bool {
        next.srv.saturating_sub(self.srv) == 1
            && self.is_unit_tick()
            && next.is_unit_tick()
            && is_impossible_tick_bounce(self, next)
    }
}

#[inline(always)]
fn is_impossible_tick_bounce(prev: &HistEntry, next: &HistEntry) -> bool {
    if prev.d2d < 2.0 || next.d2d < 2.0 {
        return false;
    }
    let dot = prev.dx * next.dx + prev.dy * next.dy;
    dot < 0.0 && dot / (prev.d2d * next.d2d) < -0.70
}

/// Clock differences are compared with small numbers only.
#[inline(always)]
fn clamp_i32(value: i64) -> i32 {
    value.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// A `HistEntry` in a quarter of a cache line
#[derive(Clone, Copy, Debug, Default)]
#[repr(align(16))]
struct PackedEntry {
    dx: f32,
    dy: f32,
    /// Low bits of the server tick
    srv: u16,
    /// LONG_GAP: the entry is `History::long`
    dsrv: u16,
    /// Both are only compared with `dsrv` and small numbers
    dsim: i16,
    offset: i16,
}

const LONG_GAP: u16 = i16::MAX as u16;

#[inline(always)]
fn clamp_i16(value: i32) -> i16 {
    value.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

/// The updates of the last HISTORY_WINDOW_TICKS server ticks before the newest one.
#[derive(Clone, Debug, Default)]
#[repr(C)]
struct History {
    /// Entry n is at n % len, the length is a power of two
    ring: Box<[PackedEntry]>,
    /// The entries are first..end, none is more than HISTORY_WINDOW_TICKS older than the next one. The
    /// oldest ones may be out of the window or overwritten.
    first: u32,
    end: u32,
    newest_srv: u32,
    /// The entry after a gap of at least LONG_GAP ticks, which is the first one of the window
    long: HistEntry,
}

impl History {
    #[inline(always)]
    fn clear(&mut self) {
        self.first = self.end;
    }

    #[inline(always)]
    fn push(&mut self, entry: HistEntry) {
        if entry.srv.saturating_sub(self.newest_srv) > HISTORY_WINDOW_TICKS {
            self.clear();
        }
        self.newest_srv = entry.srv;
        let packed = PackedEntry {
            dx: entry.dx,
            dy: entry.dy,
            srv: entry.srv as u16,
            dsrv: entry.dsrv.min(LONG_GAP as u32) as u16,
            dsim: clamp_i16(entry.dsim),
            offset: clamp_i16(entry.offset),
        };
        if packed.dsrv == LONG_GAP {
            self.long = entry;
        }
        if self.end - self.first >= self.ring.len() as u32 {
            let oldest = self.ring.get(self.end as usize & self.ring.len().wrapping_sub(1));
            if oldest.map_or(true, |oldest| packed.srv.wrapping_sub(oldest.srv) <= HISTORY_WINDOW_TICKS as u16) {
                self.grow();
            }
        }
        let mask = self.ring.len() - 1;
        self.ring[self.end as usize & mask] = packed;
        self.end += 1;
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let mut ring = vec![PackedEntry::default(); (self.ring.len() * 2).max(128)].into_boxed_slice();
        self.first = self.first.max(self.end.saturating_sub(self.ring.len() as u32));
        for n in self.first..self.end {
            ring[n as usize & (ring.len() - 1)] = self.ring[n as usize & (self.ring.len() - 1)];
        }
        self.ring = ring;
    }

    #[inline(always)]
    fn unpack(&self, packed: &PackedEntry) -> HistEntry {
        if packed.dsrv == LONG_GAP {
            return self.long;
        }
        let &PackedEntry { dx, dy, .. } = packed;
        HistEntry {
            srv: self.newest_srv - u32::from((self.newest_srv as u16).wrapping_sub(packed.srv)),
            dx,
            dy,
            d2d: (dx * dx + dy * dy).sqrt(),
            dsrv: packed.dsrv.into(),
            dsim: packed.dsim.into(),
            offset: packed.offset.into(),
        }
    }

    #[inline(always)]
    fn newest(&self) -> Option<HistEntry> {
        if self.first == self.end {
            return None;
        }
        let newest = self.ring.get((self.end as usize).wrapping_sub(1) & self.ring.len().wrapping_sub(1));
        newest.map(|packed| self.unpack(packed))
    }

    /// Newest first
    #[inline(always)]
    fn iter(&self) -> impl Iterator<Item = HistEntry> + '_ {
        let mask = self.ring.len().wrapping_sub(1);
        let first = self.first.max(self.end.saturating_sub(self.ring.len() as u32));
        (first..self.end)
            .rev()
            .filter_map(move |n| self.ring.get(n as usize & mask))
            .map(|packed| self.unpack(packed))
            .take_while(|h| self.newest_srv - h.srv <= HISTORY_WINDOW_TICKS)
    }
}

#[derive(Clone, Debug)]
struct PendingWarp {
    demo_tick: u32,
    start_srv: u32,
    end_srv: u32,
    end_pos: Vector,
    total_d2d: f32,
    total_dz_abs: f32,
    jump_dx: f32,
    jump_dy: f32,
    total_dsrv: u32,
    total_dsim: i64,
    burst_ticks: u32,
    sim_rollback: bool,
    offset_before: i64,
    offset_after: i64,
    prev_hu_per_tick: f32,
    baseline_hu: f32,
    class_base_hu: f32,
    class_name: &'static str,
    weapon_name: String,
    on_ground: bool,
    min_after_hu: f32,
    after_samples: u32,
    after_bounce_samples: u32,
    last_after: HistEntry,
    rubberband_cos_1: f32,
    rubberband_cos_4: f32,
    ticks_waited: u32,
}

#[derive(Clone, Debug)]
struct PendingCharge {
    demo_tick: u32,
    start_srv: u32,
    dsrv: u32,
    dsim_snap: i64,
    frozen_snaps: u32,
    offset_before: i64,
    offset_after: i64,
    fell_behind: bool,
    clock_corrected: bool,
    correction_delay: i64,
    d2d_resume: f32,
    prev_avg_hu: f32,
    class_base_hu: f32,
    pre_drift_frac_30: f32,
    pre_isolated_ticks: f32,
    others_frozen_frac: f32,
    after_own_combat: bool,
    max_after_hu_per_sim: f32,
    total_after_dist: f32,
    after_drift_samples: u32,
    after_samples: u32,
    after_max_dsrv: u32,
    ticks_waited: u32,
    class_name: &'static str,
    weapon_name: String,
}

/// The current tick
#[derive(Clone, Copy)]
struct Now {
    demo: u32,
    srv: u32,
    /// Server ticks since the previous one
    srv_step: u32,
}

/// What changed for a player since his previous update
struct Step<'s> {
    player: &'s Player,
    weapon_name: &'s str,
    sim: i64,
    /// Simulation tick - server tick
    offset: i64,
    dx: f32,
    dy: f32,
    dz: f32,
    d2d: f32,
    /// Server ticks since the previous update, at least 1
    dsrv: u32,
    dsim: i64,
}

impl Step<'_> {
    #[inline(always)]
    fn entry(&self, srv: u32) -> HistEntry {
        HistEntry {
            srv,
            dx: self.dx,
            dy: self.dy,
            d2d: self.d2d,
            dsrv: self.dsrv,
            dsim: clamp_i32(self.dsim),
            offset: clamp_i32(self.offset),
        }
    }
}

/// A player in sight at the start of the tick
#[derive(Clone, Copy)]
struct Seen {
    pid: u16,
    last_srv: u32,
    enter_srv: u32,
}

#[derive(Clone, Default)]
#[repr(C, align(64))]
struct Track {
    // Read every tick
    /// Simulation tick, server tick, demo tick and position of the last update
    last_sim: i64,
    last_pos: Vector,
    last_srv: u32,
    last_demo: u32,
    last_snap_srv: u32,
    frozen_snaps: u32,
    /// Demo tick of the last spawn, resupply or teleport
    guard_tick: u32,
    last_movement_cond_tick: u32,
    last_health: u16,
    last_class: Class,
    initialized: bool,
    /// There is a pending warp or charge
    pending: bool,
    pvs_updates: u32,
    /// Movement of the last update if it was one tick of time, otherwise 0
    last_unit_move: (f32, f32),

    /// Server tick of the first sample since the player came in sight
    pvs_enter_srv: u32,
    history: History,
    /// Speed (HU per tick) of the last four regular updates, the newest at (recent_count - 1) % 4
    recent_hu_per_tick: [f32; 4],
    recent_count: u32,
    // Whole-demo per-player accumulators (preserved across PVS exits / respawns)
    observed_srv_ticks: u32,
    post_combat_alive_ticks: u32,
    update_count: u32,
    single_step_updates: u32,
    lag_catchup_bursts: u32,
    bg_drift_updates: u32,
    bg_neg_offset_updates: u32,
    bg_bounces: u32,
    last_combat_srv: Option<u32>,

    last_solo_freeze_srv: Option<u32>,
    last_spawn: u32,
    last_teleport: u32,
    sid: u64,
    pings: Vec<u16>,
    pending_warp: Option<PendingWarp>,
    pending_charge: Option<PendingCharge>,
    last_fire_bullets: Option<ShotRecord>,
    last_anim_attack: Option<ShotRecord>,
    last_projectile: Option<ShotRecord>,
    /// Bullet events of every minigun entity: (server tick, count)
    deliveries: Vec<(EntityId, VecDeque<(u32, u32)>)>,
    freeze_lengths: Vec<u16>,
    passive_snaps: u32,
    passive_snap_events: Vec<(u32, &'static str, String)>,
    warps: Vec<WarpRecord>,
    charges: Vec<ChargeRecord>,
    dts: Vec<DtRecord>,
}

impl Track {
    /// The player went out of sight, died, spawned or jumped: candidates end here and the next
    /// sample starts over.
    fn reset(&mut self) {
        self.finalize_pending();
        self.initialized = false;
        self.pvs_updates = 0;
        self.pvs_enter_srv = 0;
        self.frozen_snaps = 0;
        self.recent_count = 0;
        self.history.clear();
        self.last_fire_bullets = None;
        self.last_anim_attack = None;
        self.last_projectile = None;
        self.deliveries.clear();
    }

    fn finalize_pending(&mut self) {
        if self.pending {
            if let Some(pw) = self.pending_warp.take() {
                self.finalize_warp(pw);
            }
            if let Some(pc) = self.pending_charge.take() {
                self.finalize_charge(pc);
            }
            self.pending = false;
        }
    }

    /// The first sample after a reset.
    fn restart(&mut self, sid: u64, player: &Player, sim: i64, now: Now) {
        self.reset();
        self.sid = sid;
        self.initialized = true;
        self.pvs_updates = 1;
        self.pvs_enter_srv = now.srv;
        self.last_class = player.class;
        self.last_health = player.health;
        self.last_srv = now.srv;
        self.last_snap_srv = now.srv;
        self.last_demo = now.demo;
        self.last_sim = sim;
        self.last_pos = player.position;
        self.last_unit_move = (0.0, 0.0);
    }

    /// The movement reverses from the last update to this one, see `HistEntry::bounces_into`.
    #[inline(always)]
    fn bounced(&self, entry: &HistEntry) -> bool {
        let (dx, dy) = self.last_unit_move;
        // Most of the time the player just goes on
        if dx * entry.dx + dy * entry.dy >= 0.0 {
            return false;
        }
        let last = HistEntry { srv: self.last_srv, dx, dy, d2d: (dx * dx + dy * dy).sqrt(), dsrv: 1, dsim: 1, offset: 0 };
        last.bounces_into(entry)
    }

    #[inline(always)]
    fn updated(&mut self, step: &Step, now: Now) {
        self.last_unit_move = if step.dsrv == 1 && step.dsim == 1 { (step.dx, step.dy) } else { (0.0, 0.0) };
        self.pvs_updates = self.pvs_updates.saturating_add(1);
        self.last_srv = now.srv;
        self.last_snap_srv = now.srv;
        self.last_demo = now.demo;
        self.last_sim = step.sim;
        self.last_pos = step.player.position;
        self.frozen_snaps = 0;
    }

    fn avg_recent_hu(&self) -> f32 {
        let count = self.recent_count.min(4);
        if count == 0 {
            return 0.0;
        }
        // Added up from the oldest to the newest
        let oldest = self.recent_count - count;
        let sum: f32 = (oldest..self.recent_count).map(|n| self.recent_hu_per_tick[n as usize % 4]).sum();
        sum / count as f32
    }

    fn max_recent_hu(&self) -> f32 {
        self.recent_hu_per_tick[..self.recent_count.min(4) as usize].iter().copied().fold(0.0_f32, f32::max)
    }

    #[inline(always)]
    fn push_recent_hu(&mut self, hu: f32) {
        self.recent_hu_per_tick[self.recent_count as usize % 4] = hu;
        self.recent_count += 1;
    }

    fn drift_stats(&self, start_srv: u32, end_srv: u32) -> (f32, f32, u32) {
        let mut total = 0u32;
        let mut drift = 0u32;
        let mut neg = 0u32;
        let mut max_dsrv = 0u32;
        for h in self.history.iter() {
            if h.srv > end_srv {
                continue;
            }
            if h.srv < start_srv {
                break;
            }
            total += 1;
            if h.is_clock_drift() {
                drift += 1;
            }
            if h.offset < 0 {
                neg += 1;
            }
            max_dsrv = max_dsrv.max(h.dsrv);
        }
        if total == 0 {
            (0.0, 0.0, max_dsrv)
        } else {
            (drift as f32 / total as f32, neg as f32 / total as f32, max_dsrv)
        }
    }

    fn zero_offset_frac(&self, start_srv: u32, end_srv: u32) -> f32 {
        let mut total = 0u32;
        let mut zeros = 0u32;
        for h in self.history.iter() {
            if h.srv > end_srv {
                continue;
            }
            if h.srv < start_srv {
                break;
            }
            total += 1;
            if h.offset == 0 {
                zeros += 1;
            }
        }
        if total == 0 {
            0.0
        } else {
            zeros as f32 / total as f32
        }
    }

    fn impossible_bounces_in(&self, start_srv: u32, end_srv: u32) -> u32 {
        let mut bounces = 0u32;
        let mut next_entry: Option<HistEntry> = None;
        for h in self.history.iter() {
            if h.srv > end_srv {
                continue;
            }
            if h.srv < start_srv {
                break;
            }
            if next_entry.is_some_and(|next| h.bounces_into(&next)) {
                bounces += 1;
            }
            next_entry = Some(h);
        }
        bounces
    }

    fn pre_freeze_stats(&self, warp_start_srv: u32, window: u32, est_hu: f32, burst_d2d: f32) -> (f32, f32) {
        let start = warp_start_srv.saturating_sub(window);
        let mut freeze_ticks = 0u32;
        let mut stalled_dist = 0.0f32;
        for h in self.history.iter() {
            if h.srv >= warp_start_srv {
                continue;
            }
            if h.srv < start {
                break;
            }
            if h.dsrv >= 4 {
                freeze_ticks += h.dsrv.saturating_sub(1);
                let expected = h.dsrv as f32 * est_hu;
                stalled_dist += (expected - h.d2d).max(0.0);
            }
        }
        (freeze_ticks as f32, stalled_dist / burst_d2d.max(1.0))
    }

    fn surplus_over(&self, win_start: u32, win_end: u32, min_span: u32, baseline_hu: f32, class_base_hu: f32) -> f32 {
        let mut sum_d2d = 0.0f32;
        let mut oldest_srv: Option<u32> = None;
        let mut newest_srv: Option<u32> = None;
        for h in self.history.iter() {
            if h.srv > win_end {
                continue;
            }
            if h.srv < win_start {
                break;
            }
            sum_d2d += h.d2d;
            oldest_srv = Some(h.srv);
            if newest_srv.is_none() {
                newest_srv = Some(h.srv);
            }
        }
        let (Some(old), Some(new)) = (oldest_srv, newest_srv) else {
            return f32::NAN;
        };
        let span = new.saturating_sub(old);
        if span < min_span {
            return f32::NAN;
        }
        (sum_d2d - baseline_hu * span as f32) / class_base_hu.max(1.0)
    }

    /// Largest step of the simulation tick between two samples of the last 30 ticks.
    fn max_sim_step_30(&self, srv: u32) -> i64 {
        let in_window = |t: u32| srv.saturating_sub(t) <= 30;
        let mut best = 0i64;
        let mut entries = self.history.iter().peekable();
        while let Some(h) = entries.next() {
            if !in_window(h.srv) {
                break;
            }
            // The step leads from the previous sample, for the first update that is the one of `restart`
            let previous = entries.peek().map_or(self.pvs_enter_srv, |previous| previous.srv);
            if in_window(previous) && h.dsim < 100 {
                best = best.max(h.dsim as i64);
            }
        }
        best
    }

    fn had_recent_lag_event(&self, curr_srv: u32, window: u32) -> bool {
        self.history
            .iter()
            .take_while(|h| curr_srv.saturating_sub(h.srv) <= window)
            .any(|h| h.dsrv >= 4 || h.dsim >= 5 || h.dsim < 0 || h.offset < 0)
    }

    fn had_recent_passive_lag_event(&self, curr_srv: u32, window: u32) -> bool {
        self.history
            .iter()
            .take_while(|h| curr_srv.saturating_sub(h.srv) <= window)
            .any(|h| h.dsrv >= 4 || h.dsim >= 5 || h.dsim < 0 || h.offset < -2)
    }

    fn had_recent_dt_lag_event(&self, curr_srv: u32, window: u32) -> bool {
        self.history
            .iter()
            .take_while(|h| curr_srv.saturating_sub(h.srv) <= window)
            .any(|h| h.dsrv >= 4 || h.dsim >= 5 || h.offset < 0)
    }

    /// Nothing changed since the last update: the player's clock stands still.
    #[inline(always)]
    fn no_update(&mut self, now: Now) {
        if now.srv > self.last_snap_srv {
            self.frozen_snaps = self.frozen_snaps.saturating_add(1);
        }
        if self.pending {
            if let Some(mut pw) = self.pending_warp.take() {
                pw.ticks_waited += now.srv_step;
                if pw.ticks_waited >= WARP_LOOKAHEAD_TICKS {
                    self.finalize_warp(pw);
                } else {
                    self.pending_warp = Some(pw);
                }
            }
            if let Some(mut pc) = self.pending_charge.take() {
                pc.ticks_waited += now.srv_step;
                if pc.ticks_waited >= CHARGE_LOOKAHEAD_TICKS {
                    self.finalize_charge(pc);
                } else {
                    self.pending_charge = Some(pc);
                }
            }
            self.pending = self.pending_warp.is_some() || self.pending_charge.is_some();
        }
        self.last_snap_srv = now.srv;
    }

    /// Up to three ticks of time, less than MIN_WARP_STEP of movement and no pending candidate. The same
    /// as `irregular_update` without everything that can't happen then.
    #[inline(always)]
    fn regular_update(&mut self, step: &Step, now: Now) {
        let entry = step.entry(now.srv);
        self.update_count += 1;
        self.single_step_updates += u32::from(entry.is_unit_tick());
        self.bg_drift_updates += u32::from(entry.is_clock_drift());
        self.bg_neg_offset_updates += u32::from(entry.offset < 0);
        if self.bounced(&entry) {
            self.bg_bounces += 1;
        }
        let sim_ticks = step.dsim as f32;
        let hu_per_sim = step.d2d / sim_ticks;
        if hu_per_sim >= class_base_hu(step.player.class) * 2.2
            && step.d2d >= 3.0 * sim_ticks
            && self.had_recent_lag_event(now.srv, 8)
        {
            self.lag_catchup_bursts += 1;
        }
        self.history.push(entry);
        self.push_recent_hu(hu_per_sim);
        self.updated(step, now);
    }

    /// Any update. False when a warp candidate was completed by it; shots of this tick aren't
    /// looked at then.
    #[inline(never)]
    fn irregular_update(&mut self, step: &Step, now: Now, pid: u16, seen: &[Seen]) -> bool {
        let &Step { player, weapon_name, offset, dx, dy, dz, d2d, dsrv, dsim, .. } = step;
        let Now { demo, srv, srv_step } = now;
        let entry = step.entry(srv);
        let pos = player.position;
        let class_base_hu = class_base_hu(player.class);
        let in_movement_cond = self.last_movement_cond_tick > 0
            && srv.saturating_sub(self.last_movement_cond_tick) <= MOVEMENT_COND_GRACE_TICKS;
        let frozen_snaps = self.frozen_snaps;
        let prev_offset = self.last_sim - self.last_srv as i64;
        let doff = offset - prev_offset;
        let prev_avg_hu = self.avg_recent_hu();
        let prev_max_hu = self.max_recent_hu();

        let hu_per_sim = d2d / dsim.max(1) as f32;
        let hu_per_srv = d2d / dsrv as f32;

        // Update whole-demo baseline network counters
        self.update_count += 1;
        if entry.is_unit_tick() {
            self.single_step_updates += 1;
        }
        if entry.is_clock_drift() {
            self.bg_drift_updates += 1;
        }
        if offset < 0 {
            self.bg_neg_offset_updates += 1;
        }
        if self.bounced(&entry) {
            self.bg_bounces += 1;
        }

        // Track freezes and distance-conserving lag catch-ups
        let freeze_len = dsrv.saturating_sub(1);
        let mut others_frozen_frac = 0.0f32;
        if freeze_len >= 4 {
            let freeze_start = self.last_srv;
            let mut tracked_others = 0usize;
            let mut frozen_others = 0usize;
            for other in seen {
                if other.pid != pid && other.enter_srv <= freeze_start {
                    tracked_others += 1;
                    if other.last_srv <= freeze_start + 1 {
                        frozen_others += 1;
                    }
                }
            }
            if tracked_others > 0 {
                others_frozen_frac = frozen_others as f32 / tracked_others as f32;
            }
            if others_frozen_frac < 0.25 && freeze_len <= 120 {
                self.freeze_lengths.push(freeze_len as u16);
            }
        }

        // Distance-conserving lag catchup / fakelag burst counter
        if dsrv >= 4 && prev_avg_hu >= 1.2 {
            let expected = prev_avg_hu * dsrv as f32;
            if d2d / expected >= 0.55 {
                self.lag_catchup_bursts += 1;
            }
        } else if (hu_per_sim >= class_base_hu * 2.2 || dsim >= 5)
            && self.had_recent_lag_event(srv, 8)
            && d2d >= 3.0 * dsim.max(1) as f32
        {
            self.lag_catchup_bursts += 1;
        }

        // Passive sawtooth recharge detection (drop 1 cmd periodically -> offset drifts <= 1 -> clock snap +4..+8 with ~1 tick of movement)
        if dsrv <= 2
            && (4..=8).contains(&dsim)
            && (2..=6).contains(&offset)
            && prev_offset <= 1
            && doff >= 3
            && d2d <= (prev_avg_hu * 1.8 + 2.0).max(12.0)
            && !in_movement_cond
            && self.passive_drop_steps(srv) >= 2
            && !self.had_recent_passive_lag_event(srv, 10)
        {
            self.passive_snaps += 1;
            if self.passive_snap_events.len() < 32 {
                self.passive_snap_events.push((demo, player.class_name(), weapon_name.to_string()));
            }
        }

        // 1) Update/merge or advance PendingWarp
        let is_warp_step = !in_movement_cond
            && self.pvs_updates >= 5
            && dsrv <= 4
            && dsim <= 8
            && d2d >= MIN_WARP_STEP
            && hu_per_sim >= (class_base_hu * 2.2).max(10.5)
            && hu_per_srv >= (class_base_hu * 1.8).max(9.0);

        let mut merged_into_warp = false;
        if let Some(mut pw) = self.pending_warp.take() {
            let gap_from_burst = srv.saturating_sub(pw.end_srv);
            let same_dir = (dx * pw.jump_dx + dy * pw.jump_dy) > 0.0;
            if is_warp_step && gap_from_burst <= 3 && same_dir && pw.after_samples == 0 {
                pw.end_srv = srv;
                pw.end_pos = pos;
                pw.total_d2d += d2d;
                pw.total_dz_abs += dz.abs();
                pw.jump_dx += dx;
                pw.jump_dy += dy;
                pw.total_dsrv += dsrv;
                pw.total_dsim += dsim;
                pw.burst_ticks += 1;
                pw.sim_rollback |= dsim <= 0;
                pw.offset_after = offset;
                pw.ticks_waited = 0;
                merged_into_warp = true;
            } else {
                pw.add_after(&entry, pos, hu_per_sim, srv_step);
                if pw.ticks_waited >= WARP_LOOKAHEAD_TICKS {
                    // The history has to include this update for surplus_40/post_drift
                    self.history.push(entry);
                    self.finalize_warp(pw);
                    if (1..=4).contains(&dsim) && dsrv <= 4 && hu_per_sim < 60.0 {
                        self.push_recent_hu(hu_per_sim);
                    }
                    self.updated(step, now);
                    self.pending = self.pending_charge.is_some();
                    return false;
                }
            }
            self.pending_warp = Some(pw);
        }

        // 2) Advance PendingCharge
        if let Some(mut pc) = self.pending_charge.take() {
            pc.ticks_waited += srv_step;
            pc.after_samples += 1;
            pc.total_after_dist += d2d;
            pc.max_after_hu_per_sim = pc.max_after_hu_per_sim.max(hu_per_sim);
            pc.after_max_dsrv = pc.after_max_dsrv.max(dsrv);

            let delayed_snap = !pc.clock_corrected
                && pc.fell_behind
                && pc.ticks_waited <= 2
                && dsim >= (pc.dsrv as i64 - 4).max(4)
                && (2..=6).contains(&offset)
                && d2d <= (pc.prev_avg_hu * 1.8 + 3.0).min(16.0);
            if delayed_snap {
                pc.clock_corrected = true;
                pc.correction_delay = pc.ticks_waited as i64;
                pc.dsim_snap += dsim;
                pc.offset_after = offset;
            } else if entry.is_clock_drift() {
                pc.after_drift_samples += 1;
            }

            if pc.ticks_waited >= CHARGE_LOOKAHEAD_TICKS {
                self.finalize_charge(pc);
            } else {
                self.pending_charge = Some(pc);
            }
        }

        // 3) Check new Warp candidate
        if !merged_into_warp && is_warp_step && self.pending_warp.is_none() {
            let baseline_hu = prev_max_hu.max(prev_avg_hu).max(class_base_hu);
            self.pending_warp = Some(PendingWarp {
                demo_tick: demo,
                start_srv: srv,
                end_srv: srv,
                end_pos: pos,
                total_d2d: d2d,
                total_dz_abs: dz.abs(),
                jump_dx: dx,
                jump_dy: dy,
                total_dsrv: dsrv,
                total_dsim: dsim,
                burst_ticks: 1,
                sim_rollback: dsim <= 0,
                offset_before: prev_offset,
                offset_after: offset,
                prev_hu_per_tick: prev_max_hu.max(prev_avg_hu),
                baseline_hu,
                class_base_hu,
                class_name: player.class_name(),
                weapon_name: weapon_name.to_string(),
                on_ground: player.is_on_ground(),
                min_after_hu: f32::MAX,
                after_samples: 0,
                after_bounce_samples: 0,
                last_after: HistEntry::default(),
                rubberband_cos_1: 0.0,
                rubberband_cos_4: 0.0,
                ticks_waited: 0,
            });
        }

        // 4) Check new Charge candidate (loose recall gate: 6..=32 frozen ticks, low move ratio)
        if self.pending_charge.is_none()
            && self.pvs_updates >= 5
            && !in_movement_cond
            && demo.saturating_sub(self.last_demo) * 2 >= dsrv
            && (6..=32).contains(&freeze_len)
            && frozen_snaps >= 4
            && prev_offset <= 6
            && self.history.newest().map_or(1, |h| h.dsim) <= 5
        {
            let expected_dist = prev_avg_hu * dsrv as f32;
            let move_ratio = if expected_dist > 1.0 { d2d / expected_dist } else { 1.0 };
            let fell_behind = dsim <= 2 && doff <= -4 && offset <= 1;
            let immediate_corr = dsim >= (dsrv as i64 - 3).max(4) && (2..=6).contains(&offset);
            // The first packet after a recharge can carry a few choked commands, so allow up
            // to ~4 ticks of resume movement; move_ratio still rejects distance-conserving lag.
            if prev_avg_hu >= 1.0
                && prev_max_hu <= 11.0
                && move_ratio <= 0.50
                && d2d <= (prev_max_hu * 4.0 + 4.0).min(36.0)
                && (fell_behind || immediate_corr)
            {
                let freeze_start = self.last_srv;
                let (pre_drift_frac_30, _, _) =
                    self.drift_stats(freeze_start.saturating_sub(30), freeze_start.saturating_sub(1));
                let pre_isolated_ticks = self
                    .last_solo_freeze_srv
                    .map_or(200.0, |prev| freeze_start.saturating_sub(prev).min(200) as f32);
                if others_frozen_frac < 0.25 {
                    self.last_solo_freeze_srv = Some(srv);
                }
                let after_own_combat = self
                    .last_combat_srv
                    .is_some_and(|c| freeze_start >= c && freeze_start - c <= POST_COMBAT_WINDOW_TICKS);
                self.pending_charge = Some(PendingCharge {
                    demo_tick: demo,
                    start_srv: freeze_start,
                    dsrv,
                    dsim_snap: dsim,
                    frozen_snaps,
                    offset_before: prev_offset,
                    offset_after: offset,
                    fell_behind,
                    clock_corrected: immediate_corr,
                    correction_delay: if immediate_corr { 0 } else { -1 },
                    d2d_resume: d2d,
                    prev_avg_hu,
                    class_base_hu,
                    pre_drift_frac_30,
                    pre_isolated_ticks,
                    others_frozen_frac,
                    after_own_combat,
                    max_after_hu_per_sim: 0.0,
                    total_after_dist: 0.0,
                    after_drift_samples: 0,
                    after_samples: 0,
                    after_max_dsrv: 0,
                    ticks_waited: 0,
                    class_name: player.class_name(),
                    weapon_name: weapon_name.to_string(),
                });
            }
        } else if freeze_len >= 6 && others_frozen_frac < 0.25 {
            self.last_solo_freeze_srv = Some(srv);
        }

        // Update history & speed baseline
        self.history.push(entry);
        if (1..=4).contains(&dsim) && dsrv <= 4 && hu_per_sim < 60.0 {
            self.push_recent_hu(hu_per_sim);
        }
        self.updated(step, now);
        self.pending = self.pending_warp.is_some() || self.pending_charge.is_some();
        true
    }

    /// Updates of the last 30 ticks in which the clock fell behind by a command.
    fn passive_drop_steps(&self, srv: u32) -> usize {
        self.history
            .iter()
            .take_while(|h| srv.saturating_sub(h.srv) <= 30)
            .filter(|h| h.dsrv <= 2 && (h.dsim as i64) < h.dsrv as i64)
            .count()
    }

    fn finalize_warp(&mut self, pw: PendingWarp) {
        let eff_sim = pw.total_dsim.max(1) as f32;
        let eff_srv = pw.total_dsrv.max(1) as f32;
        let hu_per_sim = pw.total_d2d / eff_sim;
        let hu_per_srv = pw.total_d2d / eff_srv;
        let d2d_rel = pw.total_d2d / pw.class_base_hu;
        let hu_per_sim_rel = hu_per_sim / pw.class_base_hu;
        let hu_per_srv_rel = hu_per_srv / pw.class_base_hu;
        let prev_hu_rel = pw.prev_hu_per_tick / pw.class_base_hu;
        let after_hu = if pw.after_samples > 0 {
            pw.min_after_hu
        } else {
            f32::NAN
        };
        let after_hu_rel = if after_hu.is_nan() {
            f32::NAN
        } else {
            after_hu / pw.class_base_hu
        };
        let denom_speed = pw
            .prev_hu_per_tick
            .max(if after_hu.is_nan() { 0.0 } else { after_hu })
            .max(3.0);
        let spike_ratio = hu_per_sim / denom_speed;

        let surplus_20 = self.surplus_over(
            pw.end_srv.saturating_sub(8),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
            10,
            pw.baseline_hu,
            pw.class_base_hu,
        );
        let surplus_40 = self.surplus_over(
            pw.end_srv.saturating_sub(28),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
            18,
            pw.baseline_hu,
            pw.class_base_hu,
        );
        let surplus_60 = self.surplus_over(
            pw.end_srv.saturating_sub(48),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
            28,
            pw.baseline_hu,
            pw.class_base_hu,
        );

        let est_hu = pw.prev_hu_per_tick.max(pw.class_base_hu * 0.75);
        let (pre_freeze_ticks_12, _) =
            self.pre_freeze_stats(pw.start_srv, 12, est_hu, pw.total_d2d);
        let (pre_freeze_ticks_30, pre_freeze_explained) =
            self.pre_freeze_stats(pw.start_srv, 30, est_hu, pw.total_d2d);
        let (pre_drift_frac_30, pre_neg_offset_30, _) =
            self.drift_stats(pw.start_srv.saturating_sub(30), pw.start_srv.saturating_sub(1));
        let (post_drift_frac_12, post_neg_frac_12, post_max_dsrv) =
            if pw.after_samples > 0 {
                let (d, n, m) = self.drift_stats(
                    pw.end_srv.saturating_add(1),
                    pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
                );
                (d, n, m as f32)
            } else {
                (f32::NAN, f32::NAN, f32::NAN)
            };

        let bounce_count_30 = self.impossible_bounces_in(
            pw.start_srv.saturating_sub(20),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
        ) as f32;
        let zero_offset_frac_12 = self.zero_offset_frac(
            pw.start_srv.saturating_sub(6),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
        );
        let dz_ratio = pw.total_dz_abs / pw.total_d2d.max(1.0);

        let (_, post_neg_4, post_max_dsrv_4) = if pw.after_samples > 0 {
            self.drift_stats(
                pw.end_srv.saturating_add(1),
                pw.end_srv.saturating_add(4),
            )
        } else {
            (0.0, 0.0, 0)
        };
        let post_lag = post_max_dsrv_4 >= 4
            || post_neg_4 > 0.0
            || pw.after_bounce_samples >= 2
            || pw.rubberband_cos_1 < -0.55
            || pw.rubberband_cos_4 < -0.60;
        let has_surplus = surplus_40.is_nan() && surplus_20 > 1.5
            || surplus_40 > 1.5
            || (pw.prev_hu_per_tick < 1.5 && hu_per_sim_rel >= 3.5 && pre_freeze_ticks_30 < 2.0);
        let is_clean = !post_lag
            && pw.after_samples >= 2
            && spike_ratio >= 2.2
            && pre_freeze_explained < 0.45
            && pre_freeze_ticks_12 < 3.0
            && zero_offset_frac_12 < 0.5
            && bounce_count_30 < 3.0
            && has_surplus;

        let features = [
            d2d_rel,
            hu_per_sim_rel,
            hu_per_srv_rel,
            pw.burst_ticks as f32,
            pw.total_dsim as f32,
            pw.total_dsrv as f32,
            if pw.sim_rollback { 1.0 } else { 0.0 },
            pw.offset_before as f32,
            pw.offset_after as f32,
            (pw.offset_after - pw.offset_before) as f32,
            prev_hu_rel,
            after_hu_rel,
            spike_ratio,
            surplus_20,
            surplus_40,
            surplus_60,
            pre_freeze_ticks_12,
            pre_freeze_ticks_30,
            pre_freeze_explained,
            pre_drift_frac_30,
            pre_neg_offset_30,
            post_drift_frac_12,
            post_max_dsrv,
            post_neg_frac_12,
            pw.rubberband_cos_1,
            pw.rubberband_cos_4,
            bounce_count_30,
            zero_offset_frac_12,
            dz_ratio,
            if pw.on_ground { 1.0 } else { 0.0 },
        ];

        self.warps.push(WarpRecord {
            demo_tick: pw.demo_tick,
            srv_tick: pw.start_srv,
            player: self.sid,
            class_name: pw.class_name,
            weapon_name: pw.weapon_name,
            is_clean,
            score: f32::NAN,
            features,
        });
    }

    fn finalize_charge(&mut self, pc: PendingCharge) {
        let frozen_ticks = pc.dsrv.saturating_sub(1) as f32;
        let snap_ratio = pc.dsim_snap as f32 / pc.dsrv.max(1) as f32;
        let move_ratio = pc.d2d_resume / (pc.prev_avg_hu * pc.dsrv as f32).max(1.0);
        let resume_hu_rel = pc.d2d_resume / pc.class_base_hu;
        let v_before_rel = pc.prev_avg_hu / pc.class_base_hu;
        let (v_after_rel, max_after_hu_rel, after_dist_ratio, post_drift_frac_12, post_max_dsrv_12) =
            if pc.after_samples > 0 && pc.ticks_waited > 0 {
                let after_avg_hu = pc.total_after_dist / pc.ticks_waited as f32;
                (
                    after_avg_hu / pc.class_base_hu,
                    pc.max_after_hu_per_sim / pc.class_base_hu,
                    pc.total_after_dist / (pc.prev_avg_hu * pc.ticks_waited as f32).max(1.0),
                    pc.after_drift_samples as f32 / pc.after_samples as f32,
                    pc.after_max_dsrv as f32,
                )
            } else {
                (f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN)
            };

        let is_clean = pc.clock_corrected
            && frozen_ticks >= 6.0
            && move_ratio <= 0.28
            && pc.after_samples >= 2
            && !max_after_hu_rel.is_nan()
            && max_after_hu_rel <= 2.3
            && after_dist_ratio <= 1.35
            && post_max_dsrv_12 < 4.0
            && pc.after_drift_samples < 4
            && pc.pre_isolated_ticks >= 24.0
            && pc.others_frozen_frac < 0.25;

        let features = [
            frozen_ticks,
            pc.frozen_snaps as f32,
            pc.dsim_snap as f32,
            snap_ratio,
            if pc.clock_corrected { 1.0 } else { 0.0 },
            pc.correction_delay as f32,
            pc.offset_before as f32,
            pc.offset_after as f32,
            move_ratio,
            resume_hu_rel,
            v_before_rel,
            v_after_rel,
            max_after_hu_rel,
            after_dist_ratio,
            pc.pre_drift_frac_30,
            post_drift_frac_12,
            post_max_dsrv_12,
            pc.pre_isolated_ticks,
            pc.others_frozen_frac,
        ];

        self.charges.push(ChargeRecord {
            demo_tick: pc.demo_tick,
            srv_tick: pc.start_srv,
            player: self.sid,
            class_name: pc.class_name,
            weapon_name: pc.weapon_name,
            frozen_ticks: frozen_ticks as i64,
            after_own_combat: pc.after_own_combat,
            is_clean,
            score: f32::NAN,
            features,
        });
    }

    /// Compares the shots of this tick with the refire time of the weapon (synchronized on the server tick).
    #[inline(never)]
    fn judge_shots(&mut self, step: &Step, now: Now, shots: &[PendingShot], weapon: &ActiveWeapon, before: &BeforeUpdate) {
        let &Step { player, weapon_name, sim, offset, dsrv, dsim, .. } = step;
        let Now { demo, srv, srv_step } = now;
        let pos = player.position;
        let shots = shots.iter().filter(|shot| shot.entity == player.entity);

        // Check Minigun burst stream (counts CTEFireBullets / AnimAttack deliveries)
        if weapon.timing.minigun {
            let fb_count = shots.clone().filter(|s| s.stream == FireStream::FireBullets).count() as u32;
            if fb_count > 0 && before.pvs_updates >= 6 {
                let index = self.deliveries.iter().position(|(ent, _)| *ent == weapon.entity).unwrap_or_else(|| {
                    self.deliveries.push((weapon.entity, VecDeque::new()));
                    self.deliveries.len() - 1
                });
                let dq = &mut self.deliveries[index].1;
                while dq.front().is_some_and(|(t, _)| srv.saturating_sub(*t) > MINIGUN_WINDOW_TICKS) {
                    dq.pop_front();
                }
                let (excess, win_ticks, _win_total) =
                    minigun_best_window(dq, srv, fb_count, srv_step.max(1), MINIGUN_WINDOW_TICKS, weapon.firing);
                dq.push_back((srv, fb_count));
                if excess >= 3 {
                    let max_sim_30 = self.max_sim_step_30(srv) as f32;
                    let pre_drift_20 = self.drift_stats(srv.saturating_sub(20), srv).0;
                    let pre_max_dsrv_10 = self.drift_stats(srv.saturating_sub(10), srv).2 as f32;
                    let lag_excuse_ratio = max_sim_30 / (excess as f32).max(1.0);
                    let is_clean = excess >= 5 && lag_excuse_ratio < 0.6 && pre_max_dsrv_10 < 4.0 && before.clean_history;
                    let features = [
                        excess as f32,
                        excess as f32 / 7.0,
                        win_ticks as f32,
                        srv_step as f32,
                        dsim.max(0) as f32,
                        if srv_step == 0 { 1.0 } else { 0.0 },
                        if dsim <= 0 { 1.0 } else { 0.0 },
                        max_sim_30,
                        lag_excuse_ratio,
                        pre_drift_20,
                        pre_max_dsrv_10,
                        offset as f32,
                        0.0,
                        1.0,
                    ];
                    self.dts.push(DtRecord {
                        demo_tick: demo,
                        srv_tick: srv,
                        player: self.sid,
                        class_name: player.class_name(),
                        weapon_name: weapon_name.to_string(),
                        stream: "minigun_burst",
                        is_clean,
                        score: f32::NAN,
                        features,
                    });
                }
            }
        }

        for shot in shots {
            let is_projectile = shot.stream == FireStream::Projectile;
            if is_projectile {
                let Some(proj_origin) = shot.origin else {
                    continue;
                };
                let pdx = proj_origin.x - pos.x;
                let pdy = proj_origin.y - pos.y;
                let pdz = proj_origin.z - (pos.z + 56.0);
                if pdx * pdx + pdy * pdy + pdz * pdz > 80.0 * 80.0 {
                    continue;
                }
            }
            let Some(min_fire_ticks) = weapon.timing.min_fire_ticks(shot) else {
                continue;
            };

            let rec = ShotRecord {
                srv_tick: srv,
                sim_before: before.sim,
                sim_after: sim,
                dsrv_at_shot: dsrv,
                dsim_at_shot: dsim,
                weapon_ent: weapon.entity,
                item_def: weapon.item_def,
                pvs_updates_at_shot: before.pvs_updates,
                clean_history: before.clean_history,
            };
            let last = match shot.stream {
                FireStream::FireBullets => &mut self.last_fire_bullets,
                FireStream::AnimAttack => &mut self.last_anim_attack,
                FireStream::Projectile => &mut self.last_projectile,
            };
            let Some(prev) = last.replace(rec) else {
                continue;
            };

            let req_pvs = if is_projectile { 10 } else { 5 };
            let min_possible_dt_gap =
                if is_projectile && min_fire_ticks >= 30 { (min_fire_ticks - 26).max(6) } else { 0 };
            if prev.pvs_updates_at_shot < req_pvs
                || prev.weapon_ent != rec.weapon_ent
                || prev.item_def != rec.item_def
                || rec.srv_tick < prev.srv_tick
                || rec.srv_tick - prev.srv_tick >= 200
            {
                continue;
            }
            let srv_delta = (rec.srv_tick - prev.srv_tick) as i64;
            let sim_gap = (rec.sim_after - (prev.sim_before + 1)).max(0);
            let srv_gap = srv_delta + (prev.dsrv_at_shot.saturating_sub(1)) as i64;
            let effective_gap = sim_gap.max(srv_gap);
            let deficit = min_fire_ticks - effective_gap;
            if effective_gap < min_possible_dt_gap || deficit < 3 {
                continue;
            }

            let max_sim_30 = self.max_sim_step_30(srv) as f32;
            let (pre_drift_20, _, _) = self.drift_stats(srv.saturating_sub(20), srv);
            let (_, _, pre_max_dsrv_10) = self.drift_stats(srv.saturating_sub(10), srv);
            let lag_excuse_ratio = max_sim_30 / (deficit as f32).max(1.0);
            let rollback = prev.dsim_at_shot <= 0 || rec.dsim_at_shot <= 0;
            let is_clean = prev.clean_history
                && rec.clean_history
                && deficit >= 5
                && lag_excuse_ratio < 0.5
                && pre_max_dsrv_10 < 4;
            let features = [
                deficit as f32,
                deficit as f32 / (min_fire_ticks as f32).max(1.0),
                effective_gap as f32,
                srv_delta as f32,
                sim_gap as f32,
                if srv_delta == 0 { 1.0 } else { 0.0 },
                if rollback { 1.0 } else { 0.0 },
                max_sim_30,
                lag_excuse_ratio,
                pre_drift_20,
                pre_max_dsrv_10 as f32,
                offset as f32,
                if is_projectile { 1.0 } else { 0.0 },
                0.0,
            ];
            self.dts.push(DtRecord {
                demo_tick: demo,
                srv_tick: srv,
                player: self.sid,
                class_name: player.class_name(),
                weapon_name: weapon_name.to_string(),
                stream: match shot.stream {
                    FireStream::FireBullets => "fire_bullets",
                    FireStream::AnimAttack => "anim_attack",
                    FireStream::Projectile => "projectile",
                },
                is_clean,
                score: f32::NAN,
                features,
            });
        }
    }
}

impl PendingWarp {
    /// An update after the burst.
    fn add_after(&mut self, entry: &HistEntry, pos: Vector, hu_per_sim: f32, srv_step: u32) {
        let &HistEntry { dx, dy, d2d, .. } = entry;
        self.ticks_waited += srv_step;
        self.after_samples += 1;
        self.min_after_hu = self.min_after_hu.min(hu_per_sim);
        if self.last_after.bounces_into(entry) {
            self.after_bounce_samples += 1;
        }
        self.last_after = *entry;

        let jump_mag = (self.jump_dx * self.jump_dx + self.jump_dy * self.jump_dy).sqrt();
        if self.after_samples == 1 && d2d >= 2.0 && self.total_d2d > 0.0 && jump_mag > 0.0 {
            self.rubberband_cos_1 = (dx * self.jump_dx + dy * self.jump_dy) / (d2d * jump_mag);
        }
        if self.ticks_waited <= 4 {
            let net_dx = pos.x - self.end_pos.x;
            let net_dy = pos.y - self.end_pos.y;
            let net_d = (net_dx * net_dx + net_dy * net_dy).sqrt();
            if net_d >= 4.0 && jump_mag > 0.0 {
                let cos4 = (net_dx * self.jump_dx + net_dy * self.jump_dy) / (net_d * jump_mag);
                self.rubberband_cos_4 = self.rubberband_cos_4.min(cos4);
            }
        }
    }
}

/// State of a player before the update of the tick
struct BeforeUpdate {
    sim: i64,
    pvs_updates: u32,
    /// No lag in the last ticks or in this update
    clean_history: bool,
}

/// Fastest legitimate refire of a weapon in ticks, by what shows the shot (`weapon_min_fire_ticks`)
#[derive(Clone, Copy)]
struct WeaponTiming {
    minigun: bool,
    bullets: Option<i64>,
    anim: Option<i64>,
    /// By `PendingShot::proj_subtype`: pipebombs, stickybombs, everything else
    projectile: [Option<i64>; 3],
}

impl WeaponTiming {
    fn new(item_def: Option<u16>, class_name: &str) -> Self {
        let projectile = |subtype| weapon_min_fire_ticks(item_def, class_name, FireStream::Projectile, subtype);
        WeaponTiming {
            minigun: class_name == "CTFMinigun",
            bullets: weapon_min_fire_ticks(item_def, class_name, FireStream::FireBullets, None),
            anim: weapon_min_fire_ticks(item_def, class_name, FireStream::AnimAttack, None),
            projectile: [projectile(Some(0)), projectile(Some(1)), projectile(None)],
        }
    }

    fn min_fire_ticks(&self, shot: &PendingShot) -> Option<i64> {
        match (shot.stream, shot.proj_subtype) {
            (FireStream::FireBullets, _) => self.bullets,
            (FireStream::AnimAttack, _) => self.anim,
            (FireStream::Projectile, Some(0 | 2)) => self.projectile[0],
            (FireStream::Projectile, Some(1)) => self.projectile[1],
            (FireStream::Projectile, _) => self.projectile[2],
        }
    }
}

struct ActiveWeapon<'s> {
    entity: EntityId,
    item_def: Option<u16>,
    timing: WeaponTiming,
    /// When it was firing lately, for miniguns with a known state
    firing: Option<&'s VecDeque<(u32, u32)>>,
}

/// A minigun entity whose state is known
struct Minigun {
    entity: u32,
    /// `m_iWeaponState`
    state: i64,
    /// False when it left since the last tick. Its history only survives if it is back before the next one.
    known: bool,
    /// (server tick, server ticks covered) of the recent snapshots in which it was firing
    firing: VecDeque<(u32, u32)>,
}

fn class_base_hu(class: Class) -> f32 {
    match class {
        Class::Scout => 6.0,
        Class::Medic => 4.8,
        Class::Spy => 4.8,
        Class::Pyro => 4.5,
        Class::Sniper => 4.5,
        Class::Engineer => 4.5,
        Class::Demoman => 4.2,
        Class::Soldier => 3.6,
        Class::Heavy => 3.45,
        Class::Other => 4.5,
    }
}

fn class_max_buffed_hu(class: Class) -> f32 {
    match class {
        Class::Scout => 7.8,
        Class::Spy => 6.6,
        Class::Demoman => 6.5,
        Class::Medic => 6.5,
        Class::Pyro => 6.4,
        Class::Sniper => 6.2,
        Class::Engineer => 6.2,
        Class::Soldier => 5.8,
        Class::Heavy => 5.4,
        Class::Other => 6.5,
    }
}

/// Fastest legitimate time between two shots of a weapon in ticks. `None`: not judged, or this stream
/// doesn't show its shots.
fn weapon_min_fire_ticks(
    item_def: Option<u16>,
    class_name: &str,
    stream: FireStream,
    proj_subtype: Option<i64>,
) -> Option<i64> {
    if matches!(
        class_name,
        "CTFRocketLauncher_AirStrike"
            | "CTFWeaponFlameBall"
            | "CTFMechanicalArm"
            | "CTFDRGPomson"
            | "CTFRaygun"
            | "CTFParticleCannon"
            | "CTFCompoundBow"
    ) {
        return None;
    }
    if matches!(
        item_def,
        Some(730 | 1104 | 1178 | 528 | 588 | 442 | 441 | 56 | 1092)
    ) {
        return None;
    }

    if stream == FireStream::Projectile {
        if let Some(id) = item_def {
            let mapped = match id {
                19 | 206 | 308 | 996 | 1007 | 1151 => Some(39),
                130 => Some(29),
                1150 => Some(33),
                20 | 207 | 265 | 661 => Some(39),
                18 | 205 | 127 | 228 | 237 | 414 | 513 | 658 | 1085 => Some(51),
                997 | 1055 => Some(40),
                305 | 1079 => Some(90),
                39 | 351 | 740 | 595 | 1081 => Some(120),
                17 | 204 | 36 | 412 => Some(7),
                _ => None,
            };
            if mapped.is_some() {
                return mapped;
            }
        }
        return match class_name {
            "CTFGrenadeLauncher" | "CTFCannon" => Some(39),
            "CTFPipebombLauncher" => Some(29),
            "CTFRocketLauncher" | "CTFRocketLauncher_DirectHit" => Some(51),
            "CTFShotgun_BuildingRescue" => Some(40),
            "CTFCrossbow" => Some(90),
            "CTFFlareGun" | "CTFFlareGun_Revenge" => Some(120),
            "CTFSyringeGun" => Some(7),
            _ => match proj_subtype {
                Some(0) | Some(2) => Some(39),
                Some(1) => Some(29),
                _ => None,
            },
        };
    }

    if let Some(id) = item_def {
        let mapped = match id {
            45 | 448 | 1078 => Some(20),
            220 => return (stream == FireStream::FireBullets).then_some(23),
            13 | 200 | 669 | 772 | 1103 => Some(40),
            773 => return (stream == FireStream::FireBullets).then_some(8),
            23 | 209 | 22 | 160 | 294 | 450 | 30666 => {
                return (stream == FireStream::FireBullets).then_some(9)
            }
            424 => return (stream == FireStream::FireBullets).then_some(8),
            15 | 41 | 202 | 298 | 312 | 654 | 811 | 850 => {
                return (stream == FireStream::FireBullets).then_some(7)
            }
            425 => Some(34),
            9 | 10 | 11 | 12 | 199 | 141 | 415 | 527 | 1141 | 1153 => Some(40),
            61 | 460 | 1006 => Some(39),
            24 | 210 | 161 | 224 | 525 | 1142 => Some(32),
            751 => return (stream == FireStream::FireBullets).then_some(8),
            16 | 203 | 1149 => return (stream == FireStream::FireBullets).then_some(7),
            _ => None,
        };
        if mapped.is_some() {
            return mapped;
        }
    }

    if stream == FireStream::FireBullets {
        match class_name {
            "CTFScatterGun" => Some(20),
            "CTFMinigun" => Some(7),
            "CTFPistol"
            | "CTFPistol_Scout"
            | "CTFPistol_ScoutPrimary"
            | "CTFPistol_ScoutSecondary" => Some(8),
            "CTFRevolver" => Some(32),
            "CTFSMG" => Some(7),
            s if s.starts_with("CTFShotgun") => Some(34),
            _ => None,
        }
    } else {
        None
    }
}

fn firing_ticks(firing: Option<&VecDeque<(u32, u32)>>, tick: u32, ticks: u32) -> u32 {
    let Some(hist) = firing else {
        return ticks;
    };
    let covered: u32 = hist
        .iter()
        .rev()
        .take_while(|(t, _)| tick.saturating_sub(*t) < ticks)
        .map(|(_, n)| *n)
        .sum();
    covered.min(ticks)
}

fn minigun_allowed(ticks: u32) -> u32 {
    ticks + (ticks as f32 * (MINIGUN_EVENTS_PER_TICK - 1.0)).floor() as u32
}

fn minigun_best_window(
    prev: &VecDeque<(u32, u32)>,
    tick: u32,
    events: u32,
    gap: u32,
    window: u32,
    firing: Option<&VecDeque<(u32, u32)>>,
) -> (i64, u32, u32) {
    let mut total = events;
    let mut best: Option<(i64, u32, u32)> = None;
    let mut consider = |ticks: u32, total: u32| {
        let ticks = ticks.min(firing_ticks(firing, tick, ticks).max(gap)).max(1);
        let excess = total as i64 - minigun_allowed(ticks) as i64;
        if best.map_or(true, |(e, ..)| excess < e) {
            best = Some((excess, ticks, total));
        }
    };
    for &(t, n) in prev.iter().rev() {
        let since = tick.saturating_sub(t);
        if since == 0 {
            continue;
        }
        if since > window {
            break;
        }
        consider(since, total);
        total += n;
    }
    consider(window, total);
    best.unwrap_or((events as i64 - minigun_allowed(gap) as i64, gap, events))
}

fn periodic_fraction(ticks: &[u32], min_intervals: usize) -> f32 {
    if ticks.len() <= min_intervals {
        return 0.0;
    }
    let intervals: Vec<i64> = ticks
        .windows(2)
        .map(|w| w[1] as i64 - w[0] as i64)
        .filter(|&d| d >= 20)
        .collect();
    if intervals.len() < min_intervals {
        return 0.0;
    }
    let mut best = 0usize;
    for &period in &intervals {
        let support = intervals
            .iter()
            .filter(|&&d| {
                (1..=3).any(|k| {
                    let p = period * k;
                    (d - p).abs() as f64 <= (0.02 * p as f64).max(3.0)
                })
            })
            .count();
        best = best.max(support);
    }
    best as f32 / intervals.len() as f32
}

fn quantile(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = q * (v.len() - 1) as f32;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        v[lo]
    } else {
        let f = idx - lo as f32;
        v[lo] * (1.0 - f) + v[hi] * f
    }
}

fn median(v: &mut [f32]) -> f32 {
    quantile(v, 0.5)
}

fn top3_mean(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let k = v.len().min(3);
    v[..k].iter().sum::<f32>() / k as f32
}

fn freeze_entropy(lengths: &[u16]) -> f32 {
    if lengths.is_empty() {
        return f32::NAN;
    }
    let mut counts = [0usize; 61]; // lengths are at most 120
    for &l in lengths {
        counts[usize::from(l / 2).min(60)] += 1;
    }
    let n = lengths.len() as f32;
    let mut h = 0.0f32;
    for &c in counts.iter().filter(|&&c| c > 0) {
        let p = c as f32 / n;
        h -= p * p.ln();
    }
    h
}
#[derive(Default)]
struct EntitySet([u64; MAX_ENTITIES / 64]);

impl EntitySet {
    /// False when it was already in the set.
    fn insert(&mut self, entity: u32) -> bool {
        let Some(word) = self.0.get_mut(entity as usize / 64) else {
            return false;
        };
        let new = *word >> (entity % 64) & 1 == 0;
        *word |= 1 << (entity % 64);
        new
    }

    fn remove(&mut self, entity: u32) {
        if let Some(word) = self.0.get_mut(entity as usize / 64) {
            *word &= !(1 << (entity % 64));
        }
    }
}

/// `interp_frames` of entities that aren't players in sight
const NO_INTERP_FRAME: i64 = i64::MIN;

pub struct MlTickbase {
    params: Parameters,
    /// The parameter, read once
    enabled: Option<bool>,
    codes: PropCodes,
    kinds: ClassMap<Kind>,
    /// Position of `m_ubInterpolationFrame` in the props of a player, 0 until it is seen
    interp_index: u16,
    tables_generation: u32,
    /// By pid
    tracks: Vec<Track>,
    /// By pid: whether the last entity of the player was in sight. If not, the track is not initialized.
    started: Vec<bool>,
    /// Shots since the last tick
    shots: Vec<PendingShot>,
    seen_projectiles: EntitySet,
    miniguns: Vec<Minigun>,
    /// `m_ubInterpolationFrame` by entity
    interp_frames: Vec<i64>,
    /// Players whose interpolation frame changed since the last tick (teleports)
    teleported: Vec<EntityId>,
    /// By server class and item definition
    timings: FxHashMap<(u16, Option<u16>), WeaponTiming>,
    /// Only used within `on_tick`
    seen: Vec<Seen>,
    /// Only used within `on_tick`: indices of the players in sight or with a track that was started
    watched: Vec<u16>,
    last_server_tick: u32,
    recorder_sid: Option<u64>,
    upgrade_map: Option<bool>,
    pub warps: Vec<WarpRecord>,
    pub charges: Vec<ChargeRecord>,
    pub dts: Vec<DtRecord>,
    pub units: Vec<UnitRecord>,
}

impl Default for MlTickbase {
    fn default() -> Self {
        Self::new()
    }
}

impl MlTickbase {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_score".to_string(), Parameter::Float(0.80)),
                ("min_observed_ticks".to_string(), Parameter::Int(300)),
                ("max_detections".to_string(), Parameter::Int(15)),
                // Score multiplier for players whose only evidence is one warp or charge event
                // (no doubletap): a lone freeze or burst is what a network stall looks like.
                ("isolated_weight".to_string(), Parameter::Float(0.80)),
            ]),
            enabled: None,
            codes: PropCodes::default(),
            kinds: ClassMap::default(),
            interp_index: 0,
            tables_generation: 0,
            tracks: Vec::new(),
            started: Vec::new(),
            shots: Vec::new(),
            seen_projectiles: EntitySet::default(),
            miniguns: Vec::new(),
            interp_frames: vec![NO_INTERP_FRAME; MAX_ENTITIES],
            teleported: Vec::new(),
            timings: FxHashMap::default(),
            seen: Vec::new(),
            watched: Vec::new(),
            last_server_tick: 0,
            recorder_sid: None,
            upgrade_map: None,
            warps: Vec::new(),
            charges: Vec::new(),
            dts: Vec::new(),
            units: Vec::new(),
        }
    }

    #[inline(always)]
    fn enabled(&mut self) -> bool {
        match self.enabled {
            Some(enabled) => enabled,
            None => *self.enabled.insert(get_parameter_value(&self.params, "enabled")),
        }
    }

    fn track(&mut self, pid: u16) -> &mut Track {
        let index = usize::from(pid);
        if self.tracks.len() <= index {
            self.tracks.resize_with(index + 1, Track::default);
        }
        &mut self.tracks[index]
    }

    fn entity_gone(&mut self, entity: u32) {
        if let Some(frame) = self.interp_frames.get_mut(entity as usize) {
            *frame = NO_INTERP_FRAME;
        }
        if let Some(minigun) = self.miniguns.iter_mut().find(|minigun| minigun.entity == entity) {
            minigun.known = false;
        }
    }

    /// A player teleported when his interpolation frame changes.
    #[inline(always)]
    fn player_entity(&mut self, frame: &Frame, entity: &Entity) {
        // Props are in ascending order and this one comes after those that change all the time
        let mut value = None;
        for prop in frame.own_props(entity).iter().rev() {
            if prop.index < self.interp_index {
                break;
            }
            if self.codes.get(prop) == INTERP_FRAME {
                self.interp_index = prop.index;
                value = prop.value.int();
                break;
            }
        }
        let first = entity.is_enter() || !frame.is_delta;
        if !first && value.is_none() {
            return;
        }
        let Some(current) = self.interp_frames.get_mut(entity.index as usize) else {
            return;
        };
        let value = value.unwrap_or(0);
        if !first && *current != value {
            self.teleported.push(entity.id());
        }
        *current = value;
    }

    fn minigun_entity(&mut self, frame: &Frame, entity: &Entity) {
        let mut props = frame.props(entity).iter();
        let value = props.find(|prop| self.codes.get(prop) == MINIGUN_STATE).and_then(|prop| prop.value.int());
        let minigun = self.miniguns.iter_mut().find(|minigun| minigun.entity == entity.index);
        if entity.is_enter() {
            let state = value.unwrap_or(0);
            match minigun {
                Some(minigun) => (minigun.state, minigun.known) = (state, true),
                None => {
                    self.miniguns.push(Minigun { entity: entity.index, state, known: true, firing: VecDeque::new() });
                }
            }
        } else if let (Some(minigun), Some(state)) = (minigun.filter(|minigun| minigun.known), value) {
            minigun.state = state;
        }
    }

    /// A new projectile is a shot of its owner, unless it was deflected or already lies around.
    fn projectile_entity(&mut self, frame: &Frame, entity: &Entity, pipebomb: bool) {
        if !self.seen_projectiles.insert(entity.index) {
            return;
        }
        let props = frame.props(entity);
        let get = |code: u8| props.iter().find(|prop| self.codes.get(prop) == code).map(|prop| prop.value);
        let int = |code: u8| get(code).and_then(PropValue::int);
        let vector = |code: u8| {
            let value = get(code)?;
            value.vector().or_else(|| value.vector_xy().map(|xy| Vector { x: xy.x, y: xy.y, z: 0.0 }))
        };
        if pipebomb && int(PIPE_TOUCHED).unwrap_or(0) != 0 {
            return;
        }
        if int(ROCKET_DEFLECTED).or_else(|| int(GRENADE_DEFLECTED)).unwrap_or(0) != 0 {
            return;
        }
        let Some(owner) = int(THROWER).or_else(|| int(OWNER)) else {
            return;
        };
        let origin = vector(ROCKET_ORIGIN).or_else(|| vector(GRENADE_ORIGIN)).or_else(|| vector(BASE_ORIGIN));
        if origin.is_none() {
            return;
        }
        let shot = PendingShot {
            entity: handle_to_entid(owner as u32),
            stream: FireStream::Projectile,
            origin,
            proj_subtype: if pipebomb { int(PIPE_TYPE) } else { None },
        };
        self.shots.push(shot);
    }

    /// Notes which miniguns were firing in this snapshot.
    fn update_miniguns(&mut self, now: Now) {
        self.miniguns.retain(|minigun| minigun.known);
        for minigun in &mut self.miniguns {
            if minigun.state == MINIGUN_FIRING_STATE {
                minigun.firing.push_back((now.srv, now.srv_step.max(1)));
            }
            while minigun.firing.front().is_some_and(|(t, _)| now.srv.saturating_sub(*t) > MINIGUN_WINDOW_TICKS + 4) {
                minigun.firing.pop_front();
            }
        }
    }

    /// Lists the players to look at (`watched`) and those in sight before this update (`seen`), for the
    /// concurrent freeze check. True when the server (or the recorder) skipped time, which looks like a
    /// jump of most players.
    #[inline(always)]
    fn is_server_hitch(&mut self, state: &CheatAnalyserState, srv: u32, recorder_sid: u64) -> bool {
        let mut active_players_with_sim = 0usize;
        let mut simultaneous_jumps = 0usize;
        self.seen.clear();
        self.watched.clear();
        for (index, (player, fast)) in state.fast_players().enumerate() {
            let pid = usize::from(fast.pid);
            if !is_in_sight(player) {
                // Two entities can have the same SteamID: one out of sight stops the track of the other
                if self.started.get(pid).is_some_and(|started| *started) && fast.sid != recorder_sid {
                    self.started[pid] = false;
                    self.watched.push(index as u16);
                }
                continue;
            }
            if fast.pid == NO_PID || fast.sid == recorder_sid {
                continue;
            }
            self.watched.push(index as u16);
            self.started[pid] = true;
            let Some(track) = self.tracks.get(pid).filter(|track| track.initialized) else {
                continue;
            };
            self.seen.push(Seen { pid: fast.pid, last_srv: track.last_srv, enter_srv: track.pvs_enter_srv });
            let dsim = state.fast_sim_tick(player, fast) - track.last_sim;
            if dsim != 0 {
                active_players_with_sim += 1;
                if srv.saturating_sub(track.last_srv) >= 5 || dsim >= 6 {
                    simultaneous_jumps += 1;
                }
            }
        }
        simultaneous_jumps >= 4 || (active_players_with_sim >= 4 && simultaneous_jumps * 2 > active_players_with_sim)
    }
}

#[inline(always)]
fn is_in_sight(player: &Player) -> bool {
    player.in_pvs && player.state == PlayerState::Alive
}

// Purchased movement and firing speed upgrades invalidate the model's stock timing assumptions.
fn is_upgrade_map(map: &str) -> bool {
    let name = map.rsplit(['/', '\\']).next().unwrap_or_default();
    let stem = name.split('.').next().unwrap_or_default().to_ascii_lowercase();
    stem.starts_with("mvm_") || stem == "cp_freaky_fair"
}

impl<'a> CheatAlgorithm<'a> for MlTickbase {
    fn algorithm_name(&self) -> &str {
        ALGORITHM_NAME
    }

    fn tooltip(&self) -> &'static str {
        "Machine-learning tickbase manipulation detector (warp/dash bursts, active & passive tick charging, doubletap rapid fire) trained to separate tickbase cheats from genuine network lag and fakelag."
    }

    // Aggregates tickbase evidence per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.enabled = None;
        Some(&mut self.params)
    }

    fn init(&mut self) -> Result<(), Error> {
        *self = Self { params: std::mem::take(&mut self.params), ..Self::new() };
        Ok(())
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![
            MessageType::GameEvent,
            MessageType::TempEntities,
            MessageType::PacketEntities,
        ])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        if !get_parameter_value::<bool>(&self.params, "enabled") {
            return Some(vec![]);
        }
        Some(vec![
            PropInterest { class: |name| matches!(Kind::new(name), Kind::FireBullets | Kind::AnimEvent), props: FIRE_PROPS },
            PropInterest { class: |name| Kind::new(name) == Kind::Player, props: PLAYER_PROPS },
            PropInterest { class: |name| Kind::new(name) == Kind::Minigun, props: MINIGUN_PROPS },
            PropInterest { class: |name| matches!(Kind::new(name), Kind::Pipebomb | Kind::Projectile), props: PROJECTILE_PROPS },
        ])
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        _: &ParserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        let Message::GameEvent(GameEventMessage { event, .. }) = message else {
            return Ok(vec![]);
        };
        let ticknum = u32::from(tick);
        let (user_id, teleported) = match event {
            GameEvent::PlayerSpawn(e) => (e.user_id, false),
            GameEvent::PostInventoryApplication(e) => (e.user_id, false),
            GameEvent::PlayerTeleported(e) => (e.user_id, true),
            GameEvent::PlayerHurt(e) => {
                if e.attacker != e.user_id {
                    if let Some(pid) = state.fast.pid_of_userid(e.attacker) {
                        self.track(pid).last_combat_srv = Some(state.server_tick);
                    }
                }
                return Ok(vec![]);
            }
            GameEvent::RoundStart(_) | GameEvent::TeamPlayRoundStart(_) | GameEvent::TeamPlayRoundWin(_) => {
                for track in &mut self.tracks {
                    track.reset();
                }
                self.seen_projectiles = EntitySet::default();
                return Ok(vec![]);
            }
            _ => return Ok(vec![]),
        };
        if let Some(pid) = state.fast.pid_of_userid(user_id) {
            let track = self.track(pid);
            if teleported {
                track.last_teleport = ticknum;
            } else {
                track.last_spawn = ticknum;
            }
            track.guard_tick = track.last_spawn.max(track.last_teleport);
            track.reset();
        }
        Ok(vec![])
    }

    fn on_entities(&mut self, frame: &Frame, _: &CheatAnalyserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        if !self.enabled() {
            return Ok(vec![]);
        }
        self.codes.sync(frame.tables, PROPS);
        self.kinds.sync(frame.tables, Kind::new);
        if self.tables_generation != frame.tables.generation {
            self.tables_generation = frame.tables.generation;
            self.interp_index = 0;
        }
        for &removed in frame.removed {
            self.entity_gone(removed);
            self.seen_projectiles.remove(removed);
        }
        for entity in frame.entities {
            let kind = self.kinds.get(entity.class);
            match entity.update {
                UpdateType::Preserve | UpdateType::Enter if kind == Kind::Other => {}
                UpdateType::Delete => {
                    self.entity_gone(entity.index);
                    self.seen_projectiles.remove(entity.index);
                }
                UpdateType::Leave => self.entity_gone(entity.index),
                UpdateType::Enter | UpdateType::Preserve => match kind {
                    Kind::Player => self.player_entity(frame, entity),
                    Kind::Minigun => self.minigun_entity(frame, entity),
                    Kind::Pipebomb | Kind::Projectile if entity.is_enter() => {
                        self.projectile_entity(frame, entity, kind == Kind::Pipebomb);
                    }
                    _ => {}
                },
            }
        }
        Ok(vec![])
    }

    /// Every event of a message is delta encoded against the previous event of the same class (zero for
    /// the first one), so a prop that is missing from an event keeps the value of the previous event.
    fn on_temp_entities(&mut self, frame: &TempFrame, _: &CheatAnalyserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        if !self.enabled() {
            return Ok(vec![]);
        }
        self.codes.sync(frame.tables, PROPS);
        self.kinds.sync(frame.tables, Kind::new);
        let mut prev_class = None;
        let (mut bullets_player, mut anim_handle, mut anim_event) = (0i64, 0u32, 0i64);
        for event in frame.events {
            if prev_class != Some(event.class) {
                prev_class = Some(event.class);
                (bullets_player, anim_handle, anim_event) = (0, 0, 0);
            }
            let kind = self.kinds.get(event.class);
            if kind != Kind::FireBullets && kind != Kind::AnimEvent {
                continue;
            }
            for prop in frame.props(event) {
                let Some(value) = prop.value.int() else {
                    continue;
                };
                match self.codes.get(prop) {
                    BULLETS_PLAYER => bullets_player = value,
                    ANIM_PLAYER => anim_handle = value as u32,
                    ANIM_EVENT => anim_event = value,
                    _ => {}
                }
            }
            let (entity, stream) = if kind == Kind::FireBullets {
                if !(0..101).contains(&bullets_player) {
                    continue;
                }
                (EntityId::from(bullets_player as u32 + 1), FireStream::FireBullets)
            } else {
                if anim_event != 0 || anim_handle == 0 {
                    continue;
                }
                (handle_to_entid(anim_handle), FireStream::AnimAttack)
            };
            self.shots.push(PendingShot { entity, stream, origin: None, proj_subtype: None });
        }
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        if !self.enabled() {
            self.shots.clear();
            return Ok(vec![]);
        }
        if self.recorder_sid.is_none() {
            self.recorder_sid = resolve_recorder_sid(state);
        }
        if self.upgrade_map.is_none() {
            self.upgrade_map = state.header.as_ref().map(|header| is_upgrade_map(&header.map));
        }
        if self.upgrade_map == Some(true) {
            self.shots.clear();
            self.teleported.clear();
            return Ok(vec![]);
        }

        let srv = state.server_tick;
        let srv_step = if self.last_server_tick > 0 && srv >= self.last_server_tick {
            srv - self.last_server_tick
        } else {
            1
        };
        let recorder_gap = self.last_server_tick > 0 && (srv < self.last_server_tick || srv_step > 3);
        self.last_server_tick = srv;
        let now = Now { demo: u32::from(state.tick), srv, srv_step };

        if !self.miniguns.is_empty() {
            self.update_miniguns(now);
        }
        if self.tracks.len() < state.fast.sids.len() {
            self.tracks.resize_with(state.fast.sids.len(), Track::default);
        }
        if self.started.len() < self.tracks.len() {
            self.started.resize(self.tracks.len(), false);
        }
        // 0 is the SteamID of players without a valid one, who are skipped anyway
        let recorder_sid = self.recorder_sid.unwrap_or(0);
        let is_server_hitch = self.is_server_hitch(state, srv, recorder_sid) || recorder_gap;

        let Self { tracks, watched, shots, miniguns, teleported, timings, seen, .. } = self;
        for &index in watched.iter() {
            let player = &state.players[usize::from(index)];
            let fast = &state.fast.players[usize::from(index)];
            let track = &mut tracks[usize::from(fast.pid)];
            let spawned = track.guard_tick > 0 && now.demo.saturating_sub(track.guard_tick) < SPAWN_GRACE_TICKS;
            if !is_in_sight(player) || spawned {
                if track.initialized {
                    track.reset();
                }
                continue;
            }
            if has_cond(player, MOVEMENT_CONDS) {
                track.last_movement_cond_tick = srv;
                // Not a warp, however it continues
                track.pending_warp = None;
                track.pending = track.pending_charge.is_some();
            }

            let sim = state.fast_sim_tick(player, fast);
            if !track.initialized
                || is_server_hitch
                || track.last_class != player.class
                || (!teleported.is_empty() && teleported.contains(&player.entity))
            {
                track.restart(fast.sid, player, sim, now);
                continue;
            }

            let pos = player.position;
            let dx = pos.x - track.last_pos.x;
            let dy = pos.y - track.last_pos.y;
            let dz = pos.z - track.last_pos.z;
            let d2d = (dx * dx + dy * dy).sqrt();
            let d3d_squared = dx * dx + dy * dy + dz * dz;
            // Nothing below is possible for a small step
            if d2d > 40.0 || d3d_squared > 200.0 * 200.0 {
                let health_reset_teleport = d2d > 40.0 && player.health >= track.last_health.saturating_add(40);
                let max_warp_2d = (track.max_recent_hu().max(class_max_buffed_hu(player.class)) * 26.0).min(220.0);
                if d3d_squared.sqrt() > MAX_WARP_DIST_3D || d2d > max_warp_2d || health_reset_teleport {
                    track.restart(fast.sid, player, sim, now);
                    continue;
                }
            }
            track.last_health = player.health;

            // Count alive in-PVS server ticks and combat-window baseline.
            if srv > track.last_snap_srv && srv_step <= 3 {
                track.observed_srv_ticks += srv_step;
                if track.last_combat_srv.is_some_and(|c| srv.saturating_sub(c) <= POST_COMBAT_WINDOW_TICKS) {
                    track.post_combat_alive_ticks += srv_step;
                }
                if track.observed_srv_ticks % 16 == 0 && player.ping > 0 {
                    track.pings.push(player.ping);
                }
            }

            let dsim = sim - track.last_sim;
            let step = Step {
                player,
                weapon_name: state.weapon_name(fast),
                sim,
                offset: sim - srv as i64,
                dx,
                dy,
                dz,
                d2d,
                dsrv: srv.saturating_sub(track.last_srv).max(1),
                dsim,
            };
            let before = (!shots.is_empty()
                && shots.iter().any(|shot| shot.entity == player.entity)
                && !has_cond(player, FIRERATE_CONDS))
            .then(|| BeforeUpdate {
                sim: track.last_sim,
                pvs_updates: track.pvs_updates,
                clean_history: !track.had_recent_dt_lag_event(srv, 6)
                    && step.dsrv <= 3
                    && dsim <= 4
                    && step.offset >= 0,
            });

            if dsim == 0 && d2d < MIN_WARP_STEP {
                track.no_update(now);
            } else if (1..=3).contains(&dsim) && step.dsrv <= 3 && d2d < MIN_WARP_STEP && !track.pending {
                track.regular_update(&step, now);
            } else if !track.irregular_update(&step, now, fast.pid, seen) {
                continue;
            }

            // Doubletap candidates
            if let Some(before) = before {
                track.last_combat_srv = Some(srv);
                let Some(entity) = player.active_weapon else {
                    continue;
                };
                let weapon = state.fast.weapon(entity);
                let item_def = weapon.and_then(|weapon| weapon.item_def_index);
                let new_timing = || WeaponTiming::new(item_def, state.weapons.get(&entity).map_or("", |w| w.class_name.as_str()));
                let timing = match weapon {
                    Some(weapon) => *timings.entry((weapon.class, item_def)).or_insert_with(new_timing),
                    None => new_timing(),
                };
                let minigun = miniguns.iter().find(|minigun| minigun.entity == u32::from(entity));
                let firing = minigun.map(|minigun| &minigun.firing);
                track.judge_shots(&step, now, shots, &ActiveWeapon { entity, item_def, timing, firing }, &before);
            }
        }
        shots.clear();
        teleported.clear();
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        if !self.enabled() {
            return Ok(vec![]);
        }

        let min_score: f32 = get_parameter_value(&self.params, "min_score");
        let min_observed_ticks =
            get_parameter_value::<i32>(&self.params, "min_observed_ticks").max(1) as u32;
        let max_detections =
            get_parameter_value::<i32>(&self.params, "max_detections").max(1) as usize;
        let isolated_weight: f32 = get_parameter_value(&self.params, "isolated_weight");
        let loaded_model = model();

        let mut detections = Vec::new();
        let mut tracks = std::mem::take(&mut self.tracks);
        tracks.retain(|track| track.observed_srv_ticks >= min_observed_ticks);
        tracks.sort_unstable_by_key(|track| track.sid);

        for mut tr in tracks {
            let sid = tr.sid;
            tr.finalize_pending();

            // Score individual candidate events with event boosters if loaded
            for w in &mut tr.warps {
                w.score = loaded_model
                    .map(|m| m.warp.probability(&w.features))
                    .unwrap_or(f32::NAN);
            }
            for c in &mut tr.charges {
                c.score = loaded_model
                    .map(|m| m.charge.probability(&c.features))
                    .unwrap_or(f32::NAN);
            }
            for d in &mut tr.dts {
                d.score = loaded_model
                    .map(|m| m.dt.probability(&d.features))
                    .unwrap_or(f32::NAN);
            }

            let obs_f = tr.observed_srv_ticks as f32;
            let shrunk_denom = obs_f + 1000.0;

            // Warp aggregates
            let mut warp_es: Vec<f32> = tr
                .warps
                .iter()
                .map(|w| w.score)
                .filter(|v| !v.is_nan())
                .collect();
            let warp_es_max = warp_es.iter().copied().fold(f32::NAN, f32::max);
            let warp_es_top3 = top3_mean(&mut warp_es);
            let warp_es_p90 = quantile(&mut warp_es, 0.90);
            let warp_es_med = median(&mut warp_es);
            let warp_hi_count = tr.warps.iter().filter(|w| w.score >= 0.7).count() as f32;
            let warp_hi_rate = warp_hi_count * 1000.0 / shrunk_denom;

            let clean_warps: Vec<&WarpRecord> = tr.warps.iter().filter(|w| w.is_clean).collect();
            let warp_clean_count = clean_warps.len() as f32;
            let warp_clean_rate = warp_clean_count * 1000.0 / shrunk_denom;
            let warp_rollback_count =
                clean_warps.iter().filter(|w| w.features[6] > 0.5).count() as f32;

            let mut clean_s40: Vec<f32> = clean_warps
                .iter()
                .filter(|w| !w.features[14].is_nan())
                .map(|w| w.features[14])
                .collect();
            let warp_surplus40_max = clean_s40.iter().copied().fold(f32::NAN, f32::max);
            let warp_surplus40_top3 = top3_mean(&mut clean_s40);
            let warp_surplus60_max = clean_warps
                .iter()
                .filter(|w| !w.features[15].is_nan())
                .map(|w| w.features[15])
                .fold(f32::NAN, f32::max);
            let warp_spike_max = clean_warps
                .iter()
                .map(|w| w.features[12])
                .fold(f32::NAN, f32::max);
            let warp_d2d_rel_max = clean_warps
                .iter()
                .map(|w| w.features[0])
                .fold(f32::NAN, f32::max);

            // Charge aggregates
            let mut charge_es: Vec<f32> = tr
                .charges
                .iter()
                .map(|c| c.score)
                .filter(|v| !v.is_nan())
                .collect();
            let charge_es_max = charge_es.iter().copied().fold(f32::NAN, f32::max);
            let charge_es_top3 = top3_mean(&mut charge_es);
            let charge_es_p90 = quantile(&mut charge_es, 0.90);
            let charge_hi_count = tr.charges.iter().filter(|c| c.score >= 0.7).count() as f32;

            let clean_charges: Vec<&ChargeRecord> =
                tr.charges.iter().filter(|c| c.is_clean).collect();
            let charge_clean_count = clean_charges.len() as f32;
            let charge_clean_rate = charge_clean_count * 1000.0 / shrunk_denom;

            let mut best_cluster = 0usize;
            let mut best_len = f32::NAN;
            for target_len in 6..=32i64 {
                let cnt = clean_charges
                    .iter()
                    .filter(|c| (c.frozen_ticks - target_len).abs() <= 1)
                    .count();
                if cnt > best_cluster {
                    best_cluster = cnt;
                    best_len = target_len as f32;
                }
            }
            if best_cluster < 2 {
                best_len = f32::NAN;
            }
            let charge_cluster_max = best_cluster as f32;
            let charge_cluster_in_20_25 = clean_charges
                .iter()
                .filter(|c| (20..=25).contains(&c.frozen_ticks))
                .count() as f32;
            let total_freezes = tr.freeze_lengths.len() as f32;
            let charge_cluster_conc = charge_cluster_max / total_freezes.max(1.0);
            let charge_ticks: Vec<u32> = clean_charges.iter().map(|c| c.srv_tick).collect();
            let charge_periodic_frac = periodic_fraction(&charge_ticks, 6);

            let post_combat_alive_baseline =
                tr.post_combat_alive_ticks as f32 / obs_f.max(1.0);
            let (charge_post_combat_ratio, charge_post_combat_diff) = if clean_charges.is_empty() {
                (f32::NAN, f32::NAN)
            } else {
                let post_combat_frac = clean_charges
                    .iter()
                    .filter(|c| c.after_own_combat)
                    .count() as f32
                    / clean_charges.len() as f32;
                (
                    post_combat_frac / post_combat_alive_baseline.max(0.05),
                    post_combat_frac - post_combat_alive_baseline,
                )
            };

            // Passive recharge aggregates
            let passive_snap_count = tr.passive_snaps as f32;
            let passive_snap_rate = passive_snap_count * 1000.0 / shrunk_denom;
            let passive_snap_clean_ratio =
                passive_snap_count / (passive_snap_count + tr.lag_catchup_bursts as f32 + 1.0);

            // Doubletap aggregates
            let mut dt_es: Vec<f32> = tr
                .dts
                .iter()
                .map(|d| d.score)
                .filter(|v| !v.is_nan())
                .collect();
            let dt_es_max = dt_es.iter().copied().fold(f32::NAN, f32::max);
            let dt_es_top3 = top3_mean(&mut dt_es);
            let dt_hi_count = tr.dts.iter().filter(|d| d.score >= 0.7).count() as f32;

            let clean_dts: Vec<&DtRecord> = tr.dts.iter().filter(|d| d.is_clean).collect();
            let dt_clean_count = clean_dts.len() as f32;
            let dt_clean_rate = dt_clean_count * 1000.0 / shrunk_denom;
            let dt_max_deficit = clean_dts
                .iter()
                .map(|d| d.features[0])
                .fold(f32::NAN, f32::max);
            let mut dt_episodes = 0u32;
            let mut last_dt_srv: Option<u32> = None;
            for d in &clean_dts {
                if last_dt_srv.is_none_or(|p| d.srv_tick.saturating_sub(p) > 200) {
                    dt_episodes += 1;
                }
                last_dt_srv = Some(d.srv_tick);
            }
            let dt_same_tick_clean =
                clean_dts.iter().filter(|d| d.features[5] > 0.5).count() as f32;

            // Cross-signal coupling
            let mut active_signal_types = 0.0f32;
            if warp_clean_count > 0.0 {
                active_signal_types += 1.0;
            }
            if charge_clean_count >= 2.0 {
                active_signal_types += 1.0;
            }
            if dt_clean_count > 0.0 {
                active_signal_types += 1.0;
            }
            let mut discharge_ticks: Vec<u32> = clean_warps
                .iter()
                .map(|w| w.srv_tick)
                .chain(clean_dts.iter().map(|d| d.srv_tick))
                .collect();
            discharge_ticks.sort_unstable();
            let charge_warp_coupled = clean_charges
                .iter()
                .filter(|c| {
                    discharge_ticks.iter().any(|&t| {
                        (t >= c.srv_tick && t - c.srv_tick <= 1500)
                            || (c.srv_tick > t && c.srv_tick - t <= 250)
                    })
                })
                .count() as f32;
            let charge_warp_couple_frac = if clean_charges.is_empty() {
                0.0
            } else {
                charge_warp_coupled / clean_charges.len() as f32
            };

            // Lag contrast & suppression
            let clean_to_lag_ratio = (warp_clean_count + charge_clean_count + dt_clean_count)
                / (tr.lag_catchup_bursts as f32 + 1.0);
            let lag_catchup_rate = tr.lag_catchup_bursts as f32 * 1000.0 / obs_f.max(1.0);
            let long_freeze_frac = if tr.freeze_lengths.is_empty() {
                0.0
            } else {
                tr.freeze_lengths.iter().filter(|&&l| l > 28).count() as f32
                    / tr.freeze_lengths.len() as f32
            };
            let freeze_len_entropy = freeze_entropy(&tr.freeze_lengths);
            let upd = tr.update_count.max(1) as f32;
            let bg_drift_rate = tr.bg_drift_updates as f32 / upd;
            let bg_neg_offset_rate = tr.bg_neg_offset_updates as f32 / upd;
            let bg_bounce_rate = tr.bg_bounces as f32 * 1000.0 / obs_f.max(1.0);

            // Diagnostic-only features
            let single_step_share = tr.single_step_updates as f32 / upd;
            let mut pings: Vec<f32> = tr.pings.iter().map(|&ping| ping as f32).collect();
            let ping_med = median(&mut pings);
            let n_warp_raw = tr.warps.len() as f32;
            let n_charge_raw = tr.charges.len() as f32;
            let n_dt_raw = tr.dts.len() as f32;
            let has_candidates =
                !tr.warps.is_empty() || !tr.charges.is_empty() || !tr.dts.is_empty();

            let unit_features = [
                warp_es_max,
                warp_es_top3,
                warp_es_p90,
                warp_es_med,
                warp_hi_count,
                warp_hi_rate,
                warp_clean_count,
                warp_clean_rate,
                warp_rollback_count,
                warp_surplus40_max,
                warp_surplus40_top3,
                warp_surplus60_max,
                warp_spike_max,
                warp_d2d_rel_max,
                charge_es_max,
                charge_es_top3,
                charge_es_p90,
                charge_hi_count,
                charge_clean_count,
                charge_clean_rate,
                charge_cluster_max,
                best_len,
                charge_cluster_in_20_25,
                charge_cluster_conc,
                charge_periodic_frac,
                charge_post_combat_ratio,
                charge_post_combat_diff,
                passive_snap_count,
                passive_snap_rate,
                passive_snap_clean_ratio,
                dt_es_max,
                dt_es_top3,
                dt_hi_count,
                dt_clean_count,
                dt_clean_rate,
                dt_max_deficit,
                dt_episodes as f32,
                dt_same_tick_clean,
                active_signal_types,
                charge_warp_coupled,
                charge_warp_couple_frac,
                clean_to_lag_ratio,
                lag_catchup_rate,
                long_freeze_frac,
                freeze_len_entropy,
                bg_drift_rate,
                bg_neg_offset_rate,
                bg_bounce_rate,
                obs_f,
                single_step_share,
                ping_med,
                n_warp_raw,
                n_charge_raw,
                n_dt_raw,
                total_freezes,
                if has_candidates { 1.0 } else { 0.0 },
            ];

            let score = if !has_candidates {
                0.0
            } else if let Some(m) = loaded_model {
                m.unit.probability(&unit_features)
            } else {
                f32::NAN
            };
            // Isolated evidence: at most one high-score warp / charge and no doubletap. One engine
            // stall (delayed packets dropped by the one-clc_Move-per-tick rule, then the tick base
            // correction) produces exactly one charge; see docs/ml_tickbase.md.
            let isolated = warp_hi_count + charge_hi_count <= 1.0 && dt_hi_count == 0.0;
            let score = if isolated { score * isolated_weight } else { score };

            let mut emitted_any = false;
            if has_candidates && !score.is_nan() && score >= min_score {
                // Collect candidate detection items ranked by event model score, then physical clean/severity
                enum DetItem<'b> {
                    Warp(&'b WarpRecord),
                    Charge(&'b ChargeRecord),
                    Dt(&'b DtRecord),
                }
                let mut items: Vec<(f32, u8, DetItem)> = Vec::new();
                for w in &tr.warps {
                    let s = if !w.score.is_nan() {
                        w.score + if w.is_clean { 0.25 } else { 0.0 }
                    } else if w.is_clean {
                        0.8
                    } else {
                        0.1
                    };
                    items.push((s, 0, DetItem::Warp(w)));
                }
                for c in &tr.charges {
                    let s = if !c.score.is_nan() {
                        c.score + if c.is_clean { 0.25 } else { 0.0 }
                    } else if c.is_clean {
                        0.8
                    } else {
                        0.1
                    };
                    items.push((s, 1, DetItem::Charge(c)));
                }
                for d in &tr.dts {
                    let s = if !d.score.is_nan() {
                        d.score + if d.is_clean { 0.25 } else { 0.0 }
                    } else if d.is_clean {
                        0.8
                    } else {
                        0.1
                    };
                    items.push((s, 2, DetItem::Dt(d)));
                }
                items.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                });

                let mut picked_ticks: Vec<(u8, u32)> = Vec::new();
                let mut count = 0usize;
                for (_, kind, item) in items {
                    if count >= max_detections {
                        break;
                    }
                    let tick = match item {
                        DetItem::Warp(w) => w.demo_tick,
                        DetItem::Charge(c) => c.demo_tick,
                        DetItem::Dt(d) => d.demo_tick,
                    };
                    if picked_ticks
                        .iter()
                        .any(|&(k, t)| k == kind && tick.abs_diff(t) < 20)
                    {
                        continue;
                    }
                    picked_ticks.push((kind, tick));
                    count += 1;
                    emitted_any = true;
                    let data = match item {
                        DetItem::Warp(w) => json!({
                            "type": "Warp",
                            "score": (score * 1000.0).round() / 1000.0,
                            "event_score": if w.score.is_nan() { serde_json::Value::Null } else { json!((w.score * 1000.0).round() / 1000.0) },
                            "clean": w.is_clean,
                            "d2d_rel": (w.features[0] * 10.0).round() / 10.0,
                            "hu_per_sim_rel": (w.features[1] * 10.0).round() / 10.0,
                            "surplus_40": if w.features[14].is_nan() { serde_json::Value::Null } else { json!((w.features[14] * 10.0).round() / 10.0) },
                            "spike_ratio": (w.features[12] * 10.0).round() / 10.0,
                            "dsim": w.features[4] as i64,
                            "dsrv": w.features[5] as i64,
                            "class": w.class_name,
                            "weapon": w.weapon_name,
                        }),
                        DetItem::Charge(c) => json!({
                            "type": "TickCharge",
                            "score": (score * 1000.0).round() / 1000.0,
                            "event_score": if c.score.is_nan() { serde_json::Value::Null } else { json!((c.score * 1000.0).round() / 1000.0) },
                            "clean": c.is_clean,
                            "frozen_ticks": c.frozen_ticks,
                            "dsim_snap": c.features[2] as i64,
                            "move_ratio": (c.features[8] * 100.0).round() / 100.0,
                            "after_own_combat": c.after_own_combat,
                            "class": c.class_name,
                            "weapon": c.weapon_name,
                        }),
                        DetItem::Dt(d) => json!({
                            "type": "Doubletap",
                            "stream": d.stream,
                            "score": (score * 1000.0).round() / 1000.0,
                            "event_score": if d.score.is_nan() { serde_json::Value::Null } else { json!((d.score * 1000.0).round() / 1000.0) },
                            "clean": d.is_clean,
                            "deficit_ticks": d.features[0] as i64,
                            "effective_gap": d.features[2] as i64,
                            "lag_excuse_ratio": (d.features[8] * 100.0).round() / 100.0,
                            "class": d.class_name,
                            "weapon": d.weapon_name,
                        }),
                    };
                    detections.push(Detection {
                        tick,
                        algorithm: ALGORITHM_NAME.to_string(),
                        player: sid,
                        data,
                    });
                }

                // Fallback: if player scored >= min_score solely via passive recharge snaps
                if !emitted_any && !tr.passive_snap_events.is_empty() {
                    for &(tick, cls, ref wep) in tr.passive_snap_events.iter().take(max_detections) {
                        detections.push(Detection {
                            tick,
                            algorithm: ALGORITHM_NAME.to_string(),
                            player: sid,
                            data: json!({
                                "type": "PassiveCharge",
                                "score": (score * 1000.0).round() / 1000.0,
                                "passive_snap_count": tr.passive_snaps,
                                "class": cls,
                                "weapon": wep,
                            }),
                        });
                    }
                }
            }

            self.warps.extend(tr.warps);
            self.charges.extend(tr.charges);
            self.dts.extend(tr.dts);
            self.units.push(UnitRecord {
                player: sid,
                observed_ticks: tr.observed_srv_ticks,
                has_candidates,
                score,
                features: unit_features,
            });
        }

        detections.sort_by_key(|d| (d.tick, d.player));
        Ok(detections)
    }
}

pub fn create() -> Box<dyn CheatAlgorithm<'static> + Send> {
    Box::new(MlTickbase::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::cheat_analyser_base::WeaponEntity;
    use steamid_ng::SteamID;
    use tf_demo_parser::demo::parser::analyser::{Class, Team, UserId, UserInfo};

    const STEAM_ID: &str = "[U:1:12345678]";

    #[test]
    fn upgrade_maps_skip_freaky_fair_and_mvm_only() {
        for map in ["cp_freaky_fair", "maps/CP_FREAKY_FAIR.bsp", "mvm_mannhattan", r"workshop\MvM_Rottenburg.ugc123"] {
            assert!(is_upgrade_map(map), "{map}");
        }
        for map in ["koth_slasher", "cp_freaky_fairground", "cp_badlands", ""] {
            assert!(!is_upgrade_map(map), "{map}");
        }
    }

    fn test_ps() -> ParserState {
        ParserState::new(24, |_| false, false)
    }

    fn encode_simtime(simtick: i64, entindex: u32) -> u16 {
        let base = 100 * ((simtick - (entindex % 32) as i64) / 100);
        ((simtick - base) & 0xFF) as u16
    }

    fn make_player(
        ent: u32,
        class: Class,
        pos: Vector,
        simtick: i64,
        wep: Option<EntityId>,
    ) -> Player {
        Player {
            entity: EntityId::from(ent),
            position: pos,
            health: 125,
            max_health: 125,
            class,
            team: Team::Red,
            state: PlayerState::Alive,
            info: Some(UserInfo {
                classes: Default::default(),
                name: "TestPlayer".to_string(),
                user_id: UserId::from(1u16),
                steam_id: STEAM_ID.to_string(),
                entity_id: EntityId::from(ent),
                team: Team::Red,
            }),
            simtime: encode_simtime(simtick, ent),
            in_pvs: true,
            active_weapon: wep,
            flags: 1,
            ..Default::default()
        }
    }

    fn setup(item_def: Option<u16>, wep_class: &str) -> (MlTickbase, CheatAnalyserState, u64) {
        let mut state = CheatAnalyserState::default();
        let sid = u64::from(SteamID::from_steam3(STEAM_ID).unwrap());
        state.set_entid_to_userid(EntityId::from(1u32), UserId::from(1u16));
        state.set_userid_to_id64(UserId::from(1u16), sid);
        let wep_ent = EntityId::from(100u32);
        state.weapons.insert(
            wep_ent,
            WeaponEntity {
                entity: wep_ent,
                class_name: wep_class.to_string(),
                item_def_index: item_def,
            },
        );
        let mut algo = MlTickbase::new();
        algo.params
            .insert("enabled".to_string(), Parameter::Bool(true));
        algo.params
            .insert("min_observed_ticks".to_string(), Parameter::Int(10));
        (algo, state, sid)
    }

    fn step(
        algo: &mut MlTickbase,
        state: &mut CheatAnalyserState,
        class: Class,
        srv: u32,
        sim: i64,
        pos: Vector,
    ) {
        state.tick = srv.into();
        state.server_tick = srv;
        state.players = vec![make_player(1, class, pos, sim, Some(EntityId::from(100u32)))];
        state.sim_ticks.insert(EntityId::from(1u32), sim);
        state.refresh_fast();
        algo.on_tick(state, &test_ps()).unwrap();
    }

    #[test]
    fn test_warp_candidate_and_surplus() {
        let (mut algo, mut state, _) = setup(Some(45), "CTFScatterGun");
        let mut x = 0.0_f32;
        for srv in 100..135 {
            x += 6.0;
            step(&mut algo, &mut state, Class::Scout, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        // Short 7-tick AC-mode warp (42 HU in 1 tick, sim rolled back)
        x += 42.0;
        step(&mut algo, &mut state, Class::Scout, 135, 139, Vector { x, y: 0.0, z: 0.0 });
        for srv in 136..155 {
            x += 6.0;
            step(&mut algo, &mut state, Class::Scout, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        algo.finish().unwrap();
        assert_eq!(algo.warps.len(), 1, "expected 1 warp candidate");
        assert!(algo.warps[0].is_clean, "short AC-mode warp must be clean");
        assert!(
            algo.warps[0].features[14] > 4.0,
            "surplus_40 should be strongly positive, got {}",
            algo.warps[0].features[14]
        );
    }

    #[test]
    fn test_two_stage_lag_catchup_zero_surplus() {
        let (mut algo, mut state, _) = setup(Some(18), "CTFRocketLauncher");
        let mut x = 0.0_f32;
        for srv in 100..135 {
            x += 3.6;
            step(&mut algo, &mut state, Class::Soldier, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        // 18-tick freeze
        for srv in 135..153 {
            step(&mut algo, &mut state, Class::Soldier, srv, 138, Vector { x, y: 0.0, z: 0.0 });
        }
        // Packet 1 (1 cmd), Packet 2 (10 cmds), Packet 3 (9 cmds, sim rollback + large d2d)
        x += 3.6;
        step(&mut algo, &mut state, Class::Soldier, 153, 139, Vector { x, y: 0.0, z: 0.0 });
        x += 36.0;
        step(&mut algo, &mut state, Class::Soldier, 154, 158, Vector { x, y: 0.0, z: 0.0 });
        x += 32.4;
        step(&mut algo, &mut state, Class::Soldier, 155, 159, Vector { x, y: 0.0, z: 0.0 });
        for srv in 156..175 {
            x += 3.6;
            step(&mut algo, &mut state, Class::Soldier, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        algo.finish().unwrap();
        assert!(
            algo.warps.iter().all(|w| !w.is_clean),
            "two-stage lag catchup must not produce a clean warp"
        );
        assert!(
            algo.units[0].features[42] > 0.0,
            "lag_catchup_rate must be positive"
        );
    }

    #[test]
    fn test_fakelag_conserves_distance_and_not_charge() {
        let (mut algo, mut state, _) = setup(Some(45), "CTFScatterGun");
        let mut x = 0.0_f32;
        for srv in 100..125 {
            x += 6.0;
            step(&mut algo, &mut state, Class::Scout, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        let mut srv = 125u32;
        let mut last_sim = 128i64;
        for _ in 0..4 {
            for _ in 0..14 {
                step(&mut algo, &mut state, Class::Scout, srv, last_sim, Vector { x, y: 0.0, z: 0.0 });
                srv += 1;
            }
            x += 15.0 * 6.0;
            last_sim = srv as i64 + 4;
            step(&mut algo, &mut state, Class::Scout, srv, last_sim, Vector { x, y: 0.0, z: 0.0 });
            srv += 1;
        }
        algo.finish().unwrap();
        assert!(algo.warps.iter().all(|w| !w.is_clean), "fakelag must not produce clean warps");
        assert!(algo.charges.iter().all(|c| !c.is_clean), "fakelag must not produce clean charges");
    }

    #[test]
    fn test_active_and_passive_charge_captured() {
        let (mut algo, mut state, _) = setup(Some(18), "CTFRocketLauncher");
        let mut x = 0.0_f32;
        let mut srv = 100u32;
        // Normal running + active 18-tick charge
        for _ in 0..15 {
            x += 3.6;
            step(&mut algo, &mut state, Class::Soldier, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
            srv += 1;
        }
        let frozen_sim = (srv - 1) as i64 + 4;
        for _ in 0..18 {
            step(&mut algo, &mut state, Class::Soldier, srv, frozen_sim, Vector { x, y: 0.0, z: 0.0 });
            srv += 1;
        }
        x += 3.6;
        step(&mut algo, &mut state, Class::Soldier, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        srv += 1;
        for _ in 0..15 {
            x += 3.6;
            step(&mut algo, &mut state, Class::Soldier, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
            srv += 1;
        }
        // Passive recharge sawtooth snap: drop 1 cmd 4 times (dsrv=2, dsim=1) so offset drifts +4 -> +3 -> +2 -> +1 -> 0,
        // then AdjustPlayerTimeBase snaps dsim=+5 back to offset=+4 with 1 tick of movement.
        let mut sim = (srv - 1) as i64 + 4;
        for _ in 0..4 {
            step(&mut algo, &mut state, Class::Soldier, srv, sim, Vector { x, y: 0.0, z: 0.0 });
            srv += 1;
            sim += 1;
            x += 3.6;
            step(&mut algo, &mut state, Class::Soldier, srv, sim, Vector { x, y: 0.0, z: 0.0 });
            srv += 1;
        }
        x += 3.6;
        step(&mut algo, &mut state, Class::Soldier, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });

        algo.finish().unwrap();
        assert_eq!(algo.charges.iter().filter(|c| c.is_clean).count(), 1);
        assert!(algo.units[0].features[27] >= 1.0, "expected passive_snap_count >= 1");
    }

    #[test]
    fn halloween_speed_boost_allows_half_interval_scattergun_shots() {
        let (mut algo, mut state, _) = setup(Some(13), "CTFScatterGun");
        for srv in 100u32..=205 {
            state.tick = srv.into();
            state.server_tick = srv;
            let sim = srv as i64 + 4;
            let mut player = make_player(1, Class::Scout, Vector::default(), sim, Some(EntityId::from(100u32)));
            if srv < 160 {
                player.cond_ex2 = 1 << (72 - 64);
            }
            if matches!(srv, 120 | 141 | 180 | 201) {
                algo.shots.push(PendingShot {
                    entity: player.entity,
                    stream: FireStream::FireBullets,
                    origin: None,
                    proj_subtype: None,
                });
            }
            state.sim_ticks.insert(player.entity, sim);
            state.players = vec![player];
            state.refresh_fast();
            algo.on_tick(&state, &test_ps()).unwrap();
        }
        algo.finish().unwrap();
        assert_eq!(algo.dts.len(), 1);
        assert_eq!(algo.dts[0].demo_tick, 201);
    }

    #[test]
    fn test_doubletap_captured_and_lag_excused() {
        // Clean same-tick FaN doubletap
        let (mut algo, mut state, _) = setup(Some(45), "CTFScatterGun");
        for srv in 100..112 {
            step(&mut algo, &mut state, Class::Scout, srv, srv as i64 + 4, Vector { x: 0.0, y: 0.0, z: 0.0 });
        }
        algo.shots.push(PendingShot {
            entity: EntityId::from(1u32),
            stream: FireStream::FireBullets,
            origin: None,
            proj_subtype: None,
        });
        algo.shots.push(PendingShot {
            entity: EntityId::from(1u32),
            stream: FireStream::FireBullets,
            origin: None,
            proj_subtype: None,
        });
        step(&mut algo, &mut state, Class::Scout, 112, 116, Vector { x: 0.0, y: 0.0, z: 0.0 });
        algo.finish().unwrap();
        assert_eq!(algo.dts.len(), 1);
        assert!(algo.dts[0].is_clean);

        // Lag-batched FaN shots (22-tick choke) -> NOT clean
        let (mut algo2, mut state2, _) = setup(Some(45), "CTFScatterGun");
        for srv in 100..110 {
            step(&mut algo2, &mut state2, Class::Scout, srv, srv as i64 + 4, Vector { x: 0.0, y: 0.0, z: 0.0 });
        }
        for srv in 110..131 {
            step(&mut algo2, &mut state2, Class::Scout, srv, 113, Vector { x: 0.0, y: 0.0, z: 0.0 });
        }
        algo2.shots.push(PendingShot {
            entity: EntityId::from(1u32),
            stream: FireStream::FireBullets,
            origin: None,
            proj_subtype: None,
        });
        algo2.shots.push(PendingShot {
            entity: EntityId::from(1u32),
            stream: FireStream::FireBullets,
            origin: None,
            proj_subtype: None,
        });
        step(&mut algo2, &mut state2, Class::Scout, 131, 135, Vector { x: 0.0, y: 0.0, z: 0.0 });
        algo2.finish().unwrap();
        assert!(algo2.dts.iter().all(|d| !d.is_clean));
    }

    #[test]
    fn test_rubberband_and_payload_cart_features() {
        let (mut algo, mut state, _) = setup(Some(13), "CTFScatterGun");
        let mut x = 0.0_f32;
        for srv in 100..125 {
            x += 6.0;
            step(&mut algo, &mut state, Class::Scout, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        // Jump forward +60 HU then instant rubberband -60 HU next tick
        x += 60.0;
        step(&mut algo, &mut state, Class::Scout, 125, 129, Vector { x, y: 0.0, z: 0.0 });
        x -= 60.0;
        step(&mut algo, &mut state, Class::Scout, 126, 130, Vector { x, y: 0.0, z: 0.0 });
        for srv in 127..142 {
            x += 6.0;
            step(&mut algo, &mut state, Class::Scout, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        algo.finish().unwrap();
        assert_eq!(algo.warps.len(), 1);
        assert!(!algo.warps[0].is_clean);
        assert!(algo.warps[0].features[24] < -0.55, "rubberband_cos_1 should be < -0.55");
    }

    #[test]
    fn test_warp_with_aa_choke_and_immediate_recharge() {
        let (mut algo, mut state, _) = setup(Some(45), "CTFScatterGun");
        let mut x = 0.0_f32;
        let mut srv = 100u32;
        // Steady dsrv=3, dsim=3 anti-aim choking before warp
        for _ in 0..10 {
            srv += 2;
            x += 18.0;
            step(&mut algo, &mut state, Class::Scout, srv, srv as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
            srv += 1;
        }
        // Warp 20 ticks (120 HU in 1 tick, sim advances 1)
        x += 120.0;
        let warp_srv = srv;
        step(&mut algo, &mut state, Class::Scout, warp_srv, warp_srv as i64 + 2, Vector { x, y: 0.0, z: 0.0 });
        // 5 ticks normal movement, then 12-tick active recharge starting at +5 ticks
        for i in 1..=5 {
            x += 6.0;
            step(&mut algo, &mut state, Class::Scout, warp_srv + i, (warp_srv + i) as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        let frozen_sim = (warp_srv + 5) as i64 + 4;
        for i in 6..=17 {
            step(&mut algo, &mut state, Class::Scout, warp_srv + i, frozen_sim, Vector { x, y: 0.0, z: 0.0 });
        }
        x += 6.0;
        step(&mut algo, &mut state, Class::Scout, warp_srv + 18, (warp_srv + 18) as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        for i in 19..=32 {
            x += 6.0;
            step(&mut algo, &mut state, Class::Scout, warp_srv + i, (warp_srv + i) as i64 + 4, Vector { x, y: 0.0, z: 0.0 });
        }
        algo.finish().unwrap();
        assert_eq!(algo.warps.len(), 1);
        assert!(algo.warps[0].is_clean, "warp with AA choke + immediate recharge must stay clean");
        assert_eq!(algo.warps[0].features[16], 0.0, "pre_freeze_ticks_12 must be 0.0");
    }

    #[test]
    fn test_model_feature_name_mismatch_returns_none() {
        let bad_json = r#"{"unit":{"features":["wrong"],"trees":[]},"warp":{"features":[],"trees":[]},"charge":{"features":[],"trees":[]},"dt":{"features":[],"trees":[]}}"#;
        assert!(Model::new(bad_json).is_none());
        assert!(model().is_some());
    }

    /// With two entities of the same SteamID, the one out of sight resets the track in every tick: the
    /// next sample starts over, and only an entity in sight that comes last leaves the track initialized.
    #[test]
    fn entities_with_the_same_steamid_share_a_track() {
        for visible_last in [true, false] {
            let (mut algo, mut state, _) = setup(Some(45), "CTFScatterGun");
            for srv in 100..120u32 {
                state.tick = srv.into();
                state.server_tick = srv;
                let pos = Vector { x: srv as f32 * 6.0, y: 0.0, z: 0.0 };
                let visible = make_player(1, Class::Scout, pos, srv as i64 + 4, None);
                let hidden = Player { in_pvs: false, ..make_player(2, Class::Scout, pos, 50, None) };
                state.players = if visible_last { vec![hidden, visible] } else { vec![visible, hidden] };
                for entity in 1..=2u32 {
                    state.sim_ticks.insert(EntityId::from(entity), srv as i64 + 4);
                }
                state.refresh_fast();
                algo.on_tick(&state, &test_ps()).unwrap();
                let track = &algo.tracks[usize::from(state.fast.players[0].pid)];
                assert_eq!(track.initialized, visible_last, "tick {srv}");
                assert_eq!(track.update_count, 0, "tick {srv}");
            }
        }
    }

    #[test]
    fn movement_conds_include_the_player_helpers() {
        for bit in 0..128u32 {
            let mut player = Player::default();
            let word = 1 << (bit % 32);
            match bit / 32 {
                0 => player.cond = word,
                1 => player.cond_ex = word,
                2 => player.cond_ex2 = word,
                _ => player.cond_ex3 = word,
            }
            let others = [6, 7, 17, 91, 95, 96, 97, 98, 99, 120, 121, 127];
            let expected = player.is_blastjumping()
                || player.is_knocked_into_air()
                || player.has_special_movement_cond()
                || others.contains(&bit);
            assert_eq!(has_cond(&player, MOVEMENT_CONDS), expected, "{bit}");
        }
    }
}
