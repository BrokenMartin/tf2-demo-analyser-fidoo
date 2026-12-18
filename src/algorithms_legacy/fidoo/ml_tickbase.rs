//! Legacy version of `src/algorithms/fidoo/ml_tickbase.rs` for builds with the `legacy` feature, frozen on 2026-12-18.
//! See docs/fast_parser.md. standard-hash: 8137bc5a5afd32f3
//!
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
//! embedded player LightGBM model (`unit`) stored in `assets/legacy/ml_tickbase_model.json`.
//!
//! `examples/dump_ml_tickbase_features.rs` dumps the features for model training and exploration.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use steamid_ng::SteamID;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gameevent_gen::GameEvent;
use tf_demo_parser::demo::message::gameevent::GameEventMessage;
use tf_demo_parser::demo::message::packetentities::{EntityId, UpdateType};
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::sendprop::{SendProp, SendPropIdentifier};
use tf_demo_parser::demo::vector::{Vector, VectorXY};
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Class, Player, PlayerState};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{handle_to_entid, resolve_recorder_sid, FxHashMap};

const ALGORITHM_NAME: &str = "fidoo/ml_tickbase";
const TICK_INTERVAL: f32 = 0.015;
const MAX_WARP_DIST_3D: f32 = 230.0;
const MOVEMENT_COND_GRACE_TICKS: u32 = 18;
const WARP_LOOKAHEAD_TICKS: u32 = 12;
const CHARGE_LOOKAHEAD_TICKS: u32 = 12;
const HISTORY_WINDOW_TICKS: u32 = 80;
const POST_COMBAT_WINDOW_TICKS: u32 = 200;
const MINIGUN_FIRING_STATE: i64 = 2;
const MINIGUN_EVENTS_PER_TICK: f32 = 1.2;
const MINIGUN_WINDOW_TICKS: u32 = 20;

const MINIGUN_STATE_PROP: SendPropIdentifier =
    SendPropIdentifier::new("DT_WeaponMinigun", "m_iWeaponState");

// TF_COND bit masks (from tf_shareddefs.h)
const COND_TELEPORTED: u32 = 1 << 6;
const COND_TAUNTING: u32 = 1 << 7;
const COND_SHIELD_CHARGE: u32 = 1 << 17;
const COND_EX2_RUNE_HASTE: u32 = 1 << (91 - 64);
const COND_EX2_RUNE_PRECISION: u32 = 1 << (95 - 64);
const COND_EX3_RUNE_AGILITY: u32 = 1; // bit 96 (96 - 96)
const COND_EX3_GRAPPLING_MASK: u32 = (1 << (97 - 96))
    | (1 << (98 - 96))
    | (1 << (99 - 96))
    | (1 << (120 - 96))
    | (1 << (121 - 96));
const COND_EX3_RUNE_KNOCKOUT: u32 = 1 << (103 - 96);
const COND_EX3_RUNE_KING: u32 = 1 << (109 - 96);
const COND_EX3_KING_BUFFED: u32 = 1 << (113 - 96);
const COND_EX3_ROCKETPACK: u32 = 1 << (127 - 96);

const EMBEDDED_MODEL_JSON: &str = include_str!("../../../assets/legacy/ml_tickbase_model.json");
static MODEL: OnceLock<Option<Model>> = OnceLock::new();

#[derive(Deserialize, Clone)]
struct Tree {
    feature: Vec<usize>,
    threshold: Vec<f32>,
    left: Vec<i32>,
    right: Vec<i32>,
    default_left: Vec<bool>,
    missing: Vec<u8>,
    leaf: Vec<f64>,
}

impl Tree {
    fn predict(&self, x: &[f32]) -> f64 {
        if self.feature.is_empty() {
            return self.leaf.first().copied().unwrap_or(0.0);
        }
        let mut node: i32 = 0;
        while node >= 0 {
            let n = node as usize;
            let mut v = x[self.feature[n]];
            let m = self.missing[n];
            let is_nan = v.is_nan();
            let go_default = match m {
                2 => is_nan,
                1 => is_nan || v.abs() <= 1e-35,
                _ => false,
            };
            if m != 2 && is_nan {
                v = 0.0;
            }
            let left = if go_default {
                self.default_left[n]
            } else {
                v <= self.threshold[n]
            };
            node = if left { self.left[n] } else { self.right[n] };
        }
        self.leaf[!node as usize]
    }
}

#[derive(Deserialize)]
struct Booster {
    features: Vec<String>,
    trees: Vec<Tree>,
}

impl Booster {
    fn probability(&self, x: &[f32]) -> f32 {
        let raw: f64 = self.trees.iter().map(|t| t.predict(x)).sum();
        (1.0 / (1.0 + (-raw).exp())) as f32
    }
}

#[derive(Deserialize)]
struct Model {
    unit: Booster,
    warp: Booster,
    charge: Booster,
    dt: Booster,
}

fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            let model: Model = serde_json::from_str(EMBEDDED_MODEL_JSON).ok()?;
            let ok = model.unit.features == unit_feature_names()
                && model.warp.features == warp_feature_names()
                && model.charge.features == charge_feature_names()
                && model.dt.features == dt_feature_names();
            ok.then_some(model)
        })
        .as_ref()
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

#[derive(Clone, Copy, Debug)]
struct HistEntry {
    srv: u32,
    dx: f32,
    dy: f32,
    d2d: f32,
    dsrv: u32,
    dsim: i64,
    offset: i64,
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
    first_after_dx: f32,
    first_after_dy: f32,
    first_after_d2d: f32,
    has_first_after: bool,
    after_sum_d2d: f32,
    after_ticks_observed: u32,
    min_after_hu: f32,
    after_drift_samples: u32,
    after_samples: u32,
    after_max_dsrv: u32,
    after_neg_offset: u32,
    after_bounce_samples: u32,
    last_after_dx: f32,
    last_after_dy: f32,
    last_after_d2d: f32,
    last_after_srv: u32,
    last_after_unit_tick: bool,
    rubberband_cos_1: f32,
    rubberband_cos_4: f32,
    ticks_waited: u32,
    in_movement_cond: bool,
}

#[derive(Clone, Debug)]
struct PendingCharge {
    demo_tick: u32,
    start_srv: u32,
    resume_srv: u32,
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

#[derive(Default, Clone)]
struct PlayerTrack {
    initialized: bool,
    pvs_updates: u32,
    pvs_enter_srv: u32,
    last_class: Class,
    last_health: u16,
    last_srv: u32,
    last_snap_srv: u32,
    last_demo: u32,
    last_sim: i64,
    last_pos: Vector,
    last_offset: i64,
    last_hu_per_sim: f32,
    frozen_snaps: u32,
    recent_hu_per_tick: VecDeque<f32>,
    history: VecDeque<HistEntry>,
    sim_hist: VecDeque<(u32, i64)>,
    last_movement_cond_tick: u32,
    last_solo_freeze_srv: Option<u32>,
    last_combat_srv: Option<u32>,
    pending_warp: Option<PendingWarp>,
    pending_charge: Option<PendingCharge>,
    last_fire_bullets: Option<ShotRecord>,
    last_anim_attack: Option<ShotRecord>,
    last_projectile: Option<ShotRecord>,
    deliveries: FxHashMap<EntityId, VecDeque<(u32, u32)>>,
    // Whole-demo per-player accumulators (preserved across PVS exits / respawns)
    observed_srv_ticks: u32,
    post_combat_alive_ticks: u32,
    update_count: u32,
    single_step_updates: u32,
    lag_catchup_bursts: u32,
    bg_drift_updates: u32,
    bg_neg_offset_updates: u32,
    bg_bounces: u32,
    freeze_lengths: Vec<u16>,
    passive_snaps: u32,
    passive_snap_events: Vec<(u32, u32, &'static str, String)>,
    pings: Vec<f32>,
    warps: Vec<WarpRecord>,
    charges: Vec<ChargeRecord>,
    dts: Vec<DtRecord>,
    last_class_name: &'static str,
    last_weapon_name: String,
}

impl PlayerTrack {
    fn reset_pvs(&mut self) {
        self.initialized = false;
        self.pvs_updates = 0;
        self.pvs_enter_srv = 0;
        self.last_hu_per_sim = 0.0;
        self.frozen_snaps = 0;
        self.recent_hu_per_tick.clear();
        self.history.clear();
        self.sim_hist.clear();
        self.last_fire_bullets = None;
        self.last_anim_attack = None;
        self.last_projectile = None;
        self.deliveries.clear();
    }

    fn avg_recent_hu(&self) -> f32 {
        if self.recent_hu_per_tick.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.recent_hu_per_tick.iter().sum();
        sum / self.recent_hu_per_tick.len() as f32
    }

    fn max_recent_hu(&self) -> f32 {
        self.recent_hu_per_tick
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
    }

    fn push_recent_hu(&mut self, hu: f32) {
        self.recent_hu_per_tick.push_back(hu);
        while self.recent_hu_per_tick.len() > 4 {
            self.recent_hu_per_tick.pop_front();
        }
    }

    fn push_history(&mut self, entry: HistEntry) {
        self.history.push_back(entry);
        while self
            .history
            .front()
            .is_some_and(|h| entry.srv.saturating_sub(h.srv) > HISTORY_WINDOW_TICKS)
        {
            self.history.pop_front();
        }
    }

    fn is_clock_drift_update(dsrv: u32, dsim: i64, offset: i64) -> bool {
        dsim != dsrv as i64 || dsim <= 0 || !(0..7).contains(&offset)
    }

    fn is_impossible_tick_bounce(
        prev_dx: f32,
        prev_dy: f32,
        prev_d2d: f32,
        dx: f32,
        dy: f32,
        d2d: f32,
    ) -> bool {
        if prev_d2d < 2.0 || d2d < 2.0 {
            return false;
        }
        let cos_a = (prev_dx * dx + prev_dy * dy) / (prev_d2d * d2d);
        cos_a < -0.70
    }

    fn drift_stats(&self, start_srv: u32, end_srv: u32) -> (f32, f32, u32) {
        let mut total = 0u32;
        let mut drift = 0u32;
        let mut neg = 0u32;
        let mut max_dsrv = 0u32;
        for h in self.history.iter().rev() {
            if h.srv > end_srv {
                continue;
            }
            if h.srv < start_srv {
                break;
            }
            total += 1;
            if Self::is_clock_drift_update(h.dsrv, h.dsim, h.offset) {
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
            (
                drift as f32 / total as f32,
                neg as f32 / total as f32,
                max_dsrv,
            )
        }
    }

    fn zero_offset_frac(&self, start_srv: u32, end_srv: u32) -> f32 {
        let mut total = 0u32;
        let mut zeros = 0u32;
        for h in self.history.iter().rev() {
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
        let mut next_entry: Option<&HistEntry> = None;
        for h in self.history.iter().rev() {
            if h.srv > end_srv {
                continue;
            }
            if h.srv < start_srv {
                break;
            }
            if let Some(next) = next_entry {
                if next.srv.saturating_sub(h.srv) == 1
                    && h.dsrv == 1
                    && h.dsim == 1
                    && next.dsrv == 1
                    && next.dsim == 1
                    && Self::is_impossible_tick_bounce(
                        h.dx, h.dy, h.d2d, next.dx, next.dy, next.d2d,
                    )
                {
                    bounces += 1;
                }
            }
            next_entry = Some(h);
        }
        bounces
    }

    fn pre_freeze_stats(
        &self,
        warp_start_srv: u32,
        window: u32,
        est_hu: f32,
        burst_d2d: f32,
    ) -> (f32, f32) {
        let start = warp_start_srv.saturating_sub(window);
        let mut freeze_ticks = 0u32;
        let mut stalled_dist = 0.0f32;
        for h in self.history.iter().rev() {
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
        (
            freeze_ticks as f32,
            stalled_dist / burst_d2d.max(1.0),
        )
    }

    fn surplus_over(&self, win_start: u32, win_end: u32, min_span: u32, baseline_hu: f32, class_base_hu: f32) -> f32 {
        let mut sum_d2d = 0.0f32;
        let mut oldest_srv: Option<u32> = None;
        let mut newest_srv: Option<u32> = None;
        for h in self.history.iter().rev() {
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

    fn max_sim_step_30(&self, srv: u32) -> i64 {
        let mut best = 0i64;
        let mut prev: Option<i64> = None;
        for &(t, sim) in self
            .sim_hist
            .iter()
            .filter(|(t, _)| srv.saturating_sub(*t) <= 30)
        {
            let _ = t;
            if let Some(p) = prev.filter(|p| sim - p < 100) {
                best = best.max(sim - p);
            }
            prev = Some(sim);
        }
        best
    }

    fn had_recent_lag_event(&self, curr_srv: u32, window: u32) -> bool {
        for h in self.history.iter().rev() {
            if curr_srv.saturating_sub(h.srv) > window {
                break;
            }
            if h.dsrv >= 4 || h.dsim >= 5 || h.dsim < 0 || h.offset < 0 {
                return true;
            }
        }
        false
    }

    fn had_recent_passive_lag_event(&self, curr_srv: u32, window: u32) -> bool {
        for h in self.history.iter().rev() {
            if curr_srv.saturating_sub(h.srv) > window {
                break;
            }
            if h.dsrv >= 4 || h.dsim >= 5 || h.dsim < 0 || h.offset < -2 {
                return true;
            }
        }
        false
    }

    fn had_recent_dt_lag_event(&self, curr_srv: u32, window: u32) -> bool {
        for h in self.history.iter().rev() {
            if curr_srv.saturating_sub(h.srv) > window {
                break;
            }
            if h.dsrv >= 4 || h.dsim >= 5 || h.offset < 0 {
                return true;
            }
        }
        false
    }

    fn last_history_dsim(&self) -> i64 {
        self.history.back().map(|h| h.dsim).unwrap_or(1)
    }
}

pub struct MlTickbase {
    params: Parameters,
    tracks: FxHashMap<u64, PlayerTrack>,
    last_spawn_tick: FxHashMap<u64, u32>,
    last_teleport_tick: FxHashMap<u64, u32>,
    pending_shots: Vec<PendingShot>,
    seen_projectiles: HashSet<EntityId>,
    minigun_state: FxHashMap<EntityId, i64>,
    firing_hist: FxHashMap<EntityId, VecDeque<(u32, u32)>>,
    last_interp_frame: FxHashMap<EntityId, i64>,
    interp_teleport_ents: HashSet<EntityId>,
    last_server_tick: u32,
    recorder_sid: Option<u64>,
    is_mvm_map: bool,
    map_checked: bool,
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
                ("enabled".to_string(), Parameter::Bool(false)),
                ("min_score".to_string(), Parameter::Float(0.80)),
                ("min_observed_ticks".to_string(), Parameter::Int(300)),
                ("max_detections".to_string(), Parameter::Int(15)),
                // Score multiplier for players whose only evidence is one warp or charge event
                // (no doubletap): a lone freeze or burst is what a network stall looks like.
                ("isolated_weight".to_string(), Parameter::Float(0.80)),
            ]),
            tracks: FxHashMap::default(),
            last_spawn_tick: FxHashMap::default(),
            last_teleport_tick: FxHashMap::default(),
            pending_shots: Vec::new(),
            seen_projectiles: HashSet::new(),
            minigun_state: FxHashMap::default(),
            firing_hist: FxHashMap::default(),
            last_interp_frame: FxHashMap::default(),
            interp_teleport_ents: HashSet::new(),
            last_server_tick: 0,
            recorder_sid: None,
            is_mvm_map: false,
            map_checked: false,
            warps: Vec::new(),
            charges: Vec::new(),
            dts: Vec::new(),
            units: Vec::new(),
        }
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

    fn has_warp_excluding_cond(player: &Player) -> bool {
        player.is_blastjumping()
            || player.is_knocked_into_air()
            || player.has_special_movement_cond()
            || (player.cond & (COND_TELEPORTED | COND_TAUNTING | COND_SHIELD_CHARGE)) != 0
            || (player.cond_ex2 & (COND_EX2_RUNE_HASTE | COND_EX2_RUNE_PRECISION)) != 0
            || (player.cond_ex3
                & (COND_EX3_RUNE_AGILITY | COND_EX3_GRAPPLING_MASK | COND_EX3_ROCKETPACK))
                != 0
    }

    fn has_firerate_modifying_cond(player: &Player) -> bool {
        (player.cond_ex2 & COND_EX2_RUNE_HASTE) != 0
            || (player.cond_ex3
                & (COND_EX3_RUNE_KING | COND_EX3_KING_BUFFED | COND_EX3_RUNE_KNOCKOUT))
                != 0
    }

    fn weapon_min_fire_ticks(
        item_def: Option<u16>,
        class_name: &str,
        stream: FireStream,
        proj_subtype: Option<i64>,
    ) -> Option<(i64, bool)> {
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
                    19 | 206 | 308 | 996 | 1007 | 1151 => Some((39, false)),
                    130 => Some((29, false)),
                    1150 => Some((33, false)),
                    20 | 207 | 265 | 661 => Some((39, false)),
                    18 | 205 | 127 | 228 | 237 | 414 | 513 | 658 | 1085 => Some((51, false)),
                    997 | 1055 => Some((40, false)),
                    305 | 1079 => Some((90, false)),
                    39 | 351 | 740 | 595 | 1081 => Some((120, false)),
                    17 | 204 | 36 | 412 => Some((7, true)),
                    _ => None,
                };
                if mapped.is_some() {
                    return mapped;
                }
            }
            return match class_name {
                "CTFGrenadeLauncher" | "CTFCannon" => Some((39, false)),
                "CTFPipebombLauncher" => Some((29, false)),
                "CTFRocketLauncher" | "CTFRocketLauncher_DirectHit" => Some((51, false)),
                "CTFShotgun_BuildingRescue" => Some((40, false)),
                "CTFCrossbow" => Some((90, false)),
                "CTFFlareGun" | "CTFFlareGun_Revenge" => Some((120, false)),
                "CTFSyringeGun" => Some((7, true)),
                _ => match proj_subtype {
                    Some(0) | Some(2) => Some((39, false)),
                    Some(1) => Some((29, false)),
                    _ => None,
                },
            };
        }

        if let Some(id) = item_def {
            let mapped = match id {
                45 | 448 | 1078 => Some((20, false)),
                220 => return (stream == FireStream::FireBullets).then_some((23, false)),
                13 | 200 | 669 | 772 | 1103 => Some((40, false)),
                773 => return (stream == FireStream::FireBullets).then_some((8, true)),
                23 | 209 | 22 | 160 | 294 | 450 | 30666 => {
                    return (stream == FireStream::FireBullets).then_some((9, true))
                }
                424 => return (stream == FireStream::FireBullets).then_some((8, true)),
                15 | 41 | 202 | 298 | 312 | 654 | 811 | 850 => {
                    return (stream == FireStream::FireBullets).then_some((7, true))
                }
                425 => Some((34, false)),
                9 | 10 | 11 | 12 | 199 | 141 | 415 | 527 | 1141 | 1153 => Some((40, false)),
                61 | 460 | 1006 => Some((39, false)),
                24 | 210 | 161 | 224 | 525 | 1142 => Some((32, false)),
                751 => return (stream == FireStream::FireBullets).then_some((8, true)),
                16 | 203 | 1149 => return (stream == FireStream::FireBullets).then_some((7, true)),
                _ => None,
            };
            if mapped.is_some() {
                return mapped;
            }
        }

        if stream == FireStream::FireBullets {
            match class_name {
                "CTFScatterGun" => Some((20, false)),
                "CTFMinigun" => Some((7, true)),
                "CTFPistol"
                | "CTFPistol_Scout"
                | "CTFPistol_ScoutPrimary"
                | "CTFPistol_ScoutSecondary" => Some((8, true)),
                "CTFRevolver" => Some((32, false)),
                "CTFSMG" => Some((7, true)),
                s if s.starts_with("CTFShotgun") => Some((34, false)),
                _ => None,
            }
        } else {
            None
        }
    }

    fn prop_int(props: &[SendProp], target: SendPropIdentifier) -> Option<i64> {
        props
            .iter()
            .find(|p| p.identifier == target)
            .and_then(|p| i64::try_from(&p.value).ok())
    }

    fn prop_vec(props: &[SendProp], target: SendPropIdentifier) -> Option<Vector> {
        props.iter().find(|p| p.identifier == target).and_then(|p| {
            Vector::try_from(&p.value).ok().or_else(|| {
                VectorXY::try_from(&p.value)
                    .ok()
                    .map(|xy| Vector { x: xy.x, y: xy.y, z: 0.0 })
            })
        })
    }

    fn reset_player(&mut self, sid: u64) {
        if let Some(tr) = self.tracks.get_mut(&sid) {
            if let Some(pw) = tr.pending_warp.take() {
                Self::finalize_warp(sid, pw, tr);
            }
            if let Some(pc) = tr.pending_charge.take() {
                Self::finalize_charge(sid, pc, tr);
            }
            tr.reset_pvs();
        }
    }

    fn finalize_warp(sid: u64, pw: PendingWarp, tr: &mut PlayerTrack) {
        if pw.in_movement_cond {
            return;
        }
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

        let surplus_20 = tr.surplus_over(
            pw.end_srv.saturating_sub(8),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
            10,
            pw.baseline_hu,
            pw.class_base_hu,
        );
        let surplus_40 = tr.surplus_over(
            pw.end_srv.saturating_sub(28),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
            18,
            pw.baseline_hu,
            pw.class_base_hu,
        );
        let surplus_60 = tr.surplus_over(
            pw.end_srv.saturating_sub(48),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
            28,
            pw.baseline_hu,
            pw.class_base_hu,
        );

        let est_hu = pw.prev_hu_per_tick.max(pw.class_base_hu * 0.75);
        let (pre_freeze_ticks_12, _) =
            tr.pre_freeze_stats(pw.start_srv, 12, est_hu, pw.total_d2d);
        let (pre_freeze_ticks_30, pre_freeze_explained) =
            tr.pre_freeze_stats(pw.start_srv, 30, est_hu, pw.total_d2d);
        let (pre_drift_frac_30, pre_neg_offset_30, _) =
            tr.drift_stats(pw.start_srv.saturating_sub(30), pw.start_srv.saturating_sub(1));
        let (post_drift_frac_12, post_neg_frac_12, post_max_dsrv) =
            if pw.after_samples > 0 {
                let (d, n, m) = tr.drift_stats(
                    pw.end_srv.saturating_add(1),
                    pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
                );
                (d, n, m as f32)
            } else {
                (f32::NAN, f32::NAN, f32::NAN)
            };

        let bounce_count_30 = tr.impossible_bounces_in(
            pw.start_srv.saturating_sub(20),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
        ) as f32;
        let zero_offset_frac_12 = tr.zero_offset_frac(
            pw.start_srv.saturating_sub(6),
            pw.end_srv.saturating_add(WARP_LOOKAHEAD_TICKS),
        );
        let dz_ratio = pw.total_dz_abs / pw.total_d2d.max(1.0);

        let (_, post_neg_4, post_max_dsrv_4) = if pw.after_samples > 0 {
            tr.drift_stats(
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

        tr.warps.push(WarpRecord {
            demo_tick: pw.demo_tick,
            srv_tick: pw.start_srv,
            player: sid,
            class_name: pw.class_name,
            weapon_name: pw.weapon_name,
            is_clean,
            score: f32::NAN,
            features,
        });
    }

    fn finalize_charge(sid: u64, pc: PendingCharge, tr: &mut PlayerTrack) {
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

        tr.charges.push(ChargeRecord {
            demo_tick: pc.demo_tick,
            srv_tick: pc.start_srv,
            player: sid,
            class_name: pc.class_name,
            weapon_name: pc.weapon_name,
            frozen_ticks: frozen_ticks as i64,
            after_own_combat: pc.after_own_combat,
            is_clean,
            score: f32::NAN,
            features,
        });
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
            let ticks = ticks.min(Self::firing_ticks(firing, tick, ticks).max(gap)).max(1);
            let excess = total as i64 - Self::minigun_allowed(ticks) as i64;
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
        best.unwrap_or((events as i64 - Self::minigun_allowed(gap) as i64, gap, events))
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
    let mut counts: HashMap<u16, usize> = HashMap::new();
    for &l in lengths {
        *counts.entry(l / 2).or_default() += 1;
    }
    let n = lengths.len() as f32;
    let mut h = 0.0f32;
    for &c in counts.values() {
        let p = c as f32 / n;
        h -= p * p.ln();
    }
    h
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
        Some(&mut self.params)
    }

    fn init(&mut self) -> Result<(), Error> {
        self.tracks.clear();
        self.last_spawn_tick.clear();
        self.last_teleport_tick.clear();
        self.pending_shots.clear();
        self.seen_projectiles.clear();
        self.minigun_state.clear();
        self.firing_hist.clear();
        self.last_interp_frame.clear();
        self.interp_teleport_ents.clear();
        self.last_server_tick = 0;
        self.recorder_sid = None;
        self.is_mvm_map = false;
        self.map_checked = false;
        self.warps.clear();
        self.charges.clear();
        self.dts.clear();
        self.units.clear();
        Ok(())
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![
            MessageType::GameEvent,
            MessageType::TempEntities,
            MessageType::PacketEntities,
        ])
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        parser_state: &ParserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        let ticknum = u32::from(tick);

        match message {
            Message::GameEvent(GameEventMessage { event, .. }) => match event {
                GameEvent::PlayerSpawn(e) => {
                    if let Some(sid) = state.get_id64_from_userid(e.user_id.into()) {
                        self.last_spawn_tick.insert(sid, ticknum);
                        self.reset_player(sid);
                    }
                }
                GameEvent::PostInventoryApplication(e) => {
                    if let Some(sid) = state.get_id64_from_userid(e.user_id.into()) {
                        self.last_spawn_tick.insert(sid, ticknum);
                        self.reset_player(sid);
                    }
                }
                GameEvent::PlayerTeleported(e) => {
                    if let Some(sid) = state.get_id64_from_userid(e.user_id.into()) {
                        self.last_teleport_tick.insert(sid, ticknum);
                        self.reset_player(sid);
                    }
                }
                GameEvent::PlayerHurt(e) => {
                    if e.attacker != e.user_id {
                        if let Some(sid) = state.get_id64_from_userid(e.attacker.into()) {
                            self.tracks.entry(sid).or_default().last_combat_srv =
                                Some(state.server_tick);
                        }
                    }
                }
                GameEvent::RoundStart(_)
                | GameEvent::TeamPlayRoundStart(_)
                | GameEvent::TeamPlayRoundWin(_) => {
                    let sids: Vec<u64> = self.tracks.keys().copied().collect();
                    for sid in sids {
                        self.reset_player(sid);
                    }
                    self.seen_projectiles.clear();
                }
                _ => {}
            },
            Message::TempEntities(msg) => {
                const BULLETS_PLAYER: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TEFireBullets", "m_iPlayer");
                const ANIM_PLAYER: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TEPlayerAnimEvent", "m_hPlayer");
                const ANIM_EVENT: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TEPlayerAnimEvent", "m_iEvent");

                let mut prev_class_id = None;
                let mut te_bullets_player: i64 = 0;
                let mut te_anim_handle: u32 = 0;
                let mut te_anim_event: i64 = 0;

                for ev in &msg.events {
                    if prev_class_id != Some(ev.class_id) {
                        prev_class_id = Some(ev.class_id);
                        te_bullets_player = 0;
                        te_anim_handle = 0;
                        te_anim_event = 0;
                    }
                    let Some(cls) = parser_state.server_classes.get(usize::from(ev.class_id))
                    else {
                        continue;
                    };
                    match cls.name.as_str() {
                        "CTEFireBullets" => {
                            if let Some(v) = Self::prop_int(&ev.props, BULLETS_PLAYER) {
                                te_bullets_player = v;
                            }
                            if (0..101).contains(&te_bullets_player) {
                                let ent = EntityId::from((te_bullets_player as u32) + 1);
                                self.pending_shots.push(PendingShot {
                                    entity: ent,
                                    stream: FireStream::FireBullets,
                                    origin: None,
                                    proj_subtype: None,
                                });
                            }
                        }
                        "CTEPlayerAnimEvent" => {
                            if let Some(h) = Self::prop_int(&ev.props, ANIM_PLAYER) {
                                te_anim_handle = h as u32;
                            }
                            if let Some(aev) = Self::prop_int(&ev.props, ANIM_EVENT) {
                                te_anim_event = aev;
                            }
                            if te_anim_event == 0 && te_anim_handle != 0 {
                                let ent = handle_to_entid(te_anim_handle);
                                self.pending_shots.push(PendingShot {
                                    entity: ent,
                                    stream: FireStream::AnimAttack,
                                    origin: None,
                                    proj_subtype: None,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            Message::PacketEntities(msg) => {
                const INTERP_FRAME: SendPropIdentifier =
                    SendPropIdentifier::new("DT_BaseEntity", "m_ubInterpolationFrame");
                const THROWER: SendPropIdentifier =
                    SendPropIdentifier::new("DT_BaseGrenade", "m_hThrower");
                const OWNER: SendPropIdentifier =
                    SendPropIdentifier::new("DT_BaseEntity", "m_hOwnerEntity");
                const PIPE_TYPE: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TFProjectile_Pipebomb", "m_iType");
                const PIPE_TOUCHED: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TFProjectile_Pipebomb", "m_bTouched");
                const ROCKET_ORIGIN: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TFBaseRocket", "m_vecOrigin");
                const GRENADE_ORIGIN: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TFWeaponBaseGrenadeProj", "m_vecOrigin");
                const BASE_ORIGIN: SendPropIdentifier =
                    SendPropIdentifier::new("DT_BaseEntity", "m_vecOrigin");
                const ROCKET_DEFLECTED: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TFBaseRocket", "m_iDeflected");
                const GRENADE_DEFLECTED: SendPropIdentifier =
                    SendPropIdentifier::new("DT_TFWeaponBaseGrenadeProj", "m_iDeflected");

                for removed in &msg.removed_entities {
                    self.seen_projectiles.remove(removed);
                    self.last_interp_frame.remove(removed);
                    self.minigun_state.remove(removed);
                }

                for e in &msg.entities {
                    if e.update_type == UpdateType::Delete {
                        self.seen_projectiles.remove(&e.entity_index);
                        self.last_interp_frame.remove(&e.entity_index);
                        self.minigun_state.remove(&e.entity_index);
                        continue;
                    }
                    if e.update_type == UpdateType::Leave {
                        self.last_interp_frame.remove(&e.entity_index);
                        self.minigun_state.remove(&e.entity_index);
                        continue;
                    }
                    let Some(cls) = parser_state.server_classes.get(usize::from(e.server_class))
                    else {
                        continue;
                    };
                    let cname = cls.name.as_str();
                    if cname == "CTFPlayer" {
                        let interp_val = Self::prop_int(&e.props, INTERP_FRAME);
                        if e.update_type == UpdateType::Enter || msg.delta.is_none() {
                            self.last_interp_frame
                                .insert(e.entity_index, interp_val.unwrap_or(0));
                        } else if let Some(val) = interp_val {
                            let prev = self.last_interp_frame.insert(e.entity_index, val);
                            if prev != Some(val) {
                                self.interp_teleport_ents.insert(e.entity_index);
                            }
                        }
                        continue;
                    }
                    if cname == "CTFMinigun" {
                        if e.update_type == UpdateType::Enter {
                            let props: Vec<SendProp> = e.props(parser_state).collect();
                            let v = Self::prop_int(&props, MINIGUN_STATE_PROP).unwrap_or(0);
                            self.minigun_state.insert(e.entity_index, v);
                        } else if self.minigun_state.contains_key(&e.entity_index) {
                            if let Some(v) = Self::prop_int(&e.props, MINIGUN_STATE_PROP) {
                                self.minigun_state.insert(e.entity_index, v);
                            }
                        }
                        continue;
                    }
                    if e.update_type != UpdateType::Enter {
                        continue;
                    }
                    let is_tracked_proj = matches!(
                        cname,
                        "CTFGrenadePipebombProjectile"
                            | "CTFProjectile_Rocket"
                            | "CTFProjectile_Flare"
                            | "CTFProjectile_Syringe"
                            | "CTFProjectile_HealingBolt"
                    );
                    if !is_tracked_proj {
                        continue;
                    }
                    if !self.seen_projectiles.insert(e.entity_index) {
                        continue;
                    }
                    let props: Vec<SendProp> = e.props(parser_state).collect();
                    if cname == "CTFGrenadePipebombProjectile"
                        && Self::prop_int(&props, PIPE_TOUCHED).unwrap_or(0) != 0
                    {
                        continue;
                    }
                    if Self::prop_int(&props, ROCKET_DEFLECTED)
                        .or_else(|| Self::prop_int(&props, GRENADE_DEFLECTED))
                        .unwrap_or(0)
                        != 0
                    {
                        continue;
                    }
                    let owner_ent = Self::prop_int(&props, THROWER)
                        .or_else(|| Self::prop_int(&props, OWNER))
                        .map(|h| handle_to_entid(h as u32));
                    let Some(owner_ent) = owner_ent else {
                        continue;
                    };
                    let origin = Self::prop_vec(&props, ROCKET_ORIGIN)
                        .or_else(|| Self::prop_vec(&props, GRENADE_ORIGIN))
                        .or_else(|| Self::prop_vec(&props, BASE_ORIGIN));
                    let Some(origin) = origin else {
                        continue;
                    };
                    let proj_subtype = if cname == "CTFGrenadePipebombProjectile" {
                        Self::prop_int(&props, PIPE_TYPE)
                    } else {
                        None
                    };
                    self.pending_shots.push(PendingShot {
                        entity: owner_ent,
                        stream: FireStream::Projectile,
                        origin: Some(origin),
                        proj_subtype,
                    });
                }
            }
            _ => {}
        }

        Ok(vec![])
    }

    fn on_tick(
        &mut self,
        state: &CheatAnalyserState,
        _: &ParserState,
    ) -> Result<Vec<Detection>, Error> {
        let enabled: bool = get_parameter_value(&self.params, "enabled");
        let pending_shots = std::mem::take(&mut self.pending_shots);
        let interp_teleport_ents = std::mem::take(&mut self.interp_teleport_ents);
        if !enabled {
            return Ok(vec![]);
        }

        if self.recorder_sid.is_none() {
            self.recorder_sid = resolve_recorder_sid(state);
        }

        if !self.map_checked {
            self.map_checked = true;
            if let Some(header) = &state.header {
                let map_lower = header.map.to_ascii_lowercase();
                self.is_mvm_map = map_lower.starts_with("mvm_");
            }
        }
        if self.is_mvm_map {
            return Ok(vec![]);
        }

        let ticknum = u32::from(state.tick);
        let srv = state.server_tick;
        let srv_step = if self.last_server_tick > 0 && srv >= self.last_server_tick {
            srv - self.last_server_tick
        } else {
            1
        };
        let recorder_gap =
            self.last_server_tick > 0 && (srv < self.last_server_tick || srv_step > 3);
        self.last_server_tick = srv;

        // Update minigun firing history
        self.firing_hist
            .retain(|ent, _| self.minigun_state.contains_key(ent));
        for (&ent, &st) in &self.minigun_state {
            let hist = self.firing_hist.entry(ent).or_default();
            if st == MINIGUN_FIRING_STATE {
                hist.push_back((srv, srv_step.max(1)));
            }
            while hist
                .front()
                .is_some_and(|(t, _)| srv.saturating_sub(*t) > MINIGUN_WINDOW_TICKS + 4)
            {
                hist.pop_front();
            }
        }

        // Snapshot of tracked players before this update for concurrent freeze check + server hitch check.
        let mut active_players_with_sim = 0usize;
        let mut simultaneous_jumps = 0usize;
        let mut pre_snapshot: Vec<(u64, u32, u32)> = Vec::new();
        for player in &state.players {
            let Some(info) = &player.info else { continue };
            if info.steam_id == "BOT" || !player.in_pvs || player.state != PlayerState::Alive {
                continue;
            }
            let Ok(sid) = SteamID::from_steam3(&info.steam_id).map(u64::from) else {
                continue;
            };
            if self.recorder_sid == Some(sid) {
                continue;
            }
            if let Some(tr) = self.tracks.get(&sid) {
                if tr.initialized {
                    pre_snapshot.push((sid, tr.last_srv, tr.pvs_enter_srv));
                    let sim = state.sim_tick(player);
                    if sim != tr.last_sim {
                        active_players_with_sim += 1;
                        let dsrv = srv.saturating_sub(tr.last_srv);
                        let dsim = sim - tr.last_sim;
                        if dsrv >= 5 || dsim >= 6 {
                            simultaneous_jumps += 1;
                        }
                    }
                }
            }
        }
        let is_server_hitch = recorder_gap
            || simultaneous_jumps >= 4
            || (active_players_with_sim >= 4 && simultaneous_jumps * 2 > active_players_with_sim);

        let mut shots_by_ent: FxHashMap<EntityId, Vec<PendingShot>> = FxHashMap::default();
        for s in pending_shots {
            shots_by_ent.entry(s.entity).or_default().push(s);
        }

        for player in &state.players {
            let Some(info) = &player.info else { continue };
            if info.steam_id == "BOT" {
                continue;
            }
            let Ok(sid) = SteamID::from_steam3(&info.steam_id).map(u64::from) else {
                continue;
            };
            if self.recorder_sid == Some(sid) {
                continue;
            }

            let class_name = player.class_name();
            let wep_name = state.get_player_weapon(player);
            let tr = self.tracks.entry(sid).or_default();

            if !player.in_pvs || player.state != PlayerState::Alive {
                if let Some(pw) = tr.pending_warp.take() {
                    Self::finalize_warp(sid, pw, tr);
                }
                if let Some(pc) = tr.pending_charge.take() {
                    Self::finalize_charge(sid, pc, tr);
                }
                tr.reset_pvs();
                continue;
            }

            let last_spawn = self.last_spawn_tick.get(&sid).copied().unwrap_or(0);
            let last_tele = self.last_teleport_tick.get(&sid).copied().unwrap_or(0);
            if last_spawn.max(last_tele) > 0
                && ticknum.saturating_sub(last_spawn.max(last_tele)) < 60
            {
                if let Some(pw) = tr.pending_warp.take() {
                    Self::finalize_warp(sid, pw, tr);
                }
                if let Some(pc) = tr.pending_charge.take() {
                    Self::finalize_charge(sid, pc, tr);
                }
                tr.reset_pvs();
                continue;
            }

            if Self::has_warp_excluding_cond(player) {
                tr.last_movement_cond_tick = srv;
                if let Some(mut pw) = tr.pending_warp.take() {
                    pw.in_movement_cond = true;
                }
            }
            let in_movement_cond = tr.last_movement_cond_tick > 0
                && srv.saturating_sub(tr.last_movement_cond_tick) <= MOVEMENT_COND_GRACE_TICKS;

            let sim = state.sim_tick(player);
            let offset = sim - srv as i64;
            let pos = player.position;
            let class_base_hu = Self::class_base_hu(player.class);
            let had_interp_teleport = interp_teleport_ents.contains(&player.entity);

            if !tr.initialized
                || is_server_hitch
                || tr.last_class != player.class
                || had_interp_teleport
            {
                if let Some(pw) = tr.pending_warp.take() {
                    Self::finalize_warp(sid, pw, tr);
                }
                if let Some(pc) = tr.pending_charge.take() {
                    Self::finalize_charge(sid, pc, tr);
                }
                tr.reset_pvs();
                tr.initialized = true;
                tr.pvs_updates = 1;
                tr.pvs_enter_srv = srv;
                tr.last_class = player.class;
                tr.last_health = player.health;
                tr.last_srv = srv;
                tr.last_snap_srv = srv;
                tr.last_demo = ticknum;
                tr.last_sim = sim;
                tr.last_pos = pos;
                tr.last_offset = offset;
                tr.last_class_name = class_name;
                tr.last_weapon_name = wep_name;
                tr.sim_hist.push_back((srv, sim));
                continue;
            }

            let dx = pos.x - tr.last_pos.x;
            let dy = pos.y - tr.last_pos.y;
            let dz = pos.z - tr.last_pos.z;
            let d2d = (dx * dx + dy * dy).sqrt();
            let d3d = (dx * dx + dy * dy + dz * dz).sqrt();
            let dsrv = srv.saturating_sub(tr.last_srv);
            let ddemo = ticknum.saturating_sub(tr.last_demo);
            let dsim = sim - tr.last_sim;

            let health_reset_teleport =
                d2d > 40.0 && player.health >= tr.last_health.saturating_add(40);
            let max_warp_2d = (tr
                .max_recent_hu()
                .max(Self::class_max_buffed_hu(player.class))
                * 26.0)
                .min(220.0);
            if d3d > MAX_WARP_DIST_3D || d2d > max_warp_2d || health_reset_teleport {
                if let Some(pw) = tr.pending_warp.take() {
                    Self::finalize_warp(sid, pw, tr);
                }
                if let Some(pc) = tr.pending_charge.take() {
                    Self::finalize_charge(sid, pc, tr);
                }
                tr.reset_pvs();
                tr.initialized = true;
                tr.pvs_updates = 1;
                tr.pvs_enter_srv = srv;
                tr.last_class = player.class;
                tr.last_health = player.health;
                tr.last_srv = srv;
                tr.last_snap_srv = srv;
                tr.last_demo = ticknum;
                tr.last_sim = sim;
                tr.last_pos = pos;
                tr.last_offset = offset;
                tr.last_class_name = class_name;
                tr.last_weapon_name = wep_name;
                tr.sim_hist.push_back((srv, sim));
                continue;
            }
            tr.last_health = player.health;
            tr.last_class_name = class_name;
            tr.last_weapon_name = wep_name.clone();

            // Count alive in-PVS server ticks and combat-window baseline.
            if srv > tr.last_snap_srv && srv_step <= 3 {
                tr.observed_srv_ticks += srv_step;
                if tr
                    .last_combat_srv
                    .is_some_and(|c| srv.saturating_sub(c) <= POST_COMBAT_WINDOW_TICKS)
                {
                    tr.post_combat_alive_ticks += srv_step;
                }
                if tr.observed_srv_ticks % 16 == 0 && player.ping > 0 {
                    tr.pings.push(player.ping as f32);
                }
            }

            let sim_before = tr.last_sim;
            let dsrv_this_update = dsrv.max(1);
            let pvs_updates_before = tr.pvs_updates;
            let dt_history_clean = !tr.had_recent_dt_lag_event(srv, 6)
                && dsrv_this_update <= 3
                && dsim <= 4
                && offset >= 0;

            let sim_changed = dsim != 0;
            let pos_jumped_same_sim = !sim_changed && d2d >= 14.0;

            if !sim_changed && !pos_jumped_same_sim {
                if srv > tr.last_snap_srv {
                    tr.frozen_snaps = tr.frozen_snaps.saturating_add(1);
                }
                if let Some(pw) = &mut tr.pending_warp {
                    pw.ticks_waited += srv_step;
                    if pw.ticks_waited >= WARP_LOOKAHEAD_TICKS {
                        let pw = tr.pending_warp.take().unwrap();
                        Self::finalize_warp(sid, pw, tr);
                    }
                }
                if let Some(pc) = &mut tr.pending_charge {
                    pc.ticks_waited += srv_step;
                    if pc.ticks_waited >= CHARGE_LOOKAHEAD_TICKS {
                        let pc = tr.pending_charge.take().unwrap();
                        Self::finalize_charge(sid, pc, tr);
                    }
                }
                tr.last_snap_srv = srv;
            } else {
                let frozen_snaps = tr.frozen_snaps;
                let prev_offset = tr.last_offset;
                let doff = offset - prev_offset;
                let prev_avg_hu = tr.avg_recent_hu();
                let prev_max_hu = tr.max_recent_hu();

                let eff_sim = dsim.max(1) as f32;
                let eff_srv = dsrv_this_update as f32;
                let hu_per_sim = d2d / eff_sim;
                let hu_per_srv = d2d / eff_srv;

                // Update whole-demo baseline network counters
                tr.update_count += 1;
                if dsrv_this_update == 1 && dsim == 1 {
                    tr.single_step_updates += 1;
                }
                if PlayerTrack::is_clock_drift_update(dsrv_this_update, dsim, offset) {
                    tr.bg_drift_updates += 1;
                }
                if offset < 0 {
                    tr.bg_neg_offset_updates += 1;
                }
                if let Some(prev_h) = tr.history.back() {
                    if srv.saturating_sub(prev_h.srv) == 1
                        && prev_h.dsrv == 1
                        && prev_h.dsim == 1
                        && dsrv_this_update == 1
                        && dsim == 1
                        && PlayerTrack::is_impossible_tick_bounce(
                            prev_h.dx, prev_h.dy, prev_h.d2d, dx, dy, d2d,
                        )
                    {
                        tr.bg_bounces += 1;
                    }
                }

                // Track freezes and distance-conserving lag catch-ups
                let freeze_len = dsrv_this_update.saturating_sub(1);
                let mut others_frozen_frac = 0.0f32;
                if freeze_len >= 4 {
                    let freeze_start = tr.last_srv;
                    let mut tracked_others = 0usize;
                    let mut frozen_others = 0usize;
                    for &(osid, o_last_srv, o_since) in &pre_snapshot {
                        if osid != sid && o_since <= freeze_start {
                            tracked_others += 1;
                            if o_last_srv <= freeze_start + 1 {
                                frozen_others += 1;
                            }
                        }
                    }
                    if tracked_others > 0 {
                        others_frozen_frac = frozen_others as f32 / tracked_others as f32;
                    }
                    if others_frozen_frac < 0.25 && freeze_len <= 120 {
                        tr.freeze_lengths.push(freeze_len as u16);
                    }
                }

                // Distance-conserving lag catchup / fakelag burst counter
                if dsrv_this_update >= 4 && prev_avg_hu >= 1.2 {
                    let expected = prev_avg_hu * dsrv_this_update as f32;
                    if d2d / expected >= 0.55 {
                        tr.lag_catchup_bursts += 1;
                    }
                } else if (hu_per_sim >= class_base_hu * 2.2 || dsim >= 5)
                    && tr.had_recent_lag_event(srv, 8)
                    && d2d >= 3.0 * dsim.max(1) as f32
                {
                    tr.lag_catchup_bursts += 1;
                }

                // Passive sawtooth recharge detection (drop 1 cmd periodically -> offset drifts <= 1 -> clock snap +4..+8 with ~1 tick of movement)
                let passive_drop_steps = tr
                    .history
                    .iter()
                    .rev()
                    .take_while(|h| srv.saturating_sub(h.srv) <= 30)
                    .filter(|h| h.dsrv <= 2 && h.dsim < h.dsrv as i64)
                    .count();
                if dsrv_this_update <= 2
                    && (4..=8).contains(&dsim)
                    && (2..=6).contains(&offset)
                    && prev_offset <= 1
                    && doff >= 3
                    && passive_drop_steps >= 2
                    && d2d <= (prev_avg_hu * 1.8 + 2.0).max(12.0)
                    && !in_movement_cond
                    && !tr.had_recent_passive_lag_event(srv, 10)
                {
                    tr.passive_snaps += 1;
                    if tr.passive_snap_events.len() < 32 {
                        tr.passive_snap_events.push((
                            ticknum,
                            srv,
                            class_name,
                            wep_name.clone(),
                        ));
                    }
                }

                // 1) Update/merge or advance PendingWarp
                let is_warp_step = !in_movement_cond
                    && tr.pvs_updates >= 5
                    && dsrv_this_update <= 4
                    && dsim <= 8
                    && d2d >= 14.0
                    && hu_per_sim >= (class_base_hu * 2.2).max(10.5)
                    && hu_per_srv >= (class_base_hu * 1.8).max(9.0);

                let mut merged_into_warp = false;
                if let Some(pw) = &mut tr.pending_warp {
                    let gap_from_burst = srv.saturating_sub(pw.end_srv);
                    let same_dir = (dx * pw.jump_dx + dy * pw.jump_dy) > 0.0;
                    if is_warp_step && gap_from_burst <= 3 && same_dir && pw.after_samples == 0 {
                        pw.end_srv = srv;
                        pw.end_pos = pos;
                        pw.total_d2d += d2d;
                        pw.total_dz_abs += dz.abs();
                        pw.jump_dx += dx;
                        pw.jump_dy += dy;
                        pw.total_dsrv += dsrv_this_update;
                        pw.total_dsim += dsim;
                        pw.burst_ticks += 1;
                        pw.sim_rollback |= dsim <= 0;
                        pw.offset_after = offset;
                        pw.ticks_waited = 0;
                        merged_into_warp = true;
                    }
                }

                if !merged_into_warp {
                    if let Some(mut pw) = tr.pending_warp.take() {
                        pw.ticks_waited += srv_step;
                        pw.after_samples += 1;
                        pw.after_sum_d2d += d2d;
                        pw.after_ticks_observed += dsrv_this_update;
                        pw.min_after_hu = pw.min_after_hu.min(hu_per_sim);
                        pw.after_max_dsrv = pw.after_max_dsrv.max(dsrv_this_update);
                        if offset < 0 {
                            pw.after_neg_offset += 1;
                        }
                        if PlayerTrack::is_clock_drift_update(dsrv_this_update, dsim, offset) {
                            pw.after_drift_samples += 1;
                        }
                        let cur_unit_tick = dsrv_this_update == 1 && dsim == 1;
                        if pw.last_after_unit_tick
                            && cur_unit_tick
                            && srv.saturating_sub(pw.last_after_srv) == 1
                            && PlayerTrack::is_impossible_tick_bounce(
                                pw.last_after_dx,
                                pw.last_after_dy,
                                pw.last_after_d2d,
                                dx,
                                dy,
                                d2d,
                            )
                        {
                            pw.after_bounce_samples += 1;
                        }
                        pw.last_after_dx = dx;
                        pw.last_after_dy = dy;
                        pw.last_after_d2d = d2d;
                        pw.last_after_srv = srv;
                        pw.last_after_unit_tick = cur_unit_tick;

                        if !pw.has_first_after {
                            pw.has_first_after = true;
                            pw.first_after_dx = dx;
                            pw.first_after_dy = dy;
                            pw.first_after_d2d = d2d;
                            if d2d >= 2.0 && pw.total_d2d > 0.0 {
                                let jump_mag = (pw.jump_dx * pw.jump_dx + pw.jump_dy * pw.jump_dy).sqrt();
                                if jump_mag > 0.0 {
                                    pw.rubberband_cos_1 =
                                        (dx * pw.jump_dx + dy * pw.jump_dy) / (d2d * jump_mag);
                                }
                            }
                        }
                        if pw.ticks_waited <= 4 {
                            let net_dx = pos.x - pw.end_pos.x;
                            let net_dy = pos.y - pw.end_pos.y;
                            let net_d = (net_dx * net_dx + net_dy * net_dy).sqrt();
                            let jump_mag = (pw.jump_dx * pw.jump_dx + pw.jump_dy * pw.jump_dy).sqrt();
                            if net_d >= 4.0 && jump_mag > 0.0 {
                                let cos4 =
                                    (net_dx * pw.jump_dx + net_dy * pw.jump_dy) / (net_d * jump_mag);
                                pw.rubberband_cos_4 = pw.rubberband_cos_4.min(cos4);
                            }
                        }

                        if pw.ticks_waited >= WARP_LOOKAHEAD_TICKS {
                            // Push current history entry first so surplus_40/post_drift includes it
                            tr.push_history(HistEntry {
                                srv,
                                dx,
                                dy,
                                d2d,
                                dsrv: dsrv_this_update,
                                dsim,
                                offset,
                            });
                            Self::finalize_warp(sid, pw, tr);
                            // Also avoid pushing duplicate HistEntry below by continuing after updates
                            if (1..=4).contains(&dsim) && dsrv_this_update <= 4 && hu_per_sim < 60.0 {
                                tr.push_recent_hu(hu_per_sim);
                                tr.last_hu_per_sim = hu_per_sim;
                            } else if dsim >= 1 && dsrv_this_update <= 4 {
                                tr.last_hu_per_sim = hu_per_sim;
                            }
                            tr.sim_hist.push_back((srv, sim));
                            while tr.sim_hist.front().is_some_and(|(t, _)| srv.saturating_sub(*t) > 45) {
                                tr.sim_hist.pop_front();
                            }
                            tr.pvs_updates = tr.pvs_updates.saturating_add(1);
                            tr.last_srv = srv;
                            tr.last_snap_srv = srv;
                            tr.last_demo = ticknum;
                            tr.last_sim = sim;
                            tr.last_pos = pos;
                            tr.last_offset = offset;
                            tr.frozen_snaps = 0;
                            continue;
                        } else {
                            tr.pending_warp = Some(pw);
                        }
                    }
                }

                // 2) Advance PendingCharge
                if let Some(mut pc) = tr.pending_charge.take() {
                    pc.ticks_waited += srv_step;
                    pc.after_samples += 1;
                    pc.total_after_dist += d2d;
                    pc.max_after_hu_per_sim = pc.max_after_hu_per_sim.max(hu_per_sim);
                    pc.after_max_dsrv = pc.after_max_dsrv.max(dsrv_this_update);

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
                    } else if PlayerTrack::is_clock_drift_update(dsrv_this_update, dsim, offset) {
                        pc.after_drift_samples += 1;
                    }

                    if pc.ticks_waited >= CHARGE_LOOKAHEAD_TICKS {
                        Self::finalize_charge(sid, pc, tr);
                    } else {
                        tr.pending_charge = Some(pc);
                    }
                }

                // 3) Check new Warp candidate
                if !merged_into_warp && is_warp_step && tr.pending_warp.is_none() {
                    let baseline_hu = prev_max_hu.max(prev_avg_hu).max(class_base_hu);
                    tr.pending_warp = Some(PendingWarp {
                        demo_tick: ticknum,
                        start_srv: srv,
                        end_srv: srv,
                        end_pos: pos,
                        total_d2d: d2d,
                        total_dz_abs: dz.abs(),
                        jump_dx: dx,
                        jump_dy: dy,
                        total_dsrv: dsrv_this_update,
                        total_dsim: dsim,
                        burst_ticks: 1,
                        sim_rollback: dsim <= 0,
                        offset_before: prev_offset,
                        offset_after: offset,
                        prev_hu_per_tick: prev_max_hu.max(prev_avg_hu),
                        baseline_hu,
                        class_base_hu,
                        class_name,
                        weapon_name: wep_name.clone(),
                        on_ground: player.is_on_ground(),
                        first_after_dx: 0.0,
                        first_after_dy: 0.0,
                        first_after_d2d: 0.0,
                        has_first_after: false,
                        after_sum_d2d: 0.0,
                        after_ticks_observed: 0,
                        min_after_hu: f32::MAX,
                        after_drift_samples: 0,
                        after_samples: 0,
                        after_max_dsrv: 0,
                        after_neg_offset: 0,
                        after_bounce_samples: 0,
                        last_after_dx: 0.0,
                        last_after_dy: 0.0,
                        last_after_d2d: 0.0,
                        last_after_srv: 0,
                        last_after_unit_tick: false,
                        rubberband_cos_1: 0.0,
                        rubberband_cos_4: 0.0,
                        ticks_waited: 0,
                        in_movement_cond: false,
                    });
                }

                // 4) Check new Charge candidate (loose recall gate: 6..=32 frozen ticks, low move ratio)
                if tr.pending_charge.is_none()
                    && tr.pvs_updates >= 5
                    && !in_movement_cond
                    && ddemo * 2 >= dsrv_this_update
                    && (6..=32).contains(&dsrv_this_update.saturating_sub(1))
                    && frozen_snaps >= 4
                    && prev_offset <= 6
                    && tr.last_history_dsim() <= 5
                {
                    let expected_dist = prev_avg_hu * dsrv_this_update as f32;
                    let move_ratio = if expected_dist > 1.0 {
                        d2d / expected_dist
                    } else {
                        1.0
                    };
                    let fell_behind = dsim <= 2 && doff <= -4 && offset <= 1;
                    let immediate_corr =
                        dsim >= (dsrv_this_update as i64 - 3).max(4) && (2..=6).contains(&offset);
                    // The first packet after a recharge can carry a few choked commands, so allow up
                    // to ~4 ticks of resume movement; move_ratio still rejects distance-conserving lag.
                    if prev_avg_hu >= 1.0
                        && prev_max_hu <= 11.0
                        && move_ratio <= 0.50
                        && d2d <= (prev_max_hu * 4.0 + 4.0).min(36.0)
                        && (fell_behind || immediate_corr)
                    {
                        let freeze_start = tr.last_srv;
                        let (pre_drift_frac_30, _, _) = tr.drift_stats(
                            freeze_start.saturating_sub(30),
                            freeze_start.saturating_sub(1),
                        );
                        let pre_isolated_ticks = tr
                            .last_solo_freeze_srv
                            .map_or(200.0, |prev| freeze_start.saturating_sub(prev).min(200) as f32);
                        if others_frozen_frac < 0.25 {
                            tr.last_solo_freeze_srv = Some(srv);
                        }
                        let after_own_combat = tr.last_combat_srv.is_some_and(|c| {
                            freeze_start >= c && freeze_start - c <= POST_COMBAT_WINDOW_TICKS
                        });
                        tr.pending_charge = Some(PendingCharge {
                            demo_tick: ticknum,
                            start_srv: freeze_start,
                            resume_srv: srv,
                            dsrv: dsrv_this_update,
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
                            class_name,
                            weapon_name: wep_name.clone(),
                        });
                    }
                } else if freeze_len >= 6 && others_frozen_frac < 0.25 {
                    tr.last_solo_freeze_srv = Some(srv);
                }

                // Update history & speed baseline
                tr.push_history(HistEntry {
                    srv,
                    dx,
                    dy,
                    d2d,
                    dsrv: dsrv_this_update,
                    dsim,
                    offset,
                });
                if (1..=4).contains(&dsim) && dsrv_this_update <= 4 && hu_per_sim < 60.0 {
                    tr.push_recent_hu(hu_per_sim);
                    tr.last_hu_per_sim = hu_per_sim;
                } else if dsim >= 1 && dsrv_this_update <= 4 {
                    tr.last_hu_per_sim = hu_per_sim;
                }
                tr.sim_hist.push_back((srv, sim));
                while tr
                    .sim_hist
                    .front()
                    .is_some_and(|(t, _)| srv.saturating_sub(*t) > 45)
                {
                    tr.sim_hist.pop_front();
                }

                tr.pvs_updates = tr.pvs_updates.saturating_add(1);
                tr.last_srv = srv;
                tr.last_snap_srv = srv;
                tr.last_demo = ticknum;
                tr.last_sim = sim;
                tr.last_pos = pos;
                tr.last_offset = offset;
                tr.frozen_snaps = 0;
            }

            // 5) Doubletap candidate evaluation (synchronized on server tick)
            if !Self::has_firerate_modifying_cond(player) {
                if let Some(shots) = shots_by_ent.get(&player.entity) {
                    tr.last_combat_srv = Some(srv);
                    if let Some(we) = player.active_weapon {
                        let (item_def, wep_class, active_wep_name) = match state.weapons.get(&we) {
                            Some(w) => (
                                w.item_def_index,
                                w.class_name.as_str(),
                                w.name(player.class),
                            ),
                            None => (None, "", "unknown".to_string()),
                        };

                        // Check Minigun burst stream (counts CTEFireBullets / AnimAttack deliveries)
                        if wep_class == "CTFMinigun" {
                            let fb_count = shots
                                .iter()
                                .filter(|s| s.stream == FireStream::FireBullets)
                                .count() as u32;
                            if fb_count > 0 && pvs_updates_before >= 6 {
                                let dq = tr.deliveries.entry(we).or_default();
                                while dq
                                    .front()
                                    .is_some_and(|(t, _)| srv.saturating_sub(*t) > MINIGUN_WINDOW_TICKS)
                                {
                                    dq.pop_front();
                                }
                                let (excess, win_ticks, _win_total) = Self::minigun_best_window(
                                    dq,
                                    srv,
                                    fb_count,
                                    srv_step.max(1),
                                    MINIGUN_WINDOW_TICKS,
                                    self.firing_hist.get(&we),
                                );
                                dq.push_back((srv, fb_count));
                                if excess >= 3 {
                                    let max_sim_30 = tr.max_sim_step_30(srv) as f32;
                                    let (pre_drift_20, _, pre_max_dsrv_10) = (
                                        tr.drift_stats(srv.saturating_sub(20), srv).0,
                                        0.0f32,
                                        tr.drift_stats(srv.saturating_sub(10), srv).2 as f32,
                                    );
                                    let lag_excuse_ratio = max_sim_30 / (excess as f32).max(1.0);
                                    let is_clean = excess >= 5
                                        && lag_excuse_ratio < 0.6
                                        && pre_max_dsrv_10 < 4.0
                                        && dt_history_clean;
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
                                    tr.dts.push(DtRecord {
                                        demo_tick: ticknum,
                                        srv_tick: srv,
                                        player: sid,
                                        class_name,
                                        weapon_name: active_wep_name.clone(),
                                        stream: "minigun_burst",
                                        is_clean,
                                        score: f32::NAN,
                                        features,
                                    });
                                }
                            }
                        }

                        for shot in shots {
                            if shot.stream == FireStream::Projectile {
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

                            let Some((min_fire_ticks, _is_fast)) = Self::weapon_min_fire_ticks(
                                item_def,
                                wep_class,
                                shot.stream,
                                shot.proj_subtype,
                            ) else {
                                continue;
                            };

                            let rec = ShotRecord {
                                srv_tick: srv,
                                sim_before,
                                sim_after: sim,
                                dsrv_at_shot: dsrv_this_update,
                                dsim_at_shot: dsim,
                                weapon_ent: we,
                                item_def,
                                pvs_updates_at_shot: pvs_updates_before,
                                clean_history: dt_history_clean,
                            };

                            let prev_opt = match shot.stream {
                                FireStream::FireBullets => tr.last_fire_bullets,
                                FireStream::AnimAttack => tr.last_anim_attack,
                                FireStream::Projectile => tr.last_projectile,
                            };

                            if let Some(prev) = prev_opt {
                                let req_pvs = if shot.stream == FireStream::Projectile {
                                    10
                                } else {
                                    5
                                };
                                let min_possible_dt_gap =
                                    if shot.stream == FireStream::Projectile && min_fire_ticks >= 30
                                    {
                                        (min_fire_ticks - 26).max(6)
                                    } else {
                                        0
                                    };
                                if prev.pvs_updates_at_shot >= req_pvs
                                    && prev.weapon_ent == rec.weapon_ent
                                    && prev.item_def == rec.item_def
                                    && rec.srv_tick >= prev.srv_tick
                                    && rec.srv_tick - prev.srv_tick < 200
                                {
                                    let srv_delta = (rec.srv_tick - prev.srv_tick) as i64;
                                    let sim_gap = (rec.sim_after - (prev.sim_before + 1)).max(0);
                                    let srv_gap = srv_delta
                                        + (prev.dsrv_at_shot.saturating_sub(1)) as i64;
                                    let effective_gap = sim_gap.max(srv_gap);
                                    let deficit = min_fire_ticks - effective_gap;

                                    if effective_gap >= min_possible_dt_gap && deficit >= 3 {
                                        let max_sim_30 = tr.max_sim_step_30(srv) as f32;
                                        let (pre_drift_20, _, _) =
                                            tr.drift_stats(srv.saturating_sub(20), srv);
                                        let (_, _, pre_max_dsrv_10) =
                                            tr.drift_stats(srv.saturating_sub(10), srv);
                                        let lag_excuse_ratio =
                                            max_sim_30 / (deficit as f32).max(1.0);
                                        let rollback =
                                            prev.dsim_at_shot <= 0 || rec.dsim_at_shot <= 0;
                                        let is_clean = prev.clean_history
                                            && rec.clean_history
                                            && deficit >= 5
                                            && lag_excuse_ratio < 0.5
                                            && pre_max_dsrv_10 < 4;

                                        let stream_name = match shot.stream {
                                            FireStream::FireBullets => "fire_bullets",
                                            FireStream::AnimAttack => "anim_attack",
                                            FireStream::Projectile => "projectile",
                                        };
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
                                            if shot.stream == FireStream::Projectile {
                                                1.0
                                            } else {
                                                0.0
                                            },
                                            0.0,
                                        ];
                                        tr.dts.push(DtRecord {
                                            demo_tick: ticknum,
                                            srv_tick: srv,
                                            player: sid,
                                            class_name,
                                            weapon_name: active_wep_name.clone(),
                                            stream: stream_name,
                                            is_clean,
                                            score: f32::NAN,
                                            features,
                                        });
                                    }
                                }
                            }
                            match shot.stream {
                                FireStream::FireBullets => tr.last_fire_bullets = Some(rec),
                                FireStream::AnimAttack => tr.last_anim_attack = Some(rec),
                                FireStream::Projectile => tr.last_projectile = Some(rec),
                            }
                        }
                    }
                }
            }
        }

        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let enabled: bool = get_parameter_value(&self.params, "enabled");
        if !enabled {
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
        let mut sids: Vec<u64> = self.tracks.keys().copied().collect();
        sids.sort_unstable();

        for sid in sids {
            let mut tr = self.tracks.remove(&sid).unwrap();
            if let Some(pw) = tr.pending_warp.take() {
                Self::finalize_warp(sid, pw, &mut tr);
            }
            if let Some(pc) = tr.pending_charge.take() {
                Self::finalize_charge(sid, pc, &mut tr);
            }

            if tr.observed_srv_ticks < min_observed_ticks {
                continue;
            }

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
            let charge_periodic_frac = Self::periodic_fraction(&charge_ticks, 6);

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
            let ping_med = median(&mut tr.pings);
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
                    for &(tick, _srv, cls, ref wep) in tr.passive_snap_events.iter().take(max_detections) {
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
    use tf_demo_parser::demo::parser::analyser::{Class, Team, UserId, UserInfo};

    const STEAM_ID: &str = "[U:1:12345678]";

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
    fn test_doubletap_captured_and_lag_excused() {
        // Clean same-tick FaN doubletap
        let (mut algo, mut state, _) = setup(Some(45), "CTFScatterGun");
        for srv in 100..112 {
            step(&mut algo, &mut state, Class::Scout, srv, srv as i64 + 4, Vector { x: 0.0, y: 0.0, z: 0.0 });
        }
        algo.pending_shots.push(PendingShot {
            entity: EntityId::from(1u32),
            stream: FireStream::FireBullets,
            origin: None,
            proj_subtype: None,
        });
        algo.pending_shots.push(PendingShot {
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
        algo2.pending_shots.push(PendingShot {
            entity: EntityId::from(1u32),
            stream: FireStream::FireBullets,
            origin: None,
            proj_subtype: None,
        });
        algo2.pending_shots.push(PendingShot {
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
        let parsed: Option<Model> = serde_json::from_str::<Model>(bad_json).ok().filter(|m| {
            m.unit.features == unit_feature_names()
                && m.warp.features == warp_feature_names()
                && m.charge.features == charge_feature_names()
                && m.dt.features == dt_feature_names()
        });
        assert!(parsed.is_none());
    }
}
