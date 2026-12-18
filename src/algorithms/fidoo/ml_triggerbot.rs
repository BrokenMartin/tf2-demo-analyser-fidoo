//! Pure sniper triggerbot detection using zero-label legit-only firing-hazard null models.
//! See docs/ml_triggerbot.md.
//!
//! A scoped sniper's `CSniperDot` sits at the end of the server-side aim trace with 1/32 unit precision,
//! giving exact aim direction (`dot - eye`) and wall occlusion distance (`dot_dist`) every scoped tick.
//! Rather than training supervised classifiers on scarce positive triggerbot labels, we track both fired
//! and unfired head-crossing passes against the lag-compensated 3D `HEAD_MODEL` and score each sniper on
//! three orthogonal null models trained exclusively on unmarked, non-blatant players, plus backtrack
//! rewind alignment (`CTETFBlood`):
//! 1. **Pass conversion null (`pass_hs`)**: P_legit(headshot | fired unblocked pass, causal pre-entry X).
//! 2. **Headshot hit-ratio null (`hit_hs`)**: P_legit(headshot | scoped rifle hit, pre-shot context X).
//! 3. **Collinear glide null (`glide_hs`)**: P_legit(unbraked non-flick glide | scoped headshot, context X).
//! 4. **Backtrack tail (`bt_binom`)** and deterministic blatant/silent aimbot suppression (`blatant_gated`).
//!
//! Per-player excess counts are normalized by empirical-Bayes overdispersed variance and combined via a
//! corroboration-gated monotone sigmoid into `[0, 1]`. `examples/dump_ml_triggerbot_features.rs` dumps the
//! exact shot and pass features.
//!
//! What happens when (methods in docs/algorithm_performance.md):
//! - every tick: one `Moment` with a small sample per player goes into a ring (`History`), nothing is derived from it,
//! - every tick of a zoomed sniper: `may_be_near` rejects enemies far from the crosshair without trigonometry, the
//!   ones left are followed as `PassEpisode`s,
//! - a rifle shot: its positions are copied out of the ring (`record_shot`),
//! - `finish`: angles, features and models, and only for snipers who can still reach the score threshold. In
//!   training dumps (`keeps_training_data`) for everyone.

use std::cell::OnceCell;
use std::collections::VecDeque;
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::packetentities::{EntityId, UpdateType};
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::parser::analyser::{Class, Team};
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{
    BoosterJson, ClassMap, Compare, FastPlayer, Forest, Frame, Memo, PropCodes, PropInterest, PropPattern, TempFrame, NO_PID,
};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, keeps_training_data, Parameter, Parameters};
use crate::util::helpers::FxHashMap;

/// Shots are evaluated this many ticks after being fired, so the hurt event and post-shot aim have arrived
const POST_TICKS: u32 = 10;
/// Ticks after the shot whose aim and eye angles are kept (silent-aim impulse & triggerbot follow-through)
const POST_AIM_WINDOW: i32 = 8;
/// Ticks before the shot whose aim is kept
const AIM_WINDOW: i32 = 100;
/// Ticks before/after the shot whose coarse eye angles are kept (fallback silent-aim check when dot disappears)
const EYE_PRE_WINDOW: i32 = 24;
/// Hurt events within this many ticks after the bullet still belong to it
const HURT_WINDOW_TICKS: u32 = 4;
/// Largest lag compensation offset tried (interp + latency, in ticks)
const MAX_K: i32 = 19;
/// Offset used when a sniper has too few hits to estimate it (100 ms interp + ~50 ms ping)
const DEFAULT_K: i32 = 10;
const MIN_HITS_FOR_K: usize = 4;
/// Largest per-shot shift of the lag offset by backtrack alignment (Amalgam's window is up to 200 ms)
const MAX_BT_SHIFT: i32 = 15;
/// Ticks around the hit point's rewind searched for a backtracked headshot's lag offset (see
/// `ShotRecord::refine_backtrack_k`)
const BT_REFINE: i32 = 4;
/// Ticks of target positions kept per shot
const TRACK_WINDOW: u32 = AIM_WINDOW as u32 + (MAX_K + MAX_BT_SHIFT + BT_REFINE) as u32 + 2;
const HISTORY_TICKS: usize = 172;
/// Moments in the ring, a power of two above `HISTORY_TICKS`
const RING: usize = 256;
/// Frozen dot detection thresholds (as in `fidoo/sniperaim` and `fidoo/ml_sniperaim`)
const FROZEN_DOT_YAW: f32 = 0.75;
const FROZEN_DOT_PITCH: f32 = 1.0;
const FROZEN_DOT_MOVE: f32 = 16.0;
/// Aim changes smaller than this (degrees) belong to the same server update
const SAME_AIM_EPSILON: f32 = 0.002;
/// Minimum dot-to-eye distance (HU) for a usable dot sample (avoids wall-in-face angle jumps)
const MIN_DOT_DIST: f32 = 32.0;
const MAX_HEAD_DISTANCE: f32 = 8192.0;
/// Largest gap (ticks) between updates for silent-aim / post-shot triangles
const MAX_SILENT_GAP: i32 = 3;
const MIN_NOISE_R: f32 = 0.25;
const MAX_RATIO: f32 = 50.0;
const POST_SPIKE_DEGREES: f32 = 1.0;
const SYDNEY_SLEEPER: &str = "Sydney Sleeper";
const VICTIM_MINI_CRIT_CONDS: [u32; 3] = [24, 30, 48];
const ATTACKER_MINI_CRIT_CONDS: [u32; 3] = [16, 19, 78];
/// Shots are skipped while the shooter or the shot's target (re)entered PVS fewer than this many ticks ago:
/// positions, angles and the dot are unreliable right after a player starts being transmitted again
/// (same 60-tick window JankGuard users apply after spawns and teleports)
pub const MIN_PVS_TICKS: u32 = 60;
/// Map prefixes of the regular game modes. On other maps (trade, MGE, achievement / idle, jump, surf, ...)
/// targets stand still or duel 1v1 and legit snipers reach triggerbot-like hit rates: out-of-fold flag
/// rates were 10.5% on trade and 15.8% on MGE maps vs 1.9% on regular maps (docs/ml_triggerbot.md)
pub const STANDARD_MAP_PREFIXES: [&str; 11] =
    ["cp_", "ctf_", "pl_", "plr_", "koth_", "pd_", "sd_", "tc_", "arena_", "pass_", "rd_"];

/// Whether the model scores demos on this map (unknown map names are scored)
pub fn is_standard_map(map: &str) -> bool {
    let m = map.trim_matches('\0').trim().to_ascii_lowercase();
    m.is_empty() || STANDARD_MAP_PREFIXES.iter().any(|p| m.starts_with(p))
}
const HEAD_RADIUS: f32 = 6.0;
/// Per-hit errors are clamped to this many head radii when estimating `k`
const K_ERROR_CLAMP: f32 = 10.0;
/// Candidate targets must be within this angle of the (coarse) eye angles at the shot
const TARGET_FOV: f32 = 15.0;
/// Max gap (ticks) bridged when interpolating a target's position
const MAX_INTERP_GAP: i32 = 4;
/// Ticks before the shot used for the crosshair path features
const PATH_WINDOW: i32 = 60;
/// Sniper rifle refire time (1.5 s) and the no-headshot time after zooming in (0.2 s), in ticks
const REFIRE_TICKS: i64 = 100;
const HEADSHOT_UNLOCK_TICKS: i64 = 14;
/// Caps for "long ago" timings
const MAX_SINCE_PREV: f32 = 300.0;
const MAX_ZOOM_DELAY: u32 = 66;
const MAX_READY_LATENCY: f32 = 66.0;
/// A target within this many head radii of the aim ray at the shot counts toward `n_near`
const NEAR_MISS_RADIUS: f32 = 4.0;
const TF_COND_ZOOMED: u32 = 1 << 1;

// Backtrack alignment of headshots (docs/ml_triggerbot.md §2): the blood hit point pins down which victim
// record the server rewound to (method and constants of `fidoo/sniperaim`'s backtrack_headshot).
/// Rewinds tried, whole ticks (lag compensation rewinds to a whole server tick)
const HEADSHOT_MAX_REWIND: usize = 30;
/// A rewind explains a headshot when the hit point (moved `HIT_SURFACE_DEPTH` into the head) lies this
/// close to the head centre, HU
const HEAD_MATCH: f32 = 8.0;
const HIT_SURFACE_DEPTH: f32 = 3.0;
/// Ticks around the typical rewind that count as the typical rewind
const TYPICAL_REWIND_WINDOW: usize = 2;
/// A headshot is realigned when its best rewind fits within `BT_MAX_FIT_ERROR` HU, the typical rewind is at
/// least `BT_MIN_ERROR_GAIN` HU worse and the two are at least `BT_MIN_OFFSET` ticks apart. Legit snipers:
/// 2.0% of moving headshots (same as `HEAD_MATCH` / 12 HU; the looser fit keeps 1.4x the backtracked shots
/// of the backtrack references, whose fits are often 8-10 HU off with the head model)
const BT_MAX_FIT_ERROR: f32 = 10.0;
const BT_MIN_ERROR_GAIN: f32 = 8.0;
const BT_MIN_OFFSET: f32 = 3.0;
/// Headshots fitting the typical rewind needed to know it
const BT_MIN_HEADSHOTS: usize = 4;
/// Only moving victims (HU per tick over `SPEED_RECORDS` records) say anything about the rewind
const BT_MIN_VICTIM_SPEED: f32 = 2.5;
const SPEED_RECORDS: usize = 5;
/// Simulation records kept per player, and the largest record gap interpolated over (ticks)
const HEAD_RECORDS: usize = 90;
/// Records in a player's ring, a power of two above `HEAD_RECORDS`
const RECORD_RING: usize = 128;
const MAX_RECORD_GAP: f32 = 8.0;
/// Head centre relative to the origin (copy of `fidoo/sniperaim`'s fit on 7000 server-confirmed
/// headshots): forward, forward per pitch / 90, left, up, up per pitch / 90, forward per forward speed /
/// 300 HU/s, left per left speed / 300 HU/s. Index: class, then standing / ducked.
const HEAD_MODEL: [[[f32; 7]; 2]; 9] = [
    [[10.1, -2.2, 0.6, 65.9, -5.8, 2.4, 3.2], [6.5, 18.9, 1.4, 56.7, -10.5, 4.6, -0.2]], // Scout
    [[9.5, -0.7, -0.7, 70.4, -7.4, 2.8, 0.6], [8.9, 8.9, -2.7, 66.3, 11.4, -2.2, 3.8]],  // Soldier
    [[8.7, 12.2, -2.4, 67.0, -7.8, 1.6, -0.1], [14.4, 19.3, -5.9, 57.5, 3.0, -14.6, -3.6]], // Pyro
    [[8.9, 7.8, -2.5, 70.7, -8.5, -2.0, 2.1], [12.7, -5.5, -4.9, 63.7, 13.2, 5.1, 3.5]], // Demoman
    [[3.6, 3.4, 1.6, 74.4, -2.6, 0.4, 4.4], [-0.9, -2.4, -1.2, 67.1, 16.7, 0.6, 0.3]],   // Heavy
    [[9.2, 12.1, -3.1, 65.6, -7.4, 0.0, 1.7], [11.7, 2.4, -2.5, 54.1, -7.3, -8.8, 12.1]], // Engineer
    [[4.9, -3.7, -1.0, 74.2, -4.1, 1.5, 2.2], [7.0, 0.0, -2.0, 60.0, 0.0, 0.0, 0.0]],    // Medic
    [[2.1, -4.2, -1.6, 74.3, -4.3, 6.0, 2.2], [3.0, -11.0, -3.9, 72.0, -3.4, 5.7, 9.8]], // Sniper
    [[7.4, 5.2, 0.1, 72.8, -3.3, 0.2, 2.7], [10.1, 2.8, -1.2, 68.1, 6.5, -6.0, 5.6]],    // Spy
];
const TF_DMG_CUSTOM_HEADSHOT: u16 = 1;
const TF_DMG_CUSTOM_HEADSHOT_DECAPITATION: u16 = 51;

const PROPS: &[PropPattern] = &[
    PropPattern::id("DT_BaseEntity", "m_vecOrigin"),
    PropPattern::id("DT_BaseEntity", "m_hOwnerEntity"),
    PropPattern::id("DT_TEFireBullets", "m_iPlayer"),
    PropPattern::id("DT_TEFireBullets", "m_iWeaponID"),
    PropPattern::id("DT_TEFireBullets", "m_vecOrigin"),
    PropPattern::id("DT_TETFBlood", "entindex"),
    PropPattern::id("DT_TETFBlood", "m_vecOrigin[0]"),
    PropPattern::id("DT_TETFBlood", "m_vecOrigin[1]"),
    PropPattern::id("DT_TETFBlood", "m_vecOrigin[2]"),
];
/// Codes of `PROPS`, the last one is the first of three
const DOT_ORIGIN: u8 = 1;
const DOT_OWNER: u8 = 2;
const BULLETS_PLAYER: u8 = 3;
const BULLETS_WEAPON: u8 = 4;
const BULLETS_ORIGIN: u8 = 5;
const BLOOD_ENT: u8 = 6;
const BLOOD_X: u8 = 7;

#[derive(Clone, Copy, Default, PartialEq)]
enum Kind {
    #[default]
    Other,
    Dot,
    Bullets,
    Blood,
}

impl Kind {
    fn of(class: &str) -> Self {
        match class {
            "CSniperDot" => Kind::Dot,
            "CTEFireBullets" => Kind::Bullets,
            "CTETFBlood" => Kind::Blood,
            _ => Kind::Other,
        }
    }
}

static MODEL: OnceLock<Option<Model>> = OnceLock::new();

/// Per-shot features, in the order of `SHOT_FEATURES`. Distances are in head radii, `a*` are distances
/// from the final aim point (relative to the target, so head model errors cancel), speeds per tick.
pub const SHOT_FEATURES: [&str; 90] = [
    "d0", "d1", "d2", "d4", "d8", "a1", "a2", "a4", "a8", "acq1", "acq2", "acq4", "v0", "v1", "v2", "decel",
    "ang_speed0", "approach_cos", "min_d_pre", "dwell_frac", "tgt_speed", "k_dev", "since_prev", "zoom_delay",
    "ready_latency", "ready_hold", "tgt_dir_cos", "n_near", "shooter_speed", "scope_len", "near_frac", "path_near",
    "cross", "reversals", "turn_mean", "max_step", "med_step", "smooth", "speed_cv", "y_std_near", "x_std_near",
    "v_shot", "moving_shot", "slide", "lat_shot", "near_time", "revisit", "revisit_ready", "pass_close", "entry",
    "on_before", "d_prev", "slow_slide", "hit", "headshot", "dist", "lag", "cover", "gap0", "bt_offset",
    // Silent aimbot & blatant snap features (60..74)
    "silent_imp_r", "silent_imp_deg", "silent_ratio", "silent_back_cos", "offset_imp_r", "offset_ratio",
    "eye_imp_deg", "eye_back_cos", "post_spike_err", "silent_rule", "micro_silent", "snap_out_r", "snap_out_deg",
    "snap_onset_ratio",
    // Post-shot follow-through features (74..81)
    "post_v", "post_continue_cos", "post_speed_ratio", "post_d1", "pass_through", "post_aim_speed_r", "post_aim_cos",
    // Motion decomposition & smooth/magnet pull features (81..90)
    "aim_speed_r", "aim_tgt_share", "vel_match_resid", "pull_align", "pull_monotonic", "pull_lat_ratio",
    "pull_shrink_cv", "path_jerk_med", "ready_fire_exact",
];
const IDX_SILENT_START: usize = 60;
const IDX_POST_START: usize = 74;
const IDX_PULL_START: usize = 81;
/// Path features (`scope_len` .. `slow_slide`), see `ShotRecord::path_features`
const PATH_FEATURES: usize = 24;
const IDX_PATH: usize = 29;
const IDX_D0: usize = 0;
const IDX_D1: usize = 1;
const IDX_ACQ2: usize = 10;
const IDX_DECEL: usize = 15;
const IDX_APPROACH_COS: usize = 17;
const IDX_TGT_SPEED: usize = 20;
const IDX_ZOOM_DELAY: usize = 23;
const IDX_READY_LATENCY: usize = 24;
const IDX_READY_HOLD: usize = 25;
const IDX_N_NEAR: usize = 27;
const IDX_SHOOTER_SPEED: usize = 28;
const IDX_SCOPE_LEN: usize = 29;
const IDX_CROSS: usize = 32;
const IDX_REVERSALS: usize = 33;
const IDX_SPEED_CV: usize = 38;
const IDX_V_SHOT: usize = 41;
const IDX_NEAR_TIME: usize = 45;
const IDX_ENTRY: usize = 49;
const IDX_ON_BEFORE: usize = 50;
/// Shot features ending the path block
const AGGREGATED: usize = 53;
const IDX_HIT: usize = 53;
const IDX_HEADSHOT: usize = 54;
const IDX_DIST: usize = 55;
const IDX_LAG: usize = 56;
const IDX_COVER: usize = 57;
/// Shift of the shot's lag offset by backtrack alignment (ticks, positive = older record), 0 when the
/// typical rewind explains the headshot, NaN when the rewind is unknown (no headshot hit point, still victim)
const IDX_BT_OFFSET: usize = 59;
const IDX_SILENT_RULE: usize = 69;
const IDX_MICRO_SILENT: usize = 70;
const IDX_SNAP_OUT_R: usize = 71;
#[cfg(test)]
const IDX_SNAP_OUT_DEG: usize = 72;
#[cfg(test)]
const IDX_SNAP_ONSET_RATIO: usize = 73;
const IDX_POST_CONTINUE_COS: usize = 75;
const IDX_POST_AIM_COS: usize = 80;
const IDX_AIM_SPEED_R: usize = 81;
const IDX_AIM_TGT_SHARE: usize = 82;

pub const PASS_ENTRY_RADII: f32 = 1.8;
const PASS_EXIT_RADII: f32 = 2.5;
const PASS_PROBE_RADII: f32 = 6.0;
const PASS_PRE_TICKS: u32 = 16;
const PASS_POST_TICKS: u32 = 12;
const PASS_OCCLUSION_MARGIN: f32 = 48.0;
const PASS_PROBE_OCCLUSION_MARGIN: f32 = 128.0;
const PASS_PROBE_KS: [i32; 3] = [2, 10, 18];
const PASS_ENGAGEMENT_GAP: u32 = 200;
const ALLY_BLOCK_RADIUS: f32 = 26.0;

/// Head-crossing pass features (39 features: 0..18 strictly causal pre-entry, 18..39 outcome/post-entry).
pub const PASS_FEATURES: [&str; 39] = [
    // Causal pre-entry features (identical measurement for fired & unfired passes; safe for p_0 null)
    "r_entry", "r_prev_entry", "entry_v_rel", "entry_aim_v", "entry_tgt_v", "entry_aim_share",
    "entry_decel", "entry_approach_cos", "entry_lat_offset", "dist_entry", "dot_ratio_entry",
    "zoom_age_entry", "ready_latency_entry", "near_time_entry", "shooter_speed_entry",
    "cover_pre", "teammate_blocked", "dot_jump",
    // Outcome & post-entry features (define target triggerbot events & suppress blatant aimbots)
    "fired", "hit", "headshot", "tau_18", "tau_15", "tau_12", "min_r", "fire_r",
    "dwell_18", "dwell_15", "dwell_12", "entry_signed", "on_before_15",
    "post_continue_cos", "post_aim_cos", "post_speed_ratio", "pass_through",
    "ready_latency_shot", "is_silent_shot", "snap_out_r", "bt_offset",
];

/// Causal features used by `pass_hs` null model (16 features; omits shooter speed and teammate blocker flag)
const PASS_HS_FEATURES: [&str; 16] = [
    "r_entry", "r_prev_entry", "entry_v_rel", "entry_aim_v", "entry_tgt_v", "entry_aim_share",
    "entry_decel", "entry_approach_cos", "entry_lat_offset", "dist_entry", "dot_ratio_entry",
    "zoom_age_entry", "ready_latency_entry", "near_time_entry", "cover_pre", "dot_jump",
];

const HIT_HS_FEATURES: [&str; 10] = [
    "dist", "tgt_speed", "aim_speed_r", "aim_tgt_share", "v_shot", "decel",
    "zoom_delay", "scope_len", "cover", "n_near",
];

const GLIDE_HS_FEATURES: [&str; 7] = [
    "dist", "tgt_speed", "aim_speed_r", "scope_len", "cover", "zoom_delay", "v_shot",
];

/// Snipers whose median scoped stretch before a shot is shorter than this (ticks) are not scored
const MIN_SCOPE_MED: f32 = 8.0;

/// A player at one tick
#[derive(Clone, Copy, Debug)]
struct Snap {
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    cond: u32,
    /// First tick of the current continuous PVS stretch
    pvs_since: u32,
    team: Team,
    class: Class,
    ducking: bool,
    alive: bool,
    in_pvs: bool,
}

/// All players at one tick, in the order of `CheatAnalyserState::players`. Players are only ever added to that list,
/// so a player is in every moment from the first one on.
#[derive(Default)]
struct Moment {
    tick: u32,
    /// Newest simulation tick of any player
    sim: Option<i32>,
    snaps: Vec<Snap>,
    /// Head centres that were asked for and can't change any more, else NaN
    heads: Vec<[f32; 3]>,
    /// Sniper dots by player
    dots: Vec<(usize, [f32; 3])>,
}

/// The last `HISTORY_TICKS` moments. Ticks always increase: when the demo tick jumps back, the history starts again.
struct History {
    /// Moment `n` is at `n % RING`, the valid ones are `first..end`
    ring: Vec<Moment>,
    first: usize,
    end: usize,
    /// First moment of every player
    joined: Vec<usize>,
    /// (sin, cos) of view yaws
    turns: Memo<(f32, f32)>,
}

impl Default for History {
    fn default() -> Self {
        Self {
            ring: std::iter::repeat_with(Moment::default).take(RING).collect(),
            first: 0,
            end: 0,
            joined: Vec::new(),
            turns: Memo::new(12),
        }
    }
}

impl History {
    #[inline(always)]
    fn moment(&self, n: usize) -> &Moment {
        &self.ring[n % RING]
    }

    #[inline(always)]
    fn snap(&self, n: usize, player: usize) -> &Snap {
        &self.ring[n % RING].snaps[player]
    }

    /// First moment a player is in
    #[inline(always)]
    fn start(&self, player: usize) -> usize {
        self.first.max(self.joined[player])
    }

    /// First moment at or after `tick`, `end` when there is none
    fn lower_bound(&self, tick: u32) -> usize {
        if self.first == self.end {
            return self.end;
        }
        let last = self.moment(self.end - 1).tick;
        if tick > last {
            return self.end;
        }
        // Ticks grow by at least one per moment, so it can't be earlier than this
        let mut n = (self.end - 1).saturating_sub((last - tick) as usize).max(self.first);
        while self.moment(n).tick < tick {
            n += 1;
        }
        n
    }

    /// The moment of `tick`, if the player is in it
    fn at(&self, player: usize, tick: u32) -> Option<usize> {
        let n = self.lower_bound(tick);
        (n < self.end && self.moment(n).tick == tick && n >= self.start(player)).then_some(n)
    }

    fn dot(&self, n: usize, player: usize) -> Option<[f32; 3]> {
        self.moment(n).dots.iter().find(|(p, _)| *p == player).map(|(_, pos)| *pos)
    }

    /// Movement since the previous tick (HU)
    fn speed(&self, n: usize, player: usize) -> f32 {
        let tick = self.moment(n).tick;
        if n > self.start(player) && self.moment(n - 1).tick + 1 == tick {
            dist(self.snap(n - 1, player).pos, self.snap(n, player).pos)
        } else if tick == 0 {
            0.0
        } else {
            f32::NAN
        }
    }

    /// Starts the moment of `tick` unless it is already there. True when the history had to start again.
    fn begin(&mut self, tick: u32) -> bool {
        let last = (self.first < self.end).then(|| self.moment(self.end - 1).tick);
        let restart = last.is_some_and(|last| last > tick);
        if restart {
            self.first = self.end;
        }
        if last != Some(tick) {
            let moment = &mut self.ring[self.end % RING];
            moment.tick = tick;
            moment.sim = None;
            moment.snaps.clear();
            moment.heads.clear();
            moment.dots.clear();
            self.end += 1;
            if self.end - self.first > HISTORY_TICKS {
                self.first += 1;
            }
        }
        restart
    }

    /// Adds the players to the newest moment. When the demo tick repeats, only new players are missing in it.
    fn add_players(&mut self, players: &[Player]) {
        let n = self.end - 1;
        let tick = self.moment(n).tick;
        let mut snaps = std::mem::take(&mut self.ring[n % RING].snaps);
        for (player, p) in players.iter().enumerate().skip(snaps.len()) {
            if player >= self.joined.len() {
                self.joined.push(n);
            }
            let previous = (n > self.start(player)).then(|| self.snap(n - 1, player));
            let pvs_since = match previous {
                Some(previous) if p.in_pvs && previous.in_pvs => previous.pvs_since,
                _ => tick,
            };
            snaps.push(Snap {
                pos: [p.position.x, p.position.y, p.position.z],
                yaw: p.view_angle,
                pitch: p.pitch_angle,
                cond: p.cond,
                pvs_since,
                team: p.team,
                class: p.class,
                ducking: p.is_ducking(),
                alive: p.state == PlayerState::Alive,
                in_pvs: p.in_pvs,
            });
        }
        let moment = &mut self.ring[n % RING];
        moment.heads.resize(snaps.len(), [f32::NAN; 3]);
        moment.snaps = snaps;
    }

    /// 3D head centre of a player using the calibrated 7-parameter `HEAD_MODEL` (falls back to `head_z`). The
    /// velocity comes from the moments two before and two after, so it is final once those exist.
    fn head(&mut self, n: usize, player: usize) -> [f32; 3] {
        let start = self.start(player);
        let settled = n >= start + 2 && n + 2 < self.end;
        if settled {
            let known = self.moment(n).heads[player];
            if !known[0].is_nan() {
                return known;
            }
        }
        let s = *self.snap(n, player);
        let Some(m) = head_model(s.class, s.ducking) else {
            return [s.pos[0], s.pos[1], s.pos[2] + head_z(s.class, s.ducking)];
        };
        let (na, nb) = (n.saturating_sub(2).max(start), (n + 2).min(self.end - 1));
        let (a, b) = (self.snap(na, player).pos, self.snap(nb, player).pos);
        let dt = (self.moment(nb).tick - self.moment(na).tick).max(1) as f32;
        let v = if dt <= 12.0 { [(b[0] - a[0]) / dt, (b[1] - a[1]) / dt] } else { [0.0, 0.0] };
        let turn = self.turns.get(s.yaw, |yaw| yaw.to_radians().sin_cos());
        let head = head_centre(m, s.pos, turn, s.pitch, v);
        if settled {
            self.ring[n % RING].heads[player] = head;
        }
        head
    }
}

/// Head centre by `HEAD_MODEL`, with the sine and cosine of the yaw and the velocity (HU per tick)
fn head_centre(m: &[f32; 7], pos: [f32; 3], (sin, cos): (f32, f32), pitch: f32, v: [f32; 2]) -> [f32; 3] {
    let (f, l) = ([cos, sin], [-sin, cos]);
    let p = pitch / 90.0;
    let vf = (v[0] * f[0] + v[1] * f[1]) / 4.5;
    let vl = (v[0] * l[0] + v[1] * l[1]) / 4.5;
    let forward = m[0] + m[1] * p + m[5] * vf;
    let left = m[2] + m[6] * vl;
    [pos[0] + f[0] * forward + l[0] * left, pos[1] + f[1] * forward + l[1] * left, pos[2] + m[3] + m[4] * p]
}

#[derive(Clone, Copy, Debug, Default)]
struct Dot {
    /// Entity of the dot
    id: u32,
    owner: u32,
    pos: [f32; 3],
    entered: u32,
    moved: u32,
    owner_view: Option<(f32, f32, [f32; 3])>,
    frozen: bool,
}

#[derive(Clone, Copy, Debug)]
struct Shot {
    tick: u32,
    ent: u32,
    weapon_id: i64,
    /// Previous rifle shot of the same shooter
    prev_tick: Option<u32>,
    /// Shoot position sent with the bullet (the shooter's own origin can be stale)
    origin: Option<[f32; 3]>,
}

/// One simulation step of a player, like the server's lag compensation records
#[derive(Clone, Copy, Debug)]
struct HeadRecord {
    sim: i32,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    ducking: bool,
    class: Class,
}

/// The last `HEAD_RECORDS` simulation steps of a player. Index 0 is the oldest, `sim` always increases.
struct HeadRecords {
    ring: Vec<HeadRecord>,
    first: usize,
    end: usize,
    /// Demo tick of the newest one
    tick: u32,
}

impl Default for HeadRecords {
    fn default() -> Self {
        let empty = HeadRecord { sim: 0, pos: [0.0; 3], yaw: 0.0, pitch: 0.0, ducking: false, class: Class::Other };
        Self { ring: vec![empty; RECORD_RING], first: 0, end: 0, tick: 0 }
    }
}

impl HeadRecords {
    #[inline(always)]
    fn update(&mut self, tick: u32, sim: i32, p: &Player) {
        if self.first < self.end {
            let last = self.ring[(self.end - 1) % RECORD_RING].sim;
            if last > sim || self.tick > tick {
                self.first = self.end;
            } else if last == sim {
                return;
            }
        }
        self.ring[self.end % RECORD_RING] = HeadRecord {
            sim,
            pos: [p.position.x, p.position.y, p.position.z],
            yaw: p.view_angle,
            pitch: p.pitch_angle,
            ducking: p.is_ducking(),
            class: p.class,
        };
        self.tick = tick;
        self.end += 1;
        if self.len() > HEAD_RECORDS {
            self.first += 1;
        }
    }

    fn len(&self) -> usize {
        self.end - self.first
    }

    fn at(&self, i: usize) -> &HeadRecord {
        &self.ring[(self.first + i) % RECORD_RING]
    }

    /// Number of records before a simulation tick, the index of the first one at or after it
    fn before(&self, sim: i64) -> usize {
        (0..self.len()).rev().find(|&i| i64::from(self.at(i).sim) < sim).map_or(0, |i| i + 1)
    }
}

/// Distance of a headshot's hit point from the victim's head at every whole-tick rewind (HU, infinite where
/// the victim has no record)
#[derive(Clone, Debug)]
struct RewindFit {
    errors: Vec<f32>,
    ping_ticks: f32,
}

impl RewindFit {
    /// Best rewind (ticks) and its error
    fn best(&self) -> Option<(f32, f32)> {
        let mut best: Option<(f32, f32)> = None;
        for (i, &e) in self.errors.iter().enumerate() {
            if e.is_finite() && best.is_none_or(|(_, b)| e < b) {
                best = Some((i as f32, e));
            }
        }
        best
    }

    /// Smallest error within `TYPICAL_REWIND_WINDOW` ticks of `rewind`
    fn error_near(&self, rewind: f32) -> Option<f32> {
        let centre = rewind.round().clamp(0.0, HEADSHOT_MAX_REWIND as f32) as usize;
        let lo = centre.saturating_sub(TYPICAL_REWIND_WINDOW);
        let hi = (centre + TYPICAL_REWIND_WINDOW).min(self.errors.len().saturating_sub(1));
        self.errors.get(lo..=hi)?.iter().copied().filter(|e| e.is_finite()).reduce(f32::min)
    }
}

/// Typical lag offset (rewind minus ping, ticks) of a sniper: the median over the headshots whose best
/// rewind fits the head
fn typical_lag_offset(fits: &[&RewindFit]) -> Option<f32> {
    let mut offsets: Vec<f32> =
        fits.iter().filter_map(|f| f.best().filter(|&(_, e)| e <= HEAD_MATCH).map(|(r, _)| r - f.ping_ticks)).collect();
    if offsets.len() < BT_MIN_HEADSHOTS {
        return None;
    }
    offsets.sort_unstable_by(f32::total_cmp);
    let n = offsets.len();
    Some(if n % 2 == 1 { offsets[n / 2] } else { (offsets[n / 2 - 1] + offsets[n / 2]) / 2.0 })
}

/// Lag offset shift of a headshot (ticks, positive = older record) when its typical rewind can't explain the
/// hit point and another rewind does, `Some(0)` when the typical rewind explains it, `None` when unknown
fn backtrack_shift(fit: &RewindFit, lag_offset: f32) -> Option<i32> {
    let (rewind, error) = fit.best()?;
    let typical = lag_offset + fit.ping_ticks;
    let typical_error = fit.error_near(typical)?;
    if error > BT_MAX_FIT_ERROR && typical_error > HEAD_MATCH {
        return None; // no rewind fits: the head model doesn't say anything
    }
    let offset = rewind - typical;
    if error <= BT_MAX_FIT_ERROR && typical_error >= error + BT_MIN_ERROR_GAIN && offset.abs() >= BT_MIN_OFFSET {
        return Some((offset.round() as i32).clamp(-MAX_BT_SHIFT, MAX_BT_SHIFT));
    }
    Some(0)
}

fn head_model(class: Class, ducking: bool) -> Option<&'static [f32; 7]> {
    let i = match class {
        Class::Scout => 0,
        Class::Soldier => 1,
        Class::Pyro => 2,
        Class::Demoman => 3,
        Class::Heavy => 4,
        Class::Engineer => 5,
        Class::Medic => 6,
        Class::Sniper => 7,
        Class::Spy => 8,
        _ => return None,
    };
    Some(&HEAD_MODEL[i][usize::from(ducking)])
}

/// Head centre of record `i`, its velocity taken from the records two steps away
fn head_of(records: &HeadRecords, i: usize) -> Option<[f32; 3]> {
    let r = records.at(i);
    let m = head_model(r.class, r.ducking)?;
    let (a, b) = (records.at(i.saturating_sub(2)), records.at((i + 2).min(records.len() - 1)));
    let dt = (b.sim - a.sim).max(1) as f32;
    let v = [(b.pos[0] - a.pos[0]) / dt, (b.pos[1] - a.pos[1]) / dt];
    Some(head_centre(m, r.pos, r.yaw.to_radians().sin_cos(), r.pitch, v))
}

/// Head centre at a simulation tick, interpolated between records like lag compensation
fn head_at_sim(records: &HeadRecords, sim: i64) -> Option<[f32; 3]> {
    let i = records.before(sim);
    if i == records.len() {
        return None;
    }
    let b = i64::from(records.at(i).sim);
    if b == sim {
        return head_of(records, i);
    }
    let a = i64::from(records.at(i.checked_sub(1)?).sim);
    let gap = (b - a) as f32;
    if gap > MAX_RECORD_GAP {
        return None;
    }
    let t = (sim - a) as f32 / gap;
    let (ha, hb) = (head_of(records, i - 1)?, head_of(records, i)?);
    Some([ha[0] + (hb[0] - ha[0]) * t, ha[1] + (hb[1] - ha[1]) * t, ha[2] + (hb[2] - ha[2]) * t])
}

#[derive(Clone, Copy, Debug)]
struct Hurt {
    tick: u32,
    attacker_uid: u16,
    victim_uid: u16,
    custom: u16,
    plain_mini_crit: bool,
}

#[derive(Clone, Copy, Debug)]
struct AimSample {
    j: i32,
    eye: [f32; 3],
    yaw: f32,
    pitch: f32,
}

#[derive(Clone, Copy, Debug)]
struct EyeSample {
    j: i32,
    yaw: f32,
    pitch: f32,
}

/// Consecutive ticks with identical aim, relative to the shot aim (degrees, yaw scaled by cos pitch)
#[derive(Clone, Copy, Debug)]
struct Update {
    start: i32,
    end: i32,
    pos: (f32, f32),
}

#[derive(Clone, Copy, Debug)]
struct PathPoint {
    t: i32,
    pos: (f32, f32),
}

#[derive(Clone, Copy, Debug)]
struct Triangle {
    impulse: f32,
    back_cos: f32,
}

fn len2(v: (f32, f32)) -> f32 {
    v.0.hypot(v.1)
}
fn sub2(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0 - b.0, a.1 - b.1)
}
fn add_scaled(a: (f32, f32), v: (f32, f32), t: f32) -> (f32, f32) {
    (a.0 + v.0 * t, a.1 + v.1 * t)
}
fn cos2(a: (f32, f32), b: (f32, f32)) -> f32 {
    let (la, lb) = (len2(a), len2(b));
    if la < 1e-4 || lb < 1e-4 {
        return f32::NAN;
    }
    (a.0 * b.0 + a.1 * b.1) / (la * lb)
}

fn group_updates(samples: &[AimSample], reference: &AimSample) -> Vec<Update> {
    let cos_pitch = reference.pitch.to_radians().cos();
    let mut updates: Vec<Update> = Vec::new();
    for s in samples {
        let pos = (wrap180(s.yaw - reference.yaw) * cos_pitch, s.pitch - reference.pitch);
        if let Some(last) = updates.last_mut() {
            if s.j - last.end <= 1 && len2(sub2(pos, last.pos)) < SAME_AIM_EPSILON {
                last.end = s.j;
                continue;
            }
        }
        updates.push(Update { start: s.j, end: s.j, pos });
    }
    updates
}

fn triangle(p0: Option<PathPoint>, p1: PathPoint, p2: PathPoint, p3: PathPoint, p4: Option<PathPoint>) -> Triangle {
    let nan = f32::NAN;
    let path = sub2(p3.pos, p1.pos);
    let t = (p2.t - p1.t) as f32 / (p3.t - p1.t).max(1) as f32;
    let dev_lin = len2(sub2(p2.pos, add_scaled(p1.pos, path, t)));
    let vel = |a: PathPoint, b: PathPoint| {
        let dt = (b.t - a.t).max(1) as f32;
        ((b.pos.0 - a.pos.0) / dt, (b.pos.1 - a.pos.1) / dt)
    };
    let v_pre = p0.map(|p0| vel(p0, p1));
    let v_post = p4.map(|p4| vel(p3, p4));
    let pred_pre = v_pre.map_or(nan, |v| len2(sub2(p2.pos, add_scaled(p1.pos, v, (p2.t - p1.t) as f32))));
    let pred_post = v_post.map_or(nan, |v| len2(sub2(p2.pos, add_scaled(p3.pos, v, (p2.t - p3.t) as f32))));
    let out = len2(sub2(p2.pos, p1.pos));
    let back = len2(sub2(p3.pos, p2.pos));
    let along = (sub2(p2.pos, p1.pos).0 * path.0 + sub2(p2.pos, p1.pos).1 * path.1) / (path.0 * path.0 + path.1 * path.1).max(1e-12);
    let segment = len2(sub2(p2.pos, add_scaled(p1.pos, path, along.clamp(0.0, 1.0))));
    let impulse = [dev_lin, segment, pred_pre, pred_post, out, back]
        .into_iter()
        .filter(|v| !v.is_nan())
        .fold(f32::INFINITY, f32::min);
    Triangle {
        impulse,
        back_cos: cos2(sub2(p2.pos, p1.pos), sub2(p3.pos, p2.pos)),
    }
}

fn update_triangle(updates: &[Update], k: usize, last: usize) -> Option<Triangle> {
    let point = |u: &Update| PathPoint { t: u.start, pos: u.pos };
    let cur = updates[k];
    let prev = updates[..k].last().filter(|p| cur.start - p.end <= MAX_SILENT_GAP)?;
    let next_i = (k + 1..=last).find(|&i| len2(sub2(updates[i].pos, cur.pos)) >= SAME_AIM_EPSILON)?;
    let next = updates[next_i];
    if next.start - cur.end > MAX_SILENT_GAP {
        return None;
    }
    let prev2 = updates[..k - 1].last().filter(|p| prev.start - p.end <= MAX_SILENT_GAP).map(point);
    let next2 = (next_i + 1..=last)
        .find(|&i| len2(sub2(updates[i].pos, next.pos)) >= SAME_AIM_EPSILON)
        .map(|i| updates[i])
        .filter(|u| u.start - next.end <= MAX_SILENT_GAP)
        .map(|u| point(&u));
    Some(triangle(prev2, point(prev), point(&cur), point(&next), next2))
}

fn has_cond(p: &Player, cond: u32) -> bool {
    let bits = match cond / 32 {
        0 => p.cond,
        1 => p.cond_ex,
        2 => p.cond_ex2,
        3 => p.cond_ex3,
        _ => return false,
    };
    bits & (1 << (cond % 32)) != 0
}

/// Head positions of a candidate target, by tick offset from the shot
#[derive(Clone, Debug)]
struct TargetTrack {
    sid: u64,
    /// Ticks since the target (re)entered PVS, at the shot
    pvs_age: u32,
    head: Vec<(i32, [f32; 3])>,
}

impl TargetTrack {
    /// Head position at a tick offset, linearly interpolated over short gaps
    fn head_at(&self, j: i32) -> Option<[f32; 3]> {
        let idx = self.head.partition_point(|(t, _)| *t < j);
        let (t1, p1) = *self.head.get(idx)?;
        if t1 == j {
            return Some(p1);
        }
        let (t0, p0) = *self.head.get(idx.checked_sub(1)?)?;
        if t1 - t0 > MAX_INTERP_GAP {
            return None;
        }
        let a = (j - t0) as f32 / (t1 - t0) as f32;
        Some([p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a, p0[2] + (p1[2] - p0[2]) * a])
    }
}

/// Offset of the crosshair from a target's head, in head radii
#[derive(Clone, Copy, Debug)]
struct Rel {
    x: f32,
    y: f32,
    dist: f32,
}

impl Rel {
    fn len(&self) -> f32 {
        self.x.hypot(self.y)
    }

    fn sub(&self, o: &Rel) -> f32 {
        (self.x - o.x).hypot(self.y - o.y)
    }
}

/// Offset of the crosshair from a target's head, with the direction of the head it was measured against
#[derive(Clone, Copy, Debug)]
struct Aimed {
    rel: Rel,
    /// Direction of the head from the eye (degrees)
    yaw: f32,
    pitch: f32,
    /// Head radius as seen from the eye (degrees)
    radius: f32,
}

impl Aimed {
    fn new(eye: [f32; 3], yaw: f32, pitch: f32, head: [f32; 3]) -> Self {
        let (hy, hp) = dir_angles(eye, head);
        let d = dist(eye, head);
        let r = (HEAD_RADIUS / d.max(1.0)).atan().to_degrees();
        let rel = Rel { x: wrap180(yaw - hy) * hp.to_radians().cos() / r, y: (pitch - hp) / r, dist: d };
        Self { rel, yaw: hy, pitch: hp, radius: r }
    }
}

#[derive(Clone, Debug)]
struct ShotRecord {
    tick: u32,
    weapon: String,
    headshot: bool,
    hit: bool,
    /// Index into `targets` of the hurt player, when they were trackable
    victim: Option<usize>,
    /// Ticks since zooming in, when the zoom started within the kept history
    zoom_delay: Option<u32>,
    /// Ticks since zooming in is at least this (the whole kept history was zoomed)
    zoom_long: bool,
    prev_tick: Option<u32>,
    shooter_speed: f32,
    /// Exact aim from the sniper dot (-AIM_WINDOW..=+POST_AIM_WINDOW), ordered by tick offset
    aim: Vec<AimSample>,
    /// Eye and dot positions (tick offset, eye, dot) that `find_aim` turns into `aim`
    dots: Vec<(i32, [f32; 3], [f32; 3])>,
    /// Coarse networked eye angles (-EYE_PRE_WINDOW..=+POST_AIM_WINDOW), for silent-aim fallback
    eye: Vec<EyeSample>,
    targets: Vec<TargetTrack>,
    /// Rewind fit of a headshot on a moving, standing victim with a blood hit point
    rewind: Option<RewindFit>,
    /// See `lag_error`
    lag_errors: OnceCell<[Option<f32>; MAX_K as usize + 1]>,
}

impl ShotRecord {
    /// Computes the aim angles, which are only needed for snipers who are scored
    fn find_aim(&mut self) {
        for (j, eye, dot) in std::mem::take(&mut self.dots) {
            let (yaw, pitch) = dir_angles(eye, dot);
            self.aim.push(AimSample { j, eye, yaw, pitch });
        }
    }

    /// Distance of the crosshair from the hurt player's head (head radii) at the shot, for a lag offset
    fn lag_error(&self, k: i32) -> Option<f32> {
        let errors = self.lag_errors.get_or_init(|| {
            std::array::from_fn(|k| Some(self.rel(0, self.targets.get(self.victim?)?, k as i32)?.len()))
        });
        *errors.get(usize::try_from(k).ok()?)?
    }

    fn aim_index(&self, j: i32) -> Option<usize> {
        let idx = self.aim.partition_point(|a| a.j < j);
        self.aim.get(idx).filter(|a| a.j == j).map(|_| idx)
    }

    fn aim_at(&self, j: i32) -> Option<&AimSample> {
        self.aim_index(j).map(|i| &self.aim[i])
    }

    /// Crosshair offset at tick offset `j` from where `target` was `k` ticks earlier
    fn rel(&self, j: i32, target: &TargetTrack, k: i32) -> Option<Rel> {
        Self::aimed(self.aim_at(j)?, target, k).map(|a| a.rel)
    }

    fn aimed(aim: &AimSample, target: &TargetTrack, k: i32) -> Option<Aimed> {
        Some(Aimed::new(aim.eye, aim.yaw, aim.pitch, target.head_at(aim.j - k)?))
    }

    /// The hurt player for hits, else the head closest to the crosshair at the shot
    fn target(&self, k: i32) -> Option<&TargetTrack> {
        if self.hit {
            return self.targets.get(self.victim?);
        }
        self.targets
            .iter()
            .filter_map(|t| Some((self.rel(0, t, k)?.len(), t)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, t)| t)
    }

    /// Lag offset of a backtracked headshot in this algorithm's frame: the offset within `BT_REFINE` ticks of
    /// `centre` (the sniper's offset shifted by the hit point's rewind difference) where the crosshair is
    /// closest to the victim's head. The hit point's rewind (sniper dot frame, fitted head model) and this
    /// frame (head above the origin, per demo tick) agree only to a few ticks.
    fn refine_backtrack_k(&self, centre: i32) -> Option<i32> {
        let t = self.targets.get(self.victim?)?;
        (centre - BT_REFINE..=centre + BT_REFINE)
            .filter(|kk| (0..=MAX_K + MAX_BT_SHIFT + BT_REFINE).contains(kk))
            .filter_map(|kk| Some((self.rel(0, t, kk)?.len(), kk)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, kk)| kk)
    }

    /// First tick from which the rifle could fire a headshot
    fn ready_offset(&self) -> Option<i64> {
        let refire = self.prev_tick.map_or(i64::MIN, |p| i64::from(p) + REFIRE_TICKS - i64::from(self.tick));
        let unlock = match self.zoom_delay {
            Some(z) => HEADSHOT_UNLOCK_TICKS - i64::from(z),
            None if self.zoom_long => i64::MIN,
            None => return None,
        };
        Some(refire.max(unlock))
    }

    /// Shot features at lag offset `k` (the sniper's, shifted by `bt_offset` for a backtracked headshot),
    /// `None` without aim or target at the shot.
    /// Dot samples are often only every second tick (and missing out of PVS), so the features walk the
    /// available samples instead of fixed tick offsets.
    #[cfg(test)]
    fn features(&self, k: i32, bt_offset: f32) -> Option<[f32; SHOT_FEATURES.len()]> {
        self.target_features(self.target(k)?, k, bt_offset)
    }

    /// `features` with the result of `target(k)`
    fn target_features(&self, t: &TargetTrack, k: i32, bt_offset: f32) -> Option<[f32; SHOT_FEATURES.len()]> {
        // crosshair against the target's head for every aim sample
        let aimed: Vec<Option<Aimed>> = self.aim.iter().map(|a| Self::aimed(a, t, k)).collect();
        let aimed_at = |j: i32| self.aim_index(j).and_then(|i| aimed[i]);
        let r0 = aimed_at(0)?.rel;
        let nan = f32::NAN;
        // crosshair offsets before the shot, latest first
        let before: Vec<(i32, Rel)> = (self.aim.iter().zip(&aimed))
            .rev()
            .filter(|(a, _)| a.j < 0)
            .filter_map(|(a, x)| x.map(|x| (a.j, x.rel)))
            .collect();
        // latest sample at most 2 ticks before `j`
        let at = |j: i32| before.iter().find(|(jj, _)| *jj <= j && *jj >= j - 2).map(|x| x.1);
        let d = |j: i32| at(j).map_or(nan, |r| r.len());
        let a = |j: i32| at(j).map_or(nan, |r| r.sub(&r0));
        // ticks since the crosshair was further than `radius` from the final aim point
        let acq = |radius: f32| {
            before.iter().find(|(_, r)| r.sub(&r0) > radius).map_or((AIM_WINDOW + 1) as f32, |(j, _)| -j as f32)
        };
        // speed between consecutive samples (per tick), from the shot backwards
        let seq: Vec<(i32, Rel)> = std::iter::once((0, r0)).chain(before.iter().copied()).collect();
        let v = |i: usize| match (seq.get(i), seq.get(i + 1)) {
            (Some(c), Some(p)) if c.0 - p.0 <= MAX_INTERP_GAP => c.1.sub(&p.1) / (c.0 - p.0) as f32,
            _ => nan,
        };
        let (v0, v1, v2, v3) = (v(0), v(1), v(2), v(3));
        let prior: Vec<f32> = [v1, v2, v3].into_iter().filter(|x| !x.is_nan()).collect();
        let decel = if prior.is_empty() || v0.is_nan() {
            nan
        } else {
            v0 / (prior.iter().sum::<f32>() / prior.len() as f32).max(0.05)
        };
        let prev = before.first().filter(|(j, _)| -j <= MAX_INTERP_GAP).copied();
        let gap0 = prev.map_or(nan, |(j, _)| -j as f32);
        let ang_speed0 = match (prev.and_then(|(j, _)| self.aim_at(j)), self.aim_at(0)) {
            (Some(p), Some(c)) => {
                (wrap180(c.yaw - p.yaw) * c.pitch.to_radians().cos()).hypot(c.pitch - p.pitch) / (c.j - p.j) as f32
            }
            _ => nan,
        };
        // motion into the shot against the direction to the head centre
        let approach_cos = match prev {
            Some((_, p)) if p.len() > 1e-3 && r0.sub(&p) > 1e-3 => {
                let (mx, my) = (r0.x - p.x, r0.y - p.y);
                (-(mx * p.x + my * p.y)) / (mx.hypot(my) * p.len())
            }
            _ => nan,
        };
        let pre: Vec<f32> = before.iter().filter(|(j, _)| *j >= -15).map(|(_, r)| r.len()).collect();
        let min_d_pre = if pre.is_empty() { nan } else { pre.iter().copied().fold(f32::INFINITY, f32::min) };
        let window: Vec<f32> = before.iter().filter(|(j, _)| *j >= -30).map(|(_, r)| r.len()).collect();
        let dwell_frac = if window.is_empty() {
            nan
        } else {
            window.iter().filter(|&&x| x < 1.5).count() as f32 / window.len() as f32
        };
        // target's angular motion at the shot, in head radii per tick
        let head_dir = |j: i32| aimed_at(j).map(|a| (a.yaw, a.pitch, a.radius));
        let tgt_speed = match (prev.and_then(|(j, _)| Some((j, head_dir(j)?))), head_dir(0)) {
            (Some((j, p)), Some(c)) => {
                (wrap180(c.0 - p.0) * c.1.to_radians().cos()).hypot(c.1 - p.1) / (c.2.max(1e-4) * (-j as f32))
            }
            _ => nan,
        };
        // crosshair motion vs target motion over the last ~4 ticks
        let s4 = before.iter().filter(|(j, _)| (-6..=-3).contains(j)).min_by_key(|(j, _)| (j + 4).abs()).map(|x| x.0);
        let tgt_dir_cos = match (s4.and_then(|j| self.aim_at(j)), self.aim_at(0)) {
            (Some(a0), Some(a1)) => match (aimed_at(a0.j), aimed_at(0)) {
                (Some(h0), Some(h1)) => {
                    let c = h1.pitch.to_radians().cos();
                    let tm = (wrap180(h1.yaw - h0.yaw) * c, h1.pitch - h0.pitch);
                    let am = (wrap180(a1.yaw - a0.yaw) * c, a1.pitch - a0.pitch);
                    let (tl, al) = (tm.0.hypot(tm.1), am.0.hypot(am.1));
                    if tl < 0.02 || al < 0.02 {
                        nan
                    } else {
                        (tm.0 * am.0 + tm.1 * am.1) / (tl * al)
                    }
                }
                _ => nan,
            },
            _ => nan,
        };
        // per-shot lag offset fit, compared with the sniper's
        let k_dev = if self.hit {
            (0..=MAX_K)
                .filter_map(|kk| Some((self.lag_error(kk)?, kk)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map_or(nan, |(_, kk)| (kk - k) as f32)
        } else {
            nan
        };
        let since_prev = self.prev_tick.map_or(MAX_SINCE_PREV, |p| ((self.tick - p) as f32).min(MAX_SINCE_PREV));
        let zoom_delay = match self.zoom_delay {
            Some(z) if z <= MAX_ZOOM_DELAY => z as f32,
            _ => nan,
        };
        let ready = self.ready_offset();
        let ready_latency = ready.map_or(nan, |r| (-(r as f32)).clamp(-MAX_READY_LATENCY, MAX_READY_LATENCY));
        // ticks the crosshair already sat on the final aim point while the rifle was ready
        let ready_hold = match ready {
            Some(r) => {
                let (mut hold, mut last) = (0, 0);
                for &(j, rel) in &before {
                    if i64::from(j) < r || last - j > 3 || rel.sub(&r0) >= 1.0 {
                        break;
                    }
                    (hold, last) = (-j, j);
                }
                hold as f32
            }
            None => nan,
        };
        let n_near = self.targets.iter().filter_map(|x| self.rel(0, x, k)).filter(|r| r.len() < NEAR_MISS_RADIUS).count();
        let cover = self.aim.iter().filter(|a| a.j >= -30 && a.j <= 0).count() as f32 / 31.0;
        let path = self.path_features(&aimed, (!ready_latency.is_nan()).then_some(-ready_latency));
        let silent = self.silent_and_snap_features(r0.dist);
        let post = self.post_shot_features(&aimed, r0);
        let pull = self.pull_and_motion_features(&aimed, r0, tgt_speed, ready_latency, min_d_pre);
        let mut out = [nan; SHOT_FEATURES.len()];
        out[..IDX_PATH].copy_from_slice(&[
            r0.len(), d(-1), d(-2), d(-4), d(-8), a(-1), a(-2), a(-4), a(-8), acq(1.0), acq(2.0), acq(4.0), v0, v1,
            v2, decel, ang_speed0, approach_cos, min_d_pre, dwell_frac, tgt_speed, k_dev, since_prev, zoom_delay,
            ready_latency, ready_hold, tgt_dir_cos, n_near as f32, self.shooter_speed,
        ]);
        out[IDX_PATH..AGGREGATED].copy_from_slice(&path);
        out[AGGREGATED..IDX_BT_OFFSET].copy_from_slice(&[
            f32::from(u8::from(self.hit)), f32::from(u8::from(self.headshot)), r0.dist, k as f32, cover, gap0,
        ]);
        out[IDX_BT_OFFSET] = bt_offset;
        out[IDX_SILENT_START..IDX_POST_START].copy_from_slice(&silent);
        out[IDX_POST_START..IDX_PULL_START].copy_from_slice(&post);
        out[IDX_PULL_START..].copy_from_slice(&pull);
        Some(out)
    }

    /// Silent aimbot out-and-back impulse (dot + eye angles across `j = -2..=+2`, post-shot ±1° spike) and
    /// blatant 1-update plain-snap metrics, so `ml_triggerbot` can separate silent/blatant aimbots cleanly.
    fn silent_and_snap_features(&self, target_dist: f32) -> [f32; 14] {
        let nan = f32::NAN;
        let mut out = [nan; 14];
        let Some(shot) = self.aim_at(0) else { return out };
        let head_deg = (HEAD_RADIUS / target_dist.clamp(64.0, MAX_HEAD_DISTANCE)).atan().to_degrees();
        let cos_pitch = shot.pitch.to_radians().cos();
        let updates = group_updates(&self.aim, shot);
        let Some(i2) = updates.iter().position(|u| u.start <= 0 && 0 <= u.end) else { return out };
        let cur = updates[i2];

        // Pre-shot jitter baseline (before offset -2)
        let first_off = updates.iter().position(|u| u.start >= -2).unwrap_or(updates.len());
        let mut noise = 0.0f32;
        for k in 1..first_off.saturating_sub(1).min(i2) {
            if let Some(tr) = update_triangle(&updates, k, first_off - 1) {
                noise = noise.max(tr.impulse);
            }
        }
        let noise_r = (noise / head_deg).max(MIN_NOISE_R);

        // 1-update outgoing jump into shot (even if dot ends after shot: catches plain/held snaps!)
        if cur.start == 0 {
            if let Some(prev) = updates[..i2].last().filter(|p| cur.start - p.end <= MAX_SILENT_GAP) {
                let step_deg = len2(sub2(cur.pos, prev.pos));
                let step_r = step_deg / head_deg;
                out[11] = step_r;
                out[12] = step_deg;
                if let Some(prev2) = updates[..i2 - 1].last().filter(|p2| prev.start - p2.end <= MAX_SILENT_GAP) {
                    let dt = (prev.start - prev2.start).max(1) as f32;
                    let pre_v_r = (len2(sub2(prev.pos, prev2.pos)) / dt) / head_deg;
                    out[13] = (step_r / pre_v_r.max(0.1)).min(MAX_RATIO);
                }
            }
        } else {
            // cur.start < 0: dot did not move entering tick 0 (even if it unscopes at tick 0)
            out[11] = 0.0;
            out[12] = 0.0;
            out[13] = 0.0;
        }

        // Silent impulse on the shot tick (j == 0)
        let mut dot_silent_pass = false;
        if cur.start == 0 {
            if let Some(tr) = update_triangle(&updates, i2, updates.len() - 1) {
                let r = tr.impulse / head_deg;
                let ratio = (r / noise_r).min(MAX_RATIO);
                out[0] = r;
                out[1] = tr.impulse;
                out[2] = ratio;
                out[3] = tr.back_cos;
                if r >= 3.0 && tr.impulse >= 0.3 && ratio >= 2.0 {
                    dot_silent_pass = true;
                }
                out[10] = f32::from(u8::from(r >= 0.5 && tr.back_cos <= -0.9));
            } else if cur.end >= 2 {
                out[0] = 0.0;
                out[1] = 0.0;
                out[2] = 0.0;
                out[10] = 0.0;
            }
        } else if cur.end >= 1 {
            out[0] = 0.0;
            out[1] = 0.0;
            out[2] = 0.0;
            out[10] = 0.0;
        }

        // Max dot silent impulse across offset window [-2, +2] (early / shot / delayed silent flicks)
        let (mut max_off_r, mut max_off_ratio) = (nan, nan);
        for k in first_off.max(1)..updates.len() {
            if updates[k].start > 2 {
                break;
            }
            if let Some(tr) = update_triangle(&updates, k, updates.len() - 1) {
                let r = tr.impulse / head_deg;
                let ratio = (r / noise_r).min(MAX_RATIO);
                if max_off_r.is_nan() || r > max_off_r {
                    max_off_r = r;
                    max_off_ratio = ratio;
                }
                if r >= 3.0 && tr.impulse >= 0.3 && ratio >= 2.0 {
                    dot_silent_pass = true;
                }
            }
        }
        out[4] = max_off_r;
        out[5] = max_off_ratio;

        // Post-shot ±1° spike (e.g. 76561198022035121 / 76561198003221950)
        let mut spike_pass = false;
        let moved: Vec<&Update> = updates[i2 + 1..].iter().filter(|u| len2(sub2(u.pos, cur.pos)) >= SAME_AIM_EPSILON).collect();
        if let Some(&spike) = moved.first().filter(|s| s.start - cur.end <= MAX_SILENT_GAP) {
            let post = sub2(spike.pos, cur.pos);
            let spike_err = (post.0.abs() - POST_SPIKE_DEGREES).abs().max((post.1.abs() - POST_SPIKE_DEGREES).abs());
            out[8] = spike_err;
            if let Some(back) = updates.iter().find(|u| u.start > spike.start && len2(sub2(u.pos, spike.pos)) >= SAME_AIM_EPSILON) {
                if back.start - spike.end <= MAX_SILENT_GAP && len2(post) > 1e-4 {
                    let ret = (len2(sub2(back.pos, cur.pos)) / len2(post)).min(3.0);
                    if spike_err <= 0.3 && ret <= 0.3 {
                        spike_pass = true;
                    }
                }
            }
        }

        // Eye-angle silent triangle across [-2, +2] (covers shots whose dot disappears at j=+1)
        let rel = |e: &EyeSample| PathPoint { t: e.j, pos: (wrap180(e.yaw - shot.yaw) * cos_pitch, e.pitch - shot.pitch) };
        let (mut best_eye_imp, mut best_eye_cos) = (nan, nan);
        let mut eye_silent_pass = false;
        for (i, e) in self.eye.iter().enumerate() {
            if !(-2..=2).contains(&e.j) || i == 0 || i + 1 >= self.eye.len() {
                continue;
            }
            let (e1, e3) = (&self.eye[i - 1], &self.eye[i + 1]);
            if e.j - e1.j > MAX_SILENT_GAP || e3.j - e.j > MAX_SILENT_GAP {
                continue;
            }
            let e0 = i.checked_sub(2).map(|k| &self.eye[k]).filter(|x| e1.j - x.j <= MAX_SILENT_GAP).map(rel);
            let e4 = self.eye.get(i + 2).filter(|x| x.j - e3.j <= MAX_SILENT_GAP).map(rel);
            let tr = triangle(e0, rel(e1), rel(e), rel(e3), e4);
            if tr.impulse >= 1.0 && tr.back_cos <= -0.5 {
                eye_silent_pass = true;
            }
            if best_eye_imp.is_nan() || (tr.back_cos <= -0.5 && (best_eye_cos > -0.5 || tr.impulse > best_eye_imp)) {
                best_eye_imp = tr.impulse;
                best_eye_cos = tr.back_cos;
            }
        }
        out[6] = best_eye_imp;
        out[7] = best_eye_cos;
        out[9] = f32::from(u8::from(dot_silent_pass || eye_silent_pass || spike_pass));
        out
    }

    /// Post-shot crosshair follow-through (unique dot updates across `j = 0`): a triggerbot user sweeps smoothly
    /// through the head without braking on tick 0 because human reaction time hasn't registered the auto-fired shot.
    fn post_shot_features(&self, aimed: &[Option<Aimed>], r0: Rel) -> [f32; 7] {
        let nan = f32::NAN;
        let mut out = [nan; 7];
        let Some(a0) = self.aim_at(0) else { return out };
        let cos_p = a0.pitch.to_radians().cos();
        let r_deg = (HEAD_RADIUS / r0.dist.max(1.0)).atan().to_degrees().max(1e-4);
        let moved = |a: &AimSample, b: &AimSample| {
            (wrap180(a.yaw - b.yaw) * cos_p).hypot(a.pitch - b.pitch) >= SAME_AIM_EPSILON
        };
        let post_sample = self
            .aim
            .iter()
            .zip(aimed)
            .find(|(a, _)| a.j > 0 && a.j <= MAX_INTERP_GAP && moved(a, a0));
        let Some((ap, post_aimed)) = post_sample else { return out };
        let post_aim_v = (wrap180(ap.yaw - a0.yaw) * cos_p / (r_deg * ap.j as f32), (ap.pitch - a0.pitch) / (r_deg * ap.j as f32));
        out[5] = post_aim_v.0.hypot(post_aim_v.1);
        let Some(rp) = post_aimed.map(|a| a.rel) else { return out };
        let post_vx = (rp.x - r0.x) / ap.j as f32;
        let post_vy = (rp.y - r0.y) / ap.j as f32;
        let post_v = post_vx.hypot(post_vy);
        out[0] = post_v;
        out[3] = rp.len();

        let pre_sample = self
            .aim
            .iter()
            .zip(aimed)
            .rev()
            .find(|(a, _)| a.j < 0 && -a.j <= MAX_INTERP_GAP && moved(a, a0));
        if let Some((am, pre_aimed)) = pre_sample {
            let pre_aim_v = (wrap180(a0.yaw - am.yaw) * cos_p / (r_deg * (-am.j) as f32), (a0.pitch - am.pitch) / (r_deg * (-am.j) as f32));
            out[6] = cos2(pre_aim_v, post_aim_v);
            if let Some(rm) = pre_aimed.map(|a| a.rel) {
                let pre_vx = (r0.x - rm.x) / (-am.j) as f32;
                let pre_vy = (r0.y - rm.y) / (-am.j) as f32;
                let pre_v = pre_vx.hypot(pre_vy);
                let c = cos2((pre_vx, pre_vy), (post_vx, post_vy));
                out[1] = c;
                out[2] = (post_v / pre_v.max(0.05)).min(10.0);
                out[4] = f32::from(u8::from(r0.len() < 2.0 && c > 0.5 && (rm.x * rp.x + rm.y * rp.y) < 0.0));
            }
        }
        out
    }

    /// Motion decomposition (mouse vs target) and smooth aimbot / magnet pull features over the last unique
    /// dot updates leading into `j = 0`.
    fn pull_and_motion_features(&self, aimed: &[Option<Aimed>], r0: Rel, tgt_speed: f32, ready_latency: f32, min_d_pre: f32) -> [f32; 9] {
        let nan = f32::NAN;
        let mut out = [nan; 9];
        out[8] = f32::from(u8::from((0.0..=2.0).contains(&ready_latency) && min_d_pre < 2.5));
        let Some(a0) = self.aim_at(0) else { return out };
        let cos_p = a0.pitch.to_radians().cos();
        let r_deg = (HEAD_RADIUS / r0.dist.max(1.0)).atan().to_degrees().max(1e-4);

        // Collect unique pre-shot updates (newest first, then reversed to chronological), max 9 points
        let Some(aimed0) = self.aim_index(0).and_then(|i| aimed[i]) else { return out };
        let mut uniq: Vec<(&AimSample, Aimed)> = vec![(a0, aimed0)];
        for (a, aimed) in self.aim.iter().zip(aimed).rev().filter(|(a, _)| a.j < 0) {
            let (last_a, _) = uniq.last().unwrap();
            if last_a.j - a.j > MAX_INTERP_GAP {
                break;
            }
            let diff = (wrap180(last_a.yaw - a.yaw) * cos_p).hypot(last_a.pitch - a.pitch);
            if diff < SAME_AIM_EPSILON {
                continue;
            }
            if let Some(aimed) = *aimed {
                uniq.push((a, aimed));
                if uniq.len() >= 9 {
                    break;
                }
            }
        }
        uniq.reverse();
        let n = uniq.len();
        if n < 2 {
            return out;
        }

        // Sniper's own dot angular speed into the shot (head radii / tick)
        let (a_prev, _) = uniq[n - 2];
        let dt_last = (a0.j - a_prev.j).max(1) as f32;
        let aim_speed_r = (wrap180(a0.yaw - a_prev.yaw) * cos_p).hypot(a0.pitch - a_prev.pitch) / (r_deg * dt_last);
        out[0] = aim_speed_r;
        if !tgt_speed.is_nan() {
            out[1] = aim_speed_r / (aim_speed_r + tgt_speed.max(0.0) + 0.05);
        }

        // Velocity-matching residual over the last up to 4 unique updates (smooth/magnet tracking a moving target)
        let mut match_resids: Vec<f64> = Vec::new();
        let start_v = n.saturating_sub(5);
        for i in start_v..n - 1 {
            let (ai, hi) = uniq[i];
            let (aj, hj) = uniq[i + 1];
            let dt = (aj.j - ai.j).max(1) as f32;
            let cp = hj.pitch.to_radians().cos();
            let tv = (wrap180(hj.yaw - hi.yaw) * cp / (r_deg * dt), (hj.pitch - hi.pitch) / (r_deg * dt));
            let av = (wrap180(aj.yaw - ai.yaw) * cp / (r_deg * dt), (aj.pitch - ai.pitch) / (r_deg * dt));
            let tsp = tv.0.hypot(tv.1);
            if tsp >= 0.15 {
                match_resids.push(f64::from((av.0 - tv.0).hypot(av.1 - tv.1) / tsp.max(0.2)));
            }
        }
        if !match_resids.is_empty() {
            out[2] = (quantile(&mut match_resids, 0.5) as f32).min(10.0);
        }

        // Smooth pull alignment, monotonicity, lateral ratio, geometric shrink CV, and angular jerk
        if n >= 4 {
            let mut align_sum = 0.0f32;
            let mut align_n = 0usize;
            let mut mono = 0usize;
            let mut lat_sum = 0.0f32;
            let mut shrinks: Vec<f32> = Vec::new();
            let mut vels: Vec<(f32, f32, f32)> = Vec::new();
            for i in 0..n - 1 {
                let (ai, Aimed { rel: ri, .. }) = uniq[i];
                let (aj, Aimed { rel: rj, .. }) = uniq[i + 1];
                let dt = (aj.j - ai.j).max(1) as f32;
                let di = ri.len();
                let dj = rj.len();
                if dj < di {
                    mono += 1;
                }
                let step = (rj.x - ri.x, rj.y - ri.y);
                let sl = step.0.hypot(step.1);
                vels.push((step.0 / dt, step.1 / dt, 0.5 * (ai.j + aj.j) as f32));
                if di > 0.5 && sl > 0.05 {
                    let to_head = (-ri.x / di, -ri.y / di);
                    align_sum += (step.0 * to_head.0 + step.1 * to_head.1) / sl;
                    align_n += 1;
                    lat_sum += (step.0 * to_head.1 - step.1 * to_head.0).abs();
                }
                if di > 0.8 && dj < di {
                    let frac = 1.0 - (dj / di).powf(1.0 / dt);
                    if frac.is_finite() {
                        shrinks.push(frac);
                    }
                }
            }
            if align_n >= 2 {
                out[3] = align_sum / align_n as f32;
                let closed = (uniq[0].1.rel.len() - uniq[n - 1].1.rel.len()).max(0.5);
                out[5] = (lat_sum / closed).min(10.0);
            }
            out[4] = mono as f32 / (n - 1) as f32;
            if shrinks.len() >= 3 {
                let mean = shrinks.iter().sum::<f32>() / shrinks.len() as f32;
                if mean > 0.02 {
                    let std = (shrinks.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / shrinks.len() as f32).sqrt();
                    out[6] = (std / mean).min(5.0);
                }
            }
            if vels.len() >= 2 {
                let mut jerks: Vec<f64> = Vec::new();
                for w in vels.windows(2) {
                    let dt = (w[1].2 - w[0].2).max(1.0);
                    jerks.push(f64::from((w[1].0 - w[0].0).hypot(w[1].1 - w[0].1) / dt));
                }
                out[7] = (quantile(&mut jerks, 0.5) as f32).min(20.0);
            }
        }
        out
    }

    /// Shape of the crosshair path relative to the target's head (head radii) over the scoped stretch leading
    /// into the shot (dot samples at most 4 ticks apart, last `PATH_WINDOW` ticks): how long the sniper was
    /// scoped, how much the crosshair wandered, crossed and reversed around the head, how smooth it moved, and
    /// how it was moving when the shot fired. A triggerbot user sweeps the crosshair over the head and lets
    /// the cheat fire. `ready` is the tick offset from which the rifle could fire a headshot.
    fn path_features(&self, aimed: &[Option<Aimed>], ready: Option<f32>) -> [f32; PATH_FEATURES] {
        let nan = f32::NAN;
        let mut out = [nan; PATH_FEATURES];
        let mut p: Vec<(f32, f32, f32)> = (self.aim.iter().zip(aimed))
            .filter(|(a, _)| a.j <= 0)
            .filter_map(|(a, x)| x.map(|x| (a.j as f32, x.rel.x, x.rel.y)))
            .collect();
        if p.last().map_or(true, |x| x.0 != 0.0) {
            return out;
        }
        let mut s = p.len() - 1;
        while s > 0 && p[s].0 - p[s - 1].0 <= MAX_INTERP_GAP as f32 {
            s -= 1;
        }
        out[0] = -p[s].0;
        let from = p[s].0.max(-PATH_WINDOW as f32);
        p.retain(|x| x.0 >= from);
        let n = p.len();
        if n < 4 {
            return out;
        }
        let d: Vec<f32> = p.iter().map(|x| x.1.hypot(x.2)).collect();
        let (mut vx, mut vy, mut sp, mut dt) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for w in p.windows(2) {
            let g = w[1].0 - w[0].0;
            vx.push((w[1].1 - w[0].1) / g);
            vy.push((w[1].2 - w[0].2) / g);
            sp.push(((w[1].1 - w[0].1) / g).hypot((w[1].2 - w[0].2) / g));
            dt.push(g);
        }
        let m = sp.len();
        let near_frac = d.iter().filter(|&&x| x < 3.0).count() as f32 / n as f32;
        let path_near: f32 = (0..m).filter(|&i| d[i + 1] < 6.0).map(|i| sp[i] * dt[i]).sum();
        let sign = |v: f32| if v > 0.0 { 1 } else if v < 0.0 { -1 } else { 0 };
        // crossings of the head: x changes sign at head height, y changes sign in the head column
        let cross = (0..m)
            .map(|i| {
                let (a, b) = (p[i], p[i + 1]);
                u32::from(sign(b.1) != sign(a.1) && b.2.abs() < 2.0 && a.2.abs() < 2.0)
                    + u32::from(sign(b.2) != sign(a.2) && b.1.abs() < 2.0 && a.1.abs() < 2.0)
            })
            .sum::<u32>();
        // direction reversals while moving near the head
        let (mut reversals, mut last, mut turns) = (0, None::<usize>, Vec::new());
        for i in 0..m {
            if sp[i] <= 0.08 || d[i + 1] > 6.0 {
                continue;
            }
            if let Some(l) = last {
                let c = (vx[i] * vx[l] + vy[i] * vy[l]) / (sp[i] * sp[l]);
                turns.push(c);
                if c < -0.5 {
                    reversals += 1;
                }
            }
            last = Some(i);
        }
        let turn_mean = if turns.is_empty() { nan } else { turns.iter().sum::<f32>() / turns.len() as f32 };
        let max_step = sp.iter().copied().fold(f32::MIN, f32::max);
        let med_step = quantile(&mut sp.iter().map(|&x| f64::from(x)).collect(), 0.5) as f32;
        let mean_step = sp.iter().sum::<f32>() / m as f32;
        let std_step = (sp.iter().map(|x| (x - mean_step).powi(2)).sum::<f32>() / m as f32).sqrt();
        let std = |v: &[f32]| {
            let mean = v.iter().sum::<f32>() / v.len() as f32;
            (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
        };
        let near: Vec<usize> = (0..n).filter(|&i| d[i] < 6.0).collect();
        let (y_std, x_std) = if near.len() >= 3 {
            (std(&near.iter().map(|&i| p[i].2).collect::<Vec<_>>()), std(&near.iter().map(|&i| p[i].1).collect::<Vec<_>>()))
        } else {
            (nan, nan)
        };
        let v_shot = sp[m - 1];
        let moving_shot = f32::from(u8::from(v_shot > 0.1 && d[n - 1] < 2.0));
        let (mut slide, mut lat_shot) = (nan, nan);
        if m >= 3 {
            let cos = |a: usize, b: usize| (vx[a] * vx[b] + vy[a] * vy[b]) / (sp[a] * sp[b]).max(1e-9);
            let c = cos(m - 1, m - 2).min(cos(m - 1, m - 3));
            let min3 = sp[m - 3..].iter().copied().fold(f32::MAX, f32::min);
            slide = f32::from(u8::from(c > 0.7 && v_shot > 0.05 && min3 > 0.03));
            let (px, py) = (p[n - 2].1, p[n - 2].2);
            let pl = px.hypot(py);
            if pl > 1e-3 && v_shot > 1e-3 {
                lat_shot = (vx[m - 1] * py - vy[m - 1] * px).abs() / (pl * v_shot);
            }
        }
        // ticks since the crosshair came (and stayed) within 3 radii
        let mut i = n - 1;
        while i > 0 && d[i - 1] < 3.0 {
            i -= 1;
        }
        let near_time = -p[i].0;
        // earlier visits of the final aim point, separated from the shot by leaving it
        let rel: Vec<f32> = p.iter().map(|x| (x.1 - p[n - 1].1).hypot(x.2 - p[n - 1].2)).collect();
        let is_ready = |j: f32| ready.map_or(false, |r| j >= r);
        let (mut left, mut revisit, mut revisit_ready) = (false, 0, 0);
        for t in (0..n - 1).rev() {
            if rel[t] > 1.5 {
                left = true;
            } else if left && rel[t] < 0.5 {
                revisit += 1;
                if is_ready(p[t].0) {
                    revisit_ready += 1;
                }
            }
        }
        // closest pass over the head while ready, before the final approach
        let mut lo = n - 1;
        while lo > 0 && rel[lo - 1] <= 1.5 {
            lo -= 1;
        }
        let pass_close = (0..lo)
            .filter(|&t| ready.is_none() || is_ready(p[t].0))
            .map(|t| d[t])
            .fold(f32::INFINITY, f32::min);
        let pass_close = if pass_close.is_finite() { pass_close } else { nan };
        // offset from the head centre along the motion at the shot (negative = still on the entry side), ticks
        // already on the head before the shot
        let entry = if v_shot > 1e-3 { (p[n - 1].1 * vx[m - 1] + p[n - 1].2 * vy[m - 1]) / v_shot } else { nan };
        let mut i = n as isize - 2;
        while i >= 0 && d[i as usize] < 1.2 {
            i -= 1;
        }
        let on_before = if ((i + 1) as usize) < n - 1 { -p[(i + 1) as usize].0 } else { 0.0 };
        let last4 = sp[m.saturating_sub(4)..].iter().copied().fold(f32::MIN, f32::max);
        let slow_slide = f32::from(u8::from((0.08..=1.0).contains(&v_shot) && last4 < 1.5 && d[n - 1] < 2.0));
        out[1..].copy_from_slice(&[
            near_frac, path_near, cross as f32, reversals as f32, turn_mean, max_step, med_step,
            max_step / med_step.max(0.05), std_step / mean_step.max(0.05), y_std, x_std, v_shot, moving_shot, slide,
            lat_shot, near_time, revisit as f32, revisit_ready as f32, pass_close, entry, on_before, d[n - 2],
            slow_slide,
        ]);
        out
    }
}

#[derive(Clone, Debug)]
pub struct ShotFeatures {
    pub tick: u32,
    pub shooter: u64,
    pub victim: u64,
    pub weapon: String,
    pub features: [f32; SHOT_FEATURES.len()],
    /// Predicted triggerbot/smooth probability from the 3-class shot model
    pub score: f32,
    /// Predicted blatant/silent aimbot probability from the 3-class shot model
    pub blatant_score: f32,
    /// Crosshair offset from the target's head (head radii) per dot sample, for inspection
    pub path: Vec<(i32, f32, f32)>,
}

#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub player: u64,
    pub n_hits: usize,
    pub n_shots: usize,
    pub features: Vec<f32>,
    pub score: f32,
}

#[derive(Clone, Copy, Debug)]
struct PassAimSample {
    tick: u32,
    eye: [f32; 3],
    dot: [f32; 3],
    /// Aim angles, see `PassEpisode::find_aim`
    yaw: f32,
    pitch: f32,
    dot_dist: f32,
    shooter_speed: f32,
    zoom_age: u32,
    ready_latency: i32,
    min_ally_dist: f32,
}

#[derive(Clone, Debug)]
struct PassEpisode {
    /// Index in `CheatAnalyserState::players`
    target: usize,
    target_sid: u64,
    engagement_id: u32,
    last_near_tick: u32,
    last_head_tick: u32,
    aim: Vec<PassAimSample>,
    target_head: Vec<(u32, [f32; 3])>,
}

#[derive(Clone, Debug)]
pub struct PassRecord {
    pub start_tick: u32,
    pub shooter: u64,
    pub target: u64,
    pub engagement_id: u32,
    pub features: [f32; PASS_FEATURES.len()],
}

fn ray_to_ally_dist(eye: [f32; 3], aim_yaw: f32, aim_pitch: f32, ally_pos: [f32; 3]) -> Option<f32> {
    let (sy, cy) = aim_yaw.to_radians().sin_cos();
    let (sp, cp) = aim_pitch.to_radians().sin_cos();
    let d = [cp * cy, cp * sy, -sp];
    let t = (ally_pos[0] - eye[0]) * d[0] + (ally_pos[1] - eye[1]) * d[1] + (ally_pos[2] + 45.0 - eye[2]) * d[2];
    if t <= 8.0 {
        return None;
    }
    let q = [eye[0] + t * d[0], eye[1] + t * d[1], eye[2] + t * d[2]];
    let horiz = (q[0] - ally_pos[0]).hypot(q[1] - ally_pos[1]);
    if horiz <= ALLY_BLOCK_RADIUS && q[2] >= ally_pos[2] - 4.0 && q[2] <= ally_pos[2] + 84.0 {
        Some(t)
    } else {
        None
    }
}

/// Whether a crosshair can be within `PASS_PROBE_RADII` head radii of a head, for an eye, the unit vector to the dot
/// and the head. Never false when it is.
///
/// Head radii are measured in yaw (scaled by the cosine of the head's pitch) and pitch. Within 6 radii (at most 36 HU /
/// distance, in radians) and up to 60 degrees of head pitch, the real angle is at most 1.4 times as large, so the head
/// is at most 51 HU from the line of sight. Closer than 100 HU, or steeper, nothing is ruled out.
#[inline(always)]
fn may_be_near(eye: [f32; 3], dir: [f32; 3], head: [f32; 3]) -> bool {
    let v = [head[0] - eye[0], head[1] - eye[1], head[2] - eye[2]];
    let d2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !(d2 >= 100.0 * 100.0) || v[2] * v[2] > 0.75 * d2 {
        return true;
    }
    let along = v[0] * dir[0] + v[1] * dir[1] + v[2] * dir[2];
    along > 0.0 && d2 - along * along <= 60.0 * 60.0
}

/// Distance along the line of sight to the closest teammate who blocks it, infinite without one
fn blocking_ally(eye: [f32; 3], dot: [f32; 3], dir: [f32; 3], player: &Player, state: &CheatAnalyserState) -> f32 {
    let mut angles = None;
    let mut closest = f32::INFINITY;
    for m in &state.players {
        if m.team != player.team || m.entity == player.entity || m.state != PlayerState::Alive || !m.in_pvs {
            continue;
        }
        // `ray_to_ally_dist` without the trigonometry, 1 HU more generous
        let v = [m.position.x - eye[0], m.position.y - eye[1], m.position.z - eye[2]];
        let t = v[0] * dir[0] + v[1] * dir[1] + (v[2] + 45.0) * dir[2];
        let (x, y, z) = (t * dir[0] - v[0], t * dir[1] - v[1], t * dir[2] - v[2]);
        let limit = ALLY_BLOCK_RADIUS + 1.0;
        if t <= 7.0 || x * x + y * y > limit * limit || z < -5.0 || z > 85.0 {
            continue;
        }
        let (yaw, pitch) = *angles.get_or_insert_with(|| dir_angles(eye, dot));
        if let Some(d) = ray_to_ally_dist(eye, yaw, pitch, [m.position.x, m.position.y, m.position.z]) {
            closest = closest.min(d);
        }
    }
    closest
}

impl PassEpisode {
    /// Computes the aim angles, which are only needed when the passes are looked at
    fn find_aim(&mut self) {
        for a in &mut self.aim {
            (a.yaw, a.pitch) = dir_angles(a.eye, a.dot);
        }
    }

    /// Adds the target's head for the ticks `from..=to` that aren't in it yet
    fn add_heads(&mut self, history: &mut History, from: u32, to: u32) {
        let from = from.max(self.last_head_tick.saturating_add(1));
        for n in history.lower_bound(from).max(history.start(self.target))..history.end {
            let tick = history.moment(n).tick;
            if tick > to {
                break;
            }
            let s = history.snap(n, self.target);
            if s.in_pvs && s.alive {
                self.target_head.push((tick, history.head(n, self.target)));
                self.last_head_tick = tick;
            }
        }
    }

    /// The episode is over: adds the heads up to its last tick
    fn close(&mut self, history: &mut History, max_tick: u32) {
        self.add_heads(history, 0, (self.last_near_tick + PASS_POST_TICKS).min(max_tick));
    }

    fn head_at(&self, tick: u32) -> Option<[f32; 3]> {
        let idx = self.target_head.partition_point(|(t, _)| *t < tick);
        let (t1, p1) = *self.target_head.get(idx)?;
        if t1 == tick {
            return Some(p1);
        }
        let (t0, p0) = *self.target_head.get(idx.checked_sub(1)?)?;
        let gap = t1 - t0;
        if gap > MAX_INTERP_GAP as u32 {
            return None;
        }
        let a = (tick - t0) as f32 / gap as f32;
        Some([p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a, p0[2] + (p1[2] - p0[2]) * a])
    }

    fn rel_at(&self, idx: usize, k: i32) -> Option<Rel> {
        let a = self.aim.get(idx)?;
        let k_u = u32::try_from(k).ok()?;
        let head = self.head_at(a.tick.checked_sub(k_u)?)?;
        Some(Aimed::new(a.eye, a.yaw, a.pitch, head).rel)
    }
}

/// Computes all 39 pass features given pre-evaluated `(rel, unoccluded, eligible)` per episode aim sample.
fn build_pass_features(
    ep: &PassEpisode,
    eval: &[Option<(Rel, bool)>],
    k: i32,
    entry_idx: usize,
    exit_idx: usize,
    matched_shot: Option<(&ShotFeatures, usize)>,
) -> [f32; PASS_FEATURES.len()] {
    let nan = f32::NAN;
    let mut out = [nan; PASS_FEATURES.len()];
    let a_ent = &ep.aim[entry_idx];
    let r_ent = eval[entry_idx].unwrap().0;
    let cos_p_ent = a_ent.pitch.to_radians().cos();
    let r_deg_ent = (HEAD_RADIUS / r_ent.dist.max(1.0)).atan().to_degrees().max(1e-4);

    // Causal pre-entry kinematics (strictly <= entry_idx)
    let aim_delta = |a: &PassAimSample, b: &PassAimSample, cp: f32| -> f32 {
        (wrap180(a.yaw - b.yaw) * cp).hypot(a.pitch - b.pitch)
    };
    let mut prev_rel_idx = None;
    for i in (0..entry_idx).rev() {
        let dt = a_ent.tick - ep.aim[i].tick;
        if dt > MAX_INTERP_GAP as u32 {
            break;
        }
        if eval[i].is_some() {
            if aim_delta(a_ent, &ep.aim[i], cos_p_ent) >= SAME_AIM_EPSILON || dt >= 2 {
                prev_rel_idx = Some(i);
                break;
            }
            if prev_rel_idx.is_none() {
                prev_rel_idx = Some(i);
            }
        }
    }

    let r_prev_entry = prev_rel_idx.and_then(|i| eval[i].map(|x| x.0.len())).unwrap_or(nan);
    let mut entry_v_rel = nan;
    let mut entry_approach_cos = nan;
    let mut entry_lat_offset = nan;
    if let Some(pi) = prev_rel_idx {
        let r_prev = eval[pi].unwrap().0;
        let dt = (a_ent.tick - ep.aim[pi].tick).max(1) as f32;
        let vx = (r_ent.x - r_prev.x) / dt;
        let vy = (r_ent.y - r_prev.y) / dt;
        entry_v_rel = vx.hypot(vy);
        if entry_v_rel > 1e-3 && r_ent.len() > 1e-3 {
            entry_approach_cos = -(r_ent.x * vx + r_ent.y * vy) / (r_ent.len() * entry_v_rel);
        }
        if entry_v_rel > 0.05 {
            entry_lat_offset = ((r_ent.x * vy - r_ent.y * vx).abs() / entry_v_rel).min(3.0);
        }
    }

    // Collect pre-entry aim speeds over recent intervals for entry_aim_v & entry_decel
    let mut pre_samples: Vec<usize> = Vec::new();
    let mut last_kept = entry_idx;
    for i in (0..entry_idx).rev() {
        if ep.aim[last_kept].tick - ep.aim[i].tick > MAX_INTERP_GAP as u32 {
            break;
        }
        if aim_delta(&ep.aim[last_kept], &ep.aim[i], cos_p_ent) >= SAME_AIM_EPSILON
            || ep.aim[last_kept].tick - ep.aim[i].tick >= 2
        {
            pre_samples.push(i);
            last_kept = i;
            if pre_samples.len() >= 4 {
                break;
            }
        }
    }
    let aim_interval_speed = |i1: usize, i0: usize| -> f32 {
        let dt = (ep.aim[i1].tick - ep.aim[i0].tick).max(1) as f32;
        aim_delta(&ep.aim[i1], &ep.aim[i0], cos_p_ent) / (r_deg_ent * dt)
    };
    let entry_aim_v = pre_samples.first().map_or(nan, |&i0| aim_interval_speed(entry_idx, i0));
    let mut entry_decel = nan;
    if pre_samples.len() >= 2 && !entry_aim_v.is_nan() {
        let mut chain = Vec::with_capacity(pre_samples.len() + 1);
        chain.push(entry_idx);
        chain.extend_from_slice(&pre_samples);
        let mut prior_sum = 0.0f32;
        let mut prior_n = 0usize;
        for w in chain[1..].windows(2) {
            prior_sum += aim_interval_speed(w[0], w[1]);
            prior_n += 1;
        }
        if prior_n > 0 {
            entry_decel = (entry_aim_v / (prior_sum / prior_n as f32).max(0.05)).min(10.0);
        }
    }

    let k_u = u32::try_from(k).unwrap_or(0);
    let entry_tgt_v = prev_rel_idx
        .and_then(|pi| {
            let a_p = &ep.aim[pi];
            let h_p = ep.head_at(a_p.tick.checked_sub(k_u)?)?;
            let h_e = ep.head_at(a_ent.tick.checked_sub(k_u)?)?;
            let (yp, pp) = dir_angles(a_p.eye, h_p);
            let (ye, pe) = dir_angles(a_ent.eye, h_e);
            let dt = (a_ent.tick - a_p.tick).max(1) as f32;
            Some((wrap180(ye - yp) * pe.to_radians().cos()).hypot(pe - pp) / (r_deg_ent * dt))
        })
        .unwrap_or(nan);
    let entry_aim_share = if !entry_aim_v.is_nan() && !entry_tgt_v.is_nan() {
        entry_aim_v / (entry_aim_v + entry_tgt_v + 0.05)
    } else {
        nan
    };

    let mut near_time_entry = 0.0f32;
    let mut prev_t = a_ent.tick;
    for i in (0..entry_idx).rev() {
        if prev_t - ep.aim[i].tick > MAX_INTERP_GAP as u32 {
            break;
        }
        let Some((rel, _)) = eval[i] else { break };
        if rel.len() >= 3.0 {
            break;
        }
        near_time_entry = (a_ent.tick - ep.aim[i].tick) as f32;
        prev_t = ep.aim[i].tick;
    }

    let cover_pre = ep.aim[..=entry_idx]
        .iter()
        .filter(|a| a.tick + 15 >= a_ent.tick)
        .count() as f32
        / 16.0;
    let mut dot_jump = 0.0f32;
    for i in (1..=entry_idx).rev() {
        if ep.aim[i].tick + 3 < a_ent.tick {
            break;
        }
        let dt = ep.aim[i].tick - ep.aim[i - 1].tick;
        if dt <= 2
            && (ep.aim[i].dot_dist - ep.aim[i - 1].dot_dist).abs() > 64.0
            && aim_delta(&ep.aim[i], &ep.aim[i - 1], cos_p_ent) < 1.0
        {
            dot_jump = 1.0;
            break;
        }
    }
    let teammate_blocked = if (entry_idx..=exit_idx).any(|i| {
        eval[i].is_some_and(|(rel, _)| ep.aim[i].min_ally_dist < rel.dist - 16.0)
    }) {
        1.0
    } else {
        0.0
    };

    out[0..18].copy_from_slice(&[
        r_ent.len(),
        r_prev_entry,
        entry_v_rel,
        entry_aim_v,
        entry_tgt_v,
        entry_aim_share,
        entry_decel,
        entry_approach_cos,
        entry_lat_offset,
        r_ent.dist,
        (a_ent.dot_dist / r_ent.dist.max(1.0)).min(5.0),
        (a_ent.zoom_age as f32).min(100.0),
        (a_ent.ready_latency as f32).clamp(0.0, 100.0),
        near_time_entry,
        a_ent.shooter_speed,
        cover_pre,
        teammate_blocked,
        dot_jump,
    ]);

    // Outcome & post-entry features
    let mut min_r = f32::INFINITY;
    let mut min_idx = entry_idx;
    let mut first_15_idx = None;
    let mut first_12_idx = None;
    let mut dwell_18 = 0u32;
    let mut dwell_15 = 0u32;
    let mut dwell_12 = 0u32;
    for i in entry_idx..=exit_idx {
        if let Some((rel, true)) = eval[i] {
            let rl = rel.len();
            if rl < min_r {
                min_r = rl;
                min_idx = i;
            }
            if rl <= 1.8 {
                dwell_18 += 1;
            }
            if rl <= 1.5 {
                dwell_15 += 1;
                if first_15_idx.is_none() {
                    first_15_idx = Some(i);
                }
            }
            if rl <= 1.2 {
                dwell_12 += 1;
                if first_12_idx.is_none() {
                    first_12_idx = Some(i);
                }
            }
        }
    }

    let (fired, hit, headshot, ref_idx) = match matched_shot {
        Some((sf, ref_i)) => (1.0, sf.features[IDX_HIT], sf.features[IDX_HEADSHOT], ref_i),
        None => (0.0, 0.0, 0.0, min_idx),
    };

    out[18] = fired;
    out[19] = hit;
    out[20] = headshot;
    if let Some((sf, _)) = matched_shot {
        out[21] = (sf.tick as i64 - a_ent.tick as i64) as f32;
        if let Some(i15) = first_15_idx {
            if ep.aim[i15].tick <= sf.tick {
                out[22] = (sf.tick - ep.aim[i15].tick) as f32;
            }
        }
        if let Some(i12) = first_12_idx {
            if ep.aim[i12].tick <= sf.tick {
                out[23] = (sf.tick - ep.aim[i12].tick) as f32;
            }
        }
        out[25] = sf.features[IDX_D0];
        out[35] = sf.features[IDX_READY_LATENCY];
        out[36] = sf.features[IDX_SILENT_RULE];
        out[37] = sf.features[IDX_SNAP_OUT_R];
        out[38] = sf.features[IDX_BT_OFFSET];
    } else {
        out[25] = min_r;
        out[36] = 0.0;
    }
    out[24] = min_r;
    out[26] = dwell_18 as f32;
    out[27] = dwell_15 as f32;
    out[28] = dwell_12 as f32;

    // On-before inside 1.5 radii relative to ref_idx
    if let Some(i15) = first_15_idx {
        if i15 <= ref_idx && eval[ref_idx].is_some_and(|(r, _)| r.len() <= 1.5) {
            out[30] = (ep.aim[ref_idx].tick - ep.aim[i15].tick) as f32;
        } else {
            out[30] = 0.0;
        }
    } else {
        out[30] = 0.0;
    }

    // Post-entry / post-shot follow-through across ref_idx
    let a_ref = &ep.aim[ref_idx];
    let cos_p_ref = a_ref.pitch.to_radians().cos();
    let r_ref_opt = eval[ref_idx].map(|x| x.0);
    let r_deg_ref = r_ref_opt.map_or(r_deg_ent, |r| (HEAD_RADIUS / r.dist.max(1.0)).atan().to_degrees().max(1e-4));
    let pre_s = ep.aim[..ref_idx]
        .iter()
        .enumerate()
        .rev()
        .find(|(_, a)| a_ref.tick - a.tick <= MAX_INTERP_GAP as u32 && aim_delta(a, a_ref, cos_p_ref) >= SAME_AIM_EPSILON);
    let post_s = ep.aim[ref_idx + 1..]
        .iter()
        .enumerate()
        .find(|(_, a)| a.tick - a_ref.tick <= MAX_INTERP_GAP as u32 && aim_delta(a, a_ref, cos_p_ref) >= SAME_AIM_EPSILON);

    if let (Some((pre_rel_idx, am)), Some(r_ref)) = (pre_s, r_ref_opt) {
        if let Some((rm, _)) = eval[pre_rel_idx] {
            let dt_pre = (a_ref.tick - am.tick).max(1) as f32;
            let pre_vx = (r_ref.x - rm.x) / dt_pre;
            let pre_vy = (r_ref.y - rm.y) / dt_pre;
            let pre_v = pre_vx.hypot(pre_vy);
            if pre_v > 1e-3 {
                out[29] = (r_ref.x * pre_vx + r_ref.y * pre_vy) / pre_v;
            }
            if let Some((post_off, ap)) = post_s {
                let post_idx = ref_idx + 1 + post_off;
                if let Some((rp, _)) = eval[post_idx] {
                    let dt_post = (ap.tick - a_ref.tick).max(1) as f32;
                    let post_vx = (rp.x - r_ref.x) / dt_post;
                    let post_vy = (rp.y - r_ref.y) / dt_post;
                    let post_v = post_vx.hypot(post_vy);
                    let c = cos2((pre_vx, pre_vy), (post_vx, post_vy));
                    out[31] = c;
                    out[33] = (post_v / pre_v.max(0.05)).min(10.0);
                    let crossed_past = ep.aim[post_idx..]
                        .iter()
                        .enumerate()
                        .take_while(|(_, a)| a.tick <= a_ref.tick + MAX_INTERP_GAP as u32)
                        .any(|(off, _)| {
                            eval[post_idx + off].is_some_and(|(rq, _)| (rm.x * rq.x + rm.y * rq.y) < 0.0)
                        });
                    out[34] = f32::from(u8::from(r_ref.len() < 2.0 && c > 0.5 && crossed_past));
                }
            }
        }
    }
    if let (Some((_, am)), Some((_, ap))) = (pre_s, post_s) {
        let dt_pre = (a_ref.tick - am.tick).max(1) as f32;
        let dt_post = (ap.tick - a_ref.tick).max(1) as f32;
        let pre_av = (wrap180(a_ref.yaw - am.yaw) * cos_p_ref / (r_deg_ref * dt_pre), (a_ref.pitch - am.pitch) / (r_deg_ref * dt_pre));
        let post_av = (wrap180(ap.yaw - a_ref.yaw) * cos_p_ref / (r_deg_ref * dt_post), (ap.pitch - a_ref.pitch) / (r_deg_ref * dt_post));
        out[32] = cos2(pre_av, post_av);
    }

    out
}

/// Build a synthetic `PassFeatures` from a confirmed backtracked `ShotRecord` at `k_eff = k_sniper + bt_shift`.
fn rescue_backtrack_pass(
    sid: u64,
    target_sid: u64,
    shot_rec: &ShotRecord,
    shot_feat: &ShotFeatures,
    k_eff: i32,
) -> Option<PassRecord> {
    let f = &shot_feat.features;
    let r_entry = f[IDX_D0];
    if r_entry.is_nan() || r_entry > PASS_EXIT_RADII {
        return None;
    }
    let nan = f32::NAN;
    let mut out = [nan; PASS_FEATURES.len()];
    let aim_v = f[IDX_PULL_START];
    let tgt_v = f[IDX_TGT_SPEED];
    let v_rel = f[IDX_V_SHOT];
    out[0] = r_entry;
    out[1] = f[IDX_D1];
    out[2] = v_rel;
    out[3] = aim_v;
    out[4] = tgt_v;
    out[5] = f[IDX_PULL_START + 1];
    out[6] = f[15]; // decel
    out[7] = f[IDX_APPROACH_COS];
    out[8] = f[44]; // lat_shot * d_prev approx
    out[9] = f[IDX_DIST];
    out[10] = 1.0;
    out[11] = f[IDX_ZOOM_DELAY].max(HEADSHOT_UNLOCK_TICKS as f32);
    if out[11].is_nan() {
        out[11] = 100.0;
    }
    out[12] = f[IDX_READY_LATENCY].clamp(0.0, 100.0);
    out[13] = f[IDX_NEAR_TIME];
    out[14] = f[IDX_SHOOTER_SPEED];
    out[15] = f[57]; // cover
    out[16] = 0.0;
    out[17] = 0.0;
    out[18] = 1.0;
    out[19] = f[IDX_HIT];
    out[20] = f[IDX_HEADSHOT];
    let ob = f[IDX_ON_BEFORE];
    out[21] = if ob.is_nan() { 0.0 } else { ob.min(4.0) };
    out[22] = out[21];
    out[23] = out[21];
    let t0 = shot_rec.target(k_eff)?;
    let min_r = shot_rec
        .aim
        .iter()
        .filter(|a| a.j <= 0)
        .filter_map(|a| shot_rec.rel(a.j, t0, k_eff))
        .map(|r| r.len())
        .fold(r_entry, f32::min);
    out[24] = min_r;
    out[25] = r_entry;
    out[26] = if ob.is_nan() { 1.0 } else { ob + 1.0 };
    out[27] = out[26];
    out[28] = out[26];
    out[29] = f[IDX_ENTRY];
    out[30] = f[IDX_ON_BEFORE];
    out[31] = f[IDX_POST_CONTINUE_COS];
    out[32] = f[IDX_POST_AIM_COS];
    out[33] = f[IDX_POST_START + 2];
    out[34] = f[IDX_POST_START + 4];
    out[35] = f[IDX_READY_LATENCY];
    out[36] = f[IDX_SILENT_RULE];
    out[37] = f[IDX_SNAP_OUT_R];
    out[38] = f[IDX_BT_OFFSET];
    Some(PassRecord {
        start_tick: shot_rec.tick,
        shooter: sid,
        target: target_sid,
        engagement_id: 900_000 + shot_rec.tick,
        features: out,
    })
}

/// Head-crossing passes of a sniper. `only_fired`: without the ones that no shot belongs to.
fn extract_shooter_passes(
    sid: u64,
    data: &ShooterData,
    k_sniper: i32,
    shooter_shots: &[&ShotFeatures],
    only_fired: bool,
) -> Vec<PassRecord> {
    let mut passes = Vec::new();
    let mut used_shot = vec![false; shooter_shots.len()];

    for ep in &data.episodes {
        if only_fired {
            // A shot belongs to a pass up to 2 ticks after it ended
            let (Some(start), Some(end)) = (ep.aim.first(), ep.aim.last()) else { continue };
            let in_episode = |s: &&ShotFeatures| s.victim == ep.target_sid && s.tick >= start.tick && s.tick <= end.tick + 2;
            if ep.target_sid == 0 || !shooter_shots.iter().any(in_episode) {
                continue;
            }
        }
        let eval: Vec<Option<(Rel, bool)>> = (0..ep.aim.len())
            .map(|i| {
                let rel = ep.rel_at(i, k_sniper)?;
                let a = &ep.aim[i];
                let unoccluded = a.dot_dist >= rel.dist - PASS_OCCLUSION_MARGIN;
                Some((rel, a.ready_latency >= 0 && unoccluded))
            })
            .collect();

        let mut i = 0usize;
        while i < ep.aim.len() {
            let Some((r_i, true)) = eval[i] else {
                i += 1;
                continue;
            };
            if r_i.len() > PASS_ENTRY_RADII {
                i += 1;
                continue;
            }
            let entry_idx = i;
            let mut exit_idx = i;
            while exit_idx + 1 < ep.aim.len() {
                let next = exit_idx + 1;
                if ep.aim[next].tick - ep.aim[exit_idx].tick > MAX_INTERP_GAP as u32 {
                    break;
                }
                let Some((r_next, true)) = eval[next] else {
                    break;
                };
                if r_next.len() > PASS_EXIT_RADII {
                    break;
                }
                exit_idx = next;
            }

            let entry_tick = ep.aim[entry_idx].tick;
            let exit_tick = ep.aim[exit_idx].tick;

            // Check if the next eligible pass in this episode starts before exit_tick + 2
            let mut next_entry_tick = u32::MAX;
            for k_idx in (exit_idx + 1)..ep.aim.len() {
                if let Some((rk, true)) = eval[k_idx] {
                    if rk.len() <= PASS_ENTRY_RADII {
                        next_entry_tick = ep.aim[k_idx].tick;
                        break;
                    }
                }
            }

            let mut matched: Option<(usize, usize)> = None;
            if ep.target_sid != 0 {
                let mut best_dist = u32::MAX;
                for (si, sf) in shooter_shots.iter().enumerate() {
                    if used_shot[si] || sf.victim != ep.target_sid {
                        continue;
                    }
                    let max_t = (exit_tick + 2).min(next_entry_tick.saturating_sub(1));
                    if sf.tick >= entry_tick && sf.tick <= max_t {
                        let ref_i = (entry_idx..=exit_idx)
                            .min_by_key(|&idx| ep.aim[idx].tick.abs_diff(sf.tick))
                            .unwrap_or(exit_idx);
                        let d_t = ep.aim[ref_i].tick.abs_diff(sf.tick);
                        if d_t < best_dist {
                            best_dist = d_t;
                            matched = Some((si, ref_i));
                        }
                    }
                }
            }

            let matched_shot = if let Some((si, ref_i)) = matched {
                used_shot[si] = true;
                let shot_t = shooter_shots[si].tick;
                if shot_t <= exit_tick {
                    exit_idx = exit_idx.min(ref_i);
                }
                Some((shooter_shots[si], ref_i))
            } else {
                None
            };

            if only_fired && matched_shot.is_none() {
                i = exit_idx + 1;
                continue;
            }
            let features = build_pass_features(ep, &eval, k_sniper, entry_idx, exit_idx, matched_shot);
            passes.push(PassRecord {
                start_tick: entry_tick,
                shooter: sid,
                target: ep.target_sid,
                engagement_id: ep.engagement_id,
                features,
            });
            i = exit_idx + 1;
        }
    }

    // Backtrack rescue: any unmatched confirmed backtracked headshot gets rescued at k_sniper + bt_offset
    for (si, sf) in shooter_shots.iter().enumerate() {
        if used_shot[si] || sf.features[IDX_HEADSHOT] <= 0.5 {
            continue;
        }
        let bt = sf.features[IDX_BT_OFFSET];
        if bt.is_nan() || bt.abs() < 1.0 {
            continue;
        }
        let Some(srec) = data.shots.iter().find(|r| r.tick == sf.tick) else { continue };
        let k_eff = (k_sniper + bt.round() as i32).clamp(0, MAX_K + MAX_BT_SHIFT + BT_REFINE);
        if let Some(p) = rescue_backtrack_pass(sid, sf.victim, srec, sf, k_eff) {
            passes.push(p);
        }
    }

    passes.sort_by_key(|p| (p.start_tick, p.target));
    passes
}

/// A null model: probability for a legit player
struct Booster(Forest);

impl Booster {
    fn new(json: &BoosterJson, features: &[&str]) -> Option<Self> {
        if json.features != features || json.trees.is_empty() {
            return None;
        }
        Forest::new(&json.trees, features.len(), Compare::F64).map(Self)
    }

    fn probability_clamped(&self, x: &[f32]) -> f64 {
        (1.0 / (1.0 + (-self.0.sum(x)).exp())).clamp(1e-4, 0.98)
    }
}

fn default_bt_div() -> f64 {
    3.0
}

fn default_bt_cap() -> f64 {
    2.0
}

#[derive(Clone, Copy, Deserialize)]
struct ModelConfig {
    c_pass: f64,
    c_ratio: f64,
    c_glide: f64,
    v_floor: f64,
    min_shots: usize,
    min_fired_passes: usize,
    min_hs: usize,
    w_pass: f64,
    w_ratio: f64,
    w_glide: f64,
    w_bt: f64,
    #[serde(default = "default_bt_div")]
    bt_div: f64,
    #[serde(default = "default_bt_cap")]
    bt_cap: f64,
    corrob_glide_min: f64,
    corrob_bt_min: f64,
    corrob_penalty: f64,
    score_center: f64,
    score_slope: f64,
}

struct Model {
    pass_hs: Booster,
    hit_hs: Booster,
    glide_hs: Booster,
    config: ModelConfig,
}

fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            #[derive(Deserialize)]
            struct ModelJson {
                pass_hs: BoosterJson,
                hit_hs: BoosterJson,
                glide_hs: BoosterJson,
                config: ModelConfig,
            }
            let json: ModelJson = serde_json::from_str(include_str!("../../../assets/ml_triggerbot_model.json")).ok()?;
            Some(Model {
                pass_hs: Booster::new(&json.pass_hs, &PASS_HS_FEATURES)?,
                hit_hs: Booster::new(&json.hit_hs, &HIT_HS_FEATURES)?,
                glide_hs: Booster::new(&json.glide_hs, &GLIDE_HS_FEATURES)?,
                config: json.config,
            })
        })
        .as_ref()
}

fn player_sid(player: &Player, fast: &FastPlayer, state: &CheatAnalyserState) -> Option<u64> {
    let info = player.info.as_ref()?;
    if fast.is_bot {
        return None;
    }
    if let Some(pid) = state.fast.pid_of_userid(u16::from(info.user_id)) {
        let sid = state.fast.sid(pid);
        if sid != 0 {
            return Some(sid);
        }
    }
    (fast.pid != NO_PID).then_some(fast.sid)
}

/// Head hitbox centre above the origin, calibrated on confirmed sniper headshots
fn head_z(class: Class, ducking: bool) -> f32 {
    if ducking {
        return 48.0;
    }
    match class {
        Class::Scout | Class::Soldier | Class::Demoman => 68.0,
        Class::Pyro => 67.0,
        Class::Heavy => 76.0,
        Class::Engineer => 66.0,
        Class::Medic => 73.0,
        Class::Sniper => 74.0,
        Class::Spy | Class::Other => 72.0,
    }
}

fn sniper_eye(snap: &Snap) -> [f32; 3] {
    [snap.pos[0], snap.pos[1], snap.pos[2] + if snap.ducking { 45.0 } else { 75.0 }]
}

fn wrap180(a: f32) -> f32 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

/// (yaw, pitch) of the direction from `from` to `to`, Source conventions (pitch positive = down)
fn dir_angles(from: [f32; 3], to: [f32; 3]) -> (f32, f32) {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    (dy.atan2(dx).to_degrees(), -(dz.atan2((dx * dx + dy * dy).sqrt())).to_degrees())
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// TF_WEAPON_SNIPERRIFLE, TF_WEAPON_SNIPERRIFLE_DECAP, TF_WEAPON_SNIPERRIFLE_CLASSIC (from the bullet,
/// the active weapon may already have changed when the shot is evaluated)
fn is_rifle(weapon_id: i64) -> bool {
    matches!(weapon_id, 17 | 77 | 99)
}

/// Weapon name from the bullet's weapon id, when the active weapon is no longer known
fn rifle_name(weapon_id: i64) -> &'static str {
    match weapon_id {
        77 => "Bazaar Bargain",
        99 => "Classic",
        _ => "Sniper Rifle",
    }
}

/// Linear interpolation quantile of the non-NaN values (pandas' default), NaN when there are none
fn quantile(values: &mut Vec<f64>, q: f64) -> f64 {
    values.retain(|v| !v.is_nan());
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q * (values.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    values[lo] + (values[hi] - values[lo]) * (pos - lo as f64)
}

/// `-log10(max(P(Binomial(n, p) >= k), 1e-30))` matching `scipy.stats.binom.sf(k - 1, n, p)`
fn binom_tail(k: usize, n: usize, p: f64) -> f32 {
    if k == 0 || k > n || p <= 0.0 || p >= 1.0 {
        return 0.0;
    }
    let mut ln_fact = Vec::with_capacity(n + 1);
    ln_fact.push(0.0f64);
    for i in 1..=n {
        ln_fact.push(ln_fact[i - 1] + (i as f64).ln());
    }
    let ln_p = p.ln();
    let ln_q = (1.0 - p).ln();
    let ln_n = ln_fact[n];
    let mut lps = Vec::with_capacity(n - k + 1);
    let mut max_lp = f64::NEG_INFINITY;
    for i in k..=n {
        let lp = ln_n - ln_fact[i] - ln_fact[n - i] + (i as f64) * ln_p + ((n - i) as f64) * ln_q;
        if lp > max_lp {
            max_lp = lp;
        }
        lps.push(lp);
    }
    let sum_exp: f64 = lps.iter().map(|&lp| (lp - max_lp).exp()).sum();
    let log_sf = max_lp + sum_exp.ln();
    ((-log_sf / std::f64::consts::LN_10).clamp(0.0, 30.0)) as f32
}

fn overdispersed_z(obs: f64, exp: f64, var: f64, c: f64, v_floor: f64, has_rows: bool) -> f64 {
    if !has_rows {
        return 0.0;
    }
    (obs - exp) / (var + c * exp * exp).max(v_floor).sqrt()
}

/// Lag compensation offset minimizing the median crosshair-to-head error of the sniper's hits
fn estimate_k(hits: &[&ShotRecord]) -> i32 {
    if hits.len() < MIN_HITS_FOR_K {
        return DEFAULT_K;
    }
    let mut best: Option<(f32, i32)> = None;
    for k in 0..=MAX_K {
        let mut errors: Vec<f32> = hits
            .iter()
            .filter_map(|s| s.lag_error(k))
            .map(|error| error.min(K_ERROR_CLAMP))
            .collect();
        if errors.len() < 3 {
            continue;
        }
        errors.sort_by(|a, b| a.total_cmp(b));
        let median = errors[errors.len() / 2];
        if best.map_or(true, |(m, _)| median < m) {
            best = Some((median, k));
        }
    }
    best.map_or(DEFAULT_K, |(_, k)| k)
}

struct UnitEval {
    z_pass: f64,
    z_ratio: f64,
    z_glide: f64,
    bt_binom: f32,
    n_fired_passes: usize,
    o_pass_hs: f64,
    e_pass_hs: f64,
    n_hs: usize,
    score: f32,
    summary_features: Vec<f32>,
    shot_surprise: Vec<f64>,
}

/// The part of the evaluation that only needs the shots
struct Gate {
    scope_med: f32,
    n_hs: usize,
    bt_binom: f32,
    blatant_gated: bool,
}

impl Gate {
    /// Whether the score can be above 0
    fn open(&self, n_shots: usize, cfg: &ModelConfig) -> bool {
        !self.blatant_gated && n_shots >= cfg.min_shots && self.n_hs >= cfg.min_hs && self.scope_med >= MIN_SCOPE_MED
    }
}

fn gate(shots: &[&ShotFeatures]) -> Gate {
    let mut scope_vals: Vec<f64> = shots.iter().map(|s| f64::from(s.features[IDX_SCOPE_LEN])).collect();
    let scope_med = quantile(&mut scope_vals, 0.5) as f32;

    let mut hs_pcos_vals: Vec<f64> = Vec::new();
    let mut n_hs = 0usize;
    let (mut n_sil_hs, mut n_mic_hs, mut n_snap4_hs) = (0usize, 0usize, 0usize);
    let (mut bt_n, mut bt_k) = (0usize, 0usize);
    for &s in shots {
        let f = &s.features;
        if f[IDX_HEADSHOT] > 0.5 {
            n_hs += 1;
            hs_pcos_vals.push(f64::from(f[IDX_POST_CONTINUE_COS]));
            if f[IDX_SILENT_RULE] > 0.5 { n_sil_hs += 1; }
            if f[IDX_MICRO_SILENT] > 0.5 { n_mic_hs += 1; }
            if f[IDX_SNAP_OUT_R] >= 4.0 { n_snap4_hs += 1; }
        }
        if !f[IDX_BT_OFFSET].is_nan() {
            bt_k += 1;
            if f[IDX_BT_OFFSET].abs() >= 3.0 {
                bt_n += 1;
            }
        }
    }
    let n_hs_f = n_hs.max(1) as f64;
    let hs_post_continue_cos_med = quantile(&mut hs_pcos_vals, 0.5) as f32;
    let blatant_gated = (n_sil_hs >= 2 && (n_sil_hs as f64 / n_hs_f) >= 0.10)
        || (n_mic_hs >= 2 && (n_mic_hs as f64 / n_hs_f) >= 0.18)
        || (n_snap4_hs >= 3 && (n_snap4_hs as f64 / n_hs_f) >= 0.35)
        || (n_hs >= 5 && hs_post_continue_cos_med < -0.15);
    let bt_binom = binom_tail(bt_n, bt_k, 0.025);
    Gate { scope_med, n_hs, bt_binom, blatant_gated }
}

fn evaluate_unit(shots: &[&ShotFeatures], passes: &[PassRecord], model: Option<&Model>) -> UnitEval {
    let gate = gate(shots);
    let Gate { n_hs, bt_binom, blatant_gated, .. } = gate;

    let mut shot_surprise = vec![0.0f64; shots.len()];
    let Some(m) = model else {
        return UnitEval {
            z_pass: 0.0, z_ratio: 0.0, z_glide: 0.0, bt_binom,
            n_fired_passes: 0, o_pass_hs: 0.0, e_pass_hs: 0.0,
            n_hs, score: f32::NAN,
            summary_features: vec![0.0; 9], shot_surprise,
        };
    };

    let (mut o_pass, mut e_pass, mut v_pass, mut n_fired_passes) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let mut pass_tick_surprise: FxHashMap<u32, f64> = FxHashMap::default();
    for p in passes {
        let pf = &p.features;
        if pf[18] <= 0.5 || pf[16] >= 0.5 {
            continue;
        }
        let x = [
            pf[0], pf[1], pf[2], pf[3], pf[4], pf[5], pf[6], pf[7],
            pf[8], pf[9], pf[10], pf[11], pf[12], pf[13], pf[15], pf[17],
        ];
        let prob = m.pass_hs.probability_clamped(&x);
        let y = if pf[20] > 0.5 { 1.0 } else { 0.0 };
        o_pass += y;
        e_pass += prob;
        v_pass += prob * (1.0 - prob);
        n_fired_passes += 1;
        if y > 0.5 {
            pass_tick_surprise.insert(p.start_tick, -prob.ln());
        }
    }

    let (mut o_ratio, mut e_ratio, mut v_ratio, mut n_hit_rows) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let (mut o_glide, mut e_glide, mut v_glide, mut n_glide_rows) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for (idx, &s) in shots.iter().enumerate() {
        let f = &s.features;
        if f[IDX_SCOPE_LEN] < MIN_SCOPE_MED {
            continue;
        }
        let mut s_surp = 0.0f64;
        if f[IDX_HIT] > 0.5 {
            let xh = [
                f[IDX_DIST], f[IDX_TGT_SPEED], f[IDX_AIM_SPEED_R], f[IDX_AIM_TGT_SHARE],
                f[IDX_V_SHOT], f[IDX_DECEL], f[IDX_ZOOM_DELAY], f[IDX_SCOPE_LEN], f[IDX_COVER], f[IDX_N_NEAR],
            ];
            let prob = m.hit_hs.probability_clamped(&xh);
            let y = if f[IDX_HEADSHOT] > 0.5 { 1.0 } else { 0.0 };
            o_ratio += y;
            e_ratio += prob;
            v_ratio += prob * (1.0 - prob);
            n_hit_rows += 1;
            if y > 0.5 {
                s_surp += -prob.ln();
            }
        }
        if f[IDX_HEADSHOT] > 0.5 && !f[IDX_POST_AIM_COS].is_nan() {
            let xg = [
                f[IDX_DIST], f[IDX_TGT_SPEED], f[IDX_AIM_SPEED_R],
                f[IDX_SCOPE_LEN], f[IDX_COVER], f[IDX_ZOOM_DELAY], f[IDX_V_SHOT],
            ];
            let prob = m.glide_hs.probability_clamped(&xg);
            let is_glide = f[IDX_POST_AIM_COS] > 0.975
                && f[IDX_POST_CONTINUE_COS] > 0.80
                && f[IDX_SPEED_CV] < 0.95
                && f[IDX_SILENT_RULE] < 0.5;
            let y = if is_glide { 1.0 } else { 0.0 };
            o_glide += y;
            e_glide += prob;
            v_glide += prob * (1.0 - prob);
            n_glide_rows += 1;
            if is_glide {
                s_surp += 1.5 * (-prob.ln());
            }
            if !f[IDX_BT_OFFSET].is_nan() && f[IDX_BT_OFFSET].abs() >= 3.0 {
                s_surp += 2.0;
            }
        }
        for (&pt, &ps) in &pass_tick_surprise {
            if s.tick >= pt && s.tick <= pt + 30 {
                s_surp += ps;
                break;
            }
        }
        shot_surprise[idx] = s_surp;
    }

    let cfg = &m.config;
    let z_pass = overdispersed_z(o_pass, e_pass, v_pass, cfg.c_pass, cfg.v_floor, n_fired_passes > 0);
    let z_ratio = overdispersed_z(o_ratio, e_ratio, v_ratio, cfg.c_ratio, cfg.v_floor, n_hit_rows > 0);
    let z_glide = overdispersed_z(o_glide, e_glide, v_glide, cfg.c_glide, cfg.v_floor, n_glide_rows > 0);
    let z_bt = (f64::from(bt_binom) / cfg.bt_div).min(cfg.bt_cap);

    let eligible = gate.open(shots.len(), cfg) && n_fired_passes >= cfg.min_fired_passes;

    let raw = cfg.w_pass * z_pass + cfg.w_ratio * z_ratio + cfg.w_glide * z_glide + cfg.w_bt * z_bt;
    let corrob_ok = z_glide >= cfg.corrob_glide_min || f64::from(bt_binom) >= cfg.corrob_bt_min;
    let adj = if corrob_ok { raw } else { raw - cfg.corrob_penalty };
    let score = if eligible {
        (1.0 / (1.0 + (-cfg.score_slope * (adj - cfg.score_center)).exp())) as f32
    } else {
        0.0
    };

    let summary_features = vec![
        z_pass as f32,
        z_ratio as f32,
        z_glide as f32,
        bt_binom,
        n_fired_passes as f32,
        o_pass as f32,
        n_hit_rows as f32,
        n_hs as f32,
        f32::from(u8::from(blatant_gated)),
    ];

    UnitEval {
        z_pass,
        z_ratio,
        z_glide,
        bt_binom,
        n_fired_passes,
        o_pass_hs: o_pass,
        e_pass_hs: e_pass,
        n_hs,
        score,
        summary_features,
        shot_surprise,
    }
}

#[derive(Default)]
struct ShooterData {
    shots: Vec<ShotRecord>,
    episodes: Vec<PassEpisode>,
}

/// A player while they are zoomed in with a sniper rifle
#[derive(Default)]
struct Scope {
    since: Option<u32>,
    /// Aim of the last ticks with a dot, for the start of an episode
    aim: VecDeque<PassAimSample>,
}

impl Scope {
    fn reset(&mut self) {
        self.since = None;
        self.aim.clear();
    }
}

/// A zoomed sniper with a dot at the current tick
struct Scoped {
    sid: u64,
    player: usize,
    team: Team,
    /// Unit vector from the eye to the dot
    dir: [f32; 3],
    sample: PassAimSample,
}

pub struct MlTriggerbot {
    params: Parameters,
    history: History,
    /// Simulation records by player (lag compensation history for the rewind fits)
    heads: Vec<HeadRecords>,
    dots: Vec<Dot>,
    pending: Vec<Shot>,
    /// `(latest_shot_tick, previous_shot_tick)` per shooter entity so `on_tick` can read the shot strictly before `ticknum`
    last_shot: FxHashMap<u32, (u32, Option<u32>)>,
    /// By player
    scopes: Vec<Scope>,
    /// Zoomed snipers of the current tick, kept for its memory
    scoped: Vec<Scoped>,
    active_episodes: FxHashMap<(u64, u32), PassEpisode>,
    last_engagement: FxHashMap<(u64, u32), (u32, u64, u32)>,
    next_engagement_id: u32,
    hurts: VecDeque<Hurt>,
    shooters: FxHashMap<u64, ShooterData>,
    /// Shot features of the demo, filled by `finish`. Complete only in training dumps, like the other two.
    pub shots: Vec<ShotFeatures>,
    /// Snipers with enough hits, filled by `finish`
    pub units: Vec<UnitRecord>,
    /// Head-crossing passes (fired & unfired), filled by `finish`
    pub passes: Vec<PassRecord>,
    /// Map of the demo once known; `Some(false)` = not a regular game mode map, nothing is scored
    map_ok: Option<bool>,
    map: String,
    first_tick: u32,
    /// Rifle shots per shooter entity on a skipped map (the warning needs a sniper worth checking)
    skipped_shots: FxHashMap<u32, usize>,
    /// `CTETFBlood` hit points: (tick, victim entity, position)
    bloods: VecDeque<(u32, u32, [f32; 3])>,
    codes: PropCodes,
    kinds: ClassMap<Kind>,
}

impl Default for MlTriggerbot {
    fn default() -> Self {
        Self::new()
    }
}

impl MlTriggerbot {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(false)),
                ("min_score".to_string(), Parameter::Float(0.80)),
                ("min_shots".to_string(), Parameter::Int(10)),
                ("max_detections".to_string(), Parameter::Int(3)),
                ("skip_nonstandard_maps".to_string(), Parameter::Bool(true)),
            ]),
            history: History::default(),
            heads: Vec::new(),
            dots: Vec::new(),
            pending: Vec::new(),
            last_shot: FxHashMap::default(),
            scopes: Vec::new(),
            scoped: Vec::new(),
            active_episodes: FxHashMap::default(),
            last_engagement: FxHashMap::default(),
            next_engagement_id: 1,
            hurts: VecDeque::new(),
            shooters: FxHashMap::default(),
            shots: Vec::new(),
            units: Vec::new(),
            passes: Vec::new(),
            map_ok: None,
            map: String::new(),
            first_tick: 0,
            skipped_shots: FxHashMap::default(),
            bloods: VecDeque::new(),
            codes: PropCodes::default(),
            kinds: ClassMap::default(),
        }
    }

    /// Copies everything `finish` needs about a shot out of the history
    fn record_shot(&mut self, shot: Shot, state: &CheatAnalyserState) {
        let Some(shooter_index) = state.fast.player_index(EntityId::from(shot.ent)) else { return };
        let history = &mut self.history;
        let Some(n0) = history.at(shooter_index, shot.tick) else { return };
        let s0 = *history.snap(n0, shooter_index);
        if s0.class != Class::Sniper || !is_rifle(shot.weapon_id) {
            return;
        }
        // the shooter is out of PVS (stale eye position; the dot is transmitted on its own) or only just came in
        if !s0.in_pvs || shot.tick.saturating_sub(s0.pvs_since) < MIN_PVS_TICKS {
            return;
        }
        let start = history.start(shooter_index);
        let offset = |n: usize, history: &History| (i64::from(history.moment(n).tick) - i64::from(shot.tick)) as i32;
        let dot_at = |n: usize, history: &History| {
            let dot = history.dot(n, shooter_index)?;
            let eye = sniper_eye(history.snap(n, shooter_index));
            (!(dist(eye, dot) < MIN_DOT_DIST)).then_some((offset(n, history), eye, dot))
        };
        if dot_at(n0, history).is_none() {
            return;
        }
        let shooter = &state.players[shooter_index];
        let Some(sid) = player_sid(shooter, &state.fast.players[shooter_index], state) else { return };

        let after = history.lower_bound(shot.tick + POST_AIM_WINDOW as u32 + 1);
        let first = history.lower_bound(shot.tick.saturating_sub(AIM_WINDOW as u32)).max(start);
        let dots: Vec<_> = (first..after).filter_map(|n| dot_at(n, history)).collect();
        let first = history.lower_bound(shot.tick.saturating_sub(EYE_PRE_WINDOW as u32)).max(start);
        let eye: Vec<_> = (first..after)
            .map(|n| (offset(n, history), history.snap(n, shooter_index)))
            .filter(|(_, snap)| snap.in_pvs)
            .map(|(j, snap)| EyeSample { j, yaw: snap.yaw, pitch: snap.pitch })
            .collect();

        let shooter_uid = shooter.info.as_ref().map_or(0, |i| u16::from(i.user_id));
        let hurt = self
            .hurts
            .iter()
            .filter(|h| h.attacker_uid == shooter_uid && h.victim_uid != shooter_uid && h.tick >= shot.tick && h.tick <= shot.tick + HURT_WINDOW_TICKS)
            .min_by_key(|h| h.tick)
            .copied();
        let victim_index = hurt.and_then(|h| {
            state.players.iter().position(|p| p.info.as_ref().is_some_and(|i| u16::from(i.user_id) == h.victim_uid))
        });

        let eye0 = sniper_eye(&s0);
        let mut targets = Vec::new();
        let mut victim = None;
        let first = history.lower_bound(shot.tick.saturating_sub(TRACK_WINDOW));
        for player in (0..history.moment(n0).snaps.len()).filter(|&p| p != shooter_index && n0 >= history.joined[p]).collect::<Vec<_>>() {
            let t0 = *history.snap(n0, player);
            let is_victim = Some(player) == victim_index;
            if t0.team == s0.team || !t0.in_pvs || (!t0.alive && !is_victim) {
                continue;
            }
            let head0 = history.head(n0, player);
            let (hy, hp) = dir_angles(eye0, head0);
            let off = (wrap180(s0.yaw - hy) * hp.to_radians().cos()).hypot(s0.pitch - hp);
            if off > TARGET_FOV && !is_victim {
                continue;
            }
            let sid = player_sid(&state.players[player], &state.fast.players[player], state).unwrap_or(0);
            let mut head = Vec::with_capacity(after - first);
            for n in first.max(history.start(player))..after {
                if history.snap(n, player).in_pvs {
                    head.push((offset(n, history), history.head(n, player)));
                }
            }
            if is_victim {
                victim = Some(targets.len());
            }
            targets.push(TargetTrack { sid, pvs_age: shot.tick.saturating_sub(t0.pvs_since), head });
        }

        // start of the current zoom
        let (mut zoom_delay, mut zoom_long) = (None, false);
        if s0.cond & TF_COND_ZOOMED != 0 {
            let zoomed = |n: usize| history.snap(n, shooter_index).cond & TF_COND_ZOOMED != 0;
            let unzoomed = (start..n0).rev().find(|&n| !zoomed(n));
            let delay = shot.tick - history.moment(unzoomed.map_or(start, |n| n + 1)).tick;
            if unzoomed.is_some() {
                zoom_delay = Some(delay);
            } else {
                zoom_long = delay > MAX_ZOOM_DELAY;
            }
        }
        let shooter_speed = history.speed(n0, shooter_index);
        let weapon = match state.weapon_name(&state.fast.players[shooter_index]) {
            w if w.to_lowercase().contains("unknown") => rifle_name(shot.weapon_id).to_string(),
            w => w.to_string(),
        };
        let headshot_custom =
            hurt.is_some_and(|h| matches!(h.custom, TF_DMG_CUSTOM_HEADSHOT | TF_DMG_CUSTOM_HEADSHOT_DECAPITATION));
        let is_headshot = headshot_custom || (weapon == SYDNEY_SLEEPER && hurt.is_some_and(|h| h.plain_mini_crit));
        let rewind = match (victim_index, history.moment(n0).sim) {
            (Some(index), Some(now)) if headshot_custom && victim.is_some() => {
                self.rewind_fit(&shot, i64::from(now), index, u32::from(state.players[index].entity), shooter.ping)
            }
            _ => None,
        };

        self.shooters.entry(sid).or_default().shots.push(ShotRecord {
            tick: shot.tick,
            weapon,
            headshot: is_headshot,
            hit: hurt.is_some(),
            victim,
            zoom_delay,
            zoom_long,
            prev_tick: shot.prev_tick,
            shooter_speed,
            aim: Vec::new(),
            dots,
            eye,
            targets,
            rewind,
            lag_errors: OnceCell::new(),
        });
    }

    /// How far the exact hit point of a headshot lies from the victim's head per whole-tick rewind from `now`, the
    /// simulation tick of the shot. The hit point is a 3D position on the victim as the server rewound it, so it pins
    /// down the record even when the victim moves along the ray. Ducked or slow victims say nothing about the rewind.
    fn rewind_fit(&self, shot: &Shot, now: i64, victim: usize, victim_ent: u32, ping: u16) -> Option<RewindFit> {
        let origin = shot.origin?;
        let hit = self.bloods.iter().find(|(t, e, _)| *e == victim_ent && *t >= shot.tick && *t <= shot.tick + 1)?.2;
        let d = [hit[0] - origin[0], hit[1] - origin[1], hit[2] - origin[2]];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if n <= 0.0 {
            return None;
        }
        let records = self.heads.get(victim)?;
        let at_shot = records.before(now + 1);
        if at_shot <= SPEED_RECORDS || records.at(at_shot - 1).ducking {
            return None;
        }
        let (a, b) = (records.at(at_shot - 1 - SPEED_RECORDS), records.at(at_shot - 1));
        let speed = (b.pos[0] - a.pos[0]).hypot(b.pos[1] - a.pos[1]) / (b.sim - a.sim).max(1) as f32;
        if speed < BT_MIN_VICTIM_SPEED {
            return None;
        }
        let centre = [0, 1, 2].map(|i| hit[i] + d[i] / n * HIT_SURFACE_DEPTH);
        let errors = (0..=HEADSHOT_MAX_REWIND as i64)
            .map(|r| head_at_sim(records, now - r).map_or(f32::INFINITY, |h| dist(centre, h)))
            .collect();
        Some(RewindFit { errors, ping_ticks: f32::from(ping) / 15.0 })
    }

    /// Follows the dots and puts the newest live one of every sniper into the current moment. A dot that stays while
    /// its owner's view moves is a leftover.
    fn update_dots(&mut self, ticknum: u32, state: &CheatAnalyserState) {
        for dot in &mut self.dots {
            let Some(owner) = state.fast.player_index(EntityId::from(dot.owner)).map(|i| &state.players[i]) else { continue };
            let view = (owner.view_angle, owner.pitch_angle, [owner.position.x, owner.position.y, owner.position.z]);
            match dot.owner_view {
                Some((yaw, pitch, pos)) if dot.moved != ticknum => {
                    if wrap180(view.0 - yaw).abs() > FROZEN_DOT_YAW
                        || (view.1 - pitch).abs() > FROZEN_DOT_PITCH
                        || dist(view.2, pos) > FROZEN_DOT_MOVE
                    {
                        dot.frozen = true;
                    }
                }
                _ => {
                    dot.owner_view = Some(view);
                    dot.frozen = false;
                }
            }
        }
        let rank = |dot: &Dot| (std::cmp::Reverse(dot.moved.max(dot.entered)), dot.id);
        let current = &mut self.history.ring[(self.history.end - 1) % RING].dots;
        for dot in self.dots.iter().filter(|d| !d.frozen) {
            let Some(player) = state.fast.player_index(EntityId::from(dot.owner)) else { continue };
            let newer = |d: &Dot| d.owner == dot.owner && !d.frozen && rank(d) < rank(dot);
            if !self.dots.iter().any(newer) && !current.iter().any(|(p, _)| *p == player) {
                current.push((player, dot.pos));
            }
        }
    }

    /// The zoomed snipers of this tick whose aim is known
    fn find_scoped(&mut self, ticknum: u32, state: &CheatAnalyserState, scoped: &mut Vec<Scoped>) {
        let n = self.history.end - 1;
        for (player, (p, scope)) in state.players.iter().zip(&mut self.scopes).enumerate() {
            let zoomed = p.class == Class::Sniper
                && p.state == PlayerState::Alive
                && p.in_pvs
                && (p.cond & TF_COND_ZOOMED) != 0;
            if !zoomed {
                if scope.since.is_some() {
                    scope.reset();
                }
                continue;
            }
            let since = *scope.since.get_or_insert(ticknum);
            let Some(sid) = player_sid(p, &state.fast.players[player], state) else { continue };
            let snap = self.history.snap(n, player);
            if ticknum.saturating_sub(snap.pvs_since) < MIN_PVS_TICKS {
                scope.aim.clear();
                continue;
            }
            let Some(dot) = self.history.dot(n, player) else { continue };
            let eye = sniper_eye(snap);
            let dot_dist = dist(eye, dot);
            if dot_dist < MIN_DOT_DIST {
                continue;
            }
            let dir = [0, 1, 2].map(|i| (dot[i] - eye[i]) / dot_dist);
            let zoom_age = ticknum.saturating_sub(since);
            let last_shot = self.last_shot.get(&u32::from(p.entity));
            let shot_before = last_shot.and_then(|&(last, previous)| if last < ticknum { Some(last) } else { previous });
            let refire_ok = shot_before.map_or(i64::MAX, |ps| i64::from(ticknum) - (i64::from(ps) + REFIRE_TICKS));
            let unlock_ok = i64::from(zoom_age) - HEADSHOT_UNLOCK_TICKS;
            let sample = PassAimSample {
                tick: ticknum,
                eye,
                dot,
                yaw: f32::NAN,
                pitch: f32::NAN,
                dot_dist,
                shooter_speed: self.history.speed(n, player),
                zoom_age,
                ready_latency: refire_ok.min(unlock_ok).clamp(-66, 100) as i32,
                min_ally_dist: blocking_ally(eye, dot, dir, p, state),
            };
            if scope.aim.back().is_some_and(|b| b.tick > ticknum) {
                scope.aim.clear();
            }
            if scope.aim.back().is_none_or(|b| b.tick < ticknum) {
                scope.aim.push_back(sample);
            }
            while scope.aim.len() > 32 {
                scope.aim.pop_front();
            }
            scoped.push(Scoped { sid, player, team: p.team, dir, sample });
        }
    }

    fn update_pass_episodes(&mut self, ticknum: u32, state: &CheatAnalyserState) {
        let mut scoped = std::mem::take(&mut self.scoped);
        scoped.clear();
        self.find_scoped(ticknum, state, &mut scoped);

        // Probe alive enemies for coarse head crossings
        let mut to_close: Vec<(u64, u32)> = Vec::new();
        match scoped.len() {
            0 => {}
            1 => self.probe_enemies(ticknum, state, &scoped[0], &mut to_close),
            _ => {
                // One per SteamID, in an order that doesn't depend on the order of the players. It decides the
                // engagement ids in the training data.
                let mut by_sid: FxHashMap<u64, usize> = FxHashMap::default();
                for (i, s) in scoped.iter().enumerate() {
                    by_sid.insert(s.sid, i);
                }
                for &i in by_sid.values() {
                    self.probe_enemies(ticknum, state, &scoped[i], &mut to_close);
                }
            }
        }
        for key in to_close {
            self.close_episode(key, ticknum);
        }

        if !self.active_episodes.is_empty() {
            let mut done_keys = Vec::new();
            for (&key, ep) in &mut self.active_episodes {
                if let Some(s) = scoped.iter().rfind(|s| s.sid == key.0) {
                    if ep.aim.last().is_none_or(|a| a.tick < ticknum) {
                        ep.aim.push(s.sample);
                    }
                }
                if let Some(to) = ticknum.checked_sub(2) {
                    ep.add_heads(&mut self.history, 0, to);
                }
                if ticknum > ep.last_near_tick + PASS_POST_TICKS {
                    done_keys.push(key);
                }
            }
            for key in done_keys {
                self.close_episode(key, ticknum);
            }
        }
        self.scoped = scoped;
    }

    fn close_episode(&mut self, key: (u64, u32), ticknum: u32) {
        if let Some(mut ep) = self.active_episodes.remove(&key) {
            ep.close(&mut self.history, ticknum);
            self.last_engagement.insert(key, (ep.last_near_tick, ep.target_sid, ep.engagement_id));
            self.shooters.entry(key.0).or_default().episodes.push(ep);
        }
    }

    /// Starts or continues the episodes of a sniper with the enemies near the crosshair
    fn probe_enemies(&mut self, ticknum: u32, state: &CheatAnalyserState, scoped: &Scoped, to_close: &mut Vec<(u64, u32)>) {
        let sample = &scoped.sample;
        let newest = self.history.end - 1;
        // Last moment at or before the tick of every probed lag, as far as the player was there already
        let moments = PASS_PROBE_KS.map(|k| {
            let tick = ticknum.checked_sub(k as u32)?;
            Some((tick, self.history.lower_bound(tick + 1)))
        });
        for (player, (e, fast)) in state.fast_players().enumerate() {
            if e.team == scoped.team || e.state != PlayerState::Alive || !e.in_pvs {
                continue;
            }
            if ticknum.saturating_sub(self.history.snap(newest, player).pvs_since) < MIN_PVS_TICKS {
                continue;
            }
            let mut probes = [[0.0f32; 3]; PASS_PROBE_KS.len()];
            let mut count = 0;
            let start = self.history.start(player);
            for &(target_t, end) in moments.iter().flatten() {
                let n = end.saturating_sub(1).max(start);
                if !self.history.snap(n, player).in_pvs
                    || target_t.saturating_sub(self.history.moment(n).tick) > MAX_INTERP_GAP as u32
                {
                    continue;
                }
                let head = self.history.head(n, player);
                if may_be_near(sample.eye, scoped.dir, head) {
                    probes[count] = head;
                    count += 1;
                }
            }
            let mut min_r = f32::INFINITY;
            let mut min_hd = f32::INFINITY;
            for &head in &probes[..count] {
                let hd = dist(sample.eye, head);
                let (hy, hp) = dir_angles(sample.eye, head);
                let (yaw, pitch) = dir_angles(sample.eye, sample.dot);
                let r_deg = (HEAD_RADIUS / hd.max(1.0)).atan().to_degrees().max(1e-4);
                let r = (wrap180(yaw - hy) * hp.to_radians().cos()).hypot(pitch - hp) / r_deg;
                if r < min_r {
                    min_r = r;
                    min_hd = hd;
                }
            }
            if !(min_r <= PASS_PROBE_RADII && sample.dot_dist >= min_hd - PASS_PROBE_OCCLUSION_MARGIN) {
                continue;
            }
            let target_sid = player_sid(e, fast, state).unwrap_or(0);
            let key = (scoped.sid, u32::from(e.entity));
            if let Some(ep) = self.active_episodes.get_mut(&key) {
                if ep.target_sid == target_sid {
                    ep.last_near_tick = ticknum;
                    continue;
                }
                to_close.push(key);
            }
            let engagement_id = match self.last_engagement.get(&key) {
                Some(&(prev_t, prev_sid, prev_eid)) if prev_sid == target_sid && ticknum <= prev_t + PASS_ENGAGEMENT_GAP => prev_eid,
                _ => {
                    let id = self.next_engagement_id;
                    self.next_engagement_id += 1;
                    id
                }
            };
            let mut episode = PassEpisode {
                target: player,
                target_sid,
                engagement_id,
                last_near_tick: ticknum,
                last_head_tick: 0,
                aim: self.scopes[scoped.player]
                    .aim
                    .iter()
                    .copied()
                    .filter(|a| a.tick + PASS_PRE_TICKS >= ticknum && a.tick < ticknum)
                    .collect(),
                target_head: Vec::new(),
            };
            if let Some(to) = ticknum.checked_sub(2) {
                episode.add_heads(&mut self.history, ticknum.saturating_sub(PASS_PRE_TICKS + (MAX_K as u32) + 4), to);
            }
            self.active_episodes.insert(key, episode);
        }
    }
}

impl<'a> CheatAlgorithm<'a> for MlTriggerbot {
    fn algorithm_name(&self) -> &str {
        "fidoo/ml_triggerbot"
    }

    fn tooltip(&self) -> &'static str {
        "Scores each sniper's scoped rifle shots and head-crossing passes over the demo using legit-only calibrated null models (fired-pass headshot conversion, headshot hit ratio, and unbraked collinear sweep glide) plus backtrack alignment while suppressing blatant/silent aimbotters, and marks the most anomalous hits."
    }

    // Never hidden by the global sliding window: aggregates its evidence per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }

    /// The scores aggregate all shots of the demo
    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::TempEntities, MessageType::GameEvent, MessageType::PacketEntities])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![PropInterest { class: |name| Kind::of(name) != Kind::Other, props: PROPS }])
    }

    fn init(&mut self) -> Result<(), Error> {
        let params = std::mem::take(&mut self.params);
        *self = Self::new();
        self.params = params;
        Ok(())
    }

    fn on_temp_entities(&mut self, frame: &TempFrame, _: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        self.codes.sync(frame.tables, PROPS);
        self.kinds.sync(frame.tables, Kind::of);
        let ticknum = u32::from(tick);
        for event in frame.events {
            let kind = self.kinds.get(event.class);
            if kind == Kind::Other {
                continue;
            }
            let (mut player, mut weapon_id, mut origin) = (None, None, None);
            let (mut victim, mut hit) = (None, [None; 3]);
            for prop in frame.props(event) {
                match self.codes.get(prop) {
                    BULLETS_PLAYER => player = player.or(prop.value.int()),
                    BULLETS_WEAPON => weapon_id = weapon_id.or(prop.value.int()),
                    BULLETS_ORIGIN => origin = origin.or(prop.value.vector()),
                    BLOOD_ENT => victim = victim.or(prop.value.int()),
                    code if code >= BLOOD_X => {
                        let axis = &mut hit[usize::from(code - BLOOD_X)];
                        *axis = axis.or(prop.value.float());
                    }
                    _ => {}
                }
            }
            if kind == Kind::Blood {
                // on a skipped map only rifle shots are counted
                if self.map_ok == Some(false) {
                    continue;
                }
                if let (Some(ent), [Some(x), Some(y), Some(z)]) = (victim, hit) {
                    self.bloods.push_back((ticknum, ent as u32, [x, y, z]));
                }
                continue;
            }
            let (Some(player), Some(weapon_id)) = (player, weapon_id) else { continue };
            if kind != Kind::Bullets || !is_rifle(weapon_id) {
                continue;
            }
            // m_iPlayer is the entity index - 1
            let ent = player as u32 + 1;
            let last = self.last_shot.entry(ent).or_insert((ticknum, None));
            if ticknum > last.0 {
                *last = (ticknum, Some(last.0));
            }
            let prev_tick = last.1;
            self.pending.push(Shot { tick: ticknum, ent, weapon_id, prev_tick, origin: origin.map(|v| [v.x, v.y, v.z]) });
        }
        Ok(vec![])
    }

    fn on_entities(&mut self, frame: &Frame, _: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        if self.map_ok == Some(false) {
            return Ok(vec![]);
        }
        self.codes.sync(frame.tables, PROPS);
        self.kinds.sync(frame.tables, Kind::of);
        let ticknum = u32::from(tick);
        for e in frame.entities {
            let entering = e.is_enter();
            if entering || matches!(e.update, UpdateType::Delete | UpdateType::Leave) {
                if !self.dots.is_empty() {
                    self.dots.retain(|dot| dot.id != e.index);
                }
                if !entering {
                    continue;
                }
            }
            if self.kinds.get(e.class) != Kind::Dot {
                continue;
            }
            if entering {
                self.dots.push(Dot { id: e.index, entered: ticknum, ..Default::default() });
            }
            let Some(dot) = self.dots.iter_mut().find(|dot| dot.id == e.index) else { continue };
            for prop in if entering { frame.props(e) } else { frame.own_props(e) } {
                match self.codes.get(prop) {
                    DOT_ORIGIN => {
                        if let Some(v) = prop.value.vector() {
                            dot.pos = [v.x, v.y, v.z];
                            dot.moved = ticknum;
                        }
                    }
                    DOT_OWNER => {
                        if let Some(v) = prop.value.int() {
                            dot.owner = (v as u32) & 0x7FF;
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(vec![])
    }

    fn on_message(&mut self, message: &Message, state: &CheatAnalyserState, _: &ParserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        if self.map_ok == Some(false) {
            return Ok(vec![]);
        }
        if let Message::GameEvent(ev) = message {
            if let GameEvent::PlayerHurt(h) = &ev.event {
                let by_uid = |uid: u16| state.players.iter().find(|p| p.info.as_ref().is_some_and(|i| u16::from(i.user_id) == uid));
                let other_mini_crit = || {
                    by_uid(h.user_id).is_some_and(|p| VICTIM_MINI_CRIT_CONDS.iter().any(|&c| has_cond(p, c)))
                        || by_uid(h.attacker).is_some_and(|p| ATTACKER_MINI_CRIT_CONDS.iter().any(|&c| has_cond(p, c)))
                };
                self.hurts.push_back(Hurt {
                    tick: tick.into(),
                    attacker_uid: h.attacker,
                    victim_uid: h.user_id,
                    custom: h.custom,
                    plain_mini_crit: h.mini_crit && !other_mini_crit(),
                });
            }
        }
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        let ticknum = u32::from(state.tick);
        if self.map_ok.is_none() {
            if let Some(h) = state.header.as_ref() {
                self.map = h.map.trim_matches('\0').trim().to_string();
                self.first_tick = ticknum;
                self.map_ok = Some(!get_parameter_value::<bool>(&self.params, "skip_nonstandard_maps") || is_standard_map(&self.map));
            }
        }
        if self.map_ok == Some(false) {
            for shot in self.pending.drain(..) {
                *self.skipped_shots.entry(shot.ent).or_default() += 1;
            }
            return Ok(vec![]);
        }
        if self.history.begin(ticknum) {
            // signon packets carry unrelated ticks
            self.scopes.iter_mut().for_each(Scope::reset);
        }
        self.history.add_players(&state.players);
        if self.heads.len() < state.players.len() {
            self.heads.resize_with(state.players.len(), HeadRecords::default);
            self.scopes.resize_with(state.players.len(), Scope::default);
        }
        let mut newest_sim = None;
        for ((p, fast), records) in state.fast_players().zip(&mut self.heads) {
            if p.state != PlayerState::Alive || !p.in_pvs {
                continue;
            }
            let sim = state.fast_sim_tick(p, fast) as i32;
            newest_sim = newest_sim.max(Some(sim));
            records.update(ticknum, sim, p);
        }
        let moment = &mut self.history.ring[(self.history.end - 1) % RING];
        moment.sim = moment.sim.or(newest_sim);
        while self.bloods.front().is_some_and(|b| b.0 + 2 * POST_TICKS < ticknum) {
            self.bloods.pop_front();
        }
        if !self.dots.is_empty() {
            self.update_dots(ticknum, state);
        }
        while self.hurts.front().is_some_and(|h| h.tick + 32 < ticknum) {
            self.hurts.pop_front();
        }
        if self.pending.iter().any(|s| s.tick + POST_TICKS <= ticknum) {
            let (ready, rest): (Vec<Shot>, Vec<Shot>) =
                std::mem::take(&mut self.pending).into_iter().partition(|s| s.tick + POST_TICKS <= ticknum);
            self.pending = rest;
            for shot in ready {
                self.record_shot(shot, state);
            }
        }
        self.update_pass_episodes(ticknum, state);
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        if self.map_ok == Some(false) {
            let min_shots = get_parameter_value::<i32>(&self.params, "min_shots").max(1) as usize;
            if self.skipped_shots.values().all(|&n| n < min_shots) {
                return Ok(vec![]);
            }
            return Ok(vec![Detection {
                tick: self.first_tick,
                algorithm: "fidoo/ml_triggerbot".to_string(),
                player: 0,
                data: json!({
                    "warning": format!(
                        "not checked: {} is not a regular game mode map (trade, MGE and idle maps give legit snipers triggerbot-like hit rates); set skip_nonstandard_maps = false to score it anyway",
                        self.map
                    ),
                    "map": self.map,
                }),
            }]);
        }
        let active_left = std::mem::take(&mut self.active_episodes);
        for ((sid, _), mut ep) in active_left {
            ep.close(&mut self.history, u32::MAX);
            self.shooters.entry(sid).or_default().episodes.push(ep);
        }
        let min_score = get_parameter_value::<f32>(&self.params, "min_score");
        let min_shots = get_parameter_value::<i32>(&self.params, "min_shots").max(1) as usize;
        let max_detections = get_parameter_value::<i32>(&self.params, "max_detections").max(1) as usize;
        let training = keeps_training_data(&self.params);
        // Snipers whose score is 0 whatever else they did can be skipped
        let score_all = training || !(min_score > 0.0);
        let mut sids: Vec<u64> = self.shooters.keys().copied().collect();
        sids.sort_unstable();
        let mut detections = Vec::new();
        for sid in sids {
            let Some(data) = self.shooters.get_mut(&sid) else { continue };
            if !training && data.shots.len() < min_shots {
                continue;
            }
            let model = model();
            let cfg = model.map(|m| &m.config);
            let n_headshots = data.shots.iter().filter(|s| s.headshot).count();
            if !score_all && cfg.is_none_or(|cfg| data.shots.len() < cfg.min_shots || n_headshots < cfg.min_hs) {
                continue;
            }
            data.shots.iter_mut().for_each(ShotRecord::find_aim);
            let hits: Vec<&ShotRecord> = data.shots.iter().filter(|s| s.hit && s.victim.is_some()).collect();
            let k_sniper = estimate_k(&hits);
            // backtrack alignment: a triggerbot with backtrack fires when the crosshair touches any recent
            // head record, so a headshot whose hit point only fits another rewind is measured against the
            // head track of that record (the sniper's lag offset shifted by the rewind difference)
            let fits: Vec<&RewindFit> = data.shots.iter().filter_map(|s| s.rewind.as_ref()).collect();
            let lag_offset = typical_lag_offset(&fits);
            let first = self.shots.len();
            for s in &data.shots {
                let shift = lag_offset.and_then(|o| backtrack_shift(s.rewind.as_ref()?, o));
                let k = match shift {
                    Some(sh) if sh != 0 => s.refine_backtrack_k(k_sniper + sh).unwrap_or(k_sniper),
                    _ => k_sniper,
                };
                let shift = shift.map(|sh| if sh == 0 { 0 } else { k - k_sniper });
                let Some(target) = s.target(k) else { continue };
                // the target (victim, or the closest head of a miss) only just came into PVS
                if target.pvs_age < MIN_PVS_TICKS {
                    continue;
                }
                let Some(features) = s.target_features(target, k, shift.map_or(f32::NAN, |x| x as f32)) else { continue };
                let path = if training {
                    s.aim.iter().filter_map(|a| s.rel(a.j, target, k).map(|r| (a.j, r.x, r.y))).collect()
                } else {
                    Vec::new()
                };
                self.shots.push(ShotFeatures {
                    tick: s.tick,
                    shooter: sid,
                    victim: target.sid,
                    weapon: s.weapon.clone(),
                    features,
                    score: 0.0,
                    blatant_score: 0.0,
                    path,
                });
            }
            let (n_hits, n_shots, shooter_passes, unit) = {
                let shooter_shots: Vec<&ShotFeatures> = self.shots[first..].iter().collect();
                let n_hits = shooter_shots.iter().filter(|s| s.features[IDX_HIT] > 0.5).count();
                if shooter_shots.len() < min_shots || n_hits == 0 {
                    continue;
                }
                if !score_all && cfg.is_none_or(|cfg| !gate(&shooter_shots).open(shooter_shots.len(), cfg)) {
                    continue;
                }
                data.episodes.iter_mut().for_each(PassEpisode::find_aim);
                let shooter_passes = extract_shooter_passes(sid, data, k_sniper, &shooter_shots, !training);
                let unit = evaluate_unit(&shooter_shots, &shooter_passes, model);
                (n_hits, shooter_shots.len(), shooter_passes, unit)
            };
            for (idx, &surp) in unit.shot_surprise.iter().enumerate() {
                self.shots[first + idx].score = surp as f32;
            }
            let score = unit.score;
            self.units.push(UnitRecord {
                player: sid,
                n_hits,
                n_shots,
                features: unit.summary_features,
                score,
            });
            self.passes.extend(shooter_passes);
            if !(score >= min_score) {
                continue;
            }
            // Rank hits by per-shot/pass null surprise (favoring collinear unbraked headshots)
            let mut top: Vec<(usize, &ShotFeatures)> = self.shots[first..]
                .iter()
                .enumerate()
                .filter(|(_, s)| s.features[IDX_HIT] > 0.5)
                .collect();
            top.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
            for (_, s) in top.into_iter().take(max_detections) {
                let f = &s.features;
                let opt = |v: f32| if v.is_nan() { None } else { Some(v) };
                detections.push(Detection {
                    tick: s.tick,
                    algorithm: "fidoo/ml_triggerbot".to_string(),
                    player: sid,
                    data: json!({
                        "score": score,
                        "z_pass": (unit.z_pass * 100.0).round() / 100.0,
                        "z_ratio": (unit.z_ratio * 100.0).round() / 100.0,
                        "z_glide": (unit.z_glide * 100.0).round() / 100.0,
                        "bt_binom": (f64::from(unit.bt_binom) * 100.0).round() / 100.0,
                        "fired_passes": unit.n_fired_passes,
                        "pass_headshots": unit.o_pass_hs.round(),
                        "expected_pass_hs": (unit.e_pass_hs * 100.0).round() / 100.0,
                        "shot_surprise": (f64::from(s.score) * 100.0).round() / 100.0,
                        "hits": n_hits,
                        "headshots": unit.n_hs,
                        "shots": n_shots,
                        "weapon": s.weapon,
                        "headshot": f[IDX_HEADSHOT] > 0.5,
                        "target": s.victim,
                        "distance": f[IDX_DIST].round(),
                        "head_error_radii": f[IDX_D0],
                        "scoped_ticks": f[IDX_SCOPE_LEN],
                        "near_head_ticks": opt(f[IDX_NEAR_TIME]),
                        "head_crossings": opt(f[IDX_CROSS]),
                        "reversals": opt(f[IDX_REVERSALS]),
                        "speed_at_shot_radii": opt(f[IDX_V_SHOT]),
                        "target_speed_radii": opt(f[IDX_TGT_SPEED]),
                        "post_continue_cos": opt(f[IDX_POST_CONTINUE_COS]),
                        "post_aim_cos": opt(f[IDX_POST_AIM_COS]),
                        "speed_cv": opt(f[IDX_SPEED_CV]),
                        "acquisition_ticks": f[IDX_ACQ2],
                        "ready_hold_ticks": opt(f[IDX_READY_HOLD]),
                        "zoom_delay_ticks": opt(f[IDX_ZOOM_DELAY]),
                        "lag_ticks": f[IDX_LAG],
                        "backtrack_ticks": opt(f[IDX_BT_OFFSET]).filter(|&v| v != 0.0),
                    }),
                });
            }
        }
        detections.sort_by_key(|d| (d.tick, d.player));
        Ok(detections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A static target at 1000 units; the crosshair sweeps onto its head at 0.6 radii per tick and stops
    /// at `stop_at`.
    fn sweep_shot(stop_at: i32) -> ShotRecord {
        let eye = [0.0, 0.0, 75.0];
        let head = [1000.0, 0.0, 75.0];
        let radius = (HEAD_RADIUS / 1000.0).atan().to_degrees();
        let (yaw, pitch) = dir_angles(eye, head);
        let aim = (-AIM_WINDOW..=0)
            .map(|j| AimSample { j, eye, yaw: yaw + (stop_at - j.min(stop_at)) as f32 * 0.6 * radius, pitch })
            .collect();
        ShotRecord {
            tick: 1000,
            weapon: "Sniper Rifle".to_string(),
            headshot: true,
            hit: true,
            victim: Some(0),
            zoom_delay: None,
            zoom_long: true,
            prev_tick: None,
            shooter_speed: 0.0,
            aim,
            dots: vec![],
            eye: vec![],
            targets: vec![TargetTrack { sid: 1, pvs_age: 1000, head: (-70..=POST_AIM_WINDOW).map(|j| (j, head)).collect() }],
            rewind: None,
            lag_errors: OnceCell::new(),
        }
    }

    #[test]
    fn instant_shot_has_short_ready_hold() {
        let f = sweep_shot(0).features(DEFAULT_K, f32::NAN).unwrap();
        assert!(f[IDX_D0] < 1e-3);
        assert_eq!(f[IDX_ACQ2], 4.0);
        // within 1 radius of the aim point only on the tick before
        assert_eq!(f[IDX_READY_HOLD], 1.0);
        assert!((f[12] - 0.6).abs() < 1e-2); // v0
    }

    #[test]
    fn held_shot_counts_ready_hold() {
        let f = sweep_shot(-10).features(DEFAULT_K, f32::NAN).unwrap();
        assert_eq!(f[IDX_ACQ2], 14.0);
        // on the aim point from -10 (and within 1 radius at -11)
        assert_eq!(f[IDX_READY_HOLD], 11.0);
        let mut s = sweep_shot(-10);
        // rifle ready only 3 ticks before the shot
        s.prev_tick = Some(1000 - 103);
        let f = s.features(DEFAULT_K, f32::NAN).unwrap();
        assert_eq!(f[IDX_READY_HOLD], 3.0);
        assert_eq!(f[IDX_READY_LATENCY], 3.0);
    }

    #[test]
    fn map_filter() {
        assert!(is_standard_map("plr_hightower") && is_standard_map("ctf_2fort\0\0") && is_standard_map(""));
        assert!(!is_standard_map("trade_plaza4_portal4") && !is_standard_map("mge_training_v8_beta4b"));
        assert!(!is_standard_map("achievement_idle_beta3") && !is_standard_map("2koth_trainyard"));
    }

    #[test]
    fn embedded_model_loads_cleanly() {
        let m = model().expect("assets/ml_triggerbot_model.json should parse cleanly");
        for (booster, features) in [(&m.pass_hs, 16), (&m.hit_hs, 10), (&m.glide_hs, 7)] {
            let p = booster.probability_clamped(&vec![1.0; features]);
            assert!((1e-4..=0.98).contains(&p));
        }
    }

    #[test]
    fn binom_tail_matches_exact() {
        // P(Binom(10, 0.5) >= 10) = 2^-10 = 1/1024 -> -log10 = 3.0103
        let v = binom_tail(10, 10, 0.5);
        assert!((v - 3.0103).abs() < 1e-3, "got {v}");
        assert_eq!(binom_tail(0, 10, 0.5), 0.0);
        assert_eq!(binom_tail(11, 10, 0.5), 0.0);
        // P(Binom(20, 0.1) >= 6) = 0.011253 -> -log10 = 1.9487
        let v2 = binom_tail(6, 20, 0.1);
        assert!((v2 - 1.9487).abs() < 1e-3, "got {v2}");
    }

    #[test]
    fn overdispersed_z_handles_dispersion_and_floor() {
        let z0 = overdispersed_z(5.0, 5.0, 2.5, 0.03, 0.5, true);
        assert!(z0.abs() < 1e-12);
        let z_hi = overdispersed_z(20.0, 10.0, 5.0, 0.03, 0.5, true);
        // sqrt(5 + 0.03*100) = sqrt(8)
        assert!((z_hi - 10.0 / 8.0f64.sqrt()).abs() < 1e-9);
        assert_eq!(overdispersed_z(1.0, 0.0, 0.0, 0.03, 0.5, false), 0.0);
    }

    #[test]
    fn blatant_gate_suppresses_silent_aim_only() {
        let eye = [0.0, 0.0, 75.0];
        let head = [1000.0, 0.0, 75.0];
        let radius = (HEAD_RADIUS / 1000.0).atan().to_degrees();
        let (yaw, pitch) = dir_angles(eye, head);
        let mut s_sil = sweep_shot(0);
        s_sil.aim = (-30..=4)
            .map(|j| AimSample { j, eye, yaw: yaw + if j == 0 { 0.0 } else { 5.0 * radius }, pitch })
            .collect();
        let f_sil = s_sil.features(DEFAULT_K, f32::NAN).unwrap();
        let r_sil = ShotFeatures {
            tick: 0, shooter: 0, victim: 1, weapon: String::new(),
            features: f_sil, score: 0.2, blatant_score: 0.8, path: vec![],
        };
        let u_sil = gate(&[&r_sil, &r_sil, &r_sil]);
        assert!(u_sil.blatant_gated, "expected silent aimbotter to be blatant-gated");

        let mut s_tb = sweep_shot(0);
        s_tb.aim = (-20..=4)
            .map(|j| AimSample { j, eye, yaw: yaw - j as f32 * 0.5 * radius, pitch })
            .collect();
        let f_tb = s_tb.features(DEFAULT_K, f32::NAN).unwrap();
        let r_tb = ShotFeatures {
            tick: 0, shooter: 0, victim: 1, weapon: String::new(),
            features: f_tb, score: 0.8, blatant_score: 0.02, path: vec![],
        };
        let u_tb = gate(&[&r_tb, &r_tb, &r_tb, &r_tb, &r_tb]);
        assert!(!u_tb.blatant_gated, "expected triggerbot sweep NOT to be blatant-gated");
    }

    /// Hit point error curve with its minimum `min` at rewind `at`, rising 4 HU per tick
    fn fit(at: usize, min: f32) -> RewindFit {
        RewindFit { errors: (0..=HEADSHOT_MAX_REWIND).map(|r| min + 4.0 * (r as f32 - at as f32).abs()).collect(), ping_ticks: 3.0 }
    }

    #[test]
    fn backtrack_shift_needs_a_failing_typical_rewind() {
        let typical_lag = 12.0; // typical rewind 15 with 3 ticks of ping
        assert_eq!(backtrack_shift(&fit(15, 2.0), typical_lag), Some(0));
        // 7 ticks older: 28 HU off at the typical rewind
        assert_eq!(backtrack_shift(&fit(22, 2.0), typical_lag), Some(7));
        assert_eq!(backtrack_shift(&fit(9, 2.0), typical_lag), Some(-6));
        // 3 ticks off, but only 4 HU worse at the typical window (+-2 ticks): not realigned
        assert_eq!(backtrack_shift(&fit(18, 2.0), typical_lag), Some(0));
        // no rewind fits the head
        assert_eq!(backtrack_shift(&fit(22, 9.0), typical_lag), Some(7));
        assert_eq!(backtrack_shift(&fit(22, 11.0), typical_lag), None);
        assert_eq!(backtrack_shift(&RewindFit { errors: vec![20.0; 31], ping_ticks: 3.0 }, typical_lag), None);
        let fits = [fit(15, 1.0), fit(16, 1.0), fit(14, 1.0), fit(22, 1.0)];
        assert_eq!(typical_lag_offset(&fits.iter().collect::<Vec<_>>()), Some(12.5));
    }

    #[test]
    fn shifted_lag_offset_measures_the_backtracked_head() {
        // the head moves 2 HU per tick; the crosshair sits on where it was 18 ticks ago (k 10 + 8)
        let eye = [0.0, 0.0, 75.0];
        let mut s = sweep_shot(0);
        s.targets[0].head = (-140..=0).map(|j| (j, [1000.0, 2.0 * j as f32, 75.0])).collect();
        let (yaw, pitch) = dir_angles(eye, [1000.0, -36.0, 75.0]);
        s.aim = (-AIM_WINDOW..=0).map(|j| AimSample { j, eye, yaw, pitch }).collect();
        assert!(s.features(DEFAULT_K, 0.0).unwrap()[IDX_D0] > 2.5);
        let f = s.features(DEFAULT_K + 8, 8.0).unwrap();
        assert!(f[IDX_D0] < 1e-3);
        assert_eq!(f[IDX_BT_OFFSET], 8.0);
        // the hit point's estimate (k + 6) is refined to the closest offset within BT_REFINE ticks
        assert_eq!(s.refine_backtrack_k(DEFAULT_K + 6), Some(DEFAULT_K + 8));
        assert_eq!(s.refine_backtrack_k(DEFAULT_K + 1), Some(DEFAULT_K + 5));
    }

    #[test]
    fn silent_aimbot_flick_is_detected() {
        let eye = [0.0, 0.0, 75.0];
        let head = [1000.0, 0.0, 75.0];
        let radius = (HEAD_RADIUS / 1000.0).atan().to_degrees();
        let (yaw, pitch) = dir_angles(eye, head);
        let mut s = sweep_shot(0);
        // Still aim 5 head radii off head, snaps onto head for tick 0, snaps straight back at tick +1
        s.aim = (-30..=4)
            .map(|j| AimSample { j, eye, yaw: yaw + if j == 0 { 0.0 } else { 5.0 * radius }, pitch })
            .collect();
        let f = s.features(DEFAULT_K, f32::NAN).unwrap();
        assert!(f[IDX_SILENT_START] > 4.5, "expected silent_imp_r ~5, got {}", f[IDX_SILENT_START]);
        assert!(f[IDX_SILENT_START + 3] < -0.99, "expected silent_back_cos -1");
        assert_eq!(f[IDX_SILENT_START + 9], 1.0, "expected silent_rule == 1.0");
        assert!(f[IDX_POST_START + 1] < -0.99, "expected post_continue_cos -1");
    }

    #[test]
    fn triggerbot_sweep_follow_through() {
        let eye = [0.0, 0.0, 75.0];
        let head = [1000.0, 0.0, 75.0];
        let radius = (HEAD_RADIUS / 1000.0).atan().to_degrees();
        let (yaw, pitch) = dir_angles(eye, head);
        let mut s = sweep_shot(0);
        // Continuous constant-speed sweep across the head from j=-20 to j=+4 (no stop at j=0)
        s.aim = (-20..=4)
            .map(|j| AimSample { j, eye, yaw: yaw - j as f32 * 0.5 * radius, pitch })
            .collect();
        let f = s.features(DEFAULT_K, f32::NAN).unwrap();
        assert!(f[IDX_SILENT_START] < 0.05, "expected silent_imp_r ~0, got {}", f[IDX_SILENT_START]);
        assert_eq!(f[IDX_SILENT_START + 9], 0.0, "expected silent_rule == 0.0");
        assert!(f[IDX_POST_START + 1] > 0.99, "expected post_continue_cos ~1, got {}", f[IDX_POST_START + 1]);
        assert!((f[IDX_POST_START + 2] - 1.0).abs() < 0.05, "expected post_speed_ratio ~1");
        assert_eq!(f[IDX_POST_START + 4], 1.0, "expected pass_through == 1.0");
    }

    #[test]
    fn tgt_speed_is_accurate() {
        let eye = [0.0, 0.0, 75.0];
        let mut s = sweep_shot(0);
        // Target moves laterally at 3 HU/tick = 0.5 head radii/tick at 1000 HU
        s.targets[0].head = (-70..=4).map(|j| (j, [1000.0, 3.0 * (j + DEFAULT_K) as f32, 75.0])).collect();
        let (yaw, pitch) = dir_angles(eye, [1000.0, 0.0, 75.0]);
        s.aim = (-20..=4).map(|j| AimSample { j, eye, yaw, pitch }).collect();
        let f = s.features(DEFAULT_K, f32::NAN).unwrap();
        assert!((f[20] - 0.5).abs() < 0.02, "expected tgt_speed ~0.5, got {}", f[20]);
    }

    #[test]
    fn stationary_dot_unscoping_on_shot_has_zero_snap_out() {
        // Dot stationary for ticks -10..=0 and absent at tick +1 (unscoped right on shot)
        let s = sweep_shot(-5);
        let f = s.features(DEFAULT_K, f32::NAN).unwrap();
        assert_eq!(f[IDX_SNAP_OUT_R], 0.0, "expected snap_out_r == 0.0, got {}", f[IDX_SNAP_OUT_R]);
        assert_eq!(f[IDX_SNAP_OUT_DEG], 0.0);
        assert_eq!(f[IDX_SNAP_ONSET_RATIO], 0.0);
    }

    fn synthetic_episode(dot_dist: f32, step_per_tick_r: f32, shot_tick: Option<u32>) -> (PassEpisode, Vec<ShotFeatures>) {
        let eye = [0.0, 0.0, 75.0];
        let head = [1000.0, 0.0, 75.0];
        let radius = (HEAD_RADIUS / 1000.0).atan().to_degrees();
        let (yaw, pitch) = dir_angles(eye, head);
        let aim: Vec<PassAimSample> = (90..=115)
            .map(|tick| {
                let offset = (tick as f32 - 100.0) * step_per_tick_r * radius;
                PassAimSample {
                    tick,
                    eye,
                    dot: [f32::NAN; 3],
                    yaw: yaw + offset,
                    pitch,
                    dot_dist,
                    shooter_speed: 0.0,
                    zoom_age: 40,
                    ready_latency: if shot_tick.is_some_and(|st| tick > st) { -50 } else { 30 },
                    min_ally_dist: f32::INFINITY,
                }
            })
            .collect();
        let ep = PassEpisode {
            target: 1,
            target_sid: 999,
            engagement_id: 1,
            last_near_tick: 110,
            last_head_tick: 120,
            aim,
            target_head: (75..=120).map(|t| (t, head)).collect(),
        };
        let shots = match shot_tick {
            Some(st) => {
                let mut f = [0.0f32; SHOT_FEATURES.len()];
                f[IDX_HIT] = 1.0;
                f[IDX_HEADSHOT] = 1.0;
                f[IDX_D0] = 0.0;
                f[IDX_READY_LATENCY] = 30.0;
                f[IDX_BT_OFFSET] = f32::NAN;
                vec![ShotFeatures {
                    tick: st,
                    shooter: 111,
                    victim: 999,
                    weapon: "Sniper Rifle".to_string(),
                    features: f,
                    score: 0.9,
                    blatant_score: 0.0,
                    path: vec![],
                }]
            }
            None => vec![],
        };
        (ep, shots)
    }

    #[test]
    fn pass_extractor_captures_unfired_and_fired_sweeps_and_filters_occluded() {
        // 1. Unfired sweep across unoccluded enemy
        let (ep_unfired, shots_none) = synthetic_episode(1200.0, 0.6, None);
        let p_unfired = extract_shooter_passes(
            111,
            &ShooterData { shots: vec![], episodes: vec![ep_unfired] },
            DEFAULT_K,
            &shots_none.iter().collect::<Vec<_>>(),
            false,
        );
        assert_eq!(p_unfired.len(), 1);
        assert_eq!(p_unfired[0].features[18], 0.0); // fired == 0
        assert!(p_unfired[0].features[24] < 0.1); // min_r ~ 0
        assert_eq!(p_unfired[0].features[34], 1.0); // pass_through == 1

        // 2. Fired sweep: triggerbot shoots right on tick 0 after entering 1.8 radii (tick 97 with step 0.55 => r=1.65 <= 1.8, tick 96 => r=2.2 > 1.8)
        let (ep_fired, shots_fire) = synthetic_episode(1200.0, 0.55, Some(97));
        let p_fired = extract_shooter_passes(
            111,
            &ShooterData { shots: vec![], episodes: vec![ep_fired] },
            DEFAULT_K,
            &shots_fire.iter().collect::<Vec<_>>(),
            false,
        );
        assert_eq!(p_fired.len(), 1);
        assert_eq!(p_fired[0].features[18], 1.0); // fired == 1
        assert_eq!(p_fired[0].features[20], 1.0); // headshot == 1
        assert_eq!(p_fired[0].features[21], 0.0); // tau_18 == 0
        assert_eq!(p_fired[0].features[34], 1.0); // pass_through == 1

        // 3. Occluded enemy behind wall (dot stopped at 500 HU << 1000 - 48 HU)
        let (ep_occ, shots_none2) = synthetic_episode(500.0, 0.6, None);
        let p_occ = extract_shooter_passes(
            111,
            &ShooterData { shots: vec![], episodes: vec![ep_occ] },
            DEFAULT_K,
            &shots_none2.iter().collect::<Vec<_>>(),
            false,
        );
        assert!(p_occ.is_empty(), "occluded wall-blocked sweep must not produce a pass");

        // 4. Without the training data only passes with a shot are kept, and those are the same
        for (shot, expected) in [(None, 0), (Some(97), 1), (Some(140), 0)] {
            let (ep, shots) = synthetic_episode(1200.0, 0.55, shot);
            let data = ShooterData { shots: vec![], episodes: vec![ep] };
            let passes = extract_shooter_passes(111, &data, DEFAULT_K, &shots.iter().collect::<Vec<_>>(), true);
            assert_eq!(passes.len(), expected);
            if let Some(pass) = passes.first() {
                let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
                assert!(pass.features.iter().zip(&p_fired[0].features).all(same));
            }
        }
    }

    /// A generator for random input, no need for a crate
    fn random(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / (1u64 << 24) as f32
    }

    #[test]
    fn near_filter_never_rejects_a_head_near_the_crosshair() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let (mut near, mut rejected) = (0, 0);
        for i in 0..2_000_000 {
            let mut r = || random(&mut seed);
            let eye = [r() * 8000.0 - 4000.0, r() * 8000.0 - 4000.0, r() * 2000.0 - 1000.0];
            let distance = 40.0 + r() * r() * 8000.0;
            // also steep ones, and headings around the jump at +-180 degrees
            let pitch: f32 = (r() - 0.5) * if i % 3 == 0 { 178.0 } else { 60.0 };
            let yaw: f32 = if i % 5 == 0 { 179.0 + 2.0 * r() } else { 360.0 * r() };
            let spread = if i % 2 == 0 { 60.0 } else { 12.0 };
            let radius = (HEAD_RADIUS / distance).atan().to_degrees();
            let (head_yaw, head_pitch) = (yaw.to_radians(), pitch.to_radians());
            let head = [
                eye[0] + distance * head_pitch.cos() * head_yaw.cos(),
                eye[1] + distance * head_pitch.cos() * head_yaw.sin(),
                eye[2] - distance * head_pitch.sin(),
            ];
            let aim_yaw = (yaw + (r() - 0.5) * spread * radius / pitch.to_radians().cos().max(0.02)).to_radians();
            let aim_pitch = (pitch + (r() - 0.5) * spread * radius).to_radians();
            let dot_dist = 32.0 + r() * 6000.0;
            let dot = [
                eye[0] + dot_dist * aim_pitch.cos() * aim_yaw.cos(),
                eye[1] + dot_dist * aim_pitch.cos() * aim_yaw.sin(),
                eye[2] - dot_dist * aim_pitch.sin(),
            ];
            let (yaw, pitch) = dir_angles(eye, dot);
            let d = dist(eye, dot);
            let dir = [0, 1, 2].map(|i| (dot[i] - eye[i]) / d);
            let exact = Aimed::new(eye, yaw, pitch, head).rel.len();
            let filter = may_be_near(eye, dir, head);
            near += u32::from(exact <= PASS_PROBE_RADII);
            rejected += u32::from(!filter);
            assert!(filter || exact > PASS_PROBE_RADII, "{eye:?} {dot:?} {head:?}: {exact}");
        }
        assert!(near > 100_000 && rejected > 100_000, "{near} {rejected}");
    }

    #[test]
    fn history_lookups_with_skipped_repeated_and_earlier_ticks() {
        let mut history = History::default();
        let mut players = vec![Player { in_pvs: true, state: PlayerState::Alive, ..Player::default() }];
        assert!(!history.begin(5000));
        history.add_players(&players);
        assert!(history.begin(10)); // the demo starts after the signon packets
        history.add_players(&players);
        let mut ticks = vec![10];
        for i in 0..400u32 {
            let tick = ticks.last().unwrap() + if i % 37 == 0 { 9 } else { 1 };
            history.begin(tick);
            players[0].position.x = tick as f32;
            if i == 300 {
                history.add_players(&players);
                players.push(players[0].clone());
                assert!(!history.begin(tick)); // the same tick again
            }
            history.add_players(&players);
            ticks.push(tick);
        }
        let kept = &ticks[ticks.len() - HISTORY_TICKS..];
        for tick in 0..ticks.last().unwrap() + 3 {
            let expected = kept.iter().find(|&&t| t >= tick);
            let n = history.lower_bound(tick);
            assert_eq!((n < history.end).then(|| history.moment(n).tick), expected.copied());
            assert_eq!(history.at(0, tick).map(|n| history.snap(n, 0).pos[0] as u32), kept.contains(&tick).then_some(tick));
            assert_eq!(history.at(1, tick).is_some(), kept.contains(&tick) && tick >= ticks[301]);
        }
    }
}
