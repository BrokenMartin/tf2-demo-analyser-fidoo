//! Learned low FOV hitscan silent aim detection on spectated players' eye angles. See docs/ml_silent_aim.md.
//!
//! A silent aimbot writes the aim into the one usercmd that fires (Amalgam `AimbotHitscan.cpp`, AimType Silent:
//! `pCmd->viewangles = vAngles` only when `G::Attacking == 1`) and the next usercmd carries the player's own view
//! again. In the networked eye angles a shot's update leaves the mouse path for one update and comes back (A -> B -> C).
//! With backtrack the shot also sets `tick_count` to an older record, so B points at where the victim was then.
//!
//! Every bullet of a spectated player is measured against the mouse path; a bullet that hurt an enemy is also measured
//! against the victim at every lag compensation rewind: how close is B to the victim, and could the path without B have
//! hit at all. Lag, batched usercmds and jitter are not excused by rules. They are features of the shot (update gaps,
//! the player's own impulses before the shot), and the player's impulses on shots are compared with their impulses on
//! ordinary updates. A shot model scores the suspicious hits, a player model scores the demo.
//!
//! `examples/dump_ml_silent_aim_features.rs` dumps the same features for training.

use std::collections::VecDeque;
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::packetentities::EntityId;
use tf_demo_parser::demo::message::{GameEventMessage, Message};
use tf_demo_parser::demo::parser::analyser::Class;
use tf_demo_parser::demo::sendprop::SendPropIdentifier;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{
    wrap_360, BoosterJson, ClassMap, Compare, FastPlayer, Forest, Memo, PerPlayer, PropInterest, PropPattern, TempFrame, NO_PID,
};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::resolve_recorder_sid;

const FIRE_BULLETS: &str = "CTEFireBullets";
const BULLETS_PLAYER: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_iPlayer");
const BULLETS_WEAPON: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_iWeaponID");
const PROPS: &[PropPattern] = &[PropPattern::Id(BULLETS_PLAYER), PropPattern::Id(BULLETS_WEAPON)];

/// Same exclusions as fidoo/plain_aimbot, keeping only weapons without spread
fn is_precise(name: &str) -> bool {
    let lw = name.to_lowercase();
    if lw.contains("huntsman") || lw.contains("fortified compound") || lw.contains("smg") || lw.contains("carbine") {
        return false;
    }
    [
        "sniper rifle", "machina", "hitman", "bazaar", "classic", "sydney", "awper", "shooting star", "ap-sap",
        "revolver", "ambassador", "enforcer", "diamondback", "l'etranger", "big kill",
    ]
    .iter()
    .any(|w| lw.contains(w))
}

/// Largest rewind tried, in ticks (sv_maxunlag 1 s plus a little)
pub const MAX_LAG: usize = 70;
/// Rewinds considered for the typical rewind
const LAGS: usize = 61;
/// Attacker updates used around a shot
const PRE_TICKS: u32 = 40;
const POST_TICKS: u32 = 14;
const HISTORY_TICKS: u32 = MAX_LAG as u32 + PRE_TICKS + POST_TICKS + 12;
/// The visible flick can be off the bullet tick by this many ticks (docs/ml_sniperaim.md 7.4)
const OFFSET_TICKS: i64 = 2;
/// Largest gap (sim ticks) between updates that still counts as one mouse path
const MAX_GAP: i64 = 8;
const MAX_VICTIM_GAP: i64 = 4;
/// Hurt events arrive up to 8 ticks after the bullet, or just before it in the same tick
const HURT_AFTER: u32 = 8;
const HURT_BEFORE: u32 = 1;
/// Hits of one attacker closer than this are scored once (sprays)
const MIN_HIT_SPACING: u32 = 8;
const MIN_SINCE_SPAWN: u32 = 60;
const MIN_DISTANCE: f64 = 50.0;
/// Only hits with an impulse of at least this many degrees are scored by the shot model (one yaw step is 0.35)
pub const CANDIDATE_IMPULSE: f32 = 0.3;
/// Impulses above this are not low FOV, but a large silent flick is still a silent flick: kept, capped
const MAX_ANGLE: f32 = 60.0;
const MIN_NOISE: f32 = 0.35;
const MAX_RATIO: f32 = 50.0;
const BODY_HALF_WIDTH: f64 = 24.0;
const BODY_BOTTOM: f64 = 5.0;
const BODY_TOP_STANDING: f64 = 80.0;
const BODY_TOP_DUCKING: f64 = 60.0;
/// Networked eye angle precision (degrees) added to the target's size
const EYE_TOLERANCE: f64 = 0.35;
const NEAR: i64 = 2;
const TF_DMG_CUSTOM_BURNING: u16 = 3;
const TF_DMG_CUSTOM_BLEEDING: u16 = 34;
/// Impulse levels of the per-player counters (degrees)
const LEVELS: [f32; 3] = [0.7, 1.5, 3.0];
/// Added to the rates in the shot / ordinary update ratio
const RATE_FLOOR: f32 = 0.005;
/// Lowest ordinary update rate assumed in the binomial scores
const BASE_FLOOR: f32 = 0.002;
const MAX_BINOM: f64 = 300.0;

static MODEL: OnceLock<Option<Model>> = OnceLock::new();

/// Per-hit features. p0..p4 are consecutive updates, p2 the update with the largest impulse near the bullet.
pub const SHOT_FEATURES: [&str; 66] = [
    "impulse", "impulse0", "offset", "out", "back", "span", "exact_ret", "back_cos", "in_cos", "dev_lin", "seg",
    "pred_pre", "pred_post", "detour", "noise_med", "noise_p90", "noise_max", "ratio", "near_count", "v_pre", "v_post",
    "still_pre", "still_post", "gap_pre", "gap_post", "gap_med", "gap_max", "yaw_share", "pitch", "family", "precise",
    "on_ground", "ducking", "has_target", "headshot", "dist", "ang_size", "err_b", "err_b_hu", "k_b", "err_a_kb",
    "err_c_kb", "gain_a", "gain_c", "path_err", "path_hu", "gain_path", "dir_cos", "head_hu", "n_ok", "v_target",
    "k_off", "err_b_k0", "err_a_k0", "err_c_k0", "gain_k0", "near_ok", "path_near_ok", "k0", "path_kb", "b_off", "a_off",
    "c_off", "path_off", "gain_rel", "held",
];
const IDX_IMPULSE: usize = 0;
const IDX_OFFSET: usize = 2;
const IDX_OUT: usize = 3;
const IDX_BACK: usize = 4;
const IDX_SPAN: usize = 5;
const IDX_RATIO: usize = 17;
const IDX_GAP_MED: usize = 25;
const IDX_DIST: usize = 35;
const IDX_ERR_B_HU: usize = 38;
const IDX_K_B: usize = 39;
const IDX_PATH_HU: usize = 45;
const IDX_K_OFF: usize = 51;
const IDX_ERR_B_K0: usize = 52;
const IDX_ERR_A_K0: usize = 53;
const IDX_ERR_C_K0: usize = 54;
const IDX_GAIN_K0: usize = 55;
const IDX_NEAR_OK: usize = 56;
const IDX_PATH_NEAR_OK: usize = 57;
const IDX_K0: usize = 58;
const IDX_B_OFF: usize = 60;
const IDX_HELD: usize = 65;

/// Player features, see `unit_features`. scripts/ml_silent_aim_train.py has a copy (`unit_row`).
pub const UNIT_FEATURES: [&str; 39] = [
    "n_hits", "n_shots", "n_cand", "cand_share", "k3", "k5", "k7", "k9", "s5", "s9", "top1", "top2", "top3", "top5",
    "sum_log", "sum_p", "h07", "h15", "h30", "m07", "m15", "m30", "b07", "b15", "b30", "ex07", "ex15", "ex30", "gap_med",
    "imp_med_k5", "k_need", "s_need", "k_bt", "s_bt", "k_exact", "ratio_p90", "bs07", "bs15", "bs30",
];

pub fn unit_feature_names() -> Vec<String> {
    UNIT_FEATURES.iter().map(|s| s.to_string()).collect()
}

fn shot_feature_names() -> Vec<String> {
    SHOT_FEATURES.iter().map(|s| s.to_string()).collect()
}
#[derive(Deserialize)]
struct ModelJson {
    unit: BoosterJson,
    shot: BoosterJson,
}

struct Model {
    unit: Forest,
    shot: Forest,
}

fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            let model: ModelJson = serde_json::from_str(include_str!("../../../assets/ml_silent_aim_model.json")).ok()?;
            if model.unit.features != unit_feature_names() || model.shot.features != shot_feature_names() {
                return None;
            }
            Some(Model {
                unit: Forest::new(&model.unit.trees, UNIT_FEATURES.len(), Compare::F64)?,
                shot: Forest::new(&model.shot.trees, SHOT_FEATURES.len(), Compare::F64)?,
            })
        })
        .as_ref()
}

/// `Update::scale`
fn scale_of(pitch: f32) -> f32 {
    pitch.to_radians().cos()
}

/// One update of a player: a new simulation tick or a view change
#[derive(Clone, Copy, Debug)]
struct Update {
    tick: u32,
    sim: i64,
    yaw: f32,
    pitch: f32,
    /// Cosine of the pitch: yaw degrees to arc length, see `rel`
    scale: f32,
    pos: [f32; 3],
    class: Class,
    ducking: bool,
    on_ground: bool,
}

impl Update {
    fn eye_height(&self) -> f32 {
        if self.ducking {
            return 45.0;
        }
        match self.class {
            Class::Scout => 65.0,
            Class::Sniper | Class::Medic | Class::Heavy | Class::Spy => 75.0,
            _ => 68.0,
        }
    }

    fn head_height(&self) -> f32 {
        if self.ducking {
            return 48.0;
        }
        match self.class {
            Class::Heavy => 76.0,
            Class::Sniper => 74.0,
            Class::Medic => 73.0,
            Class::Spy => 72.0,
            Class::Pyro => 67.0,
            Class::Engineer => 66.0,
            _ => 68.0,
        }
    }

    fn same_view(&self, other: &Update) -> bool {
        self.yaw == other.yaw && self.pitch == other.pitch
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingShot {
    tick: u32,
    pid: u16,
    player: u64,
    /// `FastPlayer::weapon`
    weapon: u16,
    family: u8,
}

#[derive(Clone, Copy, Debug)]
struct Hurt {
    tick: u32,
    victim_pid: u16,
    victim: u64,
    headshot: bool,
}

/// One scored hit
#[derive(Clone, Debug)]
pub struct ShotRecord {
    pub tick: u32,
    pub shooter: u64,
    pub victim: u64,
    pub weapon: String,
    pub features: [f32; SHOT_FEATURES.len()],
    pub score: f32,
    shooter_pid: u16,
    rewinds: Option<Box<Rewinds>>,
}

/// Per-player counters of the demo: impulses on the bullet update of hits and misses and on ordinary updates
#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub shots: u32,
    pub hits: u32,
    pub misses: u32,
    pub base: u32,
    pub hit_levels: [u32; 3],
    pub miss_levels: [u32; 3],
    pub base_levels: [u32; 3],
}

#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub player: u64,
    pub k0: usize,
    pub features: Vec<f32>,
    pub score: f32,
}

/// `(a + 180.0).rem_euclid(360.0) - 180.0`, without the C runtime for differences of networked angles
#[inline(always)]
fn wrap180(a: f32) -> f32 {
    let x = a + 180.0;
    // Exact: x / 2 <= 360 <= 2 * x
    (if (360.0..720.0).contains(&x) { x - 360.0 } else { wrap_360(x) }) - 180.0
}

/// `to` relative to `from` in mouse space: wrapped yaw scaled to arc length at the pitch of `from`, and pitch
#[inline(always)]
fn rel(from: &Update, to: &Update) -> (f32, f32) {
    (wrap180(to.yaw - from.yaw) * from.scale, to.pitch - from.pitch)
}

#[inline(always)]
fn hypot(a: (f32, f32)) -> f32 {
    // The pitch often stays the same
    if a.1 == 0.0 {
        a.0.abs()
    } else if a.0 == 0.0 {
        a.1.abs()
    } else {
        a.0.hypot(a.1)
    }
}

/// Square of `hypot` up to rounding, for comparisons with a margin
#[inline(always)]
fn square(a: (f32, f32)) -> f32 {
    a.0 * a.0 + a.1 * a.1
}

/// More than the relative rounding errors of `square`
const SQUARE_MARGIN: f32 = 1e-4;

fn cos2(a: (f32, f32), b: (f32, f32)) -> f32 {
    let (la, lb) = (hypot(a), hypot(b));
    if la < 1e-3 || lb < 1e-3 {
        return f32::NAN;
    }
    (a.0 * b.0 + a.1 * b.1) / (la * lb)
}

/// Vector from the closest point of the segment a-b to the origin
#[inline(always)]
fn segment_to_origin(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    let ab = (b.0 - a.0, b.1 - a.1);
    let l2 = ab.0 * ab.0 + ab.1 * ab.1;
    let t = if l2 > 0.0 { (((0.0 - a.0) * ab.0 + (0.0 - a.1) * ab.1) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (0.0 - a.0 - ab.0 * t, 0.0 - a.1 - ab.1 * t)
}

#[inline(always)]
fn gap_of(a: &Update, b: &Update) -> i64 {
    let sim = b.sim - a.sim;
    if (1..=200).contains(&sim) {
        sim
    } else {
        i64::from(b.tick.saturating_sub(a.tick)).max(1)
    }
}

/// The out-and-back measurement of an update
#[derive(Clone, Copy, Debug)]
struct Triangle {
    out: f32,
    back: f32,
    span: f32,
    exact_ret: bool,
    back_cos: f32,
    in_cos: f32,
    dev_lin: f32,
    seg: f32,
    pred_pre: f32,
    pred_post: f32,
    still_pre: f32,
    still_post: f32,
    v_pre: f32,
    v_post: f32,
    yaw_share: f32,
}

/// Mouse path around an update p2: p0, p1 before it, p3, p4 after it, relative to p2
#[derive(Clone, Copy, Debug)]
struct Path {
    p1: (f32, f32),
    p3: (f32, f32),
    /// With the gap to p1 and p3, when close enough
    p0: Option<((f32, f32), i64)>,
    p4: Option<((f32, f32), i64)>,
    gap_pre: i64,
    gap_post: i64,
}

impl Path {
    /// `None` when p2 has no neighbour close enough.
    #[inline(always)]
    fn new(u0: Option<&Update>, u1: &Update, u2: &Update, u3: &Update, u4: Option<&Update>) -> Option<Self> {
        let (gap_pre, gap_post) = (gap_of(u1, u2), gap_of(u2, u3));
        if gap_pre > MAX_GAP || gap_post > MAX_GAP {
            return None;
        }
        Some(Path {
            p1: rel(u2, u1),
            p3: rel(u2, u3),
            p0: u0.map(|u0| (rel(u2, u0), gap_of(u0, u1))).filter(|(_, gap)| *gap <= MAX_GAP),
            p4: u4.map(|u4| (rel(u2, u4), gap_of(u3, u4))).filter(|(_, gap)| *gap <= MAX_GAP),
            gap_pre,
            gap_post,
        })
    }

    /// The motion before p1 extrapolated to p2, and its speed
    #[inline(always)]
    fn before(&self) -> Option<((f32, f32), (f32, f32))> {
        self.p0.map(|(p0, g)| {
            let v = ((self.p1.0 - p0.0) / g as f32, (self.p1.1 - p0.1) / g as f32);
            ((self.p1.0 + v.0 * self.gap_pre as f32, self.p1.1 + v.1 * self.gap_pre as f32), v)
        })
    }

    /// The motion after p3 extrapolated back to p2, and its speed
    #[inline(always)]
    fn after(&self) -> Option<((f32, f32), (f32, f32))> {
        self.p4.map(|(p4, g)| {
            let v = ((p4.0 - self.p3.0) / g as f32, (p4.1 - self.p3.1) / g as f32);
            ((self.p3.0 - v.0 * self.gap_post as f32, self.p3.1 - v.1 * self.gap_post as f32), v)
        })
    }

    /// The impulse is the distance of p2 from every smooth explanation of the mouse path: the segment p1-p3, the motion
    /// before and after extrapolated, and the two legs (an aim that did not leave, or stays).
    #[inline(always)]
    fn impulse(&self) -> f32 {
        const NONE: (f32, f32) = (f32::INFINITY, 0.0);
        let distances = [
            self.p1,
            self.p3,
            segment_to_origin(self.p1, self.p3),
            self.before().map_or(NONE, |(at, _)| at),
            self.after().map_or(NONE, |(at, _)| at),
        ];
        // The smallest distance, only measuring the ones that can be it
        let squares = distances.map(square);
        let limit = squares.iter().copied().fold(f32::INFINITY, f32::min) * (1.0 + SQUARE_MARGIN);
        distances
            .iter()
            .zip(squares)
            .filter(|(_, square)| *square <= limit)
            .fold(f32::INFINITY, |smallest, (&distance, _)| smallest.min(hypot(distance)))
    }

    /// `u1` and `u3` are the updates of p1 and p3.
    fn measure(&self, u1: &Update, u3: &Update) -> Triangle {
        let (p1, p3) = (self.p1, self.p3);
        let (out, back) = (hypot(p1), hypot(p3));
        let t = self.gap_pre as f32 / (self.gap_pre + self.gap_post) as f32;
        let (pred_pre, still_pre, in_cos, v_pre) = match (self.before(), self.p0) {
            (Some((at, v)), Some((p0, _))) => {
                let step = (p1.0 - p0.0, p1.1 - p0.1);
                (hypot(at), hypot(step), cos2(step, (-p1.0, -p1.1)), hypot(v))
            }
            _ => (f32::NAN, f32::NAN, f32::NAN, f32::NAN),
        };
        let (pred_post, still_post, v_post) = match (self.after(), self.p4) {
            (Some((at, v)), Some((p4, _))) => (hypot(at), hypot((p4.0 - p3.0, p4.1 - p3.1)), hypot(v)),
            _ => (f32::NAN, f32::NAN, f32::NAN),
        };
        Triangle {
            out,
            back,
            span: hypot((p3.0 - p1.0, p3.1 - p1.1)),
            exact_ret: u1.same_view(u3),
            back_cos: cos2((-p1.0, -p1.1), p3),
            in_cos,
            dev_lin: hypot((p1.0 + (p3.0 - p1.0) * t, p1.1 + (p3.1 - p1.1) * t)),
            seg: hypot(segment_to_origin(p1, p3)),
            pred_pre,
            pred_post,
            still_pre,
            still_post,
            v_pre,
            v_post,
            yaw_share: if out > 1e-3 { p1.0.abs() / out } else { f32::NAN },
        }
    }
}

/// A held flick (the aim lands one update before the bullet and stays through it, e.g. the minigun) is two updates off
/// the path; the two must be this close to each other, as a share of the out-and-back
const HOLD_SHARE: f32 = 0.25;
/// and the whole excursion (update before the hold to the one after) at most this many sim ticks. Slower held
/// out-and-backs of 3-8 deg are ordinary close range tracking (scattergun, shotgun: 33% marked at any span, 80% at <= 4;
/// one-update flicks are 83% marked, median span 3)
const HOLD_MAX_SPAN: i64 = 4;

#[derive(Clone, Copy, Debug)]
struct Excursion {
    impulse: f32,
    path: Path,
    /// The other update of a held flick
    held: Option<usize>,
}

impl Excursion {
    /// The updates before and after the excursion of update `i`
    fn neighbours<'a>(&self, u: &'a [Update], i: usize) -> (&'a Update, &'a Update) {
        match self.held {
            Some(j) if j < i => (&u[i - 2], &u[i + 1]),
            Some(_) => (&u[i - 1], &u[i + 2]),
            None => (&u[i - 1], &u[i + 1]),
        }
    }
}

/// The out-and-back of update `i`: a one-update flick, or a held flick with the other held update `j` left out, so it is
/// measured from the update before the hold to the one after. The larger impulse wins; `held` is `j` for a held flick.
fn excursion(u: &[Update], i: usize) -> Option<Excursion> {
    let before = |n: usize| i.checked_sub(n).and_then(|index| u.get(index));
    let after = |n: usize| u.get(i + n);
    let update = u.get(i)?;
    let mut best: Option<Excursion> = None;
    if let (Some(u1), Some(u3)) = (before(1), after(1)) {
        best = Path::new(before(2), u1, update, u3, after(2)).map(|path| Excursion { impulse: path.impulse(), path, held: None });
    }
    let mut held = |j: usize, path: Option<Path>| {
        let Some(path) = path.filter(|path| path.gap_pre + path.gap_post <= HOLD_MAX_SPAN) else { return };
        // The impulse is at most the shorter leg
        let hold = rel(update, &u[j]);
        let shorter = square(path.p1).min(square(path.p3));
        if square(hold) > HOLD_SHARE * HOLD_SHARE * (1.0 + SQUARE_MARGIN) * shorter {
            return;
        }
        let impulse = path.impulse();
        if best.is_none_or(|best| impulse > best.impulse) && hypot(hold) <= HOLD_SHARE * impulse {
            best = Some(Excursion { impulse, path, held: Some(j) });
        }
    };
    if let (Some(u1), Some(u3)) = (before(2), after(1)) {
        held(i - 1, Path::new(before(3), u1, update, u3, after(2)));
    }
    if let (Some(u1), Some(u3)) = (before(1), after(2)) {
        held(i + 1, Path::new(before(2), u1, update, u3, after(3)));
    }
    best
}

fn impulse_of(u: &[Update], i: usize) -> f32 {
    excursion(u, i).map_or(0.0, |e| e.impulse)
}

/// The impulse of update `i` for a comparison with `LEVELS`: 0 when it is certainly below the lowest one, which is the
/// case for nearly all updates. `None` when it has no excursion.
#[inline(always)]
fn level_impulse(u: &[Update], i: usize) -> Option<f32> {
    if i >= 1 && i + 1 < u.len() && below_levels(u, i) {
        return Some(0.0);
    }
    excursion(u, i).map(|e| e.impulse)
}

/// Update `i` has an excursion (its neighbours are close enough), and the impulse is below `LEVELS[0]`.
#[inline(always)]
fn below_levels(u: &[Update], i: usize) -> bool {
    const LIMIT: f32 = LEVELS[0] * LEVELS[0] * (1.0 - SQUARE_MARGIN);
    const HOLD: f32 = HOLD_SHARE * HOLD_SHARE * (1.0 + SQUARE_MARGIN);
    let update = &u[i];
    if gap_of(&u[i - 1], update) > MAX_GAP || gap_of(update, &u[i + 1]) > MAX_GAP {
        return false;
    }
    let (p1, p3) = (rel(update, &u[i - 1]), rel(update, &u[i + 1]));
    let (out, back) = (square(p1), square(p3));
    // No impulse is larger than one of its legs. The held flicks have one of these two legs each.
    if out < LIMIT && back < LIMIT {
        return true;
    }
    let far = |index: usize| u.get(index).is_some_and(|other| !(square(rel(update, other)) < LIMIT));
    // Together with the update before: that one has to be close, and the one before it far away
    let held_before = !(back < LIMIT) && !(out > HOLD * back) && i >= 2 && far(i - 2);
    let held_after = !(out < LIMIT) && !(back > HOLD * out) && far(i + 2);
    !held_before && !held_after && (out < LIMIT || back < LIMIT || square(segment_to_origin(p1, p3)) < LIMIT)
}

type V3 = [f64; 3];

fn norm(a: V3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Angle between two vectors in degrees, precise for tiny angles
fn angle_between(a: V3, b: V3) -> f64 {
    let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    norm(c).atan2(d).to_degrees()
}

fn view_dir(yaw: f32, pitch: f32) -> V3 {
    let (y, p) = (f64::from(yaw).to_radians(), f64::from(pitch).to_radians());
    [p.cos() * y.cos(), p.cos() * y.sin(), -p.sin()]
}

fn eye_of(a: &Update) -> V3 {
    [f64::from(a.pos[0]), f64::from(a.pos[1]), f64::from(a.pos[2] + a.eye_height())]
}

/// Where the victim was at some rewind
#[derive(Clone, Copy, Debug)]
struct Sample {
    pos: [f32; 3],
    ducking: bool,
}

/// A line of sight
#[derive(Clone, Copy, Debug)]
struct View {
    eye: V3,
    d: V3,
    dxy: f64,
}

impl View {
    fn new(eye: V3, yaw: f32, pitch: f32) -> Self {
        let d = view_dir(yaw, pitch);
        View { eye, d, dxy: d[0].hypot(d[1]).max(1e-6) }
    }

    /// Point of the body column of `v` closest to the view height along the ray, relative to the eye
    #[inline(always)]
    fn column_point_at(&self, v: &Sample, distance: impl Fn(f64, f64) -> f64) -> V3 {
        let eye = self.eye;
        let vpos = v.pos.map(f64::from);
        let top = if v.ducking { BODY_TOP_DUCKING } else { BODY_TOP_STANDING };
        let rel = [vpos[0] - eye[0], vpos[1] - eye[1]];
        let dh = distance(rel[0], rel[1]);
        let aim_z = eye[2] + self.d[2] / self.dxy * dh;
        let tz = aim_z.clamp(vpos[2] + BODY_BOTTOM, vpos[2] + top);
        [rel[0], rel[1], tz - eye[2]]
    }

    fn column_point(&self, v: &Sample) -> V3 {
        self.column_point_at(v, f64::hypot)
    }

    /// Error (degrees) from the view to the body column of the victim
    fn error(&self, v: &Sample) -> f32 {
        angle_between(self.d, self.column_point(v)) as f32
    }

    /// A number that grows with the error, without calls into the C runtime: the squared sine of the angle up to 90
    /// degrees, then 2 minus that. Compare with a margin, see `KEY_MARGIN`.
    #[inline(always)]
    fn key(&self, v: &Sample) -> f64 {
        let (a, b) = (self.d, self.column_point_at(v, |x, y| (x * x + y * y).sqrt()));
        let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let sine = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) / (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > 0.0 {
            sine
        } else {
            2.0 - sine
        }
    }
}

/// Relative difference of two keys whose errors can be the same f32
const KEY_MARGIN: f64 = 1e-6;
/// Near 90 degrees the squared sine hardly changes, so keys above this decide nothing
const KEY_MAX: f64 = 0.97;

/// Errors with a key above this are larger than the one with the key `smallest`.
fn key_limit(smallest: f64) -> f64 {
    if smallest < KEY_MAX {
        smallest * (1.0 + KEY_MARGIN) + 1e-20
    } else {
        f64::INFINITY
    }
}

/// `error(v) <= tolerance` for small tolerances (degrees)
struct Tolerance {
    degrees: f32,
    inside: f64,
    outside: f64,
}

impl Tolerance {
    fn new(degrees: f32) -> Self {
        let sine = f64::from(degrees).to_radians().sin();
        Tolerance { degrees, inside: sine * sine * (1.0 - KEY_MARGIN), outside: sine * sine * (1.0 + KEY_MARGIN) }
    }

    #[inline(always)]
    fn contains(&self, key: f64, view: &View, v: &Sample) -> bool {
        if key < self.inside {
            true
        } else if key > self.outside {
            false
        } else {
            view.error(v) <= self.degrees
        }
    }
}

const NO_SAMPLE: u8 = u8::MAX;

/// A hit at every rewind of the bullet tick: where the victim was, and the views that are compared with it
#[derive(Clone, Debug)]
struct Rewinds {
    /// Different places in the order of the rewinds. A victim that stands still has one.
    samples: Vec<Sample>,
    /// Index in `samples` by rewind (ticks), `NO_SAMPLE` where the victim wasn't sampled
    of_lag: [u8; MAX_LAG + 1],
    /// The flick, the update before it and the one after
    b: View,
    a: View,
    c: View,
    /// The mouse path without the excursion: `a` and the chord between the updates around it
    path: [View; 5],
    ang_size: f32,
    /// Bits of the rewinds (below `LAGS`) at which the flick is on target
    on_target: u64,
}

impl Rewinds {
    fn sample(&self, lag: usize) -> Option<&Sample> {
        self.of_lag.get(lag).and_then(|&index| self.samples.get(usize::from(index)))
    }

    fn error(&self, view: &View, lag: usize) -> f32 {
        self.sample(lag).map_or(f32::NAN, |v| view.error(v))
    }

    /// Smallest error of the mouse path at these rewinds, infinite when the victim wasn't sampled at any
    fn path_error(&self, lags: std::ops::RangeInclusive<usize>) -> f32 {
        let mut indices = lags.filter_map(|lag| self.of_lag.get(lag)).filter(|&&index| index != NO_SAMPLE);
        let Some(&first) = indices.next() else { return f32::INFINITY };
        let last = indices.last().copied().unwrap_or(first);
        smallest_error(&self.path, &self.samples[usize::from(first)..=usize::from(last)])
    }
}

fn smallest_error(views: &[View], samples: &[Sample]) -> f32 {
    let mut keys = [[0.0f64; MAX_LAG + 1]; 5];
    let mut smallest = f64::INFINITY;
    for (view, keys) in views.iter().zip(&mut keys) {
        for (v, key) in samples.iter().zip(keys.iter_mut()) {
            *key = view.key(v);
            smallest = smallest.min(*key);
        }
    }
    let limit = key_limit(smallest);
    let mut error = f32::INFINITY;
    for (view, keys) in views.iter().zip(&keys) {
        for (v, key) in samples.iter().zip(keys) {
            if !(*key > limit) {
                error = error.min(view.error(v));
            }
        }
    }
    error
}

/// The victim's places at every rewind of the bullet tick, and the index in `vic` of the first update at every place
fn victim_at(vic: &[Update], tick: u32) -> (Vec<Sample>, [u8; MAX_LAG + 1], Vec<usize>) {
    let (mut samples, mut first): (Vec<Sample>, Vec<usize>) = (Vec::with_capacity(MAX_LAG + 1), Vec::with_capacity(MAX_LAG + 1));
    let mut of_lag = [NO_SAMPLE; MAX_LAG + 1];
    let mut end = vic.len();
    for (lag, index) in of_lag.iter_mut().enumerate() {
        let Some(at) = tick.checked_sub(lag as u32) else { break };
        while end > 0 && vic[end - 1].tick > at {
            end -= 1;
        }
        if end == 0 {
            break;
        }
        let v = &vic[end - 1];
        if i64::from(at - v.tick) > MAX_VICTIM_GAP {
            continue;
        }
        let same = samples.last().is_some_and(|s| s.ducking == v.ducking && s.pos.map(f32::to_bits) == v.pos.map(f32::to_bits));
        if !same {
            samples.push(Sample { pos: v.pos, ducking: v.ducking });
            first.push(end - 1);
        }
        *index = samples.len() as u8 - 1;
    }
    (samples, of_lag, first)
}

fn median(values: &mut [f32]) -> f32 {
    quantile(values, 0.5)
}

/// Linear interpolation quantile (numpy's default), NaN when empty
fn quantile(values: &mut [f32], q: f64) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    values.sort_by(f32::total_cmp);
    let pos = q * (values.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    (f64::from(values[lo]) + (f64::from(values[hi]) - f64::from(values[lo])) * (pos - lo as f64)) as f32
}

/// The update with the largest out-and-back near the bullet. `at` is the update at the bullet.
fn shot_update(u: &[Update], at: usize, tick: u32) -> Option<(usize, Excursion)> {
    let mut best = excursion(u, at).map(|e| (at, e));
    let near = |s: &Update| (i64::from(s.tick) - i64::from(tick)).abs() <= OFFSET_TICKS;
    let first = u[..at].iter().rposition(|s| !near(s)).map_or(0, |index| index + 1);
    for i in (first..at).chain(at + 1..u.len()) {
        if !near(&u[i]) {
            // Updates are in the order of their ticks
            if i > at {
                break;
            }
            continue;
        }
        if let Some(e) = excursion(u, i) {
            if e.impulse > best.as_ref().map_or(0.0, |(_, best)| best.impulse) {
                best = Some((i, e));
            }
        }
    }
    best
}

/// A bullet that hurt an enemy
struct Hit<'a> {
    tick: u32,
    /// Updates of the shooter around the bullet, and the one at the bullet
    u: &'a [Update],
    at: usize,
    /// Updates of the victim up to the bullet
    vic: &'a [Update],
    headshot: bool,
    family: u8,
    precise: bool,
}

struct HitFeatures {
    features: [f32; SHOT_FEATURES.len()],
    rewinds: Option<Box<Rewinds>>,
}

impl Hit<'_> {
    /// Rewinds at which the flick is on target when they tell something about the player's typical rewind, and the
    /// features when the impulse makes the hit a candidate.
    fn measure(&self, impulses: &mut Vec<f32>) -> Option<(Option<u64>, Option<HitFeatures>)> {
        let (best, flick) = shot_update(self.u, self.at, self.tick)?;
        let p2 = &self.u[best];
        let candidate = flick.impulse.min(MAX_ANGLE) >= CANDIDATE_IMPULSE;

        let (samples, of_lag, first) = victim_at(self.vic, self.tick);
        let b = View::new(eye_of(p2), p2.yaw, p2.pitch);
        let mut keys = [0.0f64; MAX_LAG + 1];
        for (v, key) in samples.iter().zip(&mut keys) {
            *key = b.key(v);
        }
        let limit = key_limit(keys[..samples.len()].iter().copied().fold(f64::INFINITY, f64::min));
        let mut closest: Option<(usize, f32)> = None;
        for (index, v) in samples.iter().enumerate() {
            if !(keys[index] > limit) {
                let error = b.error(v);
                if closest.is_none_or(|(_, smallest)| error.total_cmp(&smallest).is_lt()) {
                    closest = Some((index, error));
                }
            }
        }
        let closest = closest.map(|(index, err_b)| {
            let target = b.column_point(&samples[index]);
            (index, err_b, target, norm(target))
        });
        let Some((index, err_b, target, dist)) = closest.filter(|(_, _, _, dist)| *dist >= MIN_DISTANCE) else {
            let features = candidate.then(|| HitFeatures { features: self.path_features(best, &flick, impulses), rewinds: None });
            return Some((None, features));
        };

        let ang_size = BODY_HALF_WIDTH.atan2(dist).to_degrees() as f32;
        let tolerance = Tolerance::new(ang_size + EYE_TOLERANCE as f32);
        let mut hits = [false; MAX_LAG + 1];
        for (i, v) in samples.iter().enumerate() {
            hits[i] = tolerance.contains(keys[i], &b, v);
        }
        // Bits of the rewinds at which the flick is on target
        let (mut on_target, mut valid, mut n_ok) = (0u64, 0usize, 0usize);
        for (lag, &sample) in of_lag.iter().enumerate() {
            if sample != NO_SAMPLE {
                let hit = hits[usize::from(sample)];
                n_ok += usize::from(hit);
                if lag < LAGS {
                    valid += 1;
                    on_target |= u64::from(hit) << lag;
                }
            }
        }
        let n = on_target.count_ones() as usize;
        let informative = n > 0 && n * 2 <= valid;
        let mask = informative.then_some(on_target);
        if !candidate {
            return Some((mask, None));
        }

        let mut f = self.path_features(best, &flick, impulses);
        let eye = b.eye;
        let (a, c) = flick.neighbours(self.u, best);
        // the mouse path without the excursion: the chord between the updates around it
        let (dy, dp) = (wrap180(c.yaw - a.yaw), c.pitch - a.pitch);
        let before = View::new(eye_of(a), a.yaw, a.pitch);
        let chord = |n: i32| {
            let t = n as f32 / 4.0;
            View::new(eye, a.yaw + dy * t, a.pitch + dp * t)
        };
        let rewinds = Box::new(Rewinds {
            b,
            a: before,
            c: View::new(eye_of(c), c.yaw, c.pitch),
            path: [before, chord(1), chord(2), chord(3), chord(4)],
            samples,
            of_lag,
            ang_size,
            on_target,
        });
        let k_b = of_lag.iter().position(|&sample| usize::from(sample) == index).unwrap_or(0);
        let path_err = rewinds.path_error(0..=MAX_LAG);
        let (err_a, err_c) = (rewinds.error(&rewinds.a, k_b), rewinds.error(&rewinds.c, k_b));
        let hu = |deg: f32| (f64::from(deg).to_radians().tan() * dist) as f32;
        // flick direction against the direction from A to the victim at that rewind
        let (yaw_t, pitch_t) = (
            target[1].atan2(target[0]).to_degrees() as f32,
            (-target[2]).atan2(target[0].hypot(target[1])).to_degrees() as f32,
        );
        let to_target = (wrap180(yaw_t - a.yaw) * a.scale, pitch_t - a.pitch);
        let v = &self.vic[first[index]];
        let head = [f64::from(v.pos[0]) - eye[0], f64::from(v.pos[1]) - eye[1], f64::from(v.pos[2] + v.head_height()) - eye[2]];
        f[33] = 1.0;
        f[35] = dist as f32;
        f[36] = ang_size;
        f[37] = err_b;
        f[38] = hu(err_b);
        f[39] = k_b as f32;
        f[40] = err_a;
        f[41] = err_c;
        f[42] = err_a - err_b;
        f[43] = err_c - err_b;
        f[44] = path_err;
        f[45] = hu(path_err);
        f[46] = path_err - err_b;
        f[47] = cos2(rel(a, p2), to_target);
        f[48] = (angle_between(b.d, head).to_radians().tan() * norm(head)) as f32;
        f[49] = n_ok as f32;
        f[50] = rewinds.sample(k_b + 2).map_or(f32::NAN, |older| (angle_between(b.column_point(older), target) / 2.0) as f32);
        f[59] = rewinds.path_error(k_b..=k_b);
        Some((mask, Some(HitFeatures { features: f, rewinds: Some(rewinds) })))
    }

    /// Features of the shooter's own mouse path. The rewind-relative ones are NaN until `finish`.
    fn path_features(&self, best: usize, flick: &Excursion, impulses: &mut Vec<f32>) -> [f32; SHOT_FEATURES.len()] {
        let (u, tick) = (self.u, self.tick);
        let cap = |v: f32| v.min(MAX_ANGLE);
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        let p2 = &u[best];
        let (a, c) = flick.neighbours(u, best);
        let tri = flick.path.measure(a, c);
        let impulse0 = impulse_of(u, self.at);

        // the player's own impulses before the bullet, on the same measure, and similar ones close to it
        let noise = impulses;
        noise.clear();
        let similar = 0.5 * flick.impulse.max(0.35);
        let mut near_count = 0;
        for (i, s) in u.iter().enumerate() {
            if s.tick > tick + 8 {
                break;
            }
            let Some(impulse) = excursion(u, i).map(|e| e.impulse) else { continue };
            if s.tick + 3 < tick && s.tick + PRE_TICKS >= tick {
                noise.push(impulse);
            }
            if i != best && Some(i) != flick.held && s.tick + 8 >= tick && impulse >= similar {
                near_count += 1;
            }
        }
        let noise_max = noise.iter().copied().fold(f32::NAN, f32::max);
        let noise_med = median(noise);
        let noise_p90 = quantile(noise, 0.9);
        let gaps = noise;
        gaps.clear();
        gaps.extend(u.windows(2).map(|w| gap_of(&w[0], &w[1]) as f32));
        let gap_max = gaps.iter().copied().fold(0.0, f32::max);
        let gap_med = median(gaps);
        let detour = (tri.out + tri.back) / tri.span.max(MIN_NOISE);

        let mut f = [f32::NAN; SHOT_FEATURES.len()];
        f[..33].copy_from_slice(&[
            cap(flick.impulse),
            cap(impulse0),
            (i64::from(p2.tick) - i64::from(tick)) as f32,
            cap(tri.out),
            cap(tri.back),
            cap(tri.span),
            flag(tri.exact_ret),
            tri.back_cos,
            tri.in_cos,
            cap(tri.dev_lin),
            cap(tri.seg),
            cap(tri.pred_pre),
            cap(tri.pred_post),
            detour.min(20.0),
            noise_med,
            noise_p90,
            noise_max,
            (flick.impulse / noise_p90.max(MIN_NOISE)).min(MAX_RATIO),
            near_count as f32,
            tri.v_pre,
            tri.v_post,
            cap(tri.still_pre),
            cap(tri.still_post),
            flick.path.gap_pre as f32,
            flick.path.gap_post as f32,
            gap_med,
            gap_max,
            tri.yaw_share,
            p2.pitch.abs(),
            f32::from(self.family),
            flag(self.precise),
            flag(p2.on_ground),
            flag(p2.ducking),
        ]);
        f[33] = 0.0;
        f[34] = flag(self.headshot);
        f[IDX_HELD] = flag(flick.held.is_some());
        f
    }
}

fn span(lo: i64, hi: i64) -> u64 {
    let lo = lo.max(0) as u32;
    let hi = hi.min(LAGS as i64 - 1);
    if hi < i64::from(lo) {
        return 0;
    }
    let hi = hi as u32;
    (if hi >= 63 { u64::MAX } else { (1u64 << (hi + 1)) - 1 }) & !((1u64 << lo) - 1)
}

/// The rewind that explains most of a player's informative hits
fn typical_rewind(masks: &[u64]) -> usize {
    let (mut best, mut best_cover) = (0, 0);
    for l in 0..LAGS {
        let near = span(l as i64 - 1, l as i64 + 1);
        let cover = masks.iter().filter(|&&m| m & near != 0).count();
        if cover > best_cover {
            (best, best_cover) = (l, cover);
        }
    }
    best
}

/// Fills the features relative to the player's typical rewind
fn fill_rewind(f: &mut [f32; SHOT_FEATURES.len()], r: &Rewinds, k0: usize) {
    let k = k0 as i64;
    let (b, a, c) = (r.error(&r.b, k0), r.error(&r.a, k0), r.error(&r.c, k0));
    let tolerance = r.ang_size + EYE_TOLERANCE as f32;
    let (first, last) = (k0.saturating_sub(NEAR as usize), (k0 + NEAR as usize).min(MAX_LAG));
    let scored_path = r.path_error(first..=last.min(LAGS - 1));
    let near_path = if last >= LAGS { scored_path.min(r.path_error(LAGS..=last)) } else { scored_path };
    f[IDX_K_OFF] = f[IDX_K_B] - k0 as f32;
    f[IDX_ERR_B_K0] = b;
    f[IDX_ERR_A_K0] = a;
    f[IDX_ERR_C_K0] = c;
    f[IDX_GAIN_K0] = a.min(c) - b;
    f[IDX_NEAR_OK] = if r.on_target & span(k - NEAR, k + NEAR) != 0 { 1.0 } else { 0.0 };
    f[IDX_PATH_NEAR_OK] = if scored_path <= tolerance { 1.0 } else { 0.0 };
    f[IDX_K0] = k0 as f32;
    // in units of the target's size: at long range a small flick is what it takes to get on target
    f[IDX_B_OFF] = b / r.ang_size;
    f[IDX_B_OFF + 1] = a / r.ang_size;
    f[IDX_B_OFF + 2] = c / r.ang_size;
    f[IDX_B_OFF + 3] = near_path / r.ang_size;
    f[IDX_B_OFF + 4] = (a.min(c) - b) / r.ang_size;
}

/// -log10 P(X >= x) for X ~ Binomial(n, p)
fn binom_score(x: u32, n: u32, p: f64) -> f64 {
    if x == 0 || n == 0 {
        return 0.0;
    }
    let (ln_hit, ln_miss) = (p.ln(), (1.0 - p).ln());
    // ln of the binomial coefficient, from the one before. Starts like `Iterator::sum`.
    let mut lc = std::iter::empty::<f64>().sum::<f64>();
    let mut terms = Vec::with_capacity((n - x.min(n)) as usize + 1);
    for i in 0..=n {
        if i >= x {
            terms.push(lc + f64::from(i) * ln_hit + f64::from(n - i) * ln_miss);
        }
        if i < n {
            lc += f64::from(n - i).ln() - f64::from(i + 1).ln();
        }
    }
    let m = terms.iter().cloned().fold(f64::MIN, f64::max);
    let ln_tail = m + terms.iter().map(|t| (t - m).exp()).sum::<f64>().ln();
    (-ln_tail / std::f64::consts::LN_10).clamp(0.0, MAX_BINOM)
}

/// Player features of one player's scored hits and counters; `unit_row` in the training script is a copy
pub fn unit_features(cands: &[&ShotRecord], n: &Counters) -> Vec<f32> {
    let mut p: Vec<f32> = cands.iter().map(|c| c.score).collect();
    p.sort_by(|a, b| b.total_cmp(a));
    let k = |t: f32| p.iter().filter(|v| **v >= t).count() as f32;
    let top = |m: usize| {
        let m = m.min(p.len());
        p[..m].iter().sum::<f32>() / m.max(1) as f32
    };
    let hits = n.hits.max(1) as f32;
    let rate = |c: u32, of: u32| c as f32 / of.max(1) as f32;
    let h: Vec<f32> = n.hit_levels.iter().map(|&c| rate(c, n.hits)).collect();
    let m: Vec<f32> = n.miss_levels.iter().map(|&c| rate(c, n.misses)).collect();
    let b: Vec<f32> = n.base_levels.iter().map(|&c| rate(c, n.base)).collect();
    let ex = |i: usize| (h[i] + RATE_FLOOR) / (b[i] + RATE_FLOOR);
    let col = |i: usize| cands.iter().map(|c| c.features[i]).collect::<Vec<f32>>();
    let mut strong: Vec<f32> = cands.iter().filter(|c| c.score >= 0.5).map(|c| c.features[IDX_IMPULSE]).collect();
    // the excursion hit the victim at the typical rewind and the path without it could not
    let need = cands
        .iter()
        .filter(|c| c.score >= 0.3 && c.features[IDX_ERR_B_HU] <= 24.0 && c.features[IDX_PATH_HU] > 36.0)
        .count() as f32;
    // on target only away from the typical rewind, and not by the path
    let bt = cands
        .iter()
        .filter(|c| c.score >= 0.3 && c.features[IDX_NEAR_OK] == 0.0 && c.features[IDX_PATH_NEAR_OK] == 0.0 && c.features[IDX_K_OFF].abs() >= 3.0)
        .count() as f32;
    let exact = cands.iter().filter(|c| c.score >= 0.3 && c.features[6] == 1.0).count() as f32;
    let sum_log: f64 = p.iter().map(|v| -(1.0 - f64::from(v.min(0.999))).log10()).sum();
    vec![
        n.hits as f32,
        n.shots as f32,
        p.len() as f32,
        p.len() as f32 / hits,
        k(0.3),
        k(0.5),
        k(0.7),
        k(0.9),
        k(0.5) / hits,
        k(0.9) / hits,
        top(1),
        top(2),
        top(3),
        top(5),
        sum_log as f32,
        p.iter().sum(),
        h[0],
        h[1],
        h[2],
        m[0],
        m[1],
        m[2],
        b[0],
        b[1],
        b[2],
        ex(0),
        ex(1),
        ex(2),
        quantile(&mut col(IDX_GAP_MED), 0.5),
        quantile(&mut strong, 0.5),
        need,
        need / hits,
        bt,
        bt / hits,
        exact,
        quantile(&mut col(IDX_RATIO), 0.9),
        binom_score(n.hit_levels[0], n.hits, f64::from(b[0].clamp(BASE_FLOOR, 0.5))) as f32,
        binom_score(n.hit_levels[1], n.hits, f64::from(b[1].clamp(BASE_FLOOR, 0.5))) as f32,
        binom_score(n.hit_levels[2], n.hits, f64::from(b[2].clamp(BASE_FLOOR, 0.5))) as f32,
    ]
}
/// TF_WEAPON ids of CTEFireBullets: 0 sniper rifles; 1 shotguns, scatterguns, pistols, revolvers; 2 minigun and SMGs
fn family_of(weapon_id: i64) -> Option<u8> {
    match weapon_id {
        17 | 77 | 99 => Some(0),
        12..=16 | 41..=43 | 71 | 75 | 76 | 85 => Some(1),
        18 | 19 | 103 => Some(2),
        _ => None,
    }
}

/// The player's SteamID by userid, or the one in the userinfo when the userid has none
#[inline(always)]
fn player_pid(player: &Player, fast: &FastPlayer, state: &CheatAnalyserState) -> Option<u16> {
    let info = player.info.as_ref()?;
    if fast.is_bot {
        return None;
    }
    if let Some(pid) = state.fast.pid_of_userid(u16::from(info.user_id)) {
        if state.fast.sid(pid) != 0 {
            return Some(pid);
        }
    }
    (fast.pid != NO_PID).then_some(fast.pid)
}

/// `helpers::resolve_recorder_sid`, without reading SteamIDs in the usual case
fn resolve_recorder(state: &CheatAnalyserState) -> Option<u16> {
    let sid = match state.local_entity {
        _ if state.is_stv => return None,
        Some(entity) => {
            let index = state.fast.player_index(entity)?;
            state.fast.players.get(index).map(|player| player.sid).filter(|&sid| sid >= 76561197960265728)?
        }
        None => resolve_recorder_sid(state)?,
    };
    Some(state.fast.pid(sid))
}

/// Everything known about a player
#[derive(Default)]
struct Track {
    /// Updates of the last `HISTORY_TICKS`, and older ones that weren't removed yet
    updates: Vec<Update>,
    /// Updates before this one are too old
    start: usize,
    /// Recent bullets
    fires: VecDeque<u32>,
    /// No bullet is later than this
    last_fire: u32,
    hurts: VecDeque<Hurt>,
    /// Bullet of the last scored hit
    last_row: Option<u32>,
    counters: Counters,
    /// Rewind masks of all informative hits
    masks: Vec<u64>,
    /// SteamID of the player, set with the first counted bullet
    sid: u64,
}

impl Track {
    #[inline(always)]
    fn push(&mut self, update: Update) {
        if self.updates.len() == self.updates.capacity() {
            self.make_room();
        }
        self.updates.push(update);
    }

    /// Removes the old updates, and makes room for at least as many as stay. The histories of all players are written
    /// every tick, so they shouldn't be larger than that.
    #[cold]
    fn make_room(&mut self) {
        self.skip_old();
        self.updates.drain(..self.start);
        self.start = 0;
        self.updates.reserve_exact(self.updates.len().max(HISTORY_TICKS as usize));
    }

    fn skip_old(&mut self) {
        let newest = self.updates.last().map_or(0, |u| u.tick);
        while self.updates.get(self.start).is_some_and(|u| u.tick + HISTORY_TICKS < newest) {
            self.start += 1;
        }
    }

    /// Updates up to `HISTORY_TICKS` before the newest one
    fn recent(&self) -> &[Update] {
        self.updates.get(self.start..).unwrap_or(&[])
    }

    fn fire(&mut self, tick: u32) {
        self.fires.push_back(tick);
        self.last_fire = self.last_fire.max(tick);
        while self.fires.front().is_some_and(|&t| t + 40 < tick) {
            self.fires.pop_front();
        }
    }

    /// The hurt event a bullet caused, if any: a later bullet takes the events from its own tick on
    fn hurt_of(&self, tick: u32) -> Option<Hurt> {
        if self.hurts.is_empty() {
            return None;
        }
        let later = self.fires.iter().copied().find(|&t| t > tick);
        self.hurts.iter().copied().find(|h| {
            h.tick + HURT_BEFORE >= tick && h.tick <= tick + HURT_AFTER && later.is_none_or(|t| h.tick + HURT_BEFORE < t)
        })
    }

    /// Counts the impulse of the update two before the newest one (a held flick needs the update after the hold),
    /// unless a bullet is close to it
    #[inline(always)]
    fn count_base(&mut self) {
        let n = self.updates.len();
        if n < self.start + 6 {
            return;
        }
        let u = &self.updates[n - 6..];
        if u[0].tick + HISTORY_TICKS < u[5].tick {
            return;
        }
        let tick = u[3].tick;
        let near = OFFSET_TICKS as u32;
        if self.last_fire + near >= tick && self.fires.iter().any(|&b| b + near >= tick && b <= tick + near) {
            return;
        }
        let Some(impulse) = level_impulse(u, 3) else { return };
        self.counters.base += 1;
        if impulse >= LEVELS[0] {
            for (l, v) in self.counters.base_levels.iter_mut().zip(LEVELS) {
                *l += u32::from(impulse >= v);
            }
        }
    }
}

pub struct MlSilentAim {
    params: Parameters,
    tracks: PerPlayer<Track>,
    pending: VecDeque<PendingShot>,
    /// The bullets in `pending` are in the order of their ticks
    pending_sorted: bool,
    recorder: Option<u16>,
    fire_bullets: ClassMap<bool>,
    /// Name and `is_precise` by `FastPlayer::weapon`
    weapons: Vec<(String, bool)>,
    scales: Memo<f32>,
    /// Buffer of `Hit::measure`
    impulses: Vec<f32>,
    /// Hits with a candidate impulse, filled while parsing (`score` and the units by `finish`)
    pub shots: Vec<ShotRecord>,
    /// Scored players, filled by `finish`
    pub units: Vec<UnitRecord>,
    /// Counters of all players, filled by `finish` for the dumper
    pub all_counters: Vec<(u64, Counters)>,
}

impl Default for MlSilentAim {
    fn default() -> Self {
        Self::new()
    }
}

impl MlSilentAim {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_score".to_string(), Parameter::Float(0.72)),
                ("min_hits".to_string(), Parameter::Int(3)),
                ("min_shot_score".to_string(), Parameter::Float(0.65)),
                ("max_detections".to_string(), Parameter::Int(20)),
            ]),
            tracks: PerPlayer::default(),
            pending: VecDeque::new(),
            pending_sorted: true,
            recorder: None,
            fire_bullets: ClassMap::default(),
            weapons: Vec::new(),
            scales: Memo::new(10),
            impulses: Vec::new(),
            shots: Vec::new(),
            units: Vec::new(),
            all_counters: Vec::new(),
        }
    }

    /// A CTEFireBullets event
    fn bullet(&mut self, player: i64, weapon_id: i64, state: &CheatAnalyserState, tick: u32) {
        let Some(family) = family_of(weapon_id) else { return };
        // m_iPlayer is the entity index - 1
        let Some(index) = state.fast.player_index(EntityId::from((player as u32).wrapping_add(1))) else { return };
        let (Some(p), Some(fast)) = (state.players.get(index), state.fast.players.get(index)) else { return };
        if !p.in_pvs || p.state != PlayerState::Alive || p.is_taunting() {
            return;
        }
        let Some(pid) = player_pid(p, fast, state) else { return };
        if Some(pid) == self.recorder {
            return;
        }
        self.tracks.entry(pid).fire(tick);
        if state.fast.guard.spawned(pid, tick).min(state.fast.guard.teleported(pid, tick)) < MIN_SINCE_SPAWN {
            return;
        }
        for name in state.fast.weapon_names.iter().skip(self.weapons.len()) {
            self.weapons.push((name.clone(), is_precise(name)));
        }
        self.pending_sorted &= self.pending.back().is_none_or(|last| last.tick <= tick);
        self.pending.push_back(PendingShot { tick, pid, player: state.fast.sid(pid), weapon: fast.weapon, family });
    }

    fn evaluate(&mut self, shot: PendingShot) {
        let track = self.tracks.entry(shot.pid);
        track.skip_old();
        let history = track.recent();
        let end = history.iter().rposition(|s| s.tick <= shot.tick + POST_TICKS).map_or(0, |index| index + 1);
        let Some(at) = history[..end].iter().rposition(|s| s.tick <= shot.tick) else { return };
        let in_reach = |s: &Update| s.tick + PRE_TICKS >= shot.tick;
        if !in_reach(&history[at]) {
            return;
        }
        // An excursion takes up to 3 updates before the bullet
        let first = (at.saturating_sub(3)..=at).find(|&index| in_reach(&history[index])).unwrap_or(at);
        let impulse0 = level_impulse(&history[first..end], at - first).unwrap_or(0.0);
        let hurt = track.hurt_of(shot.tick);
        track.sid = shot.player;
        let counters = &mut track.counters;
        counters.shots += 1;
        let (levels, total) = match hurt {
            Some(_) => (&mut counters.hit_levels, &mut counters.hits),
            None => (&mut counters.miss_levels, &mut counters.misses),
        };
        *total += 1;
        for (c, l) in levels.iter_mut().zip(LEVELS) {
            *c += u32::from(impulse0 >= l);
        }
        let Some(hurt) = hurt else { return };
        if track.last_row.is_some_and(|t| shot.tick < t + MIN_HIT_SPACING) {
            return;
        }
        track.last_row = Some(shot.tick);
        self.tracks.entry(hurt.victim_pid).skip_old();

        let (Some(shooter), Some(victim)) = (self.tracks.get(shot.pid), self.tracks.get(hurt.victim_pid)) else { return };
        let history = shooter.recent();
        let first = history[..at].iter().rposition(|s| !in_reach(s)).map_or(0, |index| index + 1);
        let vic = victim.recent();
        let vic_end = vic.iter().rposition(|s| s.tick <= shot.tick).map_or(0, |index| index + 1);
        let (weapon, precise) = self.weapons.get(usize::from(shot.weapon)).map_or(("unknown", false), |(name, precise)| (name.as_str(), *precise));
        let hit = Hit {
            tick: shot.tick,
            u: &history[first..end],
            at: at - first,
            vic: &vic[..vic_end],
            headshot: hurt.headshot,
            family: shot.family,
            precise,
        };
        let Some((mask, candidate)) = hit.measure(&mut self.impulses) else { return };
        if let Some(candidate) = candidate {
            self.shots.push(ShotRecord {
                tick: shot.tick,
                shooter: shot.player,
                victim: hurt.victim,
                weapon: weapon.to_string(),
                features: candidate.features,
                score: f32::NAN,
                shooter_pid: shot.pid,
                rewinds: candidate.rewinds,
            });
        }
        if let Some(mask) = mask {
            self.tracks.entry(shot.pid).masks.push(mask);
        }
    }

    /// Evaluates the bullets whose following updates have arrived.
    fn evaluate_ready(&mut self, tick: u32) {
        let ready = |shot: &PendingShot| shot.tick + POST_TICKS <= tick;
        if !self.pending_sorted {
            // The ticks went back (signon packets carry unrelated ones)
            let (ready, rest): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut self.pending).into_iter().partition(ready);
            self.pending_sorted = rest.iter().zip(rest.iter().skip(1)).all(|(a, b)| a.tick <= b.tick);
            self.pending = rest;
            for shot in ready {
                self.evaluate(shot);
            }
            return;
        }
        while self.pending.front().is_some_and(ready) {
            if let Some(shot) = self.pending.pop_front() {
                self.evaluate(shot);
            }
        }
    }
}

impl<'a> CheatAlgorithm<'a> for MlSilentAim {
    fn algorithm_name(&self) -> &str {
        "fidoo/ml_silent_aim"
    }

    fn tooltip(&self) -> &'static str {
        "Scores each player's hitscan hits over the whole demo with a learned model of silent aim: a one-update out-and-back flick of the eye angles on the bullet, against the player's own jitter and update gaps, including small low FOV flicks and flicks to backtracked positions."
    }

    // Never hidden by the global sliding window: aggregates its evidence per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }

    /// The scores aggregate all hits of the demo
    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::GameEvent, MessageType::TempEntities])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![PropInterest { class: |name| name == FIRE_BULLETS, props: PROPS }])
    }

    fn init(&mut self) -> Result<(), Error> {
        let params = std::mem::take(&mut self.params);
        *self = Self::new();
        self.params = params;
        Ok(())
    }

    fn on_message(&mut self, message: &Message, state: &CheatAnalyserState, _: &ParserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        let tick = u32::from(tick);
        let Message::GameEvent(GameEventMessage { event: GameEvent::PlayerHurt(h), .. }) = message else { return Ok(vec![]) };
        // burn and bleed ticks are credited to the active weapon
        if h.custom == TF_DMG_CUSTOM_BLEEDING || h.custom == TF_DMG_CUSTOM_BURNING {
            return Ok(vec![]);
        }
        let (Some(a), Some(v)) = (state.fast.pid_of_userid(h.attacker), state.fast.pid_of_userid(h.user_id)) else {
            return Ok(vec![]);
        };
        if a == v || state.fast.sid(a) == 0 || Some(a) == self.recorder {
            return Ok(vec![]);
        }
        if state.fast.guard.spawned(v, tick).min(state.fast.guard.teleported(v, tick)) < MIN_SINCE_SPAWN {
            return Ok(vec![]);
        }
        let team = |pid: u16| state.fast_players().find(|(p, fast)| player_pid(p, fast, state) == Some(pid)).map(|(p, _)| p.team);
        if team(a) == team(v) {
            return Ok(vec![]);
        }
        let list = &mut self.tracks.entry(a).hurts;
        list.push_back(Hurt { tick, victim_pid: v, victim: state.fast.sid(v), headshot: h.custom == 1 });
        while list.front().is_some_and(|x| x.tick + 40 < tick) {
            list.pop_front();
        }
        Ok(vec![])
    }

    fn on_temp_entities(&mut self, frame: &TempFrame, state: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        self.fire_bullets.sync(frame.tables, |name| name == FIRE_BULLETS);
        for event in frame.events {
            if !self.fire_bullets.get(event.class) {
                continue;
            }
            let prop = |id| frame.find(event, id).and_then(|value| value.int());
            if let (Some(player), Some(weapon_id)) = (prop(BULLETS_PLAYER), prop(BULLETS_WEAPON)) {
                self.bullet(player, weapon_id, state, u32::from(tick));
            }
        }
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        if self.recorder.is_none() {
            self.recorder = resolve_recorder(state);
        }
        let tick = u32::from(state.tick);
        for (p, fast) in state.fast_players() {
            if !p.in_pvs || p.state != PlayerState::Alive || p.is_taunting() {
                continue;
            }
            let Some(pid) = player_pid(p, fast, state) else { continue };
            let pitch = if p.pitch_angle > 180.0 { p.pitch_angle - 360.0 } else { p.pitch_angle };
            let sim = state.fast_sim_tick(p, fast);
            let track = self.tracks.entry(pid);
            if let Some(last) = track.updates.last() {
                if last.tick > tick {
                    // signon packets carry unrelated ticks
                    track.updates.clear();
                    track.start = 0;
                } else if last.sim == sim && last.yaw == p.view_angle && last.pitch == pitch {
                    continue;
                }
            }
            track.push(Update {
                tick,
                sim,
                yaw: p.view_angle,
                pitch,
                scale: self.scales.get(pitch, scale_of),
                pos: [p.position.x, p.position.y, p.position.z],
                class: p.class,
                ducking: p.is_ducking(),
                on_ground: p.is_on_ground(),
            });
            if Some(pid) != self.recorder {
                track.count_base();
            }
        }
        if !self.pending.is_empty() {
            self.evaluate_ready(tick);
        }
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        for s in std::mem::take(&mut self.pending) {
            self.evaluate(s);
        }
        let min_score = get_parameter_value::<f32>(&self.params, "min_score");
        let min_hits = get_parameter_value::<i32>(&self.params, "min_hits").max(1) as u32;
        let min_shot_score = get_parameter_value::<f32>(&self.params, "min_shot_score");
        let max_detections = get_parameter_value::<i32>(&self.params, "max_detections").max(1) as usize;
        let model = model();

        let k0s: Vec<Option<usize>> =
            self.tracks.iter().map(|(_, track)| (!track.masks.is_empty()).then(|| typical_rewind(&track.masks))).collect();
        let k0_of = |pid: u16| k0s.get(usize::from(pid)).copied().flatten();
        for shot in &mut self.shots {
            if let (Some(rewinds), Some(k0)) = (shot.rewinds.take(), k0_of(shot.shooter_pid)) {
                fill_rewind(&mut shot.features, &rewinds, k0);
            }
            shot.score = model.map_or(f32::NAN, |m| m.shot.probability(&shot.features));
        }
        let mut players: Vec<(u64, u16, Counters)> = self
            .tracks
            .iter()
            .filter(|(_, track)| track.counters.hits >= min_hits)
            .map(|(pid, track)| (track.sid, pid, track.counters))
            .collect();
        players.sort_unstable_by_key(|(sid, _, _)| *sid);
        self.all_counters = players.iter().map(|(sid, _, counters)| (*sid, *counters)).collect();

        let mut detections = Vec::new();
        for (player, pid, counters) in players {
            let cands: Vec<&ShotRecord> = self.shots.iter().filter(|s| s.shooter_pid == pid).collect();
            if cands.is_empty() {
                continue;
            }
            let features = unit_features(&cands, &counters);
            let score = model.map_or(f32::NAN, |m| m.unit.probability(&features));
            self.units.push(UnitRecord { player, k0: k0_of(pid).unwrap_or(0), features, score });
            if !(score >= min_score) {
                continue;
            }
            let mut top = cands;
            top.sort_by(|a, b| b.score.total_cmp(&a.score));
            let n_top = top.iter().filter(|s| s.score >= min_shot_score).count().clamp(1, max_detections);
            let round = |v: f32| if v.is_nan() { None } else { Some((v * 100.0).round() / 100.0) };
            for s in top.into_iter().take(n_top) {
                let f = &s.features;
                detections.push(Detection {
                    tick: s.tick,
                    algorithm: "fidoo/ml_silent_aim".to_string(),
                    player,
                    data: json!({
                        "score": score,
                        "shot_score": s.score,
                        "hits": counters.hits,
                        "weapon": s.weapon,
                        "target": s.victim,
                        "distance": f[IDX_DIST].round(),
                        "impulse_angle": round(f[IDX_IMPULSE]),
                        "out_angle": round(f[IDX_OUT]),
                        "back_angle": round(f[IDX_BACK]),
                        "return_gap_angle": round(f[IDX_SPAN]),
                        "flick_tick_offset": f[IDX_OFFSET],
                        "flick_miss_hu": round(f[IDX_ERR_B_HU]),
                        "path_miss_hu": round(f[IDX_PATH_HU]),
                        "rewind_ticks": f[IDX_K_B],
                        "typical_rewind_ticks": f[IDX_K0],
                        "backtrack_flick": f[IDX_NEAR_OK] == 0.0 && f[IDX_PATH_NEAR_OK] == 0.0 && f[IDX_K_OFF].abs() >= 3.0,
                        "jitter_ratio": round(f[IDX_RATIO]),
                        "held_flick": f[IDX_HELD] == 1.0,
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

    fn update(tick: u32, yaw: f32, pitch: f32) -> Update {
        Update {
            tick,
            sim: i64::from(tick),
            yaw,
            pitch,
            scale: scale_of(pitch),
            pos: [0.0; 3],
            class: Class::Soldier,
            ducking: false,
            on_ground: true,
        }
    }

    fn path(views: &[(f32, f32)]) -> Vec<Update> {
        views.iter().enumerate().map(|(i, v)| update(100 + i as u32, v.0, v.1)).collect()
    }

    /// A one-update flick
    fn triangle(u: &[Update], i: usize) -> Option<(f32, Triangle)> {
        let prior = i.checked_sub(2).map(|index| &u[index]);
        let path = Path::new(prior, &u[i - 1], &u[i], &u[i + 1], u.get(i + 2))?;
        Some((path.impulse(), path.measure(&u[i - 1], &u[i + 1])))
    }

    #[test]
    fn out_and_back_has_an_impulse() {
        let u = path(&[(10.0, 0.0), (10.0, 0.0), (12.0, 1.0), (10.0, 0.0), (10.0, 0.0)]);
        let (impulse, t) = triangle(&u, 2).unwrap();
        assert!((impulse - 5f32.sqrt()).abs() < 0.01, "{impulse} {t:?}");
        assert!(t.exact_ret);
        assert!(t.back_cos < -0.99);
    }

    #[test]
    fn smooth_sweep_has_no_impulse() {
        let u = path(&[(10.0, 0.0), (11.0, 0.0), (12.0, 0.0), (13.0, 0.0), (14.0, 0.0)]);
        assert!(triangle(&u, 2).unwrap().0 < 0.01);
    }

    #[test]
    fn held_snap_has_no_impulse() {
        let u = path(&[(10.0, 0.0), (10.0, 0.0), (13.0, 0.0), (13.0, 0.0), (13.0, 0.0)]);
        assert!(triangle(&u, 2).unwrap().0 < 0.01);
    }

    #[test]
    fn sweeping_silent_shot_is_measured_off_the_sweep() {
        let u = path(&[(10.0, 0.0), (11.0, 0.0), (12.0, 2.0), (13.0, 0.0), (14.0, 0.0)]);
        let (impulse, t) = triangle(&u, 2).unwrap();
        assert!(impulse > 1.9 && impulse < 2.1, "{impulse} {t:?}");
    }

    #[test]
    fn held_flick_is_measured_around_the_hold() {
        let u = path(&[(10.0, 0.0), (10.0, 0.0), (30.0, 0.0), (30.2, 0.0), (10.0, 0.0), (10.0, 0.0)]);
        assert!(triangle(&u, 2).unwrap().0 < 0.5);
        let e = excursion(&u, 2).unwrap();
        assert_eq!(e.held, Some(3));
        assert!((e.impulse - 20.0).abs() < 0.01, "{e:?}");
        let e = excursion(&u, 3).unwrap();
        assert_eq!(e.held, Some(2));
        assert!(e.impulse > 19.0, "{e:?}");
    }

    #[test]
    fn held_snap_and_sweep_have_no_held_impulse() {
        let snap = path(&[(10.0, 0.0), (10.0, 0.0), (30.0, 0.0), (30.0, 0.0), (30.0, 0.0), (30.0, 0.0)]);
        let sweep = path(&[(10.0, 0.0), (11.0, 0.0), (12.0, 0.0), (13.0, 0.0), (14.0, 0.0), (15.0, 0.0)]);
        for u in [snap, sweep] {
            for i in 0..u.len() {
                assert!(impulse_of(&u, i) < 0.01, "{i}");
            }
        }
    }

    #[test]
    fn wide_gaps_are_not_a_path() {
        let mut u = path(&[(10.0, 0.0), (12.0, 0.0), (10.0, 0.0)]);
        u[2].tick += 20;
        u[2].sim += 20;
        assert!(triangle(&u, 1).is_none());
    }

    #[test]
    fn flick_to_a_backtracked_position_is_off_the_typical_rewind() {
        // victim walking along y: 10 units per tick, 1000 units away; A and C aim at where it is now
        let vic: Vec<Update> = (0..=120u32)
            .map(|t| {
                let mut v = update(t, 0.0, 0.0);
                v.pos = [1000.0, t as f32 * 10.0 - 1200.0, 0.0];
                v
            })
            .collect();
        // rewinds of the victim at the shot tick 120: y = -10 * k. B aims at k = 25.
        let yaw_b = (-250.0f32).atan2(1000.0).to_degrees();
        let u = path(&[(0.0, 0.0), (0.0, 0.0), (yaw_b, 0.0), (0.0, 0.0), (0.0, 0.0)])
            .into_iter()
            .enumerate()
            .map(|(i, mut s)| {
                s.tick = 118 + i as u32;
                s.sim = s.tick as i64;
                s
            })
            .collect::<Vec<_>>();
        let hit = Hit { tick: 120, u: &u, at: 2, vic: &vic, headshot: false, family: 1, precise: true };
        let (_, candidate) = hit.measure(&mut Vec::new()).unwrap();
        let HitFeatures { features: mut f, rewinds } = candidate.unwrap();
        let rewinds = rewinds.unwrap();
        assert_eq!(f[IDX_K_B] as i32, 25);
        fill_rewind(&mut f, &rewinds, 2);
        assert_eq!(f[IDX_K_OFF] as i32, 23);
        assert_eq!(f[IDX_NEAR_OK], 0.0);
        assert_eq!(f[IDX_PATH_NEAR_OK], 1.0);
    }

    /// Pseudo-random numbers below n
    fn random(seed: &mut u64, n: u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed % n
    }

    #[test]
    fn wrap180_is_exact() {
        for i in -4000..4000 {
            let a = i as f32 * 0.351_906_16;
            assert_eq!(wrap180(a).to_bits(), ((a + 180.0).rem_euclid(360.0) - 180.0).to_bits(), "{a}");
        }
    }

    /// The shortcut for small impulses never hides one that reaches a level, nor an update without an excursion.
    #[test]
    fn level_impulse_agrees_with_the_excursion() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut above = 0;
        for _ in 0..200_000 {
            let (mut tick, mut yaw, mut pitch) = (100, 0i64, 0i64);
            let u: Vec<Update> = (0..7)
                .map(|_| {
                    tick += if random(&mut seed, 12) == 0 { random(&mut seed, 12) as u32 } else { 1 };
                    match random(&mut seed, 4) {
                        0 => {}
                        1 => yaw += random(&mut seed, 9) as i64 - 4,
                        2 => (yaw, pitch) = (yaw + random(&mut seed, 41) as i64 - 20, pitch + random(&mut seed, 5) as i64 - 2),
                        _ => (yaw, pitch) = (0, 0),
                    }
                    update(tick, yaw as f32 * (360.0 / 1023.0), pitch as f32 * (180.0 / 255.0))
                })
                .collect();
            for i in 0..u.len() {
                let (fast, exact) = (level_impulse(&u, i), excursion(&u, i).map(|e| e.impulse));
                assert_eq!(fast.is_some(), exact.is_some());
                let levels = |impulse: Option<f32>| LEVELS.map(|l| impulse.unwrap_or(0.0) >= l);
                assert_eq!(levels(fast), levels(exact), "{i} {u:?}");
                above += usize::from(levels(exact)[0]);
            }
        }
        assert!(above > 10_000);
    }

    /// Choosing by key gives the smallest error of all, bit for bit, and the same side of a tolerance.
    #[test]
    fn keys_agree_with_the_errors() {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        for round in 0..3000 {
            let mut coordinate = |range: u64| random(&mut seed, range * 8) as f32 / 8.0 - range as f32 / 2.0;
            let wide = if round % 3 == 0 { 4000 } else { 300 };
            let samples: Vec<Sample> = (0..40)
                .map(|i| Sample { pos: [800.0 + coordinate(wide), coordinate(wide), coordinate(200)], ducking: i % 7 == 0 })
                .collect();
            let views: Vec<View> = (0..5)
                .map(|_| View::new([f64::from(coordinate(100)), f64::from(coordinate(100)), 68.0], coordinate(60), coordinate(20)))
                .collect();
            let errors = || views.iter().flat_map(|view| samples.iter().map(|v| view.error(v)));
            let expected = errors().fold(f32::INFINITY, f32::min);
            assert_eq!(smallest_error(&views, &samples).to_bits(), expected.to_bits());
            for degrees in [0.5f32, 2.0, 26.0].into_iter().chain(errors().filter(|e| (0.35..26.0).contains(e)).take(5)) {
                let tolerance = Tolerance::new(degrees);
                for (view, v) in views.iter().flat_map(|view| samples.iter().map(move |v| (view, v))) {
                    assert_eq!(tolerance.contains(view.key(v), view, v), view.error(v) <= degrees);
                }
            }
        }
    }
}
