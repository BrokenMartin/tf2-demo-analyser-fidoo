//! Learned auto backstab detection on spectated spies' backstabs. See docs/ml_autobackstab.md.
//!
//! Melee aimbots with auto backstab (Amalgam `AimbotMelee`, RijiN `melee_aimbot`) swing on the first tick a
//! backstab is possible, aim at the victim's origin (Amalgam: height clamped to the spy's eye, i.e. level),
//! often through a backtracked record, and with silent aim the eye angles flick onto the victim for the
//! attack tick only. Every backstab of a spectated spy keeps the spy's and the victim's samples around it;
//! per stab the aim error to the victim, the snap into and out of the attack tick, how long the stab had
//! already been possible, the knife readiness, lag compensation validity and movement are computed. The
//! stabs of a spy are aggregated over the demo, together with the knife swing / hit counts, and scored by
//! a model trained on the demo database (`assets/ml_autobackstab_model.json`). Spies at or above
//! `min_score` are reported at their highest scoring stabs (a second, per-stab model).
//!
//! `examples/dump_ml_autobackstab_features.rs` dumps the same features for training.

use std::collections::VecDeque;
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::packetentities::UpdateType;
use tf_demo_parser::demo::message::{GameEventMessage, Message};
use tf_demo_parser::demo::parser::analyser::Class;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::entities::MAX_ENTITIES;
use crate::fast::{
    wrap_360, BoosterJson, ClassMap, Compare, Forest, Frame, PerPlayer, PropCodes, PropInterest, PropPattern, TempFrame,
    NO_PID,
};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{handle_to_entid, resolve_recorder_sid};

/// Stabs are evaluated this many ticks after the hurt event (samples after the attack)
const EVAL_DELAY: u32 = 10;
/// Largest victim lag searched for a geometrically valid backstab, in ticks
const MAX_STAB_LAG: u32 = 66;
/// Spy samples before the attack used for the run / snap features
const LOOKBACK: u32 = 60;
const HISTORY_TICKS: u32 = LOOKBACK + MAX_STAB_LAG + EVAL_DELAY + 20;
/// Knife swing events closer than this belong to one swing
const SWING_MERGE: u32 = 10;
/// Swings, readiness transitions and attack events kept per spy
const LOG_TICKS: u32 = 400;
const MIN_SINCE_SPAWN: u32 = 30;
const MIN_SINCE_TELEPORT: u32 = 16;
/// The spy's sample at the attack tick may be at most this far from it
const MAX_ATTACK_SAMPLE_GAP: u32 = 2;
/// A victim sample older than this (relative to the wanted tick) does not count as a record
const MAX_RECORD_GAP: u32 = 4;
/// Floor for step sizes in ratios (about half the angle quantization)
const MIN_STEP: f32 = 0.18;
const FL_DUCKING: u32 = 1 << 1;
/// Networked pitch is quantized in ~0.7 degree steps, so a level view reads as up to 0.35
const LEVEL_PITCH: f32 = 0.36;
/// Victim lags searched for the aim point the spy's view matches best
const MAX_AIM_LAG: u32 = 30;
const ANIM_ATTACK_PRIMARY: i64 = 0;
const ANIM_CUSTOM_GESTURE: i64 = 20;

// CTFKnife swing trace: 48 HU forward ray swept with an 18 HU half-size hull, with slack for quantized and
// interpolated positions. CTFKnife::IsBehindAndFacingTarget dot tolerance.
const KNIFE_RANGE: f32 = 48.0;
const KNIFE_HULL: f32 = 18.0 + 4.0;
const DOT_TOLERANCE: f32 = 0.05;

static MODEL: OnceLock<Option<Model>> = OnceLock::new();

const KNIFE_PROPS: &[PropPattern] = &[PropPattern::Name("m_bReadyToBackstab")];
const ANIM_PROPS: &[PropPattern] = &[
    PropPattern::id("DT_TEPlayerAnimEvent", "m_hPlayer"),
    PropPattern::id("DT_TEPlayerAnimEvent", "m_iEvent"),
];
const ANIM_PLAYER: u8 = 1;
const ANIM_EVENT: u8 = 2;

fn is_knife_class(class_name: &str) -> bool {
    class_name.contains("Knife")
}

fn is_anim_event(class_name: &str) -> bool {
    class_name == "CTEPlayerAnimEvent"
}

/// Per-stab features, in the order of `STAB_FEATURES`
pub const STAB_FEATURES: [&str; 35] = [
    "yaw_err", "pitch_err", "pitch_abs", "yaw_err_m1", "yaw_err_m4", "yaw_err_p2", "step_atk", "pre_med",
    "stillness", "post_step", "post_ratio", "valid_run", "valid_frac", "range_run", "react_ready", "had_ready",
    "lag_excess", "range_excess", "impossible", "behind_dot", "facing_dot", "view_dot", "spy_speed",
    "victim_speed", "move_cos", "rel_lat", "dist2d", "swings_before", "since_prev_swing", "yaw_err_best",
    "pitch_err_best", "best_lag", "step_m1", "turn_8", "ping_ticks",
];
/// Stab features that are aggregated into the spy features (all but the context `ping_ticks`)
const AGGREGATED: usize = 34;
const IDX_YAW_ERR: usize = 0;
const IDX_PITCH_ERR: usize = 1;
const IDX_STEP_ATK: usize = 6;
const IDX_STILLNESS: usize = 8;
const IDX_POST_STEP: usize = 9;
const IDX_VALID_RUN: usize = 11;
const IDX_RANGE_RUN: usize = 13;
const IDX_REACT_READY: usize = 14;
const IDX_HAD_READY: usize = 15;
const IDX_LAG_EXCESS: usize = 16;
const IDX_IMPOSSIBLE: usize = 18;
const IDX_DIST2D: usize = 26;
const IDX_YAW_ERR_BEST: usize = 29;
const IDX_PITCH_ABS: usize = 2;

/// Spy feature names: `<stab feature>_med`, `_p10`, `_p90` for the aggregated stab features, then the
/// shares and per-demo knife counts
pub fn unit_feature_names() -> Vec<String> {
    let mut names = Vec::new();
    for suffix in ["med", "p10", "p90"] {
        names.extend(STAB_FEATURES[..AGGREGATED].iter().map(|f| format!("{f}_{suffix}")));
    }
    for n in UNIT_EXTRA {
        names.push(n.to_string());
    }
    names
}

const UNIT_EXTRA: [&str; 10] = [
    "instant_share", "aim_share", "snap_share", "bt_share", "unready_share", "stabs_per_swing", "backstab_share",
    "log_stabs", "level_share", "best_aim_share",
];

#[derive(Clone, Copy, Default)]
struct Sample {
    tick: u32,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    ducking: bool,
}

impl Sample {
    fn eye(&self) -> [f32; 3] {
        [self.pos[0], self.pos[1], self.pos[2] + if self.ducking { 45.0 } else { 75.0 }]
    }
}

#[derive(Clone, Copy, Default)]
#[repr(align(32))]
struct Entry {
    sample: Sample,
    /// Number of the same player's entry before this one, 0 = none
    previous: u32,
}

#[derive(Clone, Copy, Default)]
struct Latest {
    /// Number of the player's newest entry, 0 = none
    entry: u32,
    sim_tick: Option<i64>,
}

/// The samples of all players in one ring, in the order they were taken. They are numbered from 1; each one
/// knows the previous one of its player.
///
/// Demo ticks jump back once: the signon packets carry a high tick, then the demo starts at 0. A player's
/// history is only shortened from its oldest end, so a sample from before the jump keeps all later ones of that
/// player until the ticks have passed it.
struct History {
    /// Entry n is at n % len, the length is a power of two
    ring: Vec<Entry>,
    /// Number of the newest entry
    newest: u32,
    /// Entries up to this number don't overwrite one that is still needed
    room_until: u32,
    players: PerPlayer<Latest>,
    tick: u32,
    /// By pid: samples from before the ticks jumped back, oldest first. Empty without a jump.
    before_jump: PerPlayer<Vec<Sample>>,
    /// Number of the last entry before the jump
    jump: u32,
}

/// Entries for which room is made at once, so most ticks needn't look at the old ones
const ROOM: usize = 256;

/// Samples this long before a hurt event are needed to evaluate the stab (see `flush`): the attack is at most
/// 6 ticks earlier
const NEEDED_TICKS: u32 = 6 + MAX_STAB_LAG + LOOKBACK + 4;

impl Default for History {
    fn default() -> Self {
        History {
            ring: vec![Entry::default(); 2048],
            newest: 0,
            room_until: 0,
            players: PerPlayer::default(),
            tick: 0,
            before_jump: PerPlayer::default(),
            jump: 0,
        }
    }
}

impl History {
    /// Call before the samples of a tick are pushed, `count` at most. No sample since `keep_from` gets lost.
    #[inline(always)]
    fn begin_tick(&mut self, tick: u32, count: usize, keep_from: impl Fn() -> u32) {
        if tick < self.tick {
            self.ticks_jumped_back();
        }
        self.tick = tick;
        if self.newest as usize + count > self.room_until as usize {
            self.make_room(ROOM.max(count), keep_from());
        }
    }

    #[cold]
    fn ticks_jumped_back(&mut self) {
        let samples: Vec<(u16, Vec<Sample>)> =
            self.players.iter().map(|(pid, _)| (pid, self.between(pid, 0, u32::MAX))).collect();
        for (pid, samples) in samples {
            *self.before_jump.entry(pid) = samples;
            self.players.entry(pid).entry = 0;
        }
        self.jump = self.newest;
        self.room_until = 0;
    }

    #[inline(never)]
    fn make_room(&mut self, count: usize, keep_from: u32) {
        let until = self.newest as usize + count;
        // The newest entry that can be overwritten
        while until
            .checked_sub(self.ring.len())
            .is_some_and(|number| number > self.jump as usize && self.at(number as u32).sample.tick >= keep_from)
        {
            self.grow();
        }
        self.room_until = until as u32;
    }

    #[cold]
    fn grow(&mut self) {
        let mut ring = vec![Entry::default(); self.ring.len() * 2];
        let mask = ring.len() - 1;
        for number in self.newest.saturating_sub(self.ring.len() as u32 - 1)..=self.newest {
            ring[number as usize & mask] = *self.at(number);
        }
        self.ring = ring;
    }

    #[inline(always)]
    fn at(&self, number: u32) -> &Entry {
        &self.ring[number as usize & (self.ring.len() - 1)]
    }

    /// Adds a sample unless the player's simulation tick is still the same.
    #[inline(always)]
    fn push(&mut self, pid: u16, sim_tick: i64, player: &Player) {
        let latest = self.players.entry(pid);
        if latest.sim_tick == Some(sim_tick) {
            return;
        }
        self.newest += 1;
        let previous = latest.entry;
        *latest = Latest { entry: self.newest, sim_tick: Some(sim_tick) };
        let mask = self.ring.len() - 1;
        self.ring[self.newest as usize & mask] = Entry {
            sample: Sample {
                tick: self.tick,
                pos: [player.position.x, player.position.y, player.position.z],
                yaw: player.view_angle,
                pitch: player.pitch_angle,
                ducking: player.flags & FL_DUCKING != 0,
            },
            previous,
        };
    }

    /// The player's samples from tick `from` to `to`, oldest first. Those more than `HISTORY_TICKS` before the
    /// player's newest sample don't count.
    fn between(&self, pid: u16, from: u32, to: u32) -> Vec<Sample> {
        let newest = self.players.get(pid).map_or(0, |latest| latest.entry);
        let present = |number: u32| number != 0 && ((self.newest - number) as usize) < self.ring.len();
        let window_start =
            if present(newest) { self.at(newest).sample.tick.saturating_sub(HISTORY_TICKS) } else { 0 };
        let before_jump = self.before_jump.get(pid).map_or(&[][..], |samples| &samples[..]);
        let passed = before_jump.iter().take_while(|sample| sample.tick < window_start).count();
        let before_jump = &before_jump[passed..];
        let first = if before_jump.is_empty() { from.max(window_start) } else { from };

        let mut samples = Vec::with_capacity(HISTORY_TICKS as usize + 1);
        let mut number = newest;
        while present(number) {
            let entry = self.at(number);
            if entry.sample.tick < first {
                break;
            }
            if entry.sample.tick <= to {
                samples.push(entry.sample);
            }
            number = entry.previous;
        }
        samples.extend(before_jump.iter().rev().filter(|sample| sample.tick >= from && sample.tick <= to));
        samples.reverse();
        samples
    }
}

struct PendingStab {
    tick: u32,
    spy: u16,    // pid
    victim: u16, // pid
    spy_sid: u64,
    victim_sid: u64,
    ping_ticks: f32,
}

/// Per spy knife state of the demo
#[derive(Default)]
struct SpyLog {
    /// SteamID, set at the first knife hit
    sid: u64,
    /// Primary attack animation events
    attacks: VecDeque<u32>,
    /// Knife swings (merged attack events while the knife is out)
    swings: VecDeque<u32>,
    /// `m_bReadyToBackstab` transitions (tick, new value)
    ready: VecDeque<(u32, bool)>,
    ready_now: bool,
    n_swings: usize,
    n_knife_hits: usize,
    n_backstabs: usize,
}

#[derive(Clone, Debug)]
pub struct StabRecord {
    pub tick: u32,
    pub attack_tick: u32,
    pub spy: u64,
    pub victim: u64,
    pub features: [f32; STAB_FEATURES.len()],
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub player: u64,
    pub n_stabs: usize,
    pub n_swings: usize,
    pub n_knife_hits: usize,
    pub features: Vec<f32>,
    pub score: f32,
}

#[derive(Deserialize)]
struct ModelJson {
    unit: BoosterJson,
    stab: BoosterJson,
}

struct Model {
    unit: Forest,
    stab: Forest,
}

fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            let model: ModelJson = serde_json::from_str(include_str!("../../../assets/ml_autobackstab_model.json")).ok()?;
            let stab_names: Vec<String> = STAB_FEATURES.iter().map(|s| s.to_string()).collect();
            if model.unit.features != unit_feature_names() || model.stab.features != stab_names {
                return None;
            }
            Some(Model {
                unit: Forest::new(&model.unit.trees, model.unit.features.len(), Compare::F64)?,
                stab: Forest::new(&model.stab.trees, model.stab.features.len(), Compare::F64)?,
            })
        })
        .as_ref()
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

/// Remembers (cos, sin) of the last angle asked for: an angle often stays the same from sample to sample.
#[derive(Default)]
struct LastAngle<T> {
    bits: Option<u32>,
    cos_sin: (T, T),
}

impl<T: Copy> LastAngle<T> {
    fn get(&mut self, angle: f32, cos_sin: impl Fn(f32) -> (T, T)) -> (T, T) {
        if self.bits != Some(angle.to_bits()) {
            *self = LastAngle { bits: Some(angle.to_bits()), cos_sin: cos_sin(angle) };
        }
        self.cos_sin
    }
}

/// View directions of the spy's samples, computed from the last one backwards as far as they are needed
struct Directions<'a> {
    samples: &'a [Sample],
    /// Directions of the last samples, in reverse order
    known: Vec<V3>,
    yaw: LastAngle<f64>,
    pitch: LastAngle<f64>,
}

impl<'a> Directions<'a> {
    fn new(samples: &'a [Sample]) -> Self {
        Directions {
            samples,
            known: Vec::with_capacity(samples.len()),
            yaw: LastAngle::default(),
            pitch: LastAngle::default(),
        }
    }

    fn get(&mut self, index: usize) -> V3 {
        let cos_sin = |angle: f32| {
            let radians = f64::from(angle).to_radians();
            (radians.cos(), radians.sin())
        };
        let last = self.samples.len() - 1;
        while self.known.len() <= last - index {
            let sample = &self.samples[last - self.known.len()];
            let (yaw_cos, yaw_sin) = self.yaw.get(sample.yaw, cos_sin);
            let (pitch_cos, pitch_sin) = self.pitch.get(sample.pitch, cos_sin);
            self.known.push([pitch_cos * yaw_cos, pitch_cos * yaw_sin, -pitch_sin]);
        }
        self.known[last - index]
    }
}

fn wrap180(a: f32) -> f32 {
    wrap_360(a + 180.0) - 180.0
}

/// Linear interpolation quantile of sorted values without NaN (pandas' default), NaN when there are none
fn sorted_quantile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let pos = q * (values.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    values[lo] + (values[hi] - values[lo]) * (pos - lo as f64)
}

/// Removes the NaN values and sorts the others.
fn sort_numbers(values: &mut Vec<f64>) {
    values.retain(|v| !v.is_nan());
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
}

/// Slab test of the segment `p0 + t * d` (t in [0, 1]) against an AABB
fn segment_hits_box(p0: [f32; 3], d: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> bool {
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for i in 0..3 {
        if d[i].abs() < 1e-9 {
            if p0[i] < bmin[i] || p0[i] > bmax[i] {
                return false;
            }
        } else {
            let (mut a, mut b) = ((bmin[i] - p0[i]) / d[i], (bmax[i] - p0[i]) / d[i]);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

/// Whether the knife swing trace of `spy` (looking in direction `f`) reaches the victim record `v` (hull sweep =
/// ray against the grown box)
fn knife_reaches(spy: &Sample, f: V3, v: &Sample) -> bool {
    let eye = spy.eye();
    let d = [f[0] as f32 * KNIFE_RANGE, f[1] as f32 * KNIFE_RANGE, f[2] as f32 * KNIFE_RANGE];
    let top = if v.ducking { 62.0 } else { 82.0 };
    let bmin = [v.pos[0] - 24.0 - KNIFE_HULL, v.pos[1] - 24.0 - KNIFE_HULL, v.pos[2] - KNIFE_HULL];
    let bmax = [v.pos[0] + 24.0 + KNIFE_HULL, v.pos[1] + 24.0 + KNIFE_HULL, v.pos[2] + top + KNIFE_HULL];
    segment_hits_box(eye, d, bmin, bmax)
}

/// (cos, sin) of a yaw
fn facing(yaw: f32) -> (f32, f32) {
    let yaw = yaw.to_radians();
    (yaw.cos(), yaw.sin())
}

/// CTFKnife::IsBehindAndFacingTarget dot products (behind, facing, view) with the `facing` of both; the game
/// requires behind > 0, facing > 0.5 and view > -0.3
fn backstab_dots(spy: &Sample, (sfx, sfy): (f32, f32), v: &Sample, (vfx, vfy): (f32, f32)) -> (f32, f32, f32) {
    let (tx, ty) = (v.pos[0] - spy.pos[0], v.pos[1] - spy.pos[1]);
    let n = (tx * tx + ty * ty).sqrt().max(1e-6);
    let (tx, ty) = (tx / n, ty / n);
    (tx * vfx + ty * vfy, tx * sfx + ty * sfy, vfx * sfx + vfy * sfy)
}

fn dots_ok((behind, facing, view): (f32, f32, f32)) -> bool {
    behind > -DOT_TOLERANCE && facing > 0.5 - DOT_TOLERANCE && view > -0.3 - DOT_TOLERANCE
}

/// Index of the latest sample at or before `tick`, if it is at most `MAX_RECORD_GAP` older
fn record_at(samples: &[Sample], tick: i64) -> Option<usize> {
    let i = samples.partition_point(|s| i64::from(s.tick) <= tick).checked_sub(1)?;
    (tick - i64::from(samples[i].tick) <= i64::from(MAX_RECORD_GAP)).then_some(i)
}

/// Yaw error of the spy's view to the melee aimbot aim point of a victim record: the victim's origin
/// with the height clamped to the spy's eye into the victim's hull
fn yaw_error(spy: &Sample, v: &Sample) -> f32 {
    let (dx, dy) = (v.pos[0] - spy.pos[0], v.pos[1] - spy.pos[1]);
    let yaw = dy.atan2(dx).to_degrees();
    wrap180(spy.yaw - yaw).abs()
}

/// Pitch error to the same point
fn pitch_error(spy: &Sample, v: &Sample) -> f32 {
    let eye = spy.eye();
    let top = if v.ducking { 62.0 } else { 82.0 };
    let tz = if eye[2] < v.pos[2] {
        v.pos[2]
    } else if eye[2] > v.pos[2] + top {
        v.pos[2] + top
    } else {
        eye[2]
    };
    let (dx, dy, dz) = (v.pos[0] - eye[0], v.pos[1] - eye[1], tz - eye[2]);
    let pitch = -dz.atan2((dx * dx + dy * dy).sqrt()).to_degrees();
    (spy.pitch - pitch).abs()
}

/// Context of one stab handed to `stab_features`
struct StabContext<'a> {
    spy: &'a [Sample],
    victim: &'a [Sample],
    attack_tick: u32,
    hurt_tick: u32,
    ping_ticks: f32,
    /// Knife readiness transitions of the spy
    ready: &'a VecDeque<(u32, bool)>,
    swings: &'a VecDeque<u32>,
}

/// Whether a stab was possible at the spy's samples, against the victim record `lag` ticks older
struct Possible<'a> {
    spy: &'a [Sample],
    victim: &'a [Sample],
    lag: u32,
    /// By spy sample, what is known so far: the flags below
    known: Vec<u8>,
    spy_yaw: LastAngle<f32>,
    victim_yaw: LastAngle<f32>,
}

const REACH_CHECKED: u8 = 1;
const REACHES: u8 = 2;
const DOTS_CHECKED: u8 = 4;
const POSSIBLE: u8 = 8;

impl Possible<'_> {
    /// Without `dots` only the range counts, not the backstab angles.
    fn at(&mut self, i: usize, dots: bool, directions: &mut Directions) -> bool {
        let (checked, result) = if dots { (DOTS_CHECKED, POSSIBLE) } else { (REACH_CHECKED, REACHES) };
        if self.known[i] & checked == 0 {
            self.known[i] = self.check(i, dots, directions);
        }
        self.known[i] & result != 0
    }

    fn check(&mut self, i: usize, dots: bool, directions: &mut Directions) -> u8 {
        let spy = &self.spy[i];
        let Some(v) = record_at(self.victim, i64::from(spy.tick) - i64::from(self.lag)) else {
            return REACH_CHECKED | DOTS_CHECKED;
        };
        let v = &self.victim[v];
        if self.known[i] & REACHES == 0 && !knife_reaches(spy, directions.get(i), v) {
            return REACH_CHECKED | DOTS_CHECKED;
        }
        if !dots {
            return REACH_CHECKED | REACHES;
        }
        let possible = record_at(self.victim, i64::from(spy.tick)).is_some_and(|now| {
            let victim_facing = self.victim_yaw.get(self.victim[now].yaw, facing);
            dots_ok(backstab_dots(spy, self.spy_yaw.get(spy.yaw, facing), v, victim_facing))
        });
        REACH_CHECKED | REACHES | DOTS_CHECKED | if possible { POSSIBLE } else { 0 }
    }
}

fn horizontal_velocity(s: &[Sample], i: usize) -> Option<[f32; 2]> {
    let j = (0..i).rev().find(|&j| s[i].tick - s[j].tick >= 4)?;
    let dt = (s[i].tick - s[j].tick) as f32 / 66.67;
    (s[i].tick - s[j].tick <= 12).then(|| [(s[i].pos[0] - s[j].pos[0]) / dt, (s[i].pos[1] - s[j].pos[1]) / dt])
}

/// Features of one backstab, or `None` when the samples around it are unusable
fn stab_features(c: &StabContext) -> Option<[f32; STAB_FEATURES.len()]> {
    let s = c.spy;
    let ta = c.attack_tick;
    let h = s.partition_point(|x| x.tick <= ta).checked_sub(1)?;
    if ta - s[h].tick > MAX_ATTACK_SAMPLE_GAP || h < 4 {
        return None;
    }
    let victim_yaw_at = |t: u32| record_at(c.victim, i64::from(t)).map(|v| c.victim[v].yaw);
    let vyaw = victim_yaw_at(ta)?;
    let mut directions = Directions::new(s);

    // lag compensation: smallest victim record lag at which the stab is possible (with / without the angle
    // conditions), from the spy's samples around the attack tick
    let spy_att = [h, h - 1, (h + 1).min(s.len() - 1)]
        .map(|i| (s[i].tick + 1 >= ta && s[i].tick <= ta + 1).then(|| (&s[i], directions.get(i), facing(s[i].yaw))));
    let victim_facings = [ta, ta.saturating_sub(1), ta + 1, c.hurt_tick].map(|t| victim_yaw_at(t).map(facing));
    let mut valid_lag = None;
    let mut range_lag = None;
    'records: for v in c.victim.iter().rev().filter(|v| v.tick <= ta && ta - v.tick <= MAX_STAB_LAG) {
        let lag = ta - v.tick;
        for &(sp, direction, spy_facing) in spy_att.iter().flatten() {
            if !knife_reaches(sp, direction, v) {
                continue;
            }
            range_lag.get_or_insert(lag);
            if victim_facings.iter().flatten().any(|&facing| dots_ok(backstab_dots(sp, spy_facing, v, facing))) {
                valid_lag = Some(lag);
                break 'records;
            }
        }
    }
    let lag = valid_lag.or(range_lag).unwrap_or(c.ping_ticks.round().max(0.0) as u32);
    let rec = |t: u32| record_at(c.victim, i64::from(t) - i64::from(lag));
    let vi = rec(s[h].tick)?;
    let v0 = &c.victim[vi];

    let yaw_err = yaw_error(&s[h], v0);
    let pitch_err = pitch_error(&s[h], v0);
    let err_at = |i: usize| rec(s[i].tick).map_or(f32::NAN, |v| yaw_error(&s[i], &c.victim[v]));
    let back = |ticks: u32| (0..h).rev().find(|&i| s[i].tick + ticks <= s[h].tick);
    let yaw_err_m1 = err_at(h - 1);
    let yaw_err_m4 = back(4).map_or(f32::NAN, err_at);
    let yaw_err_p2 = (h + 1..s.len()).find(|&i| s[i].tick >= s[h].tick + 2).map_or(f32::NAN, err_at);

    // aim point the view matches best over the victim's recent records (the record a backtracking aimbot
    // aimed at is unknown)
    let mut yaw_err_best = f32::NAN;
    let mut best = None;
    for v in c.victim.iter().filter(|v| v.tick <= s[h].tick && s[h].tick - v.tick <= MAX_AIM_LAG) {
        let ye = yaw_error(&s[h], v);
        if !(ye >= yaw_err_best) {
            yaw_err_best = ye;
            best = Some(v);
        }
    }
    let pitch_err_best = best.map_or(f32::NAN, |v| pitch_error(&s[h], v));
    let best_lag = best.map_or(f32::NAN, |v| (s[h].tick - v.tick) as f32);

    // view motion
    let mut rate = |i: usize| {
        let angle = angle_between(directions.get(i + 1), directions.get(i));
        (angle / f64::from((s[i + 1].tick - s[i].tick).max(1))) as f32
    };
    let step_atk = rate(h - 1);
    let mut pre: Vec<f64> = (0..h - 1).filter(|&i| s[i].tick + 12 >= s[h].tick).map(|i| f64::from(rate(i))).collect();
    sort_numbers(&mut pre);
    let pre_med = sorted_quantile(&pre, 0.5) as f32;
    let post_step = (h..(h + 3).min(s.len() - 1)).map(&mut rate).fold(f32::NAN, f32::max);
    let stillness = step_atk / pre_med.max(MIN_STEP);
    let step_m1 = rate(h - 2);
    let turn_8 = back(8).map_or(f32::NAN, |i| angle_between(directions.get(h), directions.get(i)) as f32);
    let post_ratio = post_step / step_atk.max(MIN_STEP);

    // how long the stab had been possible (at the same victim lag) and in range before the attack
    let mut possible = Possible {
        spy: s,
        victim: c.victim,
        lag,
        known: vec![0; h + 1],
        spy_yaw: LastAngle::default(),
        victim_yaw: LastAngle::default(),
    };
    let mut run = |dots: bool| {
        if !possible.at(h, dots, &mut directions) {
            return f32::NAN;
        }
        let mut j = h;
        while j > 0 && s[j - 1].tick + LOOKBACK >= ta && possible.at(j - 1, dots, &mut directions) {
            j -= 1;
        }
        (ta - s[j].tick) as f32
    };
    let valid_run = run(true);
    let range_run = run(false);
    let (mut window, mut valid) = (0, 0);
    for i in (0..h).rev().filter(|&i| s[i].tick + 30 >= ta) {
        window += 1;
        valid += usize::from(possible.at(i, true, &mut directions));
    }
    let valid_frac = if window == 0 { f32::NAN } else { valid as f32 / window as f32 };

    // knife readiness: ticks since m_bReadyToBackstab rose (when raised at the attack)
    let ready_at = |t: u32| c.ready.iter().rev().find(|&&(rt, _)| rt <= t).is_some_and(|&(_, r)| r);
    let had_ready = c.ready.iter().any(|&(t, r)| r && t + 60 >= c.hurt_tick && t <= c.hurt_tick)
        || ready_at(c.hurt_tick.saturating_sub(60));
    // the swing lowers the knife, so the readiness may already read false on the attack tick
    let react_ready = c.ready.iter().rev().find(|&&(t, r)| r && t <= ta).map_or(f32::NAN, |&(rise, _)| {
        let fall = c.ready.iter().find(|&&(t, r)| !r && t > rise).map(|&(t, _)| t);
        if fall.is_none_or(|f| f + 2 >= ta) { (ta - rise) as f32 } else { f32::NAN }
    });

    let excess = |l: Option<u32>| l.map_or(f32::NAN, |l| l as f32 - c.ping_ticks);
    let (behind_dot, facing_dot, view_dot) = backstab_dots(&s[h], facing(s[h].yaw), v0, facing(vyaw));

    // movement
    let spy_v = horizontal_velocity(s, h);
    let vic_v = horizontal_velocity(c.victim, vi);
    let speed = |v: Option<[f32; 2]>| v.map_or(f32::NAN, |v| v[0].hypot(v[1]));
    let (tx, ty) = (v0.pos[0] - s[h].pos[0], v0.pos[1] - s[h].pos[1]);
    let dist2d = tx.hypot(ty);
    let (ux, uy) = (tx / dist2d.max(1e-3), ty / dist2d.max(1e-3));
    let move_cos = spy_v.map_or(f32::NAN, |v| (v[0] * ux + v[1] * uy) / v[0].hypot(v[1]).max(1.0));
    let rel_lat = match (spy_v, vic_v) {
        (Some(a), Some(b)) => ((a[0] - b[0]) * -uy + (a[1] - b[1]) * ux).abs(),
        _ => f32::NAN,
    };

    let swings_before = c.swings.iter().filter(|&&t| t + 132 >= ta && t + 6 < ta).count() as f32;
    let since_prev_swing = c.swings.iter().rev().find(|&&t| t + 6 < ta).map_or(400.0, |&t| (ta - t).min(400) as f32);

    let impossible = (valid_lag.is_none() && range_lag.is_none()) as u8 as f32;
    Some([
        yaw_err, pitch_err, s[h].pitch.abs(), yaw_err_m1, yaw_err_m4, yaw_err_p2, step_atk, pre_med, stillness,
        post_step, post_ratio, valid_run, valid_frac, range_run, react_ready, had_ready as u8 as f32,
        excess(valid_lag), excess(range_lag), impossible, behind_dot, facing_dot, view_dot, speed(spy_v), speed(vic_v),
        move_cos, rel_lat, dist2d, swings_before, since_prev_swing, yaw_err_best, pitch_err_best, best_lag, step_m1,
        turn_8, c.ping_ticks,
    ])
}

/// Spy features from the spy's stab features (see `unit_feature_names`)
fn unit_features(stabs: &[&StabRecord], log: &SpyLog) -> Vec<f32> {
    let mut out = vec![0.0; AGGREGATED * 3];
    let mut column: Vec<f64> = Vec::with_capacity(stabs.len());
    for f in 0..AGGREGATED {
        column.clear();
        column.extend(stabs.iter().map(|s| f64::from(s.features[f])));
        sort_numbers(&mut column);
        for (i, q) in [0.5, 0.1, 0.9].into_iter().enumerate() {
            out[i * AGGREGATED + f] = sorted_quantile(&column, q) as f32;
        }
    }
    let n = stabs.len() as f32;
    let share = |pred: &dyn Fn(&[f32; STAB_FEATURES.len()]) -> bool| {
        stabs.iter().filter(|s| pred(&s.features)).count() as f32 / n
    };
    out.push(share(&|f| f[IDX_VALID_RUN] <= 1.0));
    out.push(share(&|f| f[IDX_YAW_ERR] <= 1.0 && f[IDX_PITCH_ERR] <= 1.0));
    out.push(share(&|f| f[IDX_STILLNESS] >= 6.0 && f[IDX_STEP_ATK] >= 5.0));
    out.push(share(&|f| f[IDX_LAG_EXCESS] > 14.0 || f[IDX_IMPOSSIBLE] > 0.5));
    out.push(share(&|f| f[IDX_HAD_READY] < 0.5));
    out.push(log.n_backstabs as f32 / log.n_swings.max(log.n_backstabs).max(1) as f32);
    out.push(log.n_backstabs as f32 / log.n_knife_hits.max(log.n_backstabs).max(1) as f32);
    out.push((1.0 + n).ln());
    out.push(share(&|f| f[IDX_PITCH_ABS] <= LEVEL_PITCH));
    out.push(share(&|f| f[IDX_YAW_ERR_BEST] <= 1.0));
    out
}

/// `m_bReadyToBackstab` of a knife entity
#[derive(Clone, Copy, Default, PartialEq)]
enum KnifeReady {
    /// No knife, or not received yet
    #[default]
    Unknown,
    Lowered,
    Raised,
}

pub struct MlAutoBackstab {
    params: Parameters,
    history: History,
    /// By entity index
    knife_ready: Box<[KnifeReady]>,
    logs: PerPlayer<SpyLog>,
    pending: Vec<PendingStab>,
    recorder: Option<u64>,
    knife_codes: PropCodes,
    anim_codes: PropCodes,
    knife_classes: ClassMap<bool>,
    anim_classes: ClassMap<bool>,
    /// Usable backstabs of the demo, in evaluation order
    pub stabs: Vec<StabRecord>,
    /// Spies with enough stabs, filled by `finish`
    pub units: Vec<UnitRecord>,
}

impl Default for MlAutoBackstab {
    fn default() -> Self {
        Self::new()
    }
}

impl MlAutoBackstab {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_score".to_string(), Parameter::Float(0.32)),
                ("min_stabs".to_string(), Parameter::Int(3)),
                ("max_detections".to_string(), Parameter::Int(20)),
            ]),
            history: History::default(),
            knife_ready: vec![KnifeReady::Unknown; MAX_ENTITIES].into_boxed_slice(),
            logs: PerPlayer::default(),
            pending: Vec::new(),
            recorder: None,
            knife_codes: PropCodes::default(),
            anim_codes: PropCodes::default(),
            knife_classes: ClassMap::default(),
            anim_classes: ClassMap::default(),
            stabs: Vec::new(),
            units: Vec::new(),
        }
    }

    /// Evaluates the pending stabs whose window has passed (all of them when `all`)
    fn flush(&mut self, now: u32, all: bool) {
        let mut i = 0;
        while i < self.pending.len() {
            if !all && self.pending[i].tick + EVAL_DELAY > now {
                i += 1;
                continue;
            }
            let p = self.pending.swap_remove(i);
            let log = self.logs.entry(p.spy);
            let attack_tick = attack_tick(&log.attacks, p.tick);
            let until = p.tick + EVAL_DELAY;
            let spy = self.history.between(p.spy, attack_tick.saturating_sub(LOOKBACK + 4), until);
            let victim = self.history.between(p.victim, attack_tick.saturating_sub(MAX_STAB_LAG + LOOKBACK + 4), until);
            let ctx = StabContext {
                spy: &spy,
                victim: &victim,
                attack_tick,
                hurt_tick: p.tick,
                ping_ticks: p.ping_ticks,
                ready: &log.ready,
                swings: &log.swings,
            };
            if let Some(features) = stab_features(&ctx) {
                self.stabs.push(StabRecord {
                    tick: p.tick,
                    attack_tick,
                    spy: p.spy_sid,
                    victim: p.victim_sid,
                    features,
                    score: f32::NAN,
                });
            }
        }
    }
}

/// Start of the final cluster of attack events at or before the hurt tick (the hurt event usually arrives
/// 1-3 ticks after the swing)
fn attack_tick(attacks: &VecDeque<u32>, hurt_tick: u32) -> u32 {
    let mut atk: Vec<u32> = attacks.iter().copied().filter(|&t| t + 6 >= hurt_tick && t <= hurt_tick).collect();
    atk.sort_unstable();
    atk.dedup();
    let Some(&last) = atk.last() else { return hurt_tick };
    let mut start = last;
    for &t in atk.iter().rev() {
        if start - t <= 2 {
            start = t;
        } else {
            break;
        }
    }
    start
}

impl<'a> CheatAlgorithm<'a> for MlAutoBackstab {
    fn algorithm_name(&self) -> &str {
        "fidoo/ml_autobackstab"
    }

    fn tooltip(&self) -> &'static str {
        "Scores each spectated spy's backstabs over the whole demo with a learned model of auto backstab use (stab on the first possible tick without raising the knife, view snapping onto the victim's origin, level pitch, backtracked records) and marks the most auto-backstab-like stabs."
    }

    // Never hidden by the global sliding window: aggregates its evidence per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }

    /// The scores aggregate all backstabs of the demo
    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::GameEvent, MessageType::TempEntities, MessageType::PacketEntities])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![
            PropInterest { class: is_knife_class, props: KNIFE_PROPS },
            PropInterest { class: is_anim_event, props: ANIM_PROPS },
        ])
    }

    fn init(&mut self) -> Result<(), Error> {
        let params = std::mem::take(&mut self.params);
        *self = Self::new();
        self.params = params;
        Ok(())
    }

    fn on_entities(&mut self, frame: &Frame, _: &CheatAnalyserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        self.knife_codes.sync(frame.tables, KNIFE_PROPS);
        self.knife_classes.sync(frame.tables, is_knife_class);
        for entity in frame.entities {
            let deleted = entity.update == UpdateType::Delete;
            if !deleted && !self.knife_classes.get(entity.class) {
                continue;
            }
            let Some(ready) = self.knife_ready.get_mut(entity.index as usize) else { continue };
            if deleted {
                *ready = KnifeReady::Unknown;
                continue;
            }
            for prop in frame.props(entity) {
                if self.knife_codes.get(prop) != 0 {
                    if let Some(value) = prop.value.int() {
                        *ready = if value != 0 { KnifeReady::Raised } else { KnifeReady::Lowered };
                    }
                }
            }
        }
        Ok(vec![])
    }

    fn on_temp_entities(&mut self, frame: &TempFrame, state: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        self.anim_codes.sync(frame.tables, ANIM_PROPS);
        self.anim_classes.sync(frame.tables, is_anim_event);
        let tick = u32::from(tick);
        // events are delta encoded against the previous event of the same class
        let mut prev_class = None;
        let (mut handle, mut event_id) = (0u32, 0i64);
        for event in frame.events {
            if prev_class != Some(event.class) {
                (handle, event_id) = (0, 0);
                prev_class = Some(event.class);
            }
            if !self.anim_classes.get(event.class) {
                continue;
            }
            for prop in frame.props(event) {
                match (self.anim_codes.get(prop), prop.value.int()) {
                    (ANIM_PLAYER, Some(value)) => handle = u32::try_from(value).unwrap_or(handle),
                    (ANIM_EVENT, Some(value)) => event_id = value,
                    _ => {}
                }
            }
            // PLAYERANIMEVENT_ATTACK_PRIMARY; a backstab sends PLAYERANIMEVENT_CUSTOM_GESTURE instead
            // (CTFKnife::SendPlayerAnimEvent)
            if event_id != ANIM_ATTACK_PRIMARY && event_id != ANIM_CUSTOM_GESTURE {
                continue;
            }
            let Some(index) = state.fast.player_index(handle_to_entid(handle)) else { continue };
            let (Some(player), Some(fast)) = (state.players.get(index), state.fast.players.get(index)) else { continue };
            if player.class != Class::Spy || fast.pid == NO_PID {
                continue;
            }
            self.knife_classes.sync(frame.tables, is_knife_class);
            let knife = player
                .active_weapon
                .and_then(|weapon| state.fast.weapon(weapon))
                .is_some_and(|weapon| self.knife_classes.get(weapon.class));
            if event_id == ANIM_CUSTOM_GESTURE && !knife {
                continue;
            }
            let log = self.logs.entry(fast.pid);
            if log.attacks.back() != Some(&tick) {
                log.attacks.push_back(tick);
            }
            if knife && log.swings.back().is_none_or(|&t| t + SWING_MERGE <= tick) {
                log.swings.push_back(tick);
                log.n_swings += 1;
            }
        }
        Ok(vec![])
    }

    fn on_message(&mut self, message: &Message, state: &CheatAnalyserState, _: &ParserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        let Message::GameEvent(GameEventMessage { event: GameEvent::PlayerHurt(h), .. }) = message else {
            return Ok(vec![]);
        };
        let knife_hit = h.weapon_id == 7 || h.custom == 2;
        if !knife_hit || h.damage_amount == 0 {
            return Ok(vec![]);
        }
        let (Some(a), Some(v)) = (state.fast.pid_of_userid(h.attacker), state.fast.pid_of_userid(h.user_id)) else {
            return Ok(vec![]);
        };
        let spy_sid = state.fast.sid(a);
        if a == v || spy_sid == 0 || Some(spy_sid) == self.recorder {
            return Ok(vec![]);
        }
        let spy = state.fast_players().find(|(p, fast)| fast.pid == a && p.state == PlayerState::Alive);
        let victim = state.fast_players().find(|(_, fast)| fast.pid == v);
        let (Some((ap, _)), Some((vp, _))) = (spy, victim) else {
            return Ok(vec![]);
        };
        if ap.class != Class::Spy || ap.team == vp.team || !ap.in_pvs || ap.is_taunting() {
            return Ok(vec![]);
        }
        let log = self.logs.entry(a);
        log.sid = spy_sid;
        log.n_knife_hits += 1;
        if h.custom != 2 {
            return Ok(vec![]);
        }
        log.n_backstabs += 1;
        let tick = u32::from(tick);
        let guard = &state.fast.guard;
        if guard.spawned(a, tick) < MIN_SINCE_SPAWN
            || guard.teleported(a, tick) < MIN_SINCE_TELEPORT
            || guard.teleported(v, tick) < MIN_SINCE_TELEPORT
        {
            return Ok(vec![]);
        }
        self.pending.push(PendingStab {
            tick,
            spy: a,
            victim: v,
            spy_sid,
            victim_sid: state.fast.sid(v),
            ping_ticks: f32::from(ap.ping) / 15.0,
        });
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        if self.recorder.is_none() {
            self.recorder = resolve_recorder_sid(state);
        }
        let tick = u32::from(state.tick);
        let pending = &self.pending;
        self.history.begin_tick(tick, state.players.len(), || {
            let oldest_stab = pending.iter().map(|p| p.tick).fold(tick, u32::min);
            oldest_stab.saturating_sub(NEEDED_TICKS)
        });
        for (player, fast) in state.fast_players() {
            if !player.in_pvs || player.state != PlayerState::Alive || fast.pid == NO_PID {
                continue;
            }
            if player.class == Class::Spy {
                let ready = player.active_weapon.and_then(|weapon| self.knife_ready.get(usize::from(weapon)));
                if let Some(&ready @ (KnifeReady::Lowered | KnifeReady::Raised)) = ready {
                    let ready = ready == KnifeReady::Raised;
                    let log = self.logs.entry(fast.pid);
                    if ready != log.ready_now {
                        log.ready_now = ready;
                        log.ready.push_back((tick, ready));
                    }
                }
            }
            self.history.push(fast.pid, state.fast_sim_tick(player, fast), player);
        }
        if tick % 64 == 0 {
            for (_, log) in self.logs.iter_mut() {
                while log.attacks.front().is_some_and(|&t| t + LOG_TICKS < tick) {
                    log.attacks.pop_front();
                }
                while log.swings.front().is_some_and(|&t| t + LOG_TICKS < tick) {
                    log.swings.pop_front();
                }
                // keep the latest transition so the current state stays known
                while log.ready.len() > 1 && log.ready[1].0 + LOG_TICKS < tick {
                    log.ready.pop_front();
                }
            }
        }
        if !self.pending.is_empty() {
            self.flush(tick, false);
        }
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        self.flush(u32::MAX, true);
        let min_score = get_parameter_value::<f32>(&self.params, "min_score");
        let min_stabs = get_parameter_value::<i32>(&self.params, "min_stabs").max(1) as usize;
        let max_detections = get_parameter_value::<i32>(&self.params, "max_detections").max(1) as usize;
        if self.stabs.is_empty() {
            return Ok(vec![]);
        }
        let model = model();
        if let Some(m) = model {
            for s in &mut self.stabs {
                s.score = m.stab.probability(&s.features);
            }
        }
        let mut spies: Vec<u64> = self.stabs.iter().map(|s| s.spy).collect();
        spies.sort_unstable();
        spies.dedup();
        let mut detections = Vec::new();
        let empty = SpyLog::default();
        for spy in spies {
            let stabs: Vec<&StabRecord> = self.stabs.iter().filter(|s| s.spy == spy).collect();
            if stabs.len() < min_stabs {
                continue;
            }
            let log = self.logs.iter().map(|(_, log)| log).find(|log| log.sid == spy).unwrap_or(&empty);
            let features = unit_features(&stabs, log);
            let score = model.map_or(f32::NAN, |m| m.unit.probability(&features));
            self.units.push(UnitRecord {
                player: spy,
                n_stabs: stabs.len(),
                n_swings: log.n_swings,
                n_knife_hits: log.n_knife_hits,
                features,
                score,
            });
            if !(score >= min_score) {
                continue;
            }
            let mut top = stabs.clone();
            top.sort_by(|a, b| b.score.total_cmp(&a.score));
            for s in top.into_iter().take(max_detections) {
                let f = &s.features;
                let opt = |v: f32| if v.is_nan() { None } else { Some(v) };
                detections.push(Detection {
                    tick: s.tick,
                    algorithm: "fidoo/ml_autobackstab".to_string(),
                    player: spy,
                    data: json!({
                        "score": score,
                        "stab_score": s.score,
                        "stabs": stabs.len(),
                        "swings": log.n_swings,
                        "target": s.victim,
                        "attack_tick": s.attack_tick,
                        "yaw_error_deg": f[IDX_YAW_ERR],
                        "pitch_error_deg": f[IDX_PITCH_ERR],
                        "snap_deg_per_tick": f[IDX_STEP_ATK],
                        "return_deg_per_tick": opt(f[IDX_POST_STEP]),
                        "possible_for_ticks": opt(f[IDX_VALID_RUN]),
                        "in_range_for_ticks": opt(f[IDX_RANGE_RUN]),
                        "knife_ready_ticks": opt(f[IDX_REACT_READY]),
                        "lag_excess_ticks": opt(f[IDX_LAG_EXCESS]),
                        "distance": f[IDX_DIST2D].round(),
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

    fn sample(tick: u32, x: f32, yaw: f32, pitch: f32) -> Sample {
        Sample { tick, pos: [x, 0.0, 0.0], yaw, pitch, ducking: false }
    }

    #[test]
    fn aim_error_zero_at_origin_level() {
        let spy = sample(0, -50.0, 0.0, 0.0);
        let v = sample(0, 0.0, 0.0, 0.0);
        assert!(yaw_error(&spy, &v) < 1e-4 && pitch_error(&spy, &v) < 1e-4);
        assert!(knife_reaches(&spy, Directions::new(&[spy]).get(0), &v));
        assert!(dots_ok(backstab_dots(&spy, facing(spy.yaw), &v, facing(0.0))));
        assert!(!dots_ok(backstab_dots(&spy, facing(spy.yaw), &v, facing(180.0))));
    }

    #[test]
    fn instant_stab_has_zero_valid_run() {
        // spy walks up behind a static victim; the view turns onto the back only on the attack tick
        let spy: Vec<Sample> = (0..=70u32).map(|t| sample(t, -50.0, if t < 70 { 90.0 } else { 0.0 }, 0.0)).collect();
        let victim: Vec<Sample> = (0..=80u32).map(|t| sample(t, 0.0, 0.0, 0.0)).collect();
        let ready = VecDeque::new();
        let swings = VecDeque::new();
        let c = StabContext { spy: &spy, victim: &victim, attack_tick: 70, hurt_tick: 71, ping_ticks: 2.0, ready: &ready, swings: &swings };
        let f = stab_features(&c).unwrap();
        assert_eq!(f[IDX_VALID_RUN], 0.0);
        assert!(f[IDX_YAW_ERR] < 1e-3);
        assert!(f[IDX_STEP_ATK] > 50.0);
        assert_eq!(f[IDX_HAD_READY], 0.0);
        assert_eq!(f.len(), STAB_FEATURES.len());
    }

    #[test]
    fn unit_features_match_names() {
        let s = StabRecord { tick: 0, attack_tick: 0, spy: 1, victim: 2, features: [0.0; STAB_FEATURES.len()], score: 0.0 };
        assert_eq!(unit_features(&[&s], &SpyLog::default()).len(), unit_feature_names().len());
    }

    #[test]
    fn model_is_usable() {
        assert!(model().is_some());
    }

    /// The ring keeps what a pending stab needs, also when it has to grow.
    #[test]
    fn history_keeps_needed_samples() {
        let player = Player::default();
        let mut history = History::default();
        for tick in 1..=920u32 {
            // A stab at tick 800 stays pending for the rest
            history.begin_tick(tick, 40, || tick.min(800).saturating_sub(NEEDED_TICKS));
            for pid in 0..40u16 {
                history.push(pid, i64::from(tick / 2), &player);
            }
        }
        let ticks: Vec<u32> = history.between(7, 800 - NEEDED_TICKS, 810).iter().map(|s| s.tick).collect();
        // Samples more than HISTORY_TICKS before the newest one (tick 920) don't count
        let expected: Vec<u32> = (800 - NEEDED_TICKS..=810).filter(|t| t % 2 == 0 && t + HISTORY_TICKS >= 920).collect();
        assert_eq!(ticks, expected);
        assert!(history.ring.len() > 2048);
    }

    /// A sample from the signon packets keeps the player's later ones until the ticks have passed it.
    #[test]
    fn history_after_signon() {
        let player = Player::default();
        let mut history = History::default();
        for tick in std::iter::once(500).chain(0..=700) {
            history.begin_tick(tick, 1, || 0);
            history.push(0, if tick == 500 { -1 } else { i64::from(tick) }, &player);
            let ticks: Vec<u32> = history.between(0, 100, 10_000).iter().map(|s| s.tick).collect();
            if history.newest > 1 {
                let from = if tick <= 500 + HISTORY_TICKS { 100 } else { tick - HISTORY_TICKS };
                let signon = (tick <= 500 + HISTORY_TICKS).then_some(500);
                let expected: Vec<u32> = signon.into_iter().chain(from..=tick).collect();
                assert_eq!(ticks, expected, "{tick}");
            }
        }
    }
}
