//! Learned projectile silent aim detection. See docs/ml_psilent.md.
//!
//! A pSilent cheat writes the aim into the one usercmd that fires and chokes it (Amalgam `G::PSilentAngles`,
//! `Ticks.cpp ManagePacket`), so the following cmd restores the player's view and only that one is networked in
//! `m_angEyeAngles`. The projectile keeps the fired direction in `m_vInitialVelocity`.
//!
//! The server derives a rocket-like launch direction from the fired view only (`GetProjectileFireSetup`):
//! `forward * (d - x) - right * y - up * z`, where (x, y, z) is the muzzle offset of the weapon and d the length of
//! the eye trace (200..2000 units; a shorter trace falls back to 2000). The eye position cancels out, so the distance
//! between a view and the launch needs no position, eye height or lag correction.
//!
//! Every launch is compared with the player's networked view path around it. Lag, batched usercmds and hidden flicks
//! are not excused by rules: their measurements (update gaps, turn speed, reach) are features of the launch.
//! `examples/dump_ml_psilent_features.rs` dumps the same features for training.
//!
//! One shared ring holds the views of all players, a tick writes one frame. Launches whose deviation is too small to
//! be scored are only counted, the other features are computed for the rest.

use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::message::packetentities::{EntityId, UpdateType};
use tf_demo_parser::demo::parser::analyser::Class;
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{BoosterJson, ClassMap, Compare, Forest, Frame, PropCodes, PropInterest, PropPattern, PropValue, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, keeps_training_data, Parameter, Parameters};
use crate::util::helpers::{handle_to_entid, resolve_recorder_sid, FxHashMap};

/// Ticks of view kept before and after a launch
const PRE_TICKS: i32 = 40;
const POST_TICKS: i32 = 36;
const HISTORY_TICKS: usize = (PRE_TICKS + POST_TICKS + 8) as usize;
/// Frames in the ring, a power of two above `HISTORY_TICKS`
const RING_FRAMES: usize = 128;
/// Largest update gap (ticks) whose chord still counts as a view path
const MAX_CHORD_GAP: i64 = 16;
const MAX_OWNER_DISTANCE: f32 = 115.0;
/// Eye trace lengths of `GetProjectileFireSetup`: the end point is used when the trace fraction is above 0.1
const MIN_TRACE: f32 = 200.0;
const MAX_TRACE: f32 = 2000.0;
/// Random part of a pipe's launch velocity (FirePipeBomb)
const PIPE_UP: f32 = 200.0;
const PIPE_NOISE: f32 = 10.0;
/// Only launches at least this far (degrees) off the chord of the update pair around them are scored
const CANDIDATE_DEVIATION: f32 = 0.5;
/// Deviation of a launch with no measurable path
const MAX_DEVIATION: f32 = 180.0;
/// Launch spread (degrees) of projectiles whose direction comes from `m_angRotation`
const ROTATION_NOISE: f32 = 3.0;
const MIN_LAUNCH_SPEED: f32 = 300.0;
/// `DT_TFBaseRocket::m_vInitialVelocity` (12-bit) and `DT_TFWeaponBaseGrenadeProj::m_vInitialVelocity`
/// (20-bit) both network each component in `[-3000.0, 3000.0]`. A component hitting that limit is
/// clamped while the other axes are not, which bends the apparent launch direction (e.g. speed perks
/// on `arena_perks` or MvM/custom servers).
const INITIAL_VELOCITY_CLAMP: f32 = 2999.5;
const MAX_RATIO: f32 = 50.0;
const MIN_DIVISOR: f32 = 0.25;
/// A launch key seen this many ticks ago belongs to an earlier projectile (Delete events can be missed)
const KEY_EXPIRY_TICKS: u32 = 4000;
/// Huntsman arrow speed at full charge (`CTFCompoundBow::GetProjectileSpeed`, 1800..2600). A bow
/// can only be overcharged (held >= 5 s) once it is fully charged, so slower arrows have no spread.
const BOW_FULL_CHARGE_SPEED: f32 = 2600.0;
/// Tolerance for the quantised m_vInitialVelocity.
const BOW_SPEED_TOLERANCE: f32 = 15.0;
/// TF_ARROW_MAX_CHARGE_TIME (5 s) at 66.67 ticks/s, minus slack for cond update delays.
const BOW_OVERCHARGE_TICKS: u32 = 320;
/// The aiming cond is removed when the arrow fires, possibly in an update before the projectile.
const BOW_RELEASE_SLACK_TICKS: u32 = 4;
const TF_COND_AIMING: u32 = 1 << 0;

const KIND_ROCKET: u8 = 0;
const KIND_PIPE: u8 = 1;
const KIND_STICKY: u8 = 2;
const KIND_FLARE: u8 = 3;
const KIND_ARROW: u8 = 4;
const KIND_BOLT: u8 = 5;
const KIND_ENERGY_BALL: u8 = 6;
const KIND_ENERGY_RING: u8 = 7;
const KIND_ORB: u8 = 8;
const KIND_FIREBALL: u8 = 9;

static MODEL: OnceLock<Option<Model>> = OnceLock::new();

/// Per-launch features, in the order computed by `features`. A = last view update before the batch that delivered
/// the projectile, B = first update at or after the launch tick. Angles in degrees, gaps in sim ticks.
pub const SHOT_FEATURES: [&str; 49] = [
    "kind", "launch_pitch", "view_pitch", "dev_a", "dev_b", "dev_ab", "dev_pa", "dev_bn", "dev_tight", "dev_w5",
    "dev_w10", "dev_w18", "dev_w32", "raw_b", "span_ab", "gap_ab", "gap_pre", "gap_post", "b_delay", "out", "back",
    "back_cos", "in_cos", "ab_cos", "next_move", "v_pre", "v_post", "reach_ratio", "noise", "dev_ratio", "gap_med",
    "gap_max", "update_share", "ping_ticks", "on_ground", "ducking", "speed_h", "dvz", "owner_dist", "origin_err",
    "origin_side", "spike", "miss_launch", "miss_view", "enemy_dist", "enemy_ang_launch", "enemy_ang_view",
    "speed", "n_pre",
];

/// Player features, see `unit_features`
pub const UNIT_FEATURES: [&str; 26] = [
    "n_launches", "n_cand", "cand_share", "k3", "k5", "k7", "k9", "s5", "s9", "top1", "top2", "top3", "top5", "sum_log",
    "sum_p", "dev_med_k5", "dev_max", "k_d2", "k_d6", "s_d2", "k_w6", "s_w6", "gap_med", "gap_ab_med", "ratio_p90",
    "down_share",
];
const IDX_KIND: usize = 0;
const IDX_LAUNCH_PITCH: usize = 1;
const IDX_DEV_AB: usize = 5;
const IDX_DEV_TIGHT: usize = 8;
const IDX_DEV_W32: usize = 12;
const IDX_GAP_AB: usize = 15;
const IDX_REACH: usize = 27;
const IDX_DEV_RATIO: usize = 29;
const IDX_GAP_MED: usize = 30;

pub fn unit_feature_names() -> Vec<String> {
    UNIT_FEATURES.iter().map(|s| s.to_string()).collect()
}

/// View and movement of a player at one tick
#[derive(Clone, Copy)]
struct Sample {
    /// Simulation tick. Only differences are used, so the upper bits don't matter.
    sim: i32,
    yaw: f32,
    /// As networked, see `signed_pitch`
    pitch: f32,
    pos: [f32; 3],
    flags: u8,
}

const USABLE: u8 = 1;
const ON_GROUND: u8 = 2;
const DUCKING: u8 = 4;

/// All players at one tick, in the order of `CheatAnalyserState::players`. Players are only ever added to that list,
/// so a player is in every frame from the first one on.
#[derive(Clone, Default)]
struct HistoryFrame {
    tick: u32,
    samples: Vec<Sample>,
}

/// A view change or a new simulation tick of the player
#[derive(Clone, Copy, Debug)]
struct ViewUpdate {
    tick: u32,
    sim: i64,
    yaw: f32,
    pitch: f32,
}

#[derive(Clone, Debug)]
pub struct LaunchFeatures {
    pub tick: u32,
    pub player: u64,
    pub weapon: String,
    pub recorder: bool,
    pub features: [f32; SHOT_FEATURES.len()],
    pub score: f32,
    /// (tick offset, sim offset, yaw - launch yaw, pitch - launch pitch), only with `MlPsilent::dump_paths`
    pub path: Vec<(i32, i32, f32, f32)>,
}

#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub player: u64,
    pub n_launches: usize,
    pub features: Vec<f32>,
    pub score: f32,
}

struct Model {
    unit: Forest,
    shot: Forest,
}

impl Model {
    fn load() -> Option<Self> {
        #[derive(Deserialize)]
        struct ModelJson {
            unit: BoosterJson,
            shot: BoosterJson,
        }
        let json: ModelJson = serde_json::from_str(include_str!("../../../assets/ml_psilent_model.json")).ok()?;
        if json.unit.features != unit_feature_names() || json.shot.features != SHOT_FEATURES {
            return None;
        }
        Some(Self {
            unit: Forest::new(&json.unit.trees, UNIT_FEATURES.len(), Compare::F64)?,
            shot: Forest::new(&json.shot.trees, SHOT_FEATURES.len(), Compare::F64)?,
        })
    }
}

fn model() -> Option<&'static Model> {
    MODEL.get_or_init(Model::load).as_ref()
}

fn wrap180(a: f32) -> f32 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

/// Forward, right and up of a view (Source's AngleVectors, roll 0)
fn angle_vectors(yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let (sy, cy) = yaw.to_radians().sin_cos();
    let (sp, cp) = pitch.to_radians().sin_cos();
    ([cp * cy, cp * sy, -sp], [sy, -cy, 0.0], [sp * cy, sp * sy, cp])
}

/// Source's angles of a direction (pitch positive = down)
fn vector_angles(v: [f32; 3]) -> (f32, f32) {
    (v[1].atan2(v[0]).to_degrees(), (-v[2]).atan2((v[0] * v[0] + v[1] * v[1]).sqrt()).to_degrees())
}

/// Angle (degrees) between two unit vectors
fn angle_between(a: [f32; 3], b: [f32; 3]) -> f32 {
    dot3(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// View change in mouse space: wrapped yaw scaled to arc length at the mean pitch, and pitch
fn mouse(from: (f32, f32), to: (f32, f32)) -> (f32, f32) {
    let scale = ((from.1 + to.1) * 0.5).to_radians().cos();
    (wrap180(to.0 - from.0) * scale, to.1 - from.1)
}

fn cos2(a: (f32, f32), b: (f32, f32)) -> f32 {
    let (la, lb) = (a.0.hypot(a.1), b.0.hypot(b.1));
    if la < 1e-3 || lb < 1e-3 {
        return f32::NAN;
    }
    (a.0 * b.0 + a.1 * b.1) / (la * lb)
}

fn point_segment(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let ab = (b.0 - a.0, b.1 - a.1);
    let l2 = ab.0 * ab.0 + ab.1 * ab.1;
    let t = if l2 > 0.0 { (((p.0 - a.0) * ab.0 + (p.1 - a.1) * ab.1) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p.0 - a.0 - ab.0 * t).hypot(p.1 - a.1 - ab.1 * t)
}

/// Muzzle offset of a projectile: forward, right candidates (flipped view models, centre fire), up (standing, ducked)
fn muzzle(kind: u8) -> (f32, &'static [f32], [f32; 2]) {
    match kind {
        KIND_ROCKET => (23.5, &[12.0, -12.0, 0.0], [-3.0, 8.0]),
        KIND_FLARE => (23.5, &[12.0, -12.0], [-3.0, 8.0]),
        KIND_ARROW | KIND_BOLT => (23.5, &[-8.0, 8.0, 0.0], [-3.0, -2.0]),
        KIND_ENERGY_BALL | KIND_ENERGY_RING => (23.5, &[-8.0, 8.0], [-3.0, 8.0]),
        KIND_PIPE | KIND_STICKY => (16.0, &[8.0, -8.0], [-6.0, -6.0]),
        _ => (23.5, &[0.0], [0.0, 0.0]),
    }
}

type Axes = ([f32; 3], [f32; 3], [f32; 3]);

/// Launch line of one projectile
#[derive(Clone, Copy, Debug)]
struct Launch {
    kind: u8,
    dir: [f32; 3],
    speed: f32,
    angles: (f32, f32),
}

impl Launch {
    /// Smallest angle (degrees) between the launch and any launch direction the view can produce
    fn deviation(&self, yaw: f32, pitch: f32) -> f32 {
        self.deviation_from(&angle_vectors(yaw, pitch))
    }

    /// `deviation` of the view with these `angle_vectors`
    fn deviation_from(&self, (f, r, u): &Axes) -> f32 {
        let along = dot3(self.dir, *f);
        if along < 0.5 {
            return along.clamp(-1.0, 1.0).acos().to_degrees();
        }
        let p = (dot3(self.dir, *r) / along, dot3(self.dir, *u) / along);
        let distance = match self.kind {
            KIND_PIPE | KIND_STICKY => {
                let forward = (self.speed * self.speed - PIPE_UP * PIPE_UP).max(1.0).sqrt();
                let noise = PIPE_NOISE / forward;
                let up = PIPE_UP / forward;
                let dx = (p.0.abs() - noise).max(0.0);
                let dy = ((p.1 - up).abs() - noise).max(0.0);
                dx.hypot(dy)
            }
            // networked as a coarse rotation, spread over about +-2.5 degrees in both axes
            KIND_ORB | KIND_FIREBALL => {
                let noise = ROTATION_NOISE.to_radians().tan();
                (p.0.abs() - noise).max(0.0).hypot((p.1.abs() - noise).max(0.0))
            }
            kind => {
                let (x, sides, ups) = muzzle(kind);
                let mut best = f32::INFINITY;
                for &y in sides {
                    for z in ups {
                        let far = (-y / (MAX_TRACE - x), -z / (MAX_TRACE - x));
                        let near = (-y / (MIN_TRACE - x), -z / (MIN_TRACE - x));
                        best = best.min(point_segment(p, near, far));
                    }
                }
                best
            }
        };
        distance.atan().to_degrees()
    }

    /// Smallest deviation along the straight path between two views, where `from_a` is the one of `a`. None as soon
    /// as one is below `limit`.
    fn chord(&self, a: &ViewUpdate, b: &ViewUpdate, from_a: f32, limit: f32) -> Option<f32> {
        let mut best = f32::INFINITY.min(from_a);
        if best < limit {
            return None;
        }
        let (dy, dp) = (wrap180(b.yaw - a.yaw), b.pitch - a.pitch);
        if dy == 0.0 && dp == 0.0 {
            return Some(best); // the same view all along
        }
        let span = dy.abs().max(dp.abs());
        let steps = ((span / 0.25).ceil() as usize).clamp(1, 32);
        for i in (1..=steps).rev() {
            let t = i as f32 / steps as f32;
            best = best.min(self.deviation(a.yaw + dy * t, a.pitch + dp * t));
            if best < limit {
                return None;
            }
        }
        Some(best)
    }
}

/// Everything the features of one launch need; samples are complete once the post-launch window has passed
#[derive(Clone, Debug)]
struct Pending {
    tick: u32,
    player: u64,
    /// Index in `CheatAnalyserState::players`
    index: usize,
    weapon: String,
    recorder: bool,
    launch: Launch,
    origin: [f32; 3],
    /// Lead-corrected centres of the enemies in PVS at the launch
    targets: Vec<[f32; 3]>,
    ping: u16,
    view_height: f32,
}

fn gap_of(a: &ViewUpdate, b: &ViewUpdate) -> i64 {
    let sim = b.sim - a.sim;
    if (1..=200).contains(&sim) {
        sim
    } else {
        i64::from(b.tick.saturating_sub(a.tick)).max(1)
    }
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    values.sort_by(f32::total_cmp);
    let m = values.len() / 2;
    if values.len() % 2 == 1 {
        values[m]
    } else {
        (values[m - 1] + values[m]) * 0.5
    }
}

/// Miss distance (units) of a ray from a target centre; gravity projectiles only count the horizontal miss
fn ray_miss(origin: [f32; 3], dir: [f32; 3], target: [f32; 3], gravity: bool) -> f32 {
    let (mut w, mut d) = (sub3(target, origin), dir);
    if gravity {
        w[2] = 0.0;
        d[2] = 0.0;
        let l = len3(d).max(1e-3);
        d = [d[0] / l, d[1] / l, 0.0];
    }
    let t = dot3(w, d).max(0.0);
    len3(sub3(w, [d[0] * t, d[1] * t, d[2] * t]))
}

/// Pitch in -90..90, positive = down
fn signed_pitch(pitch: f32) -> f32 {
    if pitch > 180.0 {
        pitch - 360.0
    } else {
        pitch
    }
}

/// The player's view path around a launch
#[derive(Default)]
struct ViewPath {
    /// The contiguous usable samples around the launch, with their tick
    stretch: Vec<(u32, Sample)>,
    /// Index of the latest one at the launch
    at_launch: usize,
    updates: Vec<ViewUpdate>,
    /// `angle_vectors` and deviation from the launch of every update, only for launches that are scored
    axes: Vec<Axes>,
    deviations: Vec<f32>,
}

impl ViewPath {
    /// Reads the path from the frames of the history (oldest first). Returns the index of the first update at or
    /// after the launch; None without one or without an update before it.
    fn read<'a>(&mut self, p: &Pending, frames: impl Iterator<Item = &'a HistoryFrame>) -> Option<usize> {
        self.stretch.clear();
        self.updates.clear();
        let mut at_launch = None;
        for frame in frames {
            let Some(sample) = frame.samples.get(p.index) else {
                continue;
            };
            if frame.tick + (PRE_TICKS as u32) < p.tick || frame.tick > p.tick + POST_TICKS as u32 {
                continue;
            }
            // only the contiguous usable stretch around the launch (death, respawn, PVS gaps end the path)
            if sample.flags & USABLE == 0 {
                if frame.tick > p.tick {
                    break;
                }
                self.stretch.clear();
                at_launch = None;
                continue;
            }
            if frame.tick <= p.tick {
                at_launch = Some(self.stretch.len());
            }
            self.stretch.push((frame.tick, *sample));
        }
        self.at_launch = at_launch?;
        for &(tick, s) in &self.stretch {
            let (sim, yaw, pitch) = (i64::from(s.sim), s.yaw, signed_pitch(s.pitch));
            if let Some(last) = self.updates.last() {
                if last.sim == sim && (last.yaw - yaw).abs() < 0.001 && (last.pitch - pitch).abs() < 0.001 {
                    continue;
                }
            }
            self.updates.push(ViewUpdate { tick, sim, yaw, pitch });
        }
        self.updates.iter().position(|u| u.tick >= p.tick).filter(|&b| b > 0)
    }

    /// Smallest deviation between the updates `i` and `i + 1`, None when it is below `limit`
    fn chord(&self, l: &Launch, i: usize, limit: f32) -> Option<f32> {
        let (a, b) = (&self.updates[i], &self.updates[i + 1]);
        if gap_of(a, b) > MAX_CHORD_GAP {
            return Some(f32::INFINITY);
        }
        let from_a = self.deviations.get(i).copied().unwrap_or_else(|| l.deviation(a.yaw, a.pitch));
        l.chord(a, b, from_a, limit)
    }

    /// The features of a launch whose first update at or after it is `b`
    fn features(&mut self, p: &Pending, b: usize, dev_ab: f32) -> [f32; SHOT_FEATURES.len()] {
        let l = &p.launch;
        self.axes.clear();
        self.axes.extend(self.updates.iter().map(|u| angle_vectors(u.yaw, u.pitch)));
        self.deviations.clear();
        self.deviations.extend(self.axes.iter().map(|axes| l.deviation_from(axes)));
        let (updates, axes, deviations, stretch) = (&self.updates, &self.axes, &self.deviations, &self.stretch);
        let (ub, ua) = (updates[b], updates[b - 1]);
        let up = (b >= 2).then(|| updates[b - 2]);
        let un = updates.get(b + 1).copied();
        let in_window = |i: usize, n: u32| updates[i + 1].tick + n >= p.tick && updates[i].tick <= p.tick + n;
        let chords: Vec<f32> = (0..updates.len() - 1)
            .map(|i| {
                if i == b - 1 {
                    dev_ab
                } else if i + 2 == b || i == b || in_window(i, 32) {
                    self.chord(l, i, f32::NEG_INFINITY).unwrap_or(f32::INFINITY)
                } else {
                    f32::INFINITY // in none of the windows
                }
            })
            .collect();
        let dev_pa = if b >= 2 { chords[b - 2] } else { f32::NAN };
        let dev_bn = chords.get(b).copied().unwrap_or(f32::NAN);
        let dev_tight = [dev_ab, dev_pa, dev_bn].into_iter().filter(|v| !v.is_nan()).fold(f32::INFINITY, f32::min);
        let dev_window = |n: u32| {
            chords.iter().enumerate().filter(|&(i, _)| in_window(i, n)).map(|(_, c)| *c).fold(f32::INFINITY, f32::min)
        };
        let view = |u: &ViewUpdate| (u.yaw, u.pitch);
        let between = |i: usize, j: usize| angle_between(axes[i].0, axes[j].0);
        let launch_axes = angle_vectors(l.angles.0, l.angles.1);
        let span = between(b - 1, b);
        let gap = gap_of(&ua, &ub);
        let (out, back) = (angle_between(axes[b - 1].0, launch_axes.0), angle_between(launch_axes.0, axes[b].0));
        let m_out = mouse(view(&ua), l.angles);
        let m_back = mouse(l.angles, view(&ub));
        let in_cos = up.map_or(f32::NAN, |u| cos2(mouse(view(&u), view(&ua)), m_out));
        let ab_cos = cos2(mouse(view(&ua), view(&ub)), m_out);
        // turn speed between the updates i and i + 1
        let speed = |i: usize| between(i, i + 1) / gap_of(&updates[i], &updates[i + 1]) as f32;
        let pairs = updates.len() - 1;
        let v_pre = (b.saturating_sub(4)..b - 1).map(speed).fold(0.0, f32::max);
        let v_post = (b..(b + 3).min(pairs)).map(speed).fold(0.0, f32::max);
        let local = v_pre.max(v_post);
        let reach = if local > 1e-3 { ((out + back) / (local * gap as f32)).min(MAX_RATIO) } else { MAX_RATIO };
        let mut around: Vec<f32> = (b.saturating_sub(12)..(b + 13).min(pairs)).filter(|&i| i != b - 1).map(speed).collect();
        let noise = median(&mut around);
        let dev_ratio = (dev_tight.min(MAX_DEVIATION) / (noise.max(0.0) * gap as f32).max(MIN_DIVISOR)).min(MAX_RATIO);
        let mut gaps: Vec<f32> = updates.windows(2).map(|w| gap_of(&w[0], &w[1]) as f32).collect();
        let gap_max = gaps.iter().copied().fold(0.0, f32::max);
        let gap_med = median(&mut gaps);
        let tick_span = stretch[stretch.len() - 1].0.saturating_sub(stretch[0].0).max(1);
        let update_share = updates.len().saturating_sub(1) as f32 / tick_span as f32;

        // a visible one-update flick to the launch direction (silent aim without a choked packet)
        let mut spike = 0.0f32;
        for i in 1..updates.len().saturating_sub(1) {
            if updates[i].tick.abs_diff(p.tick) > 2 || deviations[i] > 2.0 {
                continue;
            }
            let leg = between(i - 1, i).min(between(i, i + 1));
            spike = spike.max(leg - between(i - 1, i + 1));
        }

        // movement at the launch; dvz separates rocket jumps
        let (launch_tick, s0) = stretch[self.at_launch];
        let z_speed = |from: i64, to: i64| -> f32 {
            let pick = |t: i64| stretch.iter().find(|s| i64::from(s.0) >= t);
            match (pick(i64::from(p.tick) + from), pick(i64::from(p.tick) + to)) {
                (Some(a), Some(b)) if b.0 > a.0 => (b.1.pos[2] - a.1.pos[2]) / (b.0 - a.0) as f32 * 66.0,
                _ => f32::NAN,
            }
        };
        let dvz = z_speed(3, 12) - z_speed(-6, 0);
        let horizontal = stretch
            .iter()
            .find(|s| s.0 + 4 >= p.tick)
            .filter(|a| a.0 < launch_tick)
            .map_or(f32::NAN, |a| (s0.pos[0] - a.1.pos[0]).hypot(s0.pos[1] - a.1.pos[1]) / (launch_tick - a.0) as f32 * 66.0);

        // muzzle consistency of the projectile's first origin at the launch's own view (perpendicular to the flight)
        let ducking = s0.flags & DUCKING != 0;
        let eye = [s0.pos[0], s0.pos[1], s0.pos[2] + if ducking { 45.0 } else { p.view_height }];
        let (_, lr, lu) = launch_axes;
        let to_origin = sub3(p.origin, eye);
        let origin_side = dot3(to_origin, lr);
        let (_, sides, ups) = muzzle(l.kind);
        let mut origin_err = f32::INFINITY;
        for &y in sides {
            for z in ups {
                origin_err = origin_err.min((origin_side - y).hypot(dot3(to_origin, lu) - z));
            }
        }

        // nearest enemy to the launch line and to the view
        let gravity = matches!(l.kind, KIND_PIPE | KIND_STICKY | KIND_ARROW | KIND_BOLT);
        let fb = axes[b].0;
        let best = p
            .targets
            .iter()
            .map(|t| (ray_miss(p.origin, l.dir, *t, gravity), *t))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let (miss_launch, miss_view, enemy_dist, ang_launch, ang_view) = match best {
            Some((miss, target)) => {
                let w = sub3(target, p.origin);
                let d = len3(w).max(1.0);
                let unit = [w[0] / d, w[1] / d, w[2] / d];
                let angle = |dir: [f32; 3]| {
                    if gravity {
                        wrap180(vector_angles(dir).0 - vector_angles(unit).0).abs()
                    } else {
                        angle_between(dir, unit)
                    }
                };
                (miss, ray_miss(p.origin, fb, target, gravity), d, angle(l.dir), angle(fb))
            }
            None => (f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN),
        };

        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        let cap = |v: f32| v.min(MAX_DEVIATION);
        [
            f32::from(l.kind),
            l.angles.1,
            ub.pitch,
            deviations[b - 1],
            deviations[b],
            cap(dev_ab),
            cap(dev_pa),
            cap(dev_bn),
            cap(dev_tight),
            cap(dev_window(5)),
            cap(dev_window(10)),
            cap(dev_window(18)),
            cap(dev_window(32)),
            back,
            span,
            gap as f32,
            up.map_or(f32::NAN, |u| gap_of(&u, &ua) as f32),
            un.map_or(f32::NAN, |u| gap_of(&ub, &u) as f32),
            ub.tick.saturating_sub(p.tick) as f32,
            out,
            back,
            cos2(m_out, m_back),
            in_cos,
            ab_cos,
            un.map_or(f32::NAN, |_| between(b, b + 1)),
            v_pre,
            v_post,
            reach,
            noise,
            dev_ratio,
            gap_med,
            gap_max,
            update_share,
            (f32::from(p.ping) / 15.0).round(),
            flag(s0.flags & ON_GROUND != 0),
            flag(ducking),
            horizontal,
            dvz,
            len3(to_origin),
            origin_err,
            origin_side,
            spike,
            miss_launch,
            miss_view,
            enemy_dist,
            ang_launch,
            ang_view,
            l.speed,
            b as f32,
        ]
    }

    /// `LaunchFeatures::path`
    fn relative_to(&self, p: &Pending, b: usize) -> Vec<(i32, i32, f32, f32)> {
        let (updates, l) = (&self.updates, &p.launch);
        updates
            .iter()
            .map(|u| (u.tick as i32 - p.tick as i32, (u.sim - updates[b].sim) as i32, wrap180(u.yaw - l.angles.0), u.pitch - l.angles.1))
            .collect()
    }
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

/// Features of one player from their `n_launches` launches, of which `candidates` were scored.
/// scripts/ml_psilent_train.py has a copy (`unit_row`), which trains on out-of-fold launch scores.
fn unit_features(candidates: &[&LaunchFeatures], n_launches: usize) -> Vec<f32> {
    let n = n_launches as f32;
    let mut p: Vec<f32> = candidates.iter().map(|c| c.score).collect();
    p.sort_by(|a, b| b.total_cmp(a));
    let k = |t: f32| p.iter().filter(|v| **v >= t).count() as f32;
    let top = |m: usize| {
        let m = m.min(p.len());
        p[..m].iter().sum::<f32>() / m.max(1) as f32
    };
    let column = |i: usize| candidates.iter().map(|c| c.features[i]).collect::<Vec<f32>>();
    let dev = column(IDX_DEV_TIGHT);
    let k_d = |t: f32| dev.iter().filter(|v| **v >= t).count() as f32;
    let k_w6 = column(IDX_DEV_W32).iter().filter(|v| **v >= 6.0).count() as f32;
    let mut strong: Vec<f32> = candidates.iter().filter(|c| c.score >= 0.5).map(|c| c.features[IDX_DEV_TIGHT]).collect();
    let down = column(IDX_LAUNCH_PITCH).iter().filter(|v| **v >= 45.0).count() as f32;
    let sum_log: f64 = p.iter().map(|v| -(1.0 - f64::from(v.min(0.999))).log10()).sum();
    vec![
        n,
        p.len() as f32,
        p.len() as f32 / n,
        k(0.3),
        k(0.5),
        k(0.7),
        k(0.9),
        k(0.5) / n,
        k(0.9) / n,
        top(1),
        top(2),
        top(3),
        top(5),
        sum_log as f32,
        p.iter().sum(),
        quantile(&mut strong, 0.5),
        dev.iter().copied().fold(0.0, f32::max),
        k_d(2.0),
        k_d(6.0),
        k_d(2.0) / n,
        k_w6,
        k_w6 / n,
        quantile(&mut column(IDX_GAP_MED), 0.5),
        quantile(&mut column(IDX_GAP_AB), 0.5),
        quantile(&mut column(IDX_DEV_RATIO), 0.9),
        down / p.len().max(1) as f32,
    ]
}

fn kind_name(kind: f32) -> &'static str {
    match kind as u8 {
        KIND_ROCKET => "rocket",
        KIND_PIPE => "pipe",
        KIND_STICKY => "sticky",
        KIND_FLARE => "flare",
        KIND_ARROW => "arrow",
        KIND_BOLT => "bolt",
        KIND_ENERGY_BALL => "energy_ball",
        KIND_ENERGY_RING => "energy_ring",
        KIND_ORB => "orb",
        _ => "fireball",
    }
}

fn player_sid(index: usize, state: &CheatAnalyserState) -> Option<u64> {
    let (player, fast) = (state.players.get(index)?, state.fast.players.get(index)?);
    let info = player.info.as_ref()?;
    if fast.is_bot {
        return None;
    }
    if let Some(sid) = state.get_id64_from_userid(info.user_id) {
        if sid != 0 {
            return Some(sid);
        }
    }
    (fast.pid != NO_PID).then_some(fast.sid)
}

const PROPS: &[PropPattern] = &[
    PropPattern::id("DT_BaseGrenade", "m_hThrower"),
    PropPattern::id("DT_BaseEntity", "m_hOwnerEntity"),
    PropPattern::id("DT_TFBaseRocket", "m_vecOrigin"),
    PropPattern::id("DT_TFWeaponBaseGrenadeProj", "m_vecOrigin"),
    PropPattern::id("DT_BaseEntity", "m_vecOrigin"),
    PropPattern::id("DT_TFBaseRocket", "m_angRotation"),
    PropPattern::id("DT_BaseEntity", "m_angRotation"),
    PropPattern::id("DT_TFBaseRocket", "m_vInitialVelocity"),
    PropPattern::id("DT_TFWeaponBaseGrenadeProj", "m_vInitialVelocity"),
    PropPattern::id("DT_TFBaseRocket", "m_iDeflected"),
    PropPattern::id("DT_TFWeaponBaseGrenadeProj", "m_iDeflected"),
    PropPattern::id("DT_TFProjectile_Pipebomb", "m_bTouched"),
    PropPattern::id("DT_TFProjectile_Pipebomb", "m_hLauncher"),
    PropPattern::id("DT_TFBaseRocket", "m_hLauncher"),
    PropPattern::id("DT_BaseProjectile", "m_hOriginalLauncher"),
    PropPattern::id("DT_TFProjectile_Pipebomb", "m_iType"),
];
// Positions in PROPS plus one, each list in order of preference
const THROWER: &[usize] = &[1];
const OWNER: &[usize] = &[2];
const ORIGIN: &[usize] = &[3, 4, 5];
const ROTATION: &[usize] = &[6, 7];
const INITIAL_VELOCITY: &[usize] = &[8, 9];
const DEFLECTED: &[usize] = &[10, 11];
const TOUCHED: &[usize] = &[12];
const LAUNCHER: &[usize] = &[13, 14, 15];
const PIPE_TYPE: &[usize] = &[16];

/// The values of `PROPS` of one projectile
struct ProjectileProps([Option<PropValue>; PROPS.len() + 1]);

impl ProjectileProps {
    fn vector(&self, codes: &[usize]) -> Option<Vector> {
        codes.iter().find_map(|&code| self.0[code].and_then(PropValue::vector))
    }

    fn int(&self, codes: &[usize]) -> Option<i64> {
        codes.iter().find_map(|&code| self.0[code].and_then(PropValue::int))
    }
}

/// The kind of a projectile class. Pipes and stickies share one, see `pipe_kind`.
fn projectile_kind(class: &str) -> Option<u8> {
    Some(match class {
        "CTFProjectile_Rocket" => KIND_ROCKET,
        "CTFGrenadePipebombProjectile" => KIND_PIPE,
        "CTFProjectile_Flare" => KIND_FLARE,
        "CTFProjectile_Arrow" => KIND_ARROW,
        "CTFProjectile_HealingBolt" => KIND_BOLT,
        "CTFProjectile_EnergyBall" => KIND_ENERGY_BALL,
        "CTFProjectile_EnergyRing" => KIND_ENERGY_RING,
        "CTFProjectile_MechanicalArmOrb" => KIND_ORB,
        "CTFProjectile_BallOfFire" => KIND_FIREBALL,
        _ => return None,
    })
}

fn pipe_kind(props: &ProjectileProps) -> u8 {
    match props.int(PIPE_TYPE) {
        Some(1) | Some(2) => KIND_STICKY,
        _ => KIND_PIPE,
    }
}

fn is_clamped_initial_velocity(v: [f32; 3]) -> bool {
    v.into_iter().any(|c| c.abs() >= INITIAL_VELOCITY_CLAMP)
}

fn launch_velocity(kind: u8, props: &ProjectileProps) -> Option<[f32; 3]> {
    if !matches!(kind, KIND_ORB | KIND_FIREBALL) {
        if let Some(v) = props.vector(INITIAL_VELOCITY) {
            let v = [v.x, v.y, v.z];
            if is_clamped_initial_velocity(v) {
                return None;
            }
            if len3(v) > 1.0 {
                return Some(v);
            }
        }
    }
    let rot = props.vector(ROTATION)?;
    let f = angle_vectors(rot.y, rot.x).0;
    let speed = if kind == KIND_FIREBALL { 3000.0 } else { 1100.0 };
    Some([f[0] * speed, f[1] * speed, f[2] * speed])
}

/// Index in `CheatAnalyserState::players` of the player who fired the projectile
fn owner_of(props: &ProjectileProps, state: &CheatAnalyserState) -> Option<usize> {
    [THROWER, OWNER].into_iter().find_map(|codes| state.fast.player_index(handle_to_entid(props.int(codes)? as u32)))
}

fn launcher_of(props: &ProjectileProps) -> Option<EntityId> {
    let ent = handle_to_entid(props.int(LAUNCHER)? as u32);
    (u32::from(ent) != 0 && u32::from(ent) != 0x7FF).then_some(ent)
}

/// Projectiles of another class are reflected or not this player's launch
fn class_fires(class: Class, kind: u8) -> bool {
    match kind {
        KIND_ROCKET | KIND_ENERGY_BALL => class == Class::Soldier,
        KIND_PIPE | KIND_STICKY => class == Class::Demoman,
        KIND_FLARE | KIND_FIREBALL => class == Class::Pyro,
        KIND_ARROW => class == Class::Sniper,
        KIND_BOLT => class == Class::Medic,
        KIND_ENERGY_RING => matches!(class, Class::Soldier | Class::Engineer),
        KIND_ORB => class == Class::Engineer,
        _ => false,
    }
}

fn is_excluded_weapon(name: &str) -> bool {
    name.contains("Beggar") || name.contains("Rocket Jumper") || name.contains("Sticky Jumper")
}

fn is_bow(name: &str) -> bool {
    name.contains("Huntsman") || name.contains("Compound")
}

/// Continuous TF_COND_AIMING run of a player. The bow adds the cond exactly when the charge
/// starts and removes it on release, lower and holster. `start` is None when the run was already
/// active when first seen (demo start, re-entering PVS, respawn) and its length is unknown.
#[derive(Clone, Copy, Default)]
struct AimingRun {
    start: Option<u32>,
    end: u32,
}

#[derive(Clone, Copy, Default, PartialEq)]
enum AimingStatus {
    /// Not in PVS or not alive
    #[default]
    Unseen,
    NotAiming,
    Aiming,
}

#[derive(Clone, Copy, Default)]
struct AimingTracker {
    /// `NotAiming` right before a run starts makes the run's start exact.
    status: AimingStatus,
    /// Only valid while `status` is `Aiming`
    current: AimingRun,
    last: Option<AimingRun>,
}

impl AimingTracker {
    #[inline(always)]
    fn update(&mut self, tick: u32, player: &Player) {
        let status = if !player.in_pvs || player.state != PlayerState::Alive {
            AimingStatus::Unseen
        } else if player.cond & TF_COND_AIMING != 0 {
            AimingStatus::Aiming
        } else {
            AimingStatus::NotAiming
        };
        if status != self.status || status == AimingStatus::Aiming {
            self.change(tick, status);
        }
    }

    fn change(&mut self, tick: u32, status: AimingStatus) {
        match (self.status, status) {
            (AimingStatus::Aiming, AimingStatus::Aiming) => self.current.end = self.current.end.max(tick),
            (AimingStatus::Aiming, _) => self.last = Some(self.current),
            (previous, AimingStatus::Aiming) => {
                let start = (previous == AimingStatus::NotAiming).then_some(tick);
                self.current = AimingRun { start, end: tick };
            }
            _ => {}
        }
        self.status = status;
    }

    /// Whether a run ends after the current tick: the ticks went back since (signon packets).
    fn has_run_after(&self, tick: u32) -> bool {
        (self.status == AimingStatus::Aiming && self.current.end > tick) || self.last.is_some_and(|run| run.end > tick)
    }

    /// Charge length (ticks) of the aiming run released at `tick`: Some(None) when its start is
    /// unknown, None when no such run was seen.
    fn charge_ticks(&self, tick: u32) -> Option<Option<u32>> {
        let run = if self.status == AimingStatus::Aiming {
            self.current
        } else {
            self.last.filter(|run| tick.saturating_sub(run.end) <= BOW_RELEASE_SLACK_TICKS)?
        };
        Some(run.start.map(|start| run.end.max(tick).saturating_sub(start)))
    }
}

fn may_be_overcharged_arrow(kind: u8, weapon: &str, speed: f32, charge_ticks: Option<Option<u32>>) -> bool {
    kind == KIND_ARROW
        && is_bow(weapon)
        && speed >= BOW_FULL_CHARGE_SPEED - BOW_SPEED_TOLERANCE
        && match charge_ticks {
            // Start not seen: may have been held long enough.
            Some(None) => true,
            Some(Some(ticks)) => ticks >= BOW_OVERCHARGE_TICKS,
            // No aiming run seen at all.
            None => false,
        }
}

fn view_height(player: &Player) -> f32 {
    match player.class {
        Class::Scout => 65.0,
        Class::Sniper | Class::Medic | Class::Spy => 75.0,
        _ => 68.0,
    }
}

pub struct MlPsilent {
    params: Parameters,
    /// The latest frames, frame n is at `n % RING_FRAMES`
    ring: Vec<HistoryFrame>,
    /// Number of frames so far
    end: usize,
    /// First frame since the tick last went back
    first: usize,
    /// Velocities before the tick went back, by player index. Used until there are enough new frames.
    old_velocity: Vec<[f32; 3]>,
    /// By player index
    aiming: Vec<AimingTracker>,
    aiming_tick: u32,
    /// Tick of the latest on_entities since the last on_tick: the players haven't changed since
    updated: Option<u32>,
    /// Tick of the launch by entity and serial number
    seen: FxHashMap<(u32, u32), u32>,
    pending: Vec<Pending>,
    recorder: Option<u64>,
    codes: PropCodes,
    /// `projectile_kind` plus one
    kinds: ClassMap<u8>,
    path: ViewPath,
    /// Launch features of the demo, filled while parsing (`score` and the units by `finish`). All NaN for a launch
    /// that isn't scored, except in training data (`keeps_training_data`) and with `dump_paths`.
    pub launches: Vec<LaunchFeatures>,
    /// Scored players, filled by `finish`
    pub units: Vec<UnitRecord>,
    /// Fill `LaunchFeatures::path` (research dumps)
    pub dump_paths: bool,
}

impl Default for MlPsilent {
    fn default() -> Self {
        Self::new()
    }
}

impl MlPsilent {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_score".to_string(), Parameter::Float(0.7)),
                ("min_launches".to_string(), Parameter::Int(1)),
                ("min_shot_score".to_string(), Parameter::Float(0.5)),
                ("max_detections".to_string(), Parameter::Int(20)),
            ]),
            ring: vec![HistoryFrame::default(); RING_FRAMES],
            end: 0,
            first: 0,
            old_velocity: Vec::new(),
            aiming: Vec::new(),
            aiming_tick: 0,
            updated: None,
            seen: FxHashMap::default(),
            pending: Vec::new(),
            recorder: None,
            codes: PropCodes::default(),
            kinds: ClassMap::default(),
            path: ViewPath::default(),
            launches: Vec::new(),
            units: Vec::new(),
            dump_paths: false,
        }
    }

    fn update_aiming(&mut self, state: &CheatAnalyserState, tick: u32) {
        if tick < self.aiming_tick {
            for tracker in self.aiming.iter_mut().filter(|tracker| tracker.has_run_after(tick)) {
                *tracker = AimingTracker::default();
            }
        }
        self.aiming_tick = tick;
        if self.aiming.len() < state.players.len() {
            self.aiming.resize(state.players.len(), AimingTracker::default());
        }
        for (tracker, player) in self.aiming.iter_mut().zip(&state.players) {
            tracker.update(tick, player);
        }
    }

    /// Adds the players' views to the ring. Only the first one of a tick counts.
    fn record_views(&mut self, state: &CheatAnalyserState, tick: u32) {
        let latest = (self.end > self.first).then(|| self.ring[(self.end - 1) % RING_FRAMES].tick);
        if latest.is_some_and(|latest| latest > tick) {
            // signon packets carry unrelated ticks
            for index in 0..state.players.len() {
                let velocity = self.velocity(index);
                match self.old_velocity.get_mut(index) {
                    Some(old) => *old = velocity,
                    None => self.old_velocity.push(velocity),
                }
            }
            self.first = self.end;
        }
        if latest != Some(tick) {
            let frame = &mut self.ring[self.end % RING_FRAMES];
            frame.tick = tick;
            frame.samples.clear();
            self.end += 1;
        }
        let samples = &mut self.ring[(self.end - 1) % RING_FRAMES].samples;
        let known = samples.len();
        if known >= state.players.len() {
            return;
        }
        samples.extend(state.players[known..].iter().zip(&state.fast.players[known..]).map(|(p, fast)| {
            let usable = (p.state == PlayerState::Alive) & p.in_pvs & (p.cond & (1 << 14 | 1 << 7) == 0);
            Sample {
                sim: state.fast_sim_tick(p, fast) as i32,
                yaw: p.view_angle,
                pitch: p.pitch_angle,
                pos: [p.position.x, p.position.y, p.position.z],
                flags: u8::from(usable) * USABLE | u8::from(p.is_on_ground()) * ON_GROUND | u8::from(p.is_ducking()) * DUCKING,
            }
        }));
    }

    /// Velocity over the last four frame intervals
    fn velocity(&self, index: usize) -> [f32; 3] {
        let recent = || {
            if self.end < self.first + 5 {
                return None;
            }
            let (new, old) = (&self.ring[(self.end - 1) % RING_FRAMES], &self.ring[(self.end - 5) % RING_FRAMES]);
            let (pos, old_pos) = (new.samples.get(index)?.pos, old.samples.get(index)?.pos);
            let dt = new.tick.saturating_sub(old.tick).max(1) as f32 / 66.0;
            Some([(pos[0] - old_pos[0]) / dt, (pos[1] - old_pos[1]) / dt, (pos[2] - old_pos[2]) / dt])
        };
        recent().or_else(|| self.old_velocity.get(index).copied()).unwrap_or([0.0; 3])
    }

    fn evaluate(&mut self, p: Pending) {
        let frames = self.first.max(self.end.saturating_sub(HISTORY_TICKS))..self.end;
        let (ring, path) = (&self.ring, &mut self.path);
        let Some(b) = path.read(&p, frames.map(|n| &ring[n % RING_FRAMES])) else { return };
        path.deviations.clear();
        let all_features = self.dump_paths || keeps_training_data(&self.params);
        let limit = if all_features { f32::NEG_INFINITY } else { CANDIDATE_DEVIATION };
        let features = match path.chord(&p.launch, b - 1, limit) {
            Some(dev_ab) => path.features(&p, b, dev_ab),
            None => [f32::NAN; SHOT_FEATURES.len()],
        };
        self.launches.push(LaunchFeatures {
            tick: p.tick,
            player: p.player,
            features,
            score: f32::NAN,
            path: if self.dump_paths { path.relative_to(&p, b) } else { Vec::new() },
            weapon: p.weapon,
            recorder: p.recorder,
        });
    }

    fn capture(&mut self, props: &ProjectileProps, kind: u8, key: (u32, u32), state: &CheatAnalyserState) {
        let tick = u32::from(state.tick);
        let kind = if kind == KIND_PIPE { pipe_kind(props) } else { kind };
        let Some(index) = owner_of(props, state) else { return };
        let (Some(player), Some(fast)) = (state.players.get(index), state.fast.players.get(index)) else { return };
        if !class_fires(player.class, kind) {
            return;
        }
        if !player.in_pvs || player.state != PlayerState::Alive || player.is_taunting() || player.cond & (1 << 7) != 0 {
            return;
        }
        let Some(sid) = player_sid(index, state) else { return };
        if props.int(DEFLECTED).is_some_and(|d| d > 0) || props.int(TOUCHED).is_some_and(|t| t > 0) {
            return;
        }
        // the launcher must be in hand: a projectile laid earlier can enter the PVS after a weapon switch
        if let Some(launcher) = launcher_of(props) {
            if player.active_weapon != Some(launcher) {
                return;
            }
        }
        let weapon = state.weapon_name(fast);
        if is_excluded_weapon(weapon) {
            return;
        }
        let Some(origin) = props.vector(ORIGIN) else { return };
        let origin = [origin.x, origin.y, origin.z];
        if len3(sub3(origin, [player.position.x, player.position.y, player.position.z])) > MAX_OWNER_DISTANCE {
            return;
        }
        let Some(velocity) = launch_velocity(kind, props) else { return };
        let speed = len3(velocity);
        if speed < MIN_LAUNCH_SPEED {
            return;
        }
        // A Huntsman / Fortified Compound held >= 5 s fires with massive random spread (+-6 deg on
        // pitch and yaw each, CTFCompoundBow::GetProjectileFireSetup); ignore overcharged arrows.
        let charge_ticks = self.aiming.get(index).and_then(|t| t.charge_ticks(tick));
        if may_be_overcharged_arrow(kind, weapon, speed, charge_ticks) {
            return;
        }
        let dir = [velocity[0] / speed, velocity[1] / speed, velocity[2] / speed];
        // a key seen recently: the projectile re-entered the PVS
        if self.seen.get(&key).is_some_and(|&first| tick.saturating_sub(first) < KEY_EXPIRY_TICKS) {
            return;
        }
        self.seen.insert(key, tick);

        let targets = state
            .players
            .iter()
            .enumerate()
            .filter(|(i, e)| e.team != player.team && e.state == PlayerState::Alive && e.in_pvs && *i != index)
            .map(|(i, e)| {
                let pos = [e.position.x, e.position.y, e.position.z + 40.0];
                let flight = len3(sub3(pos, origin)) / speed.max(1.0);
                let v = self.velocity(i);
                [pos[0] + v[0] * flight, pos[1] + v[1] * flight, pos[2] + v[2] * flight]
            })
            .collect();
        self.pending.push(Pending {
            tick,
            player: sid,
            index,
            weapon: weapon.to_string(),
            recorder: self.recorder == Some(sid),
            launch: Launch { kind, dir, speed, angles: vector_angles(dir) },
            origin,
            targets,
            ping: player.ping,
            view_height: view_height(player),
        });
    }
}

impl<'a> CheatAlgorithm<'a> for MlPsilent {
    fn algorithm_name(&self) -> &str {
        "fidoo/ml_psilent"
    }

    fn tooltip(&self) -> &'static str {
        "Scores each player's projectile launches over the whole demo with a learned model of projectile silent aim: a launch direction that no view on the player's networked view path can produce, accounting for the muzzle offset, with update gaps and turn speed deciding what lag or a hidden flick can explain."
    }

    // Never hidden by the global sliding window: aggregates its evidence per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }

    /// The scores aggregate all launches of the demo
    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::PacketEntities])
    }

    fn on_message(&mut self, message: &tf_demo_parser::demo::message::Message, _: &CheatAnalyserState, _: &ParserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        Ok(Vec::new())
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![PropInterest { class: |name| projectile_kind(name).is_some(), props: PROPS }])
    }

    fn init(&mut self) -> Result<(), Error> {
        let params = std::mem::take(&mut self.params);
        let dump_paths = self.dump_paths;
        *self = Self::new();
        self.params = params;
        self.dump_paths = dump_paths;
        Ok(())
    }

    fn on_entities(&mut self, frame: &Frame, state: &CheatAnalyserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        let tick = u32::from(state.tick);
        self.update_aiming(state, tick);
        self.updated = Some(tick);
        if self.recorder.is_none() {
            self.recorder = resolve_recorder_sid(state);
        }
        self.codes.sync(frame.tables, PROPS);
        self.kinds.sync(frame.tables, |name| projectile_kind(name).map_or(0, |kind| kind + 1));
        for entity in frame.entities {
            match entity.update {
                UpdateType::Delete => {
                    self.seen.remove(&(entity.index, u32::from(entity.serial)));
                }
                UpdateType::Enter => {
                    let Some(kind) = self.kinds.get(entity.class).checked_sub(1) else { continue };
                    let mut props = ProjectileProps([None; PROPS.len() + 1]);
                    for prop in frame.props(entity) {
                        let value = &mut props.0[usize::from(self.codes.get(prop))];
                        if value.is_none() {
                            *value = Some(prop.value);
                        }
                    }
                    self.capture(&props, kind, (entity.index, u32::from(entity.serial)), state);
                }
                _ => {}
            }
        }
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        let tick = u32::from(state.tick);
        if self.updated.take() != Some(tick) {
            self.update_aiming(state, tick);
        }
        self.record_views(state, tick);
        let is_ready = |p: &Pending| p.tick + POST_TICKS as u32 <= tick;
        if self.pending.iter().any(is_ready) {
            let (ready, rest): (Vec<Pending>, Vec<Pending>) = std::mem::take(&mut self.pending).into_iter().partition(is_ready);
            self.pending = rest;
            for p in ready {
                self.evaluate(p);
            }
        }
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        for p in std::mem::take(&mut self.pending) {
            self.evaluate(p);
        }
        let min_score = get_parameter_value::<f32>(&self.params, "min_score");
        let min_launches = get_parameter_value::<i32>(&self.params, "min_launches").max(1) as usize;
        let min_shot_score = get_parameter_value::<f32>(&self.params, "min_shot_score");
        let max_detections = get_parameter_value::<i32>(&self.params, "max_detections").max(1) as usize;
        let model = model();
        for launch in &mut self.launches {
            if launch.features[IDX_DEV_AB] >= CANDIDATE_DEVIATION {
                launch.score = model.map_or(f32::NAN, |m| m.shot.probability(&launch.features));
            }
        }
        let mut players: Vec<u64> = self.launches.iter().map(|l| l.player).collect();
        players.sort_unstable();
        players.dedup();
        let mut detections = Vec::new();
        for player in players {
            let mine: Vec<&LaunchFeatures> = self.launches.iter().filter(|l| l.player == player).collect();
            let candidates: Vec<&LaunchFeatures> = mine.iter().copied().filter(|l| l.features[IDX_DEV_AB] >= CANDIDATE_DEVIATION).collect();
            if candidates.is_empty() || mine.len() < min_launches {
                continue;
            }
            let features = unit_features(&candidates, mine.len());
            let score = model.map_or(f32::NAN, |m| m.unit.probability(&features));
            self.units.push(UnitRecord { player, n_launches: mine.len(), features, score });
            if !(score >= min_score) {
                continue;
            }
            // every launch the launch model finds silent-aim-like (at least the most suspicious one)
            let mut top = candidates.clone();
            top.sort_by(|a, b| b.score.total_cmp(&a.score));
            let n_top = top.iter().filter(|l| l.score >= min_shot_score).count().clamp(1, max_detections);
            let round = |v: f32| if v.is_nan() { None } else { Some((v * 100.0).round() / 100.0) };
            for l in top.into_iter().take(n_top) {
                let f = &l.features;
                detections.push(Detection {
                    tick: l.tick,
                    algorithm: "fidoo/ml_psilent".to_string(),
                    player,
                    data: json!({
                        "score": score,
                        "launch_score": l.score,
                        "launches": mine.len(),
                        "weapon": l.weapon,
                        "projectile": kind_name(f[IDX_KIND]),
                        "deviation": round(f[IDX_DEV_TIGHT]),
                        "update_pair_deviation": round(f[IDX_DEV_AB]),
                        "wide_window_deviation": round(f[IDX_DEV_W32]),
                        "launch_pitch": round(f[IDX_LAUNCH_PITCH]),
                        "update_gap": f[IDX_GAP_AB],
                        "typical_update_gap": round(f[IDX_GAP_MED]),
                        "reach_ratio": round(f[IDX_REACH]),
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

    fn launch_from_view(kind: u8, yaw: f32, pitch: f32, trace: f32) -> Launch {
        let (f, r, u) = angle_vectors(yaw, pitch);
        let (x, sides, ups) = muzzle(kind);
        let (y, z) = (sides[0], ups[0]);
        let d = trace - x;
        let v = [f[0] * d - r[0] * y - u[0] * z, f[1] * d - r[1] * y - u[1] * z, f[2] * d - r[2] * y - u[2] * z];
        let l = len3(v);
        let dir = [v[0] / l, v[1] / l, v[2] / l];
        Launch { kind, dir, speed: 1100.0, angles: vector_angles(dir) }
    }

    #[test]
    fn deviation_is_zero_for_a_launch_from_the_view() {
        for trace in [200.0, 700.0, 2000.0] {
            let launch = launch_from_view(KIND_ROCKET, 40.0, 25.0, trace);
            assert!(launch.deviation(40.0, 25.0) < 0.01, "{trace}");
        }
    }

    #[test]
    fn deviation_measures_a_view_off_the_launch() {
        let launch = launch_from_view(KIND_ROCKET, 40.0, 0.0, 2000.0);
        let dev = launch.deviation(50.0, 0.0);
        assert!(dev > 5.0 && dev < 11.0, "{dev}");
    }

    #[test]
    fn pipe_deviation_removes_the_upward_boost() {
        let (f, _, u) = angle_vectors(10.0, -5.0);
        let v = [f[0] * 1200.0 + u[0] * 200.0, f[1] * 1200.0 + u[1] * 200.0, f[2] * 1200.0 + u[2] * 200.0];
        let speed = len3(v);
        let dir = [v[0] / speed, v[1] / speed, v[2] / speed];
        let launch = Launch { kind: KIND_PIPE, dir, speed, angles: vector_angles(dir) };
        assert!(launch.deviation(10.0, -5.0) < 0.01);
        assert!(launch.deviation(10.0, 5.0) > 5.0);
    }

    fn chord(launch: &Launch, a: &ViewUpdate, b: &ViewUpdate) -> f32 {
        launch.chord(a, b, launch.deviation(a.yaw, a.pitch), f32::NEG_INFINITY).unwrap()
    }

    #[test]
    fn chord_finds_a_launch_passed_by_the_view() {
        let launch = launch_from_view(KIND_ROCKET, 40.0, 0.0, 2000.0);
        let update = |yaw: f32| ViewUpdate { tick: 0, sim: 0, yaw, pitch: 0.0 };
        assert!(chord(&launch, &update(30.0), &update(50.0)) < 0.1);
        assert!(chord(&launch, &update(50.0), &update(60.0)) > 5.0);
    }

    #[test]
    fn quantile_matches_numpy() {
        assert_eq!(quantile(&mut [1.0, 2.0, 3.0, 4.0], 0.5), 2.5);
        assert!(quantile(&mut [], 0.5).is_nan());
    }

    #[test]
    fn overcharged_bow_arrow_is_filtered() {
        assert!(may_be_overcharged_arrow(KIND_ARROW, "Huntsman", 2600.0, Some(Some(320))));
        assert!(may_be_overcharged_arrow(KIND_ARROW, "Fortified Compound", 2585.0, Some(None)));
        // Partial charge or short hold: not overcharged
        assert!(!may_be_overcharged_arrow(KIND_ARROW, "Huntsman", 2400.0, Some(Some(400))));
        assert!(!may_be_overcharged_arrow(KIND_ARROW, "Huntsman", 2600.0, Some(Some(100))));
        assert!(!may_be_overcharged_arrow(KIND_ARROW, "Huntsman", 2600.0, None));
        // Non-bow / non-arrow projectiles are unaffected
        assert!(!may_be_overcharged_arrow(KIND_ROCKET, "Rocket Launcher", 2600.0, Some(Some(400))));
        assert!(!may_be_overcharged_arrow(KIND_BOLT, "Crusader's Crossbow", 2600.0, Some(Some(400))));
    }

    #[test]
    fn clamped_initial_velocity_is_filtered() {
        assert!(is_clamped_initial_velocity([3000.0, 875.0, 200.0]));
        assert!(is_clamped_initial_velocity([-3000.0, 0.0, 0.0]));
        assert!(is_clamped_initial_velocity([100.0, 2999.5, 0.0]));
        // Diagonal high-speed shot whose components stay below the per-axis ±3000 cap is intact
        assert!(!is_clamped_initial_velocity([2390.0, 2390.0, 200.0]));
        // Fastest standard TF2 projectiles (Huntsman 2600, Direct Hit 1980, Loch-n-Load 1513)
        assert!(!is_clamped_initial_velocity([2600.0, 0.0, 0.0]));
    }
}
