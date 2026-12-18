//! Learned aimbot detection on spectated players' hitscan hits. See docs/ml_aimbot.md.
//!
//! Every hitscan hit on an enemy keeps the attacker's eye samples from 1 s before to 0.25 s after it and
//! the victim's positions. Per hit, the aim error to the victim's body column is computed at the best
//! lag compensation offset, together with snap (step size, stillness, jerk), tracking and approach-shape
//! features. Single hits are too coarse at the networked angle resolution, so the hits of a player are
//! aggregated over the demo (median / 10th / 90th percentile) and scored by a gradient boosted tree
//! model (`assets/ml_aimbot_model.json`, trained with LightGBM on the demo database). Players at or
//! above `min_score` are reported at their highest scoring hits (a second, per-hit model).
//!
//! Per tick only the raw samples of the players are stored; everything else is computed when the window
//! after a hit has passed. fidoo/plain_aimbot embeds an instance for its `hit` detections.
//!
//! `examples/dump_ml_aimbot_features.rs` dumps the same features for training.

use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::{GameEventMessage, Message};
use tf_demo_parser::demo::parser::analyser::Class;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, PlayerState};
use crate::fast::{BoosterJson, Compare, Forest, Memo, PerPlayer, PropInterest, WeaponMap, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, keeps_training_data, Parameter, Parameters};
use crate::util::helpers::resolve_recorder_sid;

/// Attacker samples kept before / after the hit tick
const WINDOW_BEFORE: u32 = 66;
const WINDOW_AFTER: u32 = 16;
/// Samples before the hit searched for the acquisition (how the aim got onto the target). Aimbots that wait for a
/// headshot or for charge (Amalgam `ShouldFire`) snap on and hold the target, often more than a second before the hit.
const ACQ_WINDOW_BEFORE: u32 = 198;
/// Largest lag compensation offset tried, in ticks
const MAX_LAG: usize = 24;
const HISTORY_TICKS: u32 = ACQ_WINDOW_BEFORE + MAX_LAG as u32 + WINDOW_AFTER + 8;
/// The error before the acquiring update is the largest one in this many ticks before it (a snap over two updates)
const ACQ_FROM_TICKS: i64 = 8;
/// The hold only ends where the error leaves this multiple of the on-target limit, so a tracking wobble just outside
/// the limit is not taken for the acquisition
const ACQ_EXIT: f64 = 2.5;
/// Hits of one attacker closer than this are merged into the first one (pellets, sprays)
const MIN_HIT_SPACING: u32 = 8;
const MIN_WINDOW_SAMPLES: usize = 8;
/// Hits right after a spawn / teleport, at point blank or across merged updates are not used
const MIN_SINCE_SPAWN: u32 = 60;
const MIN_DISTANCE: f32 = 50.0;
const MAX_SAMPLE_GAP: f32 = 3.0;
/// Half width of the body used for the target's angular size
const BODY_HALF_WIDTH: f32 = 24.0;
const BODY_BOTTOM: f32 = 5.0;
const BODY_TOP_STANDING: f32 = 80.0;
const BODY_TOP_DUCKING: f32 = 60.0;
/// Floor for step sizes in ratios (about half the yaw quantization)
const MIN_STEP: f32 = 0.18;
const FL_DUCKING: u32 = 1 << 1;

/// Per-hit features, in the order of `HIT_FEATURES`
pub const HIT_FEATURES: [&str; 38] = [
    "err0", "err0_rel", "err0_hu", "err_m1", "err_m2", "err_m4", "err_m8", "err_p1", "err_p2", "err_p3",
    "best_lag_gain", "step_hit", "pre_med", "stillness", "max_step_10", "post_step", "post_ratio", "t_on",
    "pre_err_max", "jerk", "trk_resid", "trk_tgt", "trk_ratio", "appr_len", "appr_drop", "appr_ratio_med",
    "appr_ratio_mad", "appr_mono", "appr_step_cv", "acq_from", "acq_step", "acq_frac", "acq_land_rel", "acq_t",
    "hold_err_rel", "hold_resid", "dist", "lag",
];
/// Hit features measured on the near-hit window (`WINDOW_BEFORE`)
const NEAR: usize = 29;
/// Acquisition features (`acquisition_features`, on `ACQ_WINDOW_BEFORE`)
const ACQ: usize = 7;
/// Hit features that are aggregated into the player features (all but the context `dist` and `lag`)
const AGGREGATED: usize = NEAR + ACQ;
pub const IDX_ERR0_REL: usize = 1;
pub const IDX_STEP_HIT: usize = 11;
pub const IDX_STILLNESS: usize = 13;
pub const IDX_JERK: usize = 19;
pub const IDX_ACQ_STEP: usize = 30;
pub const IDX_ACQ_T: usize = 33;
pub const IDX_DIST: usize = AGGREGATED;
pub const IDX_LAG: usize = AGGREGATED + 1;

/// Player feature names: `<hit feature>_med`, `_p10`, `_p90` for the aggregated hit features, then the
/// snap and precise shares
pub fn unit_feature_names() -> Vec<String> {
    let mut names = Vec::new();
    for suffix in ["med", "p10", "p90"] {
        names.extend(HIT_FEATURES[..AGGREGATED].iter().map(|f| format!("{f}_{suffix}")));
    }
    names.push("snap_share".to_string());
    names.push("precise_share".to_string());
    names
}

static MODEL: OnceLock<Option<Model>> = OnceLock::new();

/// Position and view of a player at one simulation time update
#[derive(Clone, Copy, Default)]
struct Sample {
    tick: u32,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    /// Height of the eye above the origin (`view_height`)
    eye_height: u8,
}

impl Sample {
    #[inline(always)]
    fn eye(&self) -> V3 {
        [f64::from(self.pos[0]), f64::from(self.pos[1]), f64::from(self.pos[2] + f32::from(self.eye_height))]
    }

    #[inline(always)]
    fn ducking(&self) -> bool {
        self.eye_height == DUCKING_EYE_HEIGHT
    }
}

/// The samples of one player of the last `HISTORY_TICKS`, usually one every few ticks but more than one per tick when
/// the recorder stalled.
///
/// Older samples go away when the player gets a new one. Nothing reads them in between, so they are only dropped when
/// their slot is needed or the history is read (`trim`); that saves touching the oldest sample every tick.
#[derive(Default)]
struct History {
    /// Ring buffer, a power of two long once used
    slots: Vec<Sample>,
    /// Number of samples ever pushed; the newest one is in slot `end - 1`
    end: usize,
    len: usize,
    newest_tick: u32,
    /// The demo tick ran backwards: from then on samples have to be dropped at every push
    unordered: bool,
}

impl History {
    #[inline(always)]
    fn push(&mut self, sample: Sample) {
        if sample.tick < self.newest_tick {
            self.trim();
            self.unordered = true;
        }
        self.newest_tick = sample.tick;
        if self.unordered {
            self.trim();
        }
        if self.len == self.slots.len() {
            self.make_room();
        }
        let mask = self.slots.len() - 1;
        self.slots[self.end & mask] = sample;
        self.end += 1;
        self.len += 1;
    }

    /// The ring is full: drops the oldest sample, or grows when it isn't old enough yet.
    #[inline]
    fn make_room(&mut self) {
        let mask = self.slots.len().wrapping_sub(1);
        if self.len > 0 && self.slots[self.end.wrapping_sub(self.len) & mask].tick + HISTORY_TICKS < self.newest_tick {
            self.len -= 1;
        } else {
            let (older, newer) = self.parts();
            let mut slots = Vec::with_capacity((self.len * 2).max(256));
            slots.extend_from_slice(older);
            slots.extend_from_slice(newer);
            self.end = self.len;
            slots.resize(slots.capacity().next_power_of_two(), Sample::default());
            self.slots = slots;
        }
    }

    /// Drops the samples that are too old at the newest one
    fn trim(&mut self) {
        let mask = self.slots.len().wrapping_sub(1);
        while self.len > 0 && self.slots[self.end.wrapping_sub(self.len) & mask].tick + HISTORY_TICKS < self.newest_tick {
            self.len -= 1;
        }
    }

    /// The samples in order, as two slices
    fn parts(&self) -> (&[Sample], &[Sample]) {
        if self.len == 0 {
            return (&[], &[]);
        }
        let mask = self.slots.len() - 1;
        let from = (self.end - self.len) & mask;
        let until = from + self.len;
        match until <= self.slots.len() {
            true => (&self.slots[from..until], &[]),
            false => (&self.slots[from..], &self.slots[..until - self.slots.len()]),
        }
    }

    /// Copies the samples with `from <= tick <= to`
    fn copy_window(&self, from: u32, to: u32, window: &mut Vec<Sample>) {
        window.clear();
        let (older, newer) = self.parts();
        for part in [older, newer] {
            window.extend(part.iter().filter(|s| s.tick >= from && s.tick <= to));
        }
    }
}

struct PendingHit {
    tick: u32,
    attacker: u16,
    victim: u16,
    attacker_sid: u64,
    victim_sid: u64,
    weapon: String,
    since_spawn: u32,
}

#[derive(Clone, Debug)]
pub struct HitRecord {
    pub tick: u32,
    pub attacker: u64,
    pub victim: u64,
    pub weapon: String,
    pub features: [f32; HIT_FEATURES.len()],
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub player: u64,
    pub n_hits: usize,
    pub features: Vec<f32>,
    pub score: f32,
}

#[derive(Deserialize)]
struct ModelJson {
    unit: BoosterJson,
    hit: BoosterJson,
    #[serde(default)]
    prior: Option<f64>,
    #[serde(default)]
    full_hits: Option<f64>,
}

struct Model {
    unit: Forest,
    hit: Forest,
    /// Evidence weighting (scripts/ml_aimbot_train.py `shrink`): the player score is pulled towards `prior` on the
    /// logit scale by min(1, hits / full_hits), so a few aimbot-like hits cannot give a high score
    prior: Option<f64>,
    full_hits: Option<f64>,
}

impl Model {
    fn player_score(&self, features: &[f32], hits: usize) -> f32 {
        let p = f64::from(self.unit.probability(features));
        let (Some(prior), Some(full)) = (self.prior, self.full_hits.filter(|f| *f > 0.0)) else { return p as f32 };
        let logit = |q: f64| {
            let q = q.clamp(1e-9, 1.0 - 1e-9);
            (q / (1.0 - q)).ln()
        };
        let z0 = logit(prior);
        let z = z0 + (logit(p) - z0) * (hits as f64 / full).min(1.0);
        (1.0 / (1.0 + (-z).exp())) as f32
    }
}

fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            let json: ModelJson = serde_json::from_str(include_str!("../../../assets/ml_aimbot_model.json")).ok()?;
            if json.unit.features != unit_feature_names() || json.hit.features != HIT_FEATURES {
                return None;
            }
            Some(Model {
                unit: Forest::new(&json.unit.trees, json.unit.features.len(), Compare::F64)?,
                hit: Forest::new(&json.hit.trees, HIT_FEATURES.len(), Compare::F64)?,
                prior: json.prior,
                full_hits: json.full_hits,
            })
        })
        .as_ref()
}

/// Per-hit model probability of a hit's features (`HitRecord::features`), `None` without a model. fidoo/plain_aimbot
/// uses it to flag single hits.
pub fn hit_probability(features: &[f32]) -> Option<f32> {
    model().map(|m| m.hit.probability(features))
}

/// Same exclusions as fidoo/plain_aimbot (excluded and projectile weapons) plus melee and other non-guns
pub fn is_hitscan(name: &str) -> bool {
    let lw = name.to_lowercase();
    ![
        "builder", "pda", "toolbox", "destruction", "disguise", "sapper", "red-tape", "invis watch",
        "cloak and dagger", "dead ringer", "wrangler", "giger counter", "medi gun", "medigun", "kritzkrieg",
        "quick-fix", "vaccinator", "jumper", "jarate", "mad milk", "gas passer", "mutated milk", "self-aware",
        "grenade launcher", "iron bomber", "loch-n-load", "loose cannon", "stickybomb", "scottish resistance",
        "quickiebomb", "flame", "degreaser", "backburner", "phlog", "rainblower", "nostromo", "dragon's fury",
        "crossbow", "direct hit", "liberty launcher", "rocket launcher", "black box", "air strike", "beggar",
        "mangler", "original", "righteous bison", "pomson", "manmelter", "flare gun", "detonator", "scorch shot",
        "rescue ranger", "huntsman", "fortified compound", "syringe gun", "blutsauger", "overdose",
        "knife", "wrench", "bat", "bottle", "fist", "gloves", "shovel", "axe", "kukri", "bushwacka", "saw",
        "eyelander", "katana", "pan", "sword", "skullcutter", "equalizer", "escape plan", "jag", "gunslinger",
        "spy-cicle", "eternal reward", "kunai", "sharp dresser", "powerjack", "third degree", "candy cane",
        "sandman", "ubersaw", "vita-saw", "amputator", "persuader", "caber", "zatoichi", "claidheamh",
        "market gardener", "disciplinary", "holiday punch", "eviction notice", "warrior", "big earner",
        "wrap assassin", "atomizer", "fan o'war", "unarmed combat", "homewrecker", "maul", "neon annihilator",
        "postal pummeler", "back scratcher", "lollichop", "ham shank", "conscientious", "freedom staff",
        "memory maker", "black rose", "bread bite", "necro smasher", "crossing guard", "prinny machete",
        "nessie", "golf club", "saxxy", "solemn vow", "southern hospitality", "boston basher", "sun-on-a-stick",
        "scotsman", "tribalman", "shahanshah", "melee", "lunchbox", "sandvich", "banana", "chocolate",
        "steak", "cleaver", "guillotine", "jar", "drink", "bonk", "cola", "milk", "gas", "banner", "backup",
        "concheror", "battalion", "parachute", "shield", "targe", "booties", "bootlegger", "razorback",
        "darwin", "cozy", "spellbook", "grappling", "passtime", "contract", "tool", "wearable", "unknown",
    ]
    .iter()
    .any(|w| lw.contains(w))
}

/// No standing class has this eye height
const DUCKING_EYE_HEIGHT: u8 = 45;

#[inline(always)]
fn view_height(class: Class, ducking: bool) -> u8 {
    if ducking {
        return DUCKING_EYE_HEIGHT;
    }
    match class {
        Class::Scout => 65,
        Class::Sniper | Class::Medic | Class::Heavy | Class::Spy => 75,
        _ => 68,
    }
}

/// `resolve_recorder_sid` without parsing a SteamID every tick until the recorder is known
fn recorder_sid(state: &CheatAnalyserState) -> Option<u64> {
    if state.is_stv {
        return None;
    }
    match state.local_entity {
        Some(entity) => state
            .fast
            .player_index(entity)
            .and_then(|index| state.fast.players.get(index))
            .map(|fast| fast.sid)
            .filter(|&sid| sid >= 76561197960265728),
        None => resolve_recorder_sid(state),
    }
}

type V3 = [f64; 3];

#[inline(always)]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn norm(a: V3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[inline(always)]
fn unit_vector(t: V3) -> V3 {
    let l = norm(t).max(1e-9);
    [t[0] / l, t[1] / l, t[2] / l]
}

/// Angle between two vectors in degrees, precise for tiny angles
#[inline(always)]
fn angle_between(a: V3, b: V3) -> f64 {
    let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    norm(c).atan2(d).to_degrees()
}

/// Sine and cosine by angle in degrees. Networked angles repeat all the time.
type Trig = Memo<(f64, f64)>;

#[inline(always)]
fn view_dir(yaw: f32, pitch: f32, trig: &mut Trig) -> V3 {
    let sin_cos = |degrees: f32| {
        let radians = f64::from(degrees).to_radians();
        (radians.sin(), radians.cos())
    };
    let (yaw_sin, yaw_cos) = trig.get(yaw, sin_cos);
    let (pitch_sin, pitch_cos) = trig.get(pitch, sin_cos);
    [pitch_cos * yaw_cos, pitch_cos * yaw_sin, -pitch_sin]
}

/// Linear interpolation quantile (pandas' default) of sorted values without NaN, NaN when there are none
fn sorted_quantile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let pos = q * (values.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    values[lo] + (values[hi] - values[lo]) * (pos - lo as f64)
}

/// Sorts the non-NaN values into `sorted`
fn sort_values(values: impl Iterator<Item = f64>, sorted: &mut Vec<f64>) {
    sorted.clear();
    sorted.extend(values.filter(|v| !v.is_nan()));
    sorted.sort_unstable_by(f64::total_cmp);
}

fn median(values: &[f64], sorted: &mut Vec<f64>) -> f64 {
    sort_values(values.iter().copied(), sorted);
    sorted_quantile(sorted, 0.5)
}

/// Aim error (degrees) from `eye` along `d` to the victim's body column at `v`, and the aimed point relative to the eye
#[inline(always)]
fn column_error(eye: V3, d: V3, v: &Sample) -> (f64, V3) {
    let vpos = v.pos.map(f64::from);
    let top = f64::from(if v.ducking() { BODY_TOP_DUCKING } else { BODY_TOP_STANDING });
    let rel = sub(vpos, eye);
    let dh = (rel[0] * rel[0] + rel[1] * rel[1]).sqrt();
    let dxy = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-6);
    let aim_z = eye[2] + d[2] / dxy * dh;
    // like `clamp`, which panics when the position is NaN
    let (lowest, highest) = (vpos[2] + f64::from(BODY_BOTTOM), vpos[2] + top);
    let tz = if aim_z < lowest {
        lowest
    } else if aim_z > highest {
        highest
    } else {
        aim_z
    };
    let t = [rel[0], rel[1], tz - eye[2]];
    (angle_between(d, t), t)
}

/// Finds the victim sample at a tick (the last one at or before it). Consecutive lookups are close together, so each
/// starts at the previous one.
struct VictimCursor<'v> {
    samples: &'v [Sample],
    /// False when the demo tick ran backwards within the window
    sorted: bool,
    index: usize,
}

impl<'v> VictimCursor<'v> {
    /// `samples` must not be empty
    fn new(samples: &'v [Sample]) -> Self {
        VictimCursor { samples, sorted: samples.is_sorted_by_key(|s| s.tick), index: samples.len() - 1 }
    }

    #[inline(always)]
    fn seek(&mut self, tick: i64) -> usize {
        if self.sorted {
            while self.index > 0 && i64::from(self.samples[self.index].tick) > tick {
                self.index -= 1;
            }
            while self.index + 1 < self.samples.len() && i64::from(self.samples[self.index + 1].tick) <= tick {
                self.index += 1;
            }
        } else {
            self.index = self.samples.partition_point(|s| i64::from(s.tick) <= tick).saturating_sub(1);
        }
        self.index
    }
}

/// Reused buffers of the feature code
struct Scratch {
    /// Attacker and victim samples of the window that is evaluated
    att: Vec<Sample>,
    vic: Vec<Sample>,
    dirs: Vec<V3>,
    err: Vec<f64>,
    tgt: Vec<V3>,
    values: Vec<f64>,
    sorted: Vec<f64>,
    trig: Trig,
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            att: Vec::new(),
            vic: Vec::new(),
            dirs: Vec::new(),
            err: Vec::new(),
            tgt: Vec::new(),
            values: Vec::new(),
            sorted: Vec::new(),
            trig: Memo::new(11),
        }
    }
}

/// Ticks from sample `i` to the next one
#[inline(always)]
fn gap(samples: &[Sample], i: usize) -> f64 {
    (i64::from(samples[i + 1].tick) - i64::from(samples[i].tick)).max(1) as f64
}

/// Whether the median tick gap between the (at least two) samples is above `MAX_SAMPLE_GAP`. The gaps are whole
/// numbers, so they are counted instead of sorted; how long the longest ones are makes no difference.
fn too_sparse(samples: &[Sample]) -> bool {
    let mut counts = [0usize; 16];
    for i in 0..samples.len() - 1 {
        counts[(gap(samples, i) as usize).min(15)] += 1;
    }
    let total = samples.len() - 1;
    let nth = |n: usize| {
        let mut seen = 0;
        counts.iter().position(|&count| {
            seen += count;
            seen > n
        })
    };
    match (nth((total - 1) / 2), nth(total / 2)) {
        (Some(a), Some(b)) => (a + b) as f32 / 2.0 > MAX_SAMPLE_GAP,
        _ => true,
    }
}

/// Near-hit features of one hit (the first `NEAR` of `HIT_FEATURES`, then `dist` and `lag`) from the attacker's eye
/// samples and the victim's position samples (`scratch.att`, `scratch.vic`), or `None` when the window is unusable.
/// The attacker samples are ordered by tick, `hit_tick` is the hurt tick.
fn hit_features(scratch: &mut Scratch, hit_tick: u32) -> Option<[f32; NEAR + 2]> {
    let Scratch { att, vic, dirs, err, tgt, values, sorted, trig } = scratch;
    let h = att.iter().rposition(|s| s.tick <= hit_tick)?;
    if h < 4 || vic.len() < 4 || too_sparse(att) {
        return None;
    }
    // no feature looks further than 3 samples after the hit
    let n = att.len().min(h + 4);
    dirs.clear();
    dirs.extend(att[..n].iter().map(|s| view_dir(s.yaw, s.pitch, trig)));
    let rel = |i: usize| i64::from(att[i].tick) - i64::from(hit_tick);

    // best lag: smallest mean aim error over the samples leading into the hit
    let mut cursor = VictimCursor::new(vic);
    let mut means = [0.0f64; MAX_LAG + 1];
    let lo = h.saturating_sub(3);
    for i in lo..=h {
        let eye = att[i].eye();
        let (mut last_index, mut last_error) = (usize::MAX, 0.0);
        for (lag, mean) in means.iter_mut().enumerate() {
            let index = cursor.seek(i64::from(att[i].tick) - lag as i64);
            // the same victim sample covers several lags
            if index != last_index {
                last_index = index;
                last_error = column_error(eye, dirs[i], &vic[index]).0;
            }
            *mean += last_error;
        }
    }
    for mean in &mut means {
        *mean /= (h + 1 - lo) as f64;
    }
    let k = (1..=MAX_LAG).fold(0, |best, lag| if means[lag] < means[best] { lag } else { best });
    let best_lag_gain = means.iter().copied().fold(f64::MIN, f64::max) - means[k];

    // aim error to the victim's body column for every sample at that lag
    err.clear();
    tgt.clear();
    for i in 0..n {
        let index = cursor.seek(i64::from(att[i].tick) - k as i64);
        let (e, t) = column_error(att[i].eye(), dirs[i], &vic[index]);
        err.push(e);
        tgt.push(t);
    }
    let e = &err[..];
    let dist = norm(tgt[h]);
    if dist < 1.0 || dist < f64::from(MIN_DISTANCE) {
        return None;
    }
    let ang_size = f64::from(BODY_HALF_WIDTH).atan2(dist).to_degrees();

    // view steps around the hit in degrees per tick, `rates[0]` is the step after sample `first`
    let first = h.saturating_sub(12);
    let mut rates = [0.0f64; 15];
    for i in first..n - 1 {
        rates[i - first] = angle_between(dirs[i + 1], dirs[i]) / gap(att, i);
    }
    let steps = |from: usize, to: usize| &rates[from - first..to - first];
    let largest = |values: &[f64]| values.iter().copied().fold(f64::MIN, f64::max);
    let before = |offset: usize| if h >= offset { e[h - offset] } else { f64::NAN };
    let after = |offset: usize| e.get(h + offset).copied().unwrap_or(f64::NAN);

    let pre_med = median(steps(first, h - 1), sorted);
    let step_hit = rates[h - 1 - first];
    let max_step_10 = largest(steps(h.saturating_sub(10), h));
    let post = steps(h, n - 1);
    let post_step = if post.is_empty() { f64::NAN } else { largest(post) };
    // time on target before the hit: `on` is the first sample of the run on it, `h + 1` when the hit is off target
    let on_limit = ang_size.max(1.0);
    let mut on = h + 1;
    while on > 0 && e[on - 1] <= on_limit {
        on -= 1;
    }
    let t_on = if on <= h { (rel(h) - rel(on)) as f64 } else { 0.0 };
    let pre_err_max = largest(&e[..on.max(1)]);
    // second difference of the view around the hit
    let w = &dirs[h.saturating_sub(8)..];
    let jerk = if w.len() >= 3 {
        w.windows(3)
            .map(|w| {
                norm([
                    w[2][0] - 2.0 * w[1][0] + w[0][0],
                    w[2][1] - 2.0 * w[1][1] + w[0][1],
                    w[2][2] - 2.0 * w[1][2] + w[0][2],
                ])
                .to_degrees()
            })
            .fold(f64::MIN, f64::max)
    } else {
        f64::NAN
    };
    // target motion and the view motion not explained by it
    let tracked = h.saturating_sub(10);
    let (mut resid, mut tsteps) = ([0.0f64; 10], [0.0f64; 10]);
    let mut from = unit_vector(tgt[tracked]);
    for i in tracked..h {
        let to = unit_vector(tgt[i + 1]);
        let g = gap(att, i);
        tsteps[i - tracked] = angle_between(to, from) / g;
        resid[i - tracked] = norm(sub(sub(dirs[i + 1], dirs[i]), sub(to, from))).to_degrees() / g;
        from = to;
    }
    let trk_resid = median(&resid[..h - tracked], sorted);
    let trk_tgt = median(&tsteps[..h - tracked], sorted);

    // approach shape: from the largest error in the ~30 ticks before acquisition down to it
    let acq = on.min(h);
    let approach_from = rel(acq) - 30;
    let a0 = att.partition_point(|s| i64::from(s.tick) - i64::from(hit_tick) < approach_from);
    let mut seg_lo = acq;
    if acq > a0 {
        // first index of the largest error
        seg_lo = a0;
        for i in a0 + 1..=acq {
            if e[i] > e[seg_lo] {
                seg_lo = i;
            }
        }
    }
    let es = &e[seg_lo..=acq];
    let appr_len = (rel(acq) - rel(seg_lo)) as f64;
    let appr_drop = es[0] - es[es.len() - 1];
    let (mut ratio_med, mut ratio_mad, mut mono, mut step_cv) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    if es.len() >= 4 && es[0] >= 2.0 {
        let count = es.len() - 1;
        values.clear();
        values.extend(
            (0..count)
                .filter(|&j| es[j] > 0.5)
                .map(|j| (es[j + 1].max(1e-3) / es[j].max(1e-3)).powf(1.0 / gap(att, seg_lo + j))),
        );
        if values.len() >= 3 {
            ratio_med = median(values, sorted);
            for r in values.iter_mut() {
                *r = (*r - ratio_med).abs();
            }
            ratio_mad = median(values, sorted);
            mono = (0..count).filter(|&j| es[j + 1] < es[j]).count() as f64 / count as f64;
            values.clear();
            values.extend((0..count).map(|j| -(es[j + 1] - es[j]) / gap(att, seg_lo + j)));
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let std = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt();
            step_cv = std / mean.abs().max(0.05);
        }
    }
    let stillness = if pre_med.is_nan() { f64::NAN } else { step_hit / pre_med.max(f64::from(MIN_STEP)) };
    let post_ratio = post_step / step_hit.max(f64::from(MIN_STEP));
    let trk_ratio = trk_resid / trk_tgt.max(0.05);
    let f = [
        e[h], e[h] / ang_size, e[h].to_radians() * dist, before(1), before(2), before(4), before(8),
        after(1), after(2), after(3), best_lag_gain, step_hit, pre_med, stillness, max_step_10,
        post_step, post_ratio, t_on, pre_err_max, jerk, trk_resid, trk_tgt, trk_ratio, appr_len, appr_drop,
        ratio_med, ratio_mad, mono, step_cv, dist, k as f64,
    ];
    Some(f.map(|x| x as f32))
}

/// How the aim got onto the target, in the order of `HIT_FEATURES[NEAR..AGGREGATED]`, on the long window
/// (`scratch.att`, `scratch.vic`) at the hit's lag `k`. The hold is the last run of samples within `ACQ_EXIT` times the
/// on-target limit (`max(ang_size, 1°)`) that lasts until the hit; the acquisition is its first sample on the target,
/// the acquiring update the step into it. All NaN when the aim is not on target at the hit, or already held at the
/// start of the window.
/// - `acq_from`: the largest error in the `ACQ_FROM_TICKS` before the acquisition (the approach starts there)
/// - `acq_step`: the largest view step of one update in the approach, degrees per tick
/// - `acq_frac`: the largest share of `acq_from` that one update of the approach removed (an aimbot snap: ~1)
/// - `acq_land_rel`: error right after it, in units of the target's angular size
/// - `acq_t`: ticks from the acquisition to the hit
/// - `hold_err_rel`: median error from the acquisition to the hit, in units of the target's angular size
/// - `hold_resid`: median view motion not explained by the target's motion during the hold, degrees per tick
fn acquisition_features(scratch: &mut Scratch, hit_tick: u32, k: usize, ang_size: f64) -> [f32; ACQ] {
    let nan = [f32::NAN; ACQ];
    let Scratch { att, vic, dirs, err, tgt, values, sorted, trig } = scratch;
    let Some(h) = att.iter().rposition(|s| s.tick <= hit_tick) else { return nan };
    if vic.is_empty() {
        return nan;
    }
    // filled from the hit backwards and only as far as needed: most holds are short
    for buffer in [&mut *dirs, &mut *tgt] {
        buffer.clear();
        buffer.resize(h + 1, [0.0; 3]);
    }
    err.clear();
    err.resize(h + 1, 0.0);
    let mut cursor = VictimCursor::new(vic);
    let mut compute = |i: usize, err: &mut [f64]| {
        dirs[i] = view_dir(att[i].yaw, att[i].pitch, trig);
        let index = cursor.seek(i64::from(att[i].tick) - k as i64);
        (err[i], tgt[i]) = column_error(att[i].eye(), dirs[i], &vic[index]);
        err[i]
    };
    let on_limit = ang_size.max(1.0);
    if compute(h, err) > on_limit {
        return nan;
    }
    let Some(left) = (0..h).rev().find(|&i| compute(i, err) > ACQ_EXIT * on_limit) else { return nan };
    let Some(acq) = (left + 1..=h).find(|&i| err[i] <= on_limit) else { return nan };
    // the approach: from the (first) largest error in the ticks before the acquisition to it
    let from_tick = i64::from(att[acq].tick) - ACQ_FROM_TICKS;
    let a0 = (0..acq).find(|&i| i64::from(att[i].tick) >= from_tick).unwrap_or(acq - 1);
    for i in (a0..left).rev() {
        compute(i, err);
    }
    let e = &err[..];
    let j = (a0..acq).fold(acq - 1, |b, i| if e[i] > e[b] || (e[i] == e[b] && i < b) { i } else { b });
    let from = e[j];
    let (mut step, mut frac) = (0.0f64, 0.0f64);
    for i in j..acq {
        step = step.max(angle_between(dirs[i + 1], dirs[i]) / gap(att, i));
        frac = frac.max((e[i] - e[i + 1]) / from.max(1e-6));
    }
    // view motion not explained by the target's motion
    values.clear();
    let mut previous = unit_vector(tgt[acq]);
    for i in acq..h {
        let next = unit_vector(tgt[i + 1]);
        values.push(norm(sub(sub(dirs[i + 1], dirs[i]), sub(next, previous))).to_degrees() / gap(att, i));
        previous = next;
    }
    let f = [
        from,
        step,
        frac,
        e[acq] / ang_size,
        (i64::from(att[h].tick) - i64::from(att[acq].tick)) as f64,
        median(&e[acq..=h], sorted) / ang_size,
        // NaN when the acquisition is the hit itself
        median(values, sorted),
    ];
    f.map(|x| x as f32)
}

/// Player features from the player's hit features (see `unit_feature_names`)
fn unit_features(hits: &[&HitRecord], sorted: &mut Vec<f64>) -> Vec<f32> {
    let mut out = vec![0.0; AGGREGATED * 3];
    for f in 0..AGGREGATED {
        sort_values(hits.iter().map(|h| f64::from(h.features[f])), sorted);
        for (i, q) in [0.5, 0.1, 0.9].into_iter().enumerate() {
            out[i * AGGREGATED + f] = sorted_quantile(sorted, q) as f32;
        }
    }
    let n = hits.len() as f32;
    let snap = hits.iter().filter(|h| {
        let f = &h.features;
        f[IDX_STILLNESS] >= 6.0 && f[IDX_STEP_HIT] >= 2.0 && f[IDX_ERR0_REL] <= 0.6
    });
    out.push(snap.count() as f32 / n);
    out.push(hits.iter().filter(|h| h.features[IDX_ERR0_REL] <= 0.25).count() as f32 / n);
    out
}

/// What is kept of every player
#[derive(Default)]
struct Track {
    last_sim: Option<i64>,
    last_hit: Option<u32>,
    history: History,
}

pub struct MlAimbot {
    params: Parameters,
    tracks: PerPlayer<Track>,
    pending: Vec<PendingHit>,
    recorder: Option<u64>,
    hitscan: WeaponMap<bool>,
    scratch: Scratch,
    /// Usable hits of the demo, in hit order
    pub hits: Vec<HitRecord>,
    /// Players with enough hits, filled by `finish`
    pub units: Vec<UnitRecord>,
}

impl Default for MlAimbot {
    fn default() -> Self {
        Self::new()
    }
}

impl MlAimbot {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_score".to_string(), Parameter::Float(0.33)),
                ("min_hits".to_string(), Parameter::Int(5)),
                ("max_detections".to_string(), Parameter::Int(20)),
            ]),
            tracks: PerPlayer::default(),
            pending: Vec::new(),
            recorder: None,
            hitscan: WeaponMap::default(),
            scratch: Scratch::default(),
            hits: Vec::new(),
            units: Vec::new(),
        }
    }

    /// Evaluates every pending hit into `hits` (end of the demo), for users of the hit features outside `finish`
    pub fn flush_pending(&mut self) {
        self.flush(u32::MAX, true);
    }

    /// Evaluates the pending hits whose window has passed (all of them when `all`)
    fn flush(&mut self, now: u32, all: bool) {
        let mut i = 0;
        while i < self.pending.len() {
            if !all && self.pending[i].tick + WINDOW_AFTER > now {
                i += 1;
                continue;
            }
            let hit = self.pending.swap_remove(i);
            if let Some(features) = self.features(&hit) {
                self.hits.push(HitRecord {
                    tick: hit.tick,
                    attacker: hit.attacker_sid,
                    victim: hit.victim_sid,
                    weapon: hit.weapon,
                    features,
                    score: f32::NAN,
                });
            }
        }
    }

    /// `HIT_FEATURES` of a hit, `None` when its window is unusable
    fn features(&mut self, hit: &PendingHit) -> Option<[f32; HIT_FEATURES.len()]> {
        if hit.since_spawn < MIN_SINCE_SPAWN {
            return None;
        }
        self.tracks.entry(hit.attacker).history.trim();
        self.tracks.entry(hit.victim).history.trim();
        let (a, v) = (&self.tracks.get(hit.attacker)?.history, &self.tracks.get(hit.victim)?.history);
        let scratch = &mut self.scratch;
        let lo = hit.tick.saturating_sub(WINDOW_BEFORE);
        let hi = hit.tick + WINDOW_AFTER;
        a.copy_window(lo, hi, &mut scratch.att);
        if scratch.att.len() < MIN_WINDOW_SAMPLES {
            return None;
        }
        v.copy_window(lo.saturating_sub(MAX_LAG as u32), hi, &mut scratch.vic);
        let near = hit_features(scratch, hit.tick)?;
        // the acquisition window starts after the attacker's spawn or teleport
        let acq_lo = hit.tick.saturating_sub(ACQ_WINDOW_BEFORE.min(hit.since_spawn));
        a.copy_window(acq_lo, hi, &mut scratch.att);
        v.copy_window(acq_lo.saturating_sub(MAX_LAG as u32), hi, &mut scratch.vic);
        let k = near[NEAR + 1] as usize;
        let ang_size = f64::from(BODY_HALF_WIDTH).atan2(f64::from(near[NEAR])).to_degrees();
        let acq = acquisition_features(scratch, hit.tick, k, ang_size);
        let mut features = [f32::NAN; HIT_FEATURES.len()];
        features[..NEAR].copy_from_slice(&near[..NEAR]);
        features[NEAR..AGGREGATED].copy_from_slice(&acq);
        features[IDX_DIST] = near[NEAR];
        features[IDX_LAG] = near[NEAR + 1];
        Some(features)
    }
}

impl<'a> CheatAlgorithm<'a> for MlAimbot {
    fn algorithm_name(&self) -> &str {
        "fidoo/ml_aimbot"
    }

    fn tooltip(&self) -> &'static str {
        "Scores each player's hitscan hits over the whole demo with a learned model (snaps, jerk, stillness, tracking, and how the aim got onto the target in the last 3 s, for aimbots that wait for a headshot or charge) and marks the most aimbot-like hits of high-scoring players."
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
        Ok(vec![MessageType::GameEvent])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(Vec::new())
    }

    fn init(&mut self) -> Result<(), Error> {
        let params = std::mem::take(&mut self.params);
        *self = Self::new();
        self.params = params;
        Ok(())
    }

    fn on_message(&mut self, message: &Message, state: &CheatAnalyserState, _: &ParserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        let Message::GameEvent(GameEventMessage { event: GameEvent::PlayerHurt(h), .. }) = message else { return Ok(vec![]) };
        let tick = u32::from(tick);
        let (Some(a), Some(v)) = (state.fast.pid_of_userid(h.attacker), state.fast.pid_of_userid(h.user_id)) else {
            return Ok(vec![]);
        };
        let (attacker_sid, victim_sid) = (state.fast.sid(a), state.fast.sid(v));
        if a == v || attacker_sid == 0 || Some(attacker_sid) == self.recorder {
            return Ok(vec![]);
        }
        let Some((ap, ap_fast)) = state.fast_players().find(|(p, fast)| fast.pid == a && p.state == PlayerState::Alive) else {
            return Ok(vec![]);
        };
        let Some((vp, _)) = state.fast_players().find(|(_, fast)| fast.pid == v) else { return Ok(vec![]) };
        if ap.team == vp.team || !ap.in_pvs || !self.hitscan.get(state, ap_fast.weapon, is_hitscan) {
            return Ok(vec![]);
        }
        let last_hit = &mut self.tracks.entry(a).last_hit;
        if last_hit.is_some_and(|t| tick < t + MIN_HIT_SPACING) {
            return Ok(vec![]);
        }
        *last_hit = Some(tick);
        let guard = &state.fast.guard;
        self.pending.push(PendingHit {
            tick,
            attacker: a,
            victim: v,
            attacker_sid,
            victim_sid,
            weapon: state.weapon_name(ap_fast).to_string(),
            since_spawn: guard.spawned(a, tick).min(guard.teleported(a, tick)),
        });
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        if self.recorder.is_none() {
            self.recorder = recorder_sid(state);
        }
        let tick = u32::from(state.tick);
        for (p, fast) in state.fast_players() {
            if !p.in_pvs || p.state != PlayerState::Alive || fast.pid == NO_PID {
                continue;
            }
            let sim = state.fast_sim_tick(p, fast);
            let track = self.tracks.entry(fast.pid);
            if track.last_sim == Some(sim) {
                continue;
            }
            track.last_sim = Some(sim);
            let ducking = p.flags & FL_DUCKING != 0;
            track.history.push(Sample {
                tick,
                pos: [p.position.x, p.position.y, p.position.z],
                yaw: p.view_angle,
                pitch: p.pitch_angle,
                eye_height: view_height(p.class, ducking),
            });
        }
        if !self.pending.is_empty() {
            self.flush(tick, false);
        }
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        self.flush(u32::MAX, true);
        let min_score = get_parameter_value::<f32>(&self.params, "min_score");
        let min_hits = get_parameter_value::<i32>(&self.params, "min_hits").max(1) as usize;
        let max_detections = get_parameter_value::<i32>(&self.params, "max_detections").max(1) as usize;
        let model = model();
        // Otherwise only the hits of reported players get a score
        let score_all = keeps_training_data(&self.params);
        let mut players: Vec<u64> = self.hits.iter().map(|h| h.attacker).collect();
        players.sort_unstable();
        players.dedup();
        let mut detections = Vec::new();
        for player in players {
            let hits: Vec<&HitRecord> = self.hits.iter().filter(|h| h.attacker == player).collect();
            let hit_count = hits.len();
            let mut reported = None;
            if hit_count >= min_hits {
                let features = unit_features(&hits, &mut self.scratch.sorted);
                let score = model.map_or(f32::NAN, |m| m.player_score(&features, hit_count));
                self.units.push(UnitRecord { player, n_hits: hit_count, features, score });
                reported = (score >= min_score).then_some(score);
            }
            if let Some(m) = model.filter(|_| score_all || reported.is_some()) {
                for hit in self.hits.iter_mut().filter(|h| h.attacker == player) {
                    hit.score = m.hit.probability(&hit.features);
                }
            }
            let Some(score) = reported else { continue };
            let mut top: Vec<&HitRecord> = self.hits.iter().filter(|h| h.attacker == player).collect();
            top.sort_by(|a, b| b.score.total_cmp(&a.score));
            for h in top.into_iter().take(max_detections) {
                let f = &h.features;
                detections.push(Detection {
                    tick: h.tick,
                    algorithm: "fidoo/ml_aimbot".to_string(),
                    player,
                    data: json!({
                        "score": score,
                        "hit_score": h.score,
                        "hits": hit_count,
                        "weapon": h.weapon,
                        "target": h.victim,
                        "distance": f[IDX_DIST].round(),
                        "error_deg": f[0],
                        "snap_deg_per_tick": f[IDX_STEP_HIT],
                        "stillness": f[IDX_STILLNESS],
                        "jerk_deg": f[IDX_JERK],
                        "lag_ticks": f[IDX_LAG],
                        "acquire_deg_per_tick": f[IDX_ACQ_STEP],
                        "acquired_ticks_before_hit": f[IDX_ACQ_T],
                    }),
                });
            }
        }
        Ok(detections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(tick: u32, yaw: f32) -> Sample {
        Sample { tick, pos: [0.0, 0.0, 0.0], yaw, pitch: 0.0, eye_height: 68 }
    }

    fn victim(tick: u32) -> Sample {
        Sample { tick, pos: [1000.0, 0.0, 0.0], yaw: 0.0, pitch: 0.0, eye_height: 68 }
    }

    fn acquisition(att: Vec<Sample>, ang_size: f64) -> [f32; ACQ] {
        let mut scratch = Scratch { att, vic: (0..=100).map(victim).collect(), ..Default::default() };
        acquisition_features(&mut scratch, 100, 0, ang_size)
    }

    #[test]
    fn snap_and_hold_is_one_acquiring_update() {
        // 10 deg off a still target, one-update snap onto it at tick 60, held until the hit at tick 100
        let att: Vec<Sample> = (0..=100).map(|t| sample(t, if t < 60 { 10.0 } else { 0.0 })).collect();
        let ang = f64::from(BODY_HALF_WIDTH).atan2(1000.0).to_degrees();
        let f = acquisition(att, ang);
        assert!((f[0] - 10.0).abs() < 0.01, "{f:?}");
        assert!((f[1] - 10.0).abs() < 0.01, "{f:?}");
        assert!(f[2] > 0.99, "{f:?}");
        assert!(f[3] < 0.01, "{f:?}");
        assert_eq!(f[4], 40.0);
        assert!(f[5] < 0.01 && f[6] < 0.01, "{f:?}");
    }

    #[test]
    fn few_hits_pull_the_score_towards_the_prior() {
        let empty = || Forest::new(&[], 0, Compare::F64).unwrap();
        let m = Model { unit: empty(), hit: empty(), prior: Some(0.1), full_hits: Some(15.0) };
        assert!((m.player_score(&[], 15) - 0.5).abs() < 1e-6);
        assert!((m.player_score(&[], 40) - 0.5).abs() < 1e-6);
        assert!((m.player_score(&[], 0) - 0.1).abs() < 1e-6);
        // a third of the evidence: a third of the way from the prior's logit to the model's
        let z = (0.1f64 / 0.9).ln() * (2.0 / 3.0);
        assert!((f64::from(m.player_score(&[], 5)) - 1.0 / (1.0 + (-z).exp())).abs() < 1e-6);
        let unweighted = Model { unit: empty(), hit: empty(), prior: None, full_hits: None };
        assert!((unweighted.player_score(&[], 1) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn already_held_target_has_no_acquisition() {
        let att: Vec<Sample> = (0..=100).map(|t| sample(t, 0.2)).collect();
        assert!(acquisition(att, 1.37).iter().all(|v| v.is_nan()));
    }

    #[test]
    fn wobble_just_outside_the_target_does_not_end_the_hold() {
        // snap at tick 30, then one sample 1.5x the limit off at tick 70: the hold continues
        let att: Vec<Sample> = (0..=100).map(|t| sample(t, if t < 30 { 12.0 } else if t == 70 { 2.0 } else { 0.0 })).collect();
        let ang = f64::from(BODY_HALF_WIDTH).atan2(1000.0).to_degrees();
        assert_eq!(acquisition(att, ang)[4], 70.0);
    }

    #[test]
    fn the_embedded_model_fits_the_features() {
        assert!(model().is_some());
    }

    #[test]
    fn sparse_windows_by_their_median_gap() {
        let window = |gaps: &[u32]| {
            let mut tick = 0;
            let mut samples = vec![sample(0, 0.0)];
            for gap in gaps {
                tick += gap;
                samples.push(sample(tick, 0.0));
            }
            samples
        };
        assert!(!too_sparse(&window(&[3, 3, 3, 90])));
        assert!(!too_sparse(&window(&[2, 2, 4, 90])));
        assert!(too_sparse(&window(&[2, 3, 4, 4])));
        assert!(too_sparse(&window(&[1, 1, 90, 90])));
        assert!(!too_sparse(&window(&[1, 1, 1, 90, 90])));
    }

    /// The lazily trimmed ring against the plain deque, also with stalls and a tick that runs backwards
    #[test]
    fn history_keeps_the_same_samples_as_a_deque() {
        let mut seed = 7u32;
        let mut random = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % n
        };
        for backwards in [false, true] {
            let (mut history, mut deque) = (History::default(), std::collections::VecDeque::new());
            let mut tick = 500;
            for i in 0..5000 {
                tick = match random(400) {
                    0 => tick + random(700),
                    1 if backwards => tick - random(tick.min(400)),
                    _ if (i / 600) % 3 == 1 => tick + u32::from(random(10) == 0),
                    _ => tick + random(5),
                };
                history.push(sample(tick, i as f32));
                deque.push_back(sample(tick, i as f32));
                while deque.front().is_some_and(|s| s.tick + HISTORY_TICKS < tick) {
                    deque.pop_front();
                }
                if random(20) == 0 {
                    history.trim();
                    let mut window = Vec::new();
                    history.copy_window(0, u32::MAX, &mut window);
                    assert!(window.iter().map(|s| s.yaw).eq(deque.iter().map(|s| s.yaw)), "{i}");
                }
            }
        }
    }
}
