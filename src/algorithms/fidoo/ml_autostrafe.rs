//! Learned TF2 autostrafe detection. See docs/ml_autostrafe.md.
//!
//! Evaluates airborne flights (between grounded snapshots) using simulation-tick timing.
//! Captures directional autostrafe (circle strafing with a still view, zigzag kicks) through the speed gain and rotation
//! a perpendicular wish direction produces, and through how well the movement keys explain the velocity.
//! Per-player flight metrics are aggregated across the demo and scored by an embedded LightGBM model
//! (`assets/ml_autostrafe_model.json`). Detections report the most suspicious flights for human review.
//!
//! `examples/dump_ml_autostrafe_features.rs` dumps the features for model training and extraction.
//!
//! Most of the features cost more than they matter: when a flight ends, only those are computed that
//! usually decide the player's score (`ScreenColumns`), and its velocities are kept. At the end of the
//! demo the player model is evaluated with the others unknown (`Screen::highest_probability`). Only
//! players who could still reach `min_score` get all features and the real score.

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_4, PI};
use std::ops::Range;
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::ParserState;

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState, Team};
use crate::fast::{BoosterJson, Compare, Forest, PerPlayer, PropInterest, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, keeps_training_data, Parameter, Parameters};

const ALGORITHM_NAME: &str = "fidoo/ml_autostrafe";
const MIN_AIRBORNE_TICKS: usize = 10;
const TICKRATE: f32 = 66.0;
const MIN_SPEED: f32 = 250.0;
const OPTIMAL_STRAFE_ANGLE: f32 = 90.0;
const STRAFE_ANGLE_TOLERANCE: f32 = 20.0;
const MAX_AIR_ACCEL_PER_TICK: f32 = 100.0;
const MIN_ROTATION_SPEED_KEPT: f32 = 0.9;
const FROZEN_VIEW_DELTA: f32 = 0.5;
const MIN_SPEED_GAIN_SAMPLES: usize = 12;
const EXTERNAL_MOVEMENT_CONDS: [u32; 5] = [80, 122, 82, 98, 115];
const BLAST_JUMPING_COND: u32 = 81;
const ZIGZAG_MIN_KICK: f32 = 15.0;
const ZIGZAG_MAX_KICK: f32 = 45.0;
/// Also the slowest speed the zigzag flips count at, but free air steps are faster anyway.
const KEY_MIN_SPEED: f32 = 150.0;
/// AirAccelerate: the velocity's projection on the wish direction is raised to this cap.
const AIR_SPEED_CAP: f32 = 30.0;
const GAIN_MIN_SPEED: f32 = 200.0;
const GAIN_MIN_SAMPLES: usize = 6;
const GAIN_MIN_TICKS: f32 = 6.0;
/// Stretches at least this long are compared with the perpendicular wish direction's gain.
const GAIN_THEORY_TICKS: f32 = 8.0;
const KEY_NOISE: f32 = 6.0;
const KEY_ERROR_CAP: f32 = 40.0;
const KEY_BAD_ERROR: f32 = 15.0;
const KEY_SWITCH_COST: f32 = 6.0;
const KEY_BLEND: f32 = 0.3;
const KEY_MIN_SEGMENT: usize = 6;
/// A key change this many ticks after the previous one is too fast for a finger.
const KEY_FAST_DWELL: u32 = 2;
/// Longest step between two samples of a flight.
const MAX_SAMPLE_GAP: i64 = 24;
/// A flight keeps at most this many samples: then the oldest `DROPPED_SAMPLES` go.
const MAX_SAMPLES: usize = 300;
const DROPPED_SAMPLES: usize = 100;

static MODEL: OnceLock<Option<Model>> = OnceLock::new();
const MODEL_JSON: &str = include_str!("../../../assets/ml_autostrafe_model.json");

#[derive(Deserialize)]
struct ModelJson {
    unit: BoosterJson,
    flight: BoosterJson,
}

struct Model {
    unit: Forest,
    flight: Forest,
    screen: Screen,
}

fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            let model: ModelJson = serde_json::from_str(MODEL_JSON).ok()?;
            if model.unit.features != unit_feature_names() || model.flight.features != flight_feature_names() {
                return None;
            }
            Some(Model {
                unit: Forest::new(&model.unit.trees, UNIT_FEATURES.len(), Compare::F32)?,
                flight: Forest::new(&model.flight.trees, FLIGHT_FEATURES.len(), Compare::F32)?,
                screen: serde_json::from_str::<ScreenJson>(MODEL_JSON).ok()?.unit,
            })
        })
        .as_ref()
}

#[derive(Deserialize)]
struct ScreenJson {
    unit: Screen,
}

/// The player model, for players whose features are only partly known.
#[derive(Deserialize)]
struct Screen {
    trees: Vec<ScreenTree>,
}

#[derive(Deserialize)]
struct ScreenTree {
    feature: Vec<usize>,
    threshold: Vec<f32>,
    left: Vec<i32>,
    right: Vec<i32>,
    default_left: Vec<bool>,
    missing: Vec<u8>,
    leaf: Vec<f64>,
}

impl ScreenTree {
    /// The highest value below `node`, whatever the unknown (`None`) features are.
    fn highest(&self, mut node: i32, x: &UnitScreen) -> f64 {
        while node >= 0 {
            let n = node as usize;
            let Some(value) = x[self.feature[n]] else {
                return self.highest(self.left[n], x).max(self.highest(self.right[n], x));
            };
            let default = match self.missing[n] {
                2 => value.is_nan(),
                1 => value.is_nan() || value.abs() <= 1e-35,
                _ => false,
            };
            let value = if value.is_nan() { 0.0 } else { value };
            let left = if default { self.default_left[n] } else { value <= self.threshold[n] };
            node = if left { self.left[n] } else { self.right[n] };
        }
        self.leaf[!node as usize]
    }
}

/// The unit features of a player, `None` for those that weren't computed.
type UnitScreen = [Option<f32>; UNIT_FEATURES.len()];

impl Screen {
    /// No player with these features has a higher score. The trees are added in the same order as in
    /// `Forest::sum`, so rounding can't turn the comparison around.
    fn highest_probability(&self, x: &UnitScreen) -> f32 {
        let root = |tree: &ScreenTree| if tree.feature.is_empty() { !0 } else { 0 };
        let sum: f64 = self.trees.iter().map(|tree| tree.highest(root(tree), x)).sum();
        (1.0 / (1.0 + (-sum).exp())) as f32
    }
}

pub const FLIGHT_FEATURES: [&str; 37] = [
    "airborne_ticks",
    "mean_speed",
    "max_speed",
    "speed_gain",
    "static_view_rotation",
    "frozen_view_speed_gain",
    "zigzag_flips",
    "zigzag_samples",
    "zigzag_rate",
    "max_consecutive_flips",
    "optimal_ratio",
    "perfect_ratio",
    "desync_ratio",
    "sync_ratio",
    "view_static_ratio",
    "speed_maintained_ratio",
    "max_turn_streak",
    "accel_angle_consistency",
    "mean_turn_rate",
    "ideal_turn_diff",
    "blast_jumping",
    "gain_theory_ticks",
    "gain_match_ticks",
    "gain_over_ticks",
    "gain_ticks",
    "gain_sum",
    "rot_match_ticks",
    "any_flips",
    "any_samples",
    "key_ticks",
    "key_error_sum",
    "key_bad_ticks",
    "key_switches",
    "key_fast_switches",
    "key_stuck_ticks",
    "single_steps",
    "steps",
];

pub fn flight_feature_names() -> Vec<String> {
    FLIGHT_FEATURES.iter().map(|s| s.to_string()).collect()
}

pub const UNIT_FEATURES: [&str; 56] = [
    "static_rot_med", "static_rot_p10", "static_rot_p90", "static_rot_max",
    "frozen_gain_med", "frozen_gain_p10", "frozen_gain_p90", "frozen_gain_max",
    "zigzag_rate_med", "zigzag_rate_p90",
    "optimal_ratio_med", "optimal_ratio_p90",
    "perfect_ratio_med", "perfect_ratio_p90",
    "desync_ratio_med", "desync_ratio_p90",
    "sync_ratio_med", "sync_ratio_p90",
    "view_static_med", "view_static_p90",
    "turn_diff_med", "turn_diff_p10",
    "speed_maint_med", "speed_maint_p90",
    "mean_speed_med", "max_speed_p90",
    "total_zigzag_flips", "total_zigzag_samples", "overall_zigzag_rate",
    "max_flight_flips", "max_consecutive_flips",
    "circle_flight_share", "zigzag_flight_share", "speed_gain_flight_share",
    "high_desync_share", "high_sync_share",
    "zigzag_binom_score",
    "n_flights",
    "gain_rate", "gain_match_share", "gain_match_shrunk", "gain_match_ticks", "gain_over_share", "gain_theory_ticks",
    "rot_match_share", "rot_match_shrunk",
    "any_flip_rate", "any_binom", "moving_flip_rate",
    "key_rms", "key_bad_share", "key_switch_rate", "key_fast_rate", "key_fast_binom", "key_ticks",
    "single_step_share",
];

pub fn unit_feature_names() -> Vec<String> {
    UNIT_FEATURES.iter().map(|s| s.to_string()).collect()
}

#[derive(Clone, Debug)]
pub struct FlightRecord {
    pub start_tick: u32,
    pub end_tick: u32,
    pub player: u64,
    pub features: [f32; FLIGHT_FEATURES.len()],
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub player: u64,
    pub n_flights: u32,
    pub total_flips: u32,
    pub total_samples: u32,
    pub score: f32,
    pub features: Vec<f32>,
}

/// One received position of a flight.
#[derive(Clone, Copy)]
struct Sample {
    position: Vector,
    view_yaw: f32,
    tick: u32,
    /// Simulation ticks since the previous sample; position/velocity are averaged over this span.
    dt: u8,
    flags: u8,
}

const BLAST_JUMPING: u8 = 1;
const EXTERNAL_MOVEMENT: u8 = 2;

/// What is kept of a sample until the end of the demo.
#[derive(Clone, Copy)]
struct KeptFrame {
    vx: f32,
    vy: f32,
    view_yaw: f32,
    dt: f32,
}

/// A usable flight. Its first sample has no velocity yet, so `frames` starts with the second.
struct KeptFlight {
    start_tick: u32,
    end_tick: u32,
    is_blast_jumping: bool,
    /// Simulation tick of the first frame
    first_sim_tick: i64,
    /// In `MlAutoStrafe::kept_frames`
    frames: Range<usize>,
}

#[derive(Clone, Copy, Default)]
struct GainStats {
    ticks: f32,
    sum: f32,
    theory_ticks: f32,
    match_ticks: f32,
    over_ticks: f32,
    rot_match_ticks: f32,
}

#[derive(Clone, Copy, Default)]
struct KeyFit {
    ticks: u32,
    error: f32,
    bad: u32,
    switches: u32,
    fast: u32,
    stuck: u32,
}

/// The flight features `UnitScreen` is made of, one entry per flight of a player.
#[derive(Default)]
struct ScreenColumns {
    static_view_rotation: Vec<f32>,
    frozen_view_speed_gain: Vec<f32>,
    view_static_ratio: Vec<f32>,
    speed_maintained_ratio: Vec<f32>,
    ideal_turn_diff: Vec<f32>,
    gain: GainStats,
    max_flight_flips: f32,
    max_consecutive_flips: f32,
}

/// Nothing sampled in this flight yet.
const NO_SIM_TICK: i64 = i64::MIN;

struct PlayerTracker {
    last_sim_tick: i64,
    samples: Vec<Sample>,
    /// Vertical velocity of the first sample: zero, unless earlier samples were dropped
    first_vz: f32,
    sid: u64,
    flights: Vec<KeptFlight>,
    screen: ScreenColumns,
    total_flips: u32,
    total_samples: u32,
}

impl Default for PlayerTracker {
    fn default() -> Self {
        PlayerTracker {
            last_sim_tick: NO_SIM_TICK,
            samples: Vec::new(),
            first_vz: 0.0,
            sid: 0,
            flights: Vec::new(),
            screen: ScreenColumns::default(),
            total_flips: 0,
            total_samples: 0,
        }
    }
}

impl PlayerTracker {
    /// Discard unfinished motion before checking for a landing, even on a grounded death snapshot.
    #[inline(always)]
    fn can_sample(&mut self, player: &Player) -> bool {
        if player.state != PlayerState::Alive || matches!(player.team, Team::Other | Team::Spectator) {
            self.clear_flight(NO_SIM_TICK);
            return false;
        }
        true
    }

    #[inline(always)]
    fn clear_flight(&mut self, last_sim_tick: i64) {
        self.samples.clear();
        self.first_vz = 0.0;
        self.last_sim_tick = last_sim_tick;
    }

    #[cold]
    fn drop_oldest_samples(&mut self) {
        let (previous, first) = (self.samples[DROPPED_SAMPLES - 1], self.samples[DROPPED_SAMPLES]);
        self.first_vz = (first.position.z - previous.position.z) / (f32::from(first.dt) / TICKRATE);
        self.samples.drain(..DROPPED_SAMPLES);
    }
}

type Column = [f32; MAX_SAMPLES + 4];

/// The frames of a flight as arrays, for loops the compiler can vectorise. The second group describes
/// the step from the previous frame; index 0 is unused there.
struct Flight {
    len: usize,
    is_blast_jumping: bool,
    dt: Column,
    sim_tick: Column,
    view_yaw: Column,
    vx: Column,
    vy: Column,
    speed: Column,
    velocity_yaw: Column,

    /// Horizontal velocity change, in total and per tick
    dv: Column,
    accel: Column,
    view_delta: Column,
    /// Absolute view change per tick
    view_rate: Column,
    velocity_yaw_delta: Column,

    /// Scratch space of `static_view_rotation`
    rotation: Column,
    smooth_speed: Column,
    /// Vertical velocities and steps of all samples, also the first one
    vz: Column,
    all_dt: Column,
}

impl Flight {
    fn new() -> Self {
        const ZERO: Column = [0.0; MAX_SAMPLES + 4];
        Flight {
            len: 0,
            is_blast_jumping: false,
            dt: ZERO,
            sim_tick: ZERO,
            view_yaw: ZERO,
            vx: ZERO,
            vy: ZERO,
            speed: ZERO,
            velocity_yaw: ZERO,
            dv: ZERO,
            accel: ZERO,
            view_delta: ZERO,
            view_rate: ZERO,
            velocity_yaw_delta: ZERO,
            rotation: ZERO,
            smooth_speed: ZERO,
            vz: ZERO,
            all_dt: ZERO,
        }
    }

    /// `dx`, `dy` and `total_dz`: from the first to the last sample.
    fn is_ramp_or_stair_motion(
        &mut self,
        samples: &[Sample],
        first_vz: f32,
        is_blast_jumping: bool,
        (dx, dy, total_dz): (f32, f32, f32),
    ) -> bool {
        let len = samples.len().min(self.vz.len());
        let sample_count = len.saturating_sub(1);
        if !is_blast_jumping && len >= 35 && total_dz > 15.0 {
            return true;
        }
        if sample_count < 15 {
            return false;
        }

        let (vz, dt) = (&mut self.vz[..len], &mut self.all_dt[..len]);
        dt[0] = f32::from(samples[0].dt);
        for i in 1..len {
            vz[i] = samples[i].position.z - samples[i - 1].position.z;
            dt[i] = f32::from(samples[i].dt);
        }
        for (vz, dt) in vz.iter_mut().zip(dt.iter()) {
            *vz /= *dt / TICKRATE;
        }
        vz[0] = first_vz;

        let mut total_dv_z = 0.0;
        let mut total_dt = 0.0;
        let mut supported_frames = 0;
        for i in 1..len {
            let step = (dt[i] + dt[i - 1]) * 0.5;
            let dv_z = vz[i] - vz[i - 1];
            total_dv_z += dv_z;
            total_dt += step;
            supported_frames += i32::from(dv_z / step >= -2.0);
        }
        let supported_ratio = supported_frames as f32 / sample_count as f32;
        if is_blast_jumping {
            return supported_ratio > 0.65;
        }

        let avg_accel_z = (total_dv_z / total_dt) * TICKRATE;
        if avg_accel_z > -250.0 || supported_ratio > 0.65 {
            return true;
        }

        let horiz_dist = (dx * dx + dy * dy).sqrt();
        let vert_drop = total_dz.abs();
        if horiz_dist > 180.0 && vert_drop > 8.0 {
            let slope_ratio = horiz_dist / vert_drop.max(1.0);
            if slope_ratio > 2.5 && supported_ratio > 0.55 {
                return true;
            }
        }
        false
    }

    /// Takes over the samples, except the first one: it has no velocity yet.
    fn load_samples(&mut self, samples: &[Sample], last_sim_tick: i64, is_blast_jumping: bool) -> i64 {
        let len = (samples.len() - 1).min(self.dt.len());
        self.len = len;
        self.is_blast_jumping = is_blast_jumping;
        let (vx, vy) = (&mut self.vx[..len], &mut self.vy[..len]);
        let (dt, view_yaw) = (&mut self.dt[..len], &mut self.view_yaw[..len]);
        let mut ticks = 0;
        for i in 0..len {
            let (previous, sample) = (&samples[i], &samples[i + 1]);
            vx[i] = sample.position.x - previous.position.x;
            vy[i] = sample.position.y - previous.position.y;
            dt[i] = f32::from(sample.dt);
            view_yaw[i] = sample.view_yaw;
            ticks += i64::from(sample.dt);
        }
        for i in 0..len {
            let time = dt[i] / TICKRATE;
            vx[i] /= time;
            vy[i] /= time;
        }
        let first_sim_tick = last_sim_tick - ticks + i64::from(samples[1].dt);
        self.compute_steps(first_sim_tick);
        first_sim_tick
    }

    fn load_kept(&mut self, flight: &KeptFlight, frames: &[KeptFrame]) {
        let frames = &frames[flight.frames.clone()];
        self.len = frames.len();
        self.is_blast_jumping = flight.is_blast_jumping;
        for (i, frame) in frames.iter().enumerate() {
            self.vx[i] = frame.vx;
            self.vy[i] = frame.vy;
            self.dt[i] = frame.dt;
            self.view_yaw[i] = frame.view_yaw;
        }
        self.compute_steps(flight.first_sim_tick);
    }

    fn kept_frames(&self) -> impl Iterator<Item = KeptFrame> + '_ {
        (0..self.len).map(|i| KeptFrame {
            vx: self.vx[i],
            vy: self.vy[i],
            view_yaw: self.view_yaw[i],
            dt: self.dt[i],
        })
    }

    /// Everything that follows from `dt`, `view_yaw`, `vx` and `vy`.
    fn compute_steps(&mut self, first_sim_tick: i64) {
        let len = self.len;
        let (vx, vy, dt, yaw) = (&self.vx[..len], &self.vy[..len], &self.dt[..len], &self.view_yaw[..len]);
        let (speed, sim_tick) = (&mut self.speed[..len], &mut self.sim_tick[..len]);
        for i in 0..len {
            speed[i] = (vx[i] * vx[i] + vy[i] * vy[i]).sqrt();
        }
        let mut sim = first_sim_tick;
        for i in 0..len {
            if i > 0 {
                sim += dt[i] as i64;
            }
            sim_tick[i] = sim as f32;
        }

        let (dv, accel) = (&mut self.dv[..len], &mut self.accel[..len]);
        let (view_delta, view_rate) = (&mut self.view_delta[..len], &mut self.view_rate[..len]);
        let mut largest = 0.0f32;
        for i in 1..len {
            let (dv_x, dv_y) = (vx[i] - vx[i - 1], vy[i] - vy[i - 1]);
            dv[i] = (dv_x * dv_x + dv_y * dv_y).sqrt();
            accel[i] = dv[i] / ((dt[i] + dt[i - 1]) * 0.5);
            let delta = yaw[i] - yaw[i - 1];
            largest = if delta.abs() > largest { delta.abs() } else { largest };
            let delta = normalize_once(delta);
            view_delta[i] = delta;
            view_rate[i] = delta.abs() / dt[i];
        }
        if largest > 540.0 {
            for i in 1..len {
                view_delta[i] = normalize_angle(yaw[i] - yaw[i - 1]);
                view_rate[i] = view_delta[i].abs() / dt[i];
            }
        }
    }

    /// Needed by `static_view_rotation`, `turn_stats` and `gain_stats` with rotations.
    fn compute_velocity_yaws(&mut self) {
        let len = self.len;
        let yaw = &mut self.velocity_yaw[..len];
        for ((yaw, &x), &y) in yaw.iter_mut().zip(&self.vx[..len]).zip(&self.vy[..len]) {
            *yaw = y.atan2(x) * 180.0 / PI;
        }
        let delta = &mut self.velocity_yaw_delta[..len];
        for i in 1..len {
            // The yaws are within [-180, 180]
            delta[i] = normalize_once(yaw[i] - yaw[i - 1]);
        }
    }

    /// Both frames fast enough to analyse, and no velocity kick between them that air acceleration
    /// cannot produce.
    #[inline(always)]
    fn is_free_air_step(&self, i: usize) -> bool {
        self.accel[i] <= MAX_AIR_ACCEL_PER_TICK && self.speed[i] >= MIN_SPEED && self.speed[i - 1] >= MIN_SPEED
    }

    /// Largest rotation of the velocity relative to the view within one stretch of near-static view,
    /// between two frames with at least 90% of the first one's speed at the second.
    fn static_view_rotation(&mut self) -> f32 {
        let mut best = 0.0f32;
        // First frame of the stretch; its rotations are in `rotation`
        let mut first = 0;
        let (mut lowest, mut highest) = (0, 0);
        for i in 1..self.len {
            if self.is_free_air_step(i) && self.view_rate[i] < 2.0 {
                if first == i - 1 {
                    self.rotation[first] = 0.0;
                    (lowest, highest) = (first, first);
                }
                // Relative angle deltas telescope, so per-sample noise does not accumulate
                let rotation = self.rotation[i - 1] + self.velocity_yaw_delta[i] - self.view_delta[i];
                self.rotation[i] = rotation;
                if rotation < self.rotation[lowest] {
                    lowest = i;
                }
                if rotation > self.rotation[highest] {
                    highest = i;
                }
            } else {
                best = self.stretch_rotation(first..i, lowest, highest, best);
                first = i;
            }
        }
        self.stretch_rotation(first..self.len, lowest, highest, best)
    }

    /// The higher one of `best` and the largest rotation in the stretch, whose lowest and highest
    /// rotations are given.
    fn stretch_rotation(&mut self, stretch: Range<usize>, lowest: usize, highest: usize, best: f32) -> f32 {
        if stretch.len() < 2 || self.rotation[highest] - self.rotation[lowest] <= best {
            return best;
        }
        let first = stretch.start;
        let len = stretch.len();
        let speeds = &self.speed[stretch.clone()];
        let smooth = &mut self.smooth_speed[..len];
        // Smooth speeds over 3 samples, single samples carry origin quantization noise
        smooth[0] = (speeds[0] + speeds[1]) / 2.0;
        smooth[len - 1] = (speeds[len - 2] + speeds[len - 1]) / 2.0;
        for i in 1..len - 1 {
            smooth[i] = (speeds[i - 1] + speeds[i] + speeds[i + 1]) / 3.0;
        }

        let (from, to) = (lowest.min(highest) - first, lowest.max(highest) - first);
        let range = self.rotation[highest] - self.rotation[lowest];
        if smooth[to] >= smooth[from] * MIN_ROTATION_SPEED_KEPT {
            return range;
        }
        let (low, high) = (self.rotation[lowest], self.rotation[highest]);
        let rotation = &self.rotation[stretch];
        let mut best = best;
        for i in 0..len {
            let start = rotation[i];
            if (high - start).max(start - low) <= best {
                continue;
            }
            let min_speed = smooth[i] * MIN_ROTATION_SPEED_KEPT;
            for (&rotation, &speed) in rotation[i + 1..].iter().zip(&smooth[i + 1..]) {
                let turned = (rotation - start).abs();
                if turned > best && speed >= min_speed {
                    best = turned;
                }
            }
        }
        best
    }

    /// Largest horizontal speed gain within one stretch of frozen view, as a least-squares slope.
    fn frozen_view_speed_gain(&self) -> f32 {
        let mut best = 0.0f32;
        let mut first = 0;
        for i in 1..self.len {
            if !(self.is_free_air_step(i) && self.view_rate[i] < FROZEN_VIEW_DELTA) {
                best = best.max(self.stretch_gain(first..i));
                first = i;
            }
        }
        best.max(self.stretch_gain(first..self.len))
    }

    #[inline(always)]
    fn stretch_gain(&self, stretch: Range<usize>) -> f32 {
        if stretch.len() < MIN_SPEED_GAIN_SAMPLES {
            return 0.0;
        }
        self.long_stretch_gain(stretch)
    }

    fn long_stretch_gain(&self, stretch: Range<usize>) -> f32 {
        // Times are counted from the start of the flight. They are whole numbers, so the sums are exact.
        let mut time: f32 = self.dt[..=stretch.start].iter().skip(1).sum();
        let mut times: Column = [0.0; MAX_SAMPLES + 4];
        let times = &mut times[..stretch.len()];
        for (i, (t, &dt)) in times.iter_mut().zip(&self.dt[stretch.clone()]).enumerate() {
            if i > 0 {
                time += dt;
            }
            *t = time;
        }
        let (_, var, cov) = regression(times, &self.speed[stretch]);
        if var <= 0.0 {
            return 0.0;
        }
        cov / var * (times[times.len() - 1] - times[0])
    }

    /// Tick by tick kicks: (flips, samples, most flips in a row).
    fn zigzag_stats(&self, frozen_view: bool) -> (u32, u32, u32) {
        let kick = |i: usize| {
            (self.vx[i - 1] * self.vy[i] - self.vy[i - 1] * self.vx[i]) / self.speed[i - 1]
        };
        let in_range = |k: f32| (ZIGZAG_MIN_KICK..=ZIGZAG_MAX_KICK).contains(&k.abs());

        let mut flips = 0;
        let mut samples = 0;
        let mut current_consecutive = 0;
        let mut max_consecutive = 0;
        let mut previous_usable = false;
        for i in 1..self.len {
            let usable = self.dt[i] == 1.0
                && (!frozen_view || self.view_rate[i] < FROZEN_VIEW_DELTA)
                && self.is_free_air_step(i);
            if !(usable && previous_usable && self.dt[i - 2] == 1.0) {
                previous_usable = usable;
                current_consecutive = 0;
                continue;
            }
            samples += 1;
            let k2 = kick(i);
            let flipped = in_range(k2) && {
                let k1 = kick(i - 1);
                k1 * k2 < 0.0 && in_range(k1)
            };
            if flipped {
                flips += 1;
                current_consecutive += 1;
                max_consecutive = max_consecutive.max(current_consecutive);
            } else {
                current_consecutive = 0;
            }
        }
        (flips, samples, max_consecutive)
    }

    /// Speed gain and rotation of the velocity per tick on stretches under a still view, against what a wish
    /// direction perpendicular to the velocity produces: the projection on it is raised from 0 to 30 every tick, so
    /// the speed grows by sqrt(v^2 + 30^2) - v and the velocity turns by atan(30 / v). A still view only offers 8
    /// fixed wish directions, and each gives one such kick before it saturates. Measured on the speed and on the
    /// telescoping yaw, so it needs no single-tick samples and works at every cl_cmdrate.
    fn gain_stats(&self, with_rotation: bool) -> GainStats {
        let mut stats = GainStats::default();
        let mut first = 0;
        for i in 1..=self.len {
            let joined = i < self.len
                && self.speed[i - 1] >= GAIN_MIN_SPEED
                && self.speed[i] >= GAIN_MIN_SPEED
                && self.accel[i] <= MAX_AIR_ACCEL_PER_TICK
                && self.view_rate[i] < FROZEN_VIEW_DELTA;
            if !joined {
                if i - first >= GAIN_MIN_SAMPLES {
                    self.add_gain(&mut stats, first..i, with_rotation);
                }
                first = i;
            }
        }
        stats
    }

    fn add_gain(&self, stats: &mut GainStats, stretch: Range<usize>, with_rotation: bool) {
        let times = &self.sim_tick[stretch.clone()];
        let ticks = times[times.len() - 1] - times[0];
        if !(ticks >= GAIN_MIN_TICKS) {
            return;
        }
        let (mean_v, var, cov) = regression(times, &self.speed[stretch.clone()]);
        if !(var > 0.0) {
            return;
        }
        let slope = cov / var;
        stats.ticks += ticks;
        stats.sum += slope * ticks;
        if ticks >= GAIN_THEORY_TICKS {
            let gain = (mean_v * mean_v + AIR_SPEED_CAP * AIR_SPEED_CAP).sqrt() - mean_v;
            let ratio = slope / gain;
            stats.theory_ticks += ticks;
            if (0.6..=1.4).contains(&ratio) {
                stats.match_ticks += ticks;
            } else if ratio > 1.6 {
                stats.over_ticks += ticks;
            }
            if with_rotation {
                let turn = (AIR_SPEED_CAP / mean_v).atan().to_degrees();
                let rotation = stretch
                    .skip(1)
                    .fold(0.0f32, |rotation, i| rotation + self.velocity_yaw_delta[i] - self.view_delta[i]);
                let rot = rotation.abs() / ticks / turn;
                if (0.5..=1.3).contains(&rot) {
                    stats.rot_match_ticks += ticks;
                }
            }
        }
    }

    fn turn_stats(&self) -> TurnStats {
        let mut view_static_frames = 0;
        let mut velocity_changing_frames = 0;
        let (mut turns, mut turn_sum, mut ideal_diff_sum) = (0, 0.0f32, 0.0f32);
        let mut current_turn_streak = 0;
        let mut max_turn_streak = 0;
        for i in 1..self.len {
            let dt = (self.dt[i] + self.dt[i - 1]) * 0.5;
            let vel_yaw_delta = self.velocity_yaw_delta[i].abs() / dt;
            if !(vel_yaw_delta > 1.0) {
                current_turn_streak = 0;
                continue;
            }
            velocity_changing_frames += 1;
            view_static_frames += i32::from(self.view_delta[i].abs() / dt < 0.5);
            if !(vel_yaw_delta >= 2.0) {
                current_turn_streak = 0;
                continue;
            }
            current_turn_streak += 1;
            max_turn_streak = max_turn_streak.max(current_turn_streak);
            turns += 1;
            turn_sum += vel_yaw_delta;
            let ideal_turn = if self.speed[i] > 0.0 {
                let sine = 30.0 / self.speed[i];
                if sine > 1.0 {
                    f32::NAN
                } else {
                    sine.asin().to_degrees()
                }
            } else {
                0.0
            };
            ideal_diff_sum += (vel_yaw_delta - ideal_turn).abs();
        }
        let mean = |sum: f32| if turns > 0 { sum / turns as f32 } else { f32::NAN };
        TurnStats {
            view_static_ratio: if velocity_changing_frames > 0 {
                view_static_frames as f32 / velocity_changing_frames as f32
            } else {
                0.0
            },
            max_turn_streak,
            mean_turn_rate: mean(turn_sum),
            ideal_turn_diff: mean(ideal_diff_sum),
        }
    }

    fn speed_maintained_ratio(&self) -> f32 {
        let mut speed_checks = 0;
        let mut speed_maintained = 0;
        for i in 1..self.len {
            let (previous, speed) = (self.speed[i - 1], self.speed[i]);
            let loss = (previous - speed) / ((self.dt[i] + self.dt[i - 1]) * 0.5);
            let checked = previous > MIN_SPEED && speed > MIN_SPEED;
            speed_checks += i32::from(checked);
            speed_maintained += i32::from(checked && loss < 5.0);
        }
        if speed_checks > 0 {
            speed_maintained as f32 / speed_checks as f32
        } else {
            f32::NAN
        }
    }

    /// Explains the velocity of single-tick stretches with the movement keys: every tick a key state (none or one of
    /// the 8 WASD directions relative to the eye yaw) goes through AirAccelerate. A Viterbi search with a cost per key
    /// change finds the cheapest explanation; every state keeps its own velocity estimate, blended with the 1/8 unit
    /// quantized observation. A keyboard is explained by few changes and small errors; a wish direction written by a
    /// cheat needs a change on every tick, or stays unexplained, also while the view moves.
    fn key_fit(&self) -> KeyFit {
        let mut fit = KeyFit::default();
        let mut start = 0;
        for i in 1..=self.len {
            let joined = i < self.len
                && self.dt[i] == 1.0
                && self.speed[i - 1] >= KEY_MIN_SPEED
                && self.speed[i] >= KEY_MIN_SPEED
                && self.dv[i] <= MAX_AIR_ACCEL_PER_TICK;
            if !joined {
                if i - start >= KEY_MIN_SEGMENT {
                    self.key_fit_segment(start..i, &mut fit);
                }
                start = i;
            }
        }
        fit
    }

    fn key_fit_segment(&self, segment: Range<usize>, fit: &mut KeyFit) {
        #[derive(Clone, Copy, Default)]
        struct Survivor {
            vx: f32,
            vy: f32,
            cost: f32,
            error: f32,
            bad: u32,
            switches: u32,
            fast: u32,
            dwell: u32,
            stuck: u32,
        }
        const KEYS: usize = 9;
        let first = segment.start;
        let mut states = [Survivor {
            vx: self.vx[first],
            vy: self.vy[first],
            dwell: KEY_FAST_DWELL + 1,
            ..Default::default()
        }; KEYS];
        fit.ticks += (segment.len() - 1) as u32;
        for i in segment.skip(1) {
            let yaw = self.view_yaw[i].to_radians();
            // The first one with the lowest cost
            let best_prev = (1..KEYS).fold(0, |best, k| {
                if states[k].cost.total_cmp(&states[best].cost).is_lt() { k } else { best }
            });
            let mut next = states;
            for (k, next) in next.iter_mut().enumerate() {
                // key 8 is no key; the others are 45 degree steps from the eye yaw
                let wish = (k < 8).then(|| {
                    let a = yaw + k as f32 * FRAC_PI_4;
                    (a.cos(), a.sin())
                });
                let mut best: Option<(f32, Survivor)> = None;
                for &j in &[k, best_prev] {
                    let from = &states[j];
                    let (mut vx, mut vy) = (from.vx, from.vy);
                    if let Some((wx, wy)) = wish {
                        let add = AIR_SPEED_CAP - (vx * wx + vy * wy);
                        if add > 0.0 {
                            vx += add * wx;
                            vy += add * wy;
                        }
                    }
                    let (ex, ey) = (self.vx[i] - vx, self.vy[i] - vy);
                    let err2 = (ex * ex + ey * ey).min(KEY_ERROR_CAP * KEY_ERROR_CAP);
                    let cost = from.cost + err2 / (KEY_NOISE * KEY_NOISE) + if j == k { 0.0 } else { KEY_SWITCH_COST };
                    if best.as_ref().is_none_or(|b| cost < b.0) {
                        let mut s = *from;
                        s.cost = cost;
                        s.vx = vx + KEY_BLEND * ex;
                        s.vy = vy + KEY_BLEND * ey;
                        s.error += err2;
                        if err2 >= KEY_BAD_ERROR * KEY_BAD_ERROR {
                            s.bad += 1;
                        }
                        if j == k {
                            s.dwell += 1;
                        } else {
                            s.switches += 1;
                            if s.dwell <= KEY_FAST_DWELL {
                                s.fast += 1;
                            }
                            s.dwell = 1;
                        }
                        if err2 >= KEY_ERROR_CAP * KEY_ERROR_CAP {
                            s.stuck += 1;
                        }
                        best = Some((cost, s));
                    }
                }
                if let Some((_, survivor)) = best {
                    *next = survivor;
                }
            }
            states = next;
        }
        let best = (1..KEYS).fold(0, |best, k| {
            if states[k].cost.total_cmp(&states[best].cost).is_lt() { k } else { best }
        });
        let best = &states[best];
        fit.error += best.error;
        fit.bad += best.bad;
        fit.switches += best.switches;
        fit.fast += best.fast;
        fit.stuck += best.stuck;
    }

    fn strafe_stats(&self) -> StrafeStats {
        let mut analyzed_frames = 0;
        let mut optimal_strafes = 0;
        let mut perfect_strafes = 0;
        let mut desync_strafes = 0;
        let mut synced_strafes = 0;
        let mut accel_angle_variance_sum = 0.0f32;
        let mut accel_angle_count = 0;
        let mut last_accel_angle: Option<f32> = None;

        for i in 1..self.len {
            if self.dv[i] < 1.0 {
                continue;
            }
            let (accel_x, accel_y) = (self.vx[i] - self.vx[i - 1], self.vy[i] - self.vy[i - 1]);
            let accel_angle = normalize_angle(accel_y.atan2(accel_x) * 180.0 / PI - self.velocity_yaw[i]).abs();
            analyzed_frames += 1;
            let is_optimal = (accel_angle - OPTIMAL_STRAFE_ANGLE).abs() < STRAFE_ANGLE_TOLERANCE;
            let is_perfect = (accel_angle - OPTIMAL_STRAFE_ANGLE).abs() < 10.0;
            if !is_optimal {
                continue;
            }
            optimal_strafes += 1;
            if is_perfect {
                perfect_strafes += 1;
            }

            if let Some(last) = last_accel_angle {
                accel_angle_variance_sum += (accel_angle - last).abs();
                accel_angle_count += 1;
            }
            last_accel_angle = Some(accel_angle);

            let dt = (self.dt[i] + self.dt[i - 1]) * 0.5;
            let view_yaw_delta = self.view_delta[i].abs() / dt;
            let vel_yaw_delta = self.velocity_yaw_delta[i].abs() / dt;
            let ratio = if vel_yaw_delta > 0.1 {
                view_yaw_delta / vel_yaw_delta
            } else {
                0.0
            };
            if ratio < 0.3 {
                desync_strafes += 1;
            } else if (0.7..=1.3).contains(&ratio) {
                synced_strafes += 1;
            }
        }

        let share = |count: i32, of: i32| if of > 0 { count as f32 / of as f32 } else { 0.0 };
        StrafeStats {
            optimal_ratio: share(optimal_strafes, analyzed_frames),
            perfect_ratio: share(perfect_strafes, optimal_strafes),
            desync_ratio: share(desync_strafes, optimal_strafes),
            sync_ratio: share(synced_strafes, optimal_strafes),
            accel_angle_consistency: if accel_angle_count > 0 {
                1.0 - (accel_angle_variance_sum / (accel_angle_count as f32 * 20.0)).min(1.0)
            } else {
                f32::NAN
            },
        }
    }

    /// All features. `compute_velocity_yaws` has to be called first.
    fn features(&mut self) -> [f32; FLIGHT_FEATURES.len()] {
        let len = self.len;
        let airborne_ticks = len as f32;
        let speeds = &self.speed[..len];
        let mean_speed = speeds.iter().sum::<f32>() / airborne_ticks;
        let max_speed = speeds.iter().copied().fold(0.0f32, f32::max);
        let speed_gain = speeds[len - 1] - speeds[0];

        let static_view_rotation = self.static_view_rotation();
        let frozen_view_speed_gain = self.frozen_view_speed_gain();
        let (zigzag_flips, zigzag_samples, max_consecutive_flips) = self.zigzag_stats(true);
        // Blast jumps can have other air speed caps (and knockback), so the air control physics below skip them.
        let (gain, key, any_flips, any_samples) = if self.is_blast_jumping {
            (GainStats::default(), KeyFit::default(), 0, 0)
        } else {
            let (flips, samples, _) = self.zigzag_stats(false);
            (self.gain_stats(true), self.key_fit(), flips, samples)
        };
        let single_steps = self.dt[1..len].iter().filter(|&&dt| dt == 1.0).count();
        let zigzag_rate = if zigzag_samples > 0 {
            zigzag_flips as f32 / zigzag_samples as f32
        } else {
            0.0
        };
        let strafes = self.strafe_stats();
        let turns = self.turn_stats();

        [
            airborne_ticks,
            mean_speed,
            max_speed,
            speed_gain,
            static_view_rotation,
            frozen_view_speed_gain,
            zigzag_flips as f32,
            zigzag_samples as f32,
            zigzag_rate,
            max_consecutive_flips as f32,
            strafes.optimal_ratio,
            strafes.perfect_ratio,
            strafes.desync_ratio,
            strafes.sync_ratio,
            turns.view_static_ratio,
            self.speed_maintained_ratio(),
            turns.max_turn_streak as f32,
            strafes.accel_angle_consistency,
            turns.mean_turn_rate,
            turns.ideal_turn_diff,
            if self.is_blast_jumping { 1.0 } else { 0.0 },
            gain.theory_ticks,
            gain.match_ticks,
            gain.over_ticks,
            gain.ticks,
            gain.sum,
            gain.rot_match_ticks,
            any_flips as f32,
            any_samples as f32,
            key.ticks as f32,
            key.error,
            key.bad as f32,
            key.switches as f32,
            key.fast as f32,
            key.stuck as f32,
            single_steps as f32,
            (len - 1) as f32,
        ]
    }
}

struct TurnStats {
    view_static_ratio: f32,
    max_turn_streak: i32,
    mean_turn_rate: f32,
    ideal_turn_diff: f32,
}

struct StrafeStats {
    optimal_ratio: f32,
    perfect_ratio: f32,
    desync_ratio: f32,
    sync_ratio: f32,
    accel_angle_consistency: f32,
}

/// Least squares of the speeds over the times: (mean speed, variance of the times, covariance), both
/// not divided by the count. The order of the additions matters for the last bits.
fn regression(times: &[f32], speeds: &[f32]) -> (f32, f32, f32) {
    let n = times.len() as f32;
    let (mut mean_t, mut mean_v) = (0.0f32, 0.0f32);
    for (&t, &v) in times.iter().zip(speeds) {
        mean_t += t;
        mean_v += v;
    }
    mean_t /= n;
    mean_v /= n;
    let (mut cov, mut var) = (0.0f32, 0.0f32);
    for (&t, &v) in times.iter().zip(speeds) {
        cov += (t - mean_t) * (v - mean_v);
        var += (t - mean_t) * (t - mean_t);
    }
    (mean_v, var, cov)
}

/// `normalize_angle` for angles up to 540 degrees, without loops.
#[inline(always)]
fn normalize_once(angle: f32) -> f32 {
    let lowered = if angle > 180.0 { angle - 360.0 } else { angle };
    if angle < -180.0 {
        angle + 360.0
    } else {
        lowered
    }
}

fn normalize_angle(angle: f32) -> f32 {
    let mut a = angle;
    while a > 180.0 {
        a -= 360.0;
    }
    while a < -180.0 {
        a += 360.0;
    }
    a
}

/// Position of a feature in `UNIT_FEATURES`.
const fn unit(name: &str) -> usize {
    let name = name.as_bytes();
    let mut index = 0;
    while index < UNIT_FEATURES.len() {
        let other = UNIT_FEATURES[index].as_bytes();
        let mut same = name.len() == other.len();
        let mut i = 0;
        while same && i < name.len() {
            same = name[i] == other[i];
            i += 1;
        }
        if same {
            return index;
        }
        index += 1;
    }
    panic!("unknown unit feature")
}

impl ScreenColumns {
    /// Adds a flight whose velocity yaws are computed.
    fn add(&mut self, flight: &mut Flight, flips: u32, max_consecutive_flips: u32) {
        self.static_view_rotation.push(flight.static_view_rotation());
        self.frozen_view_speed_gain.push(flight.frozen_view_speed_gain());
        self.speed_maintained_ratio.push(flight.speed_maintained_ratio());
        let turns = flight.turn_stats();
        self.view_static_ratio.push(turns.view_static_ratio);
        self.ideal_turn_diff.push(turns.ideal_turn_diff);
        if !flight.is_blast_jumping {
            let gain = flight.gain_stats(false);
            self.gain.ticks += gain.ticks;
            self.gain.sum += gain.sum;
            self.gain.theory_ticks += gain.theory_ticks;
            self.gain.match_ticks += gain.match_ticks;
            self.gain.over_ticks += gain.over_ticks;
        }
        self.max_flight_flips = self.max_flight_flips.max(flips as f32);
        self.max_consecutive_flips = self.max_consecutive_flips.max(max_consecutive_flips as f32);
    }

    /// The same values as in `unit_features`. Sorts the columns.
    fn unit_features(&mut self, total_flips: u32, total_samples: u32) -> UnitScreen {
        let n_flights = self.static_view_rotation.len() as f32;
        let at_least = |column: &[f32], limit: f32| Some(column.iter().filter(|&&v| v >= limit).count() as f32 / n_flights);
        let highest = |column: &[f32]| Some(column.iter().copied().fold(0.0f32, f32::max));
        let share = |a: f32, b: f32| Some(if b > 0.0 { a / b } else { f32::NAN });

        let mut x: UnitScreen = [None; UNIT_FEATURES.len()];
        x[const { unit("circle_flight_share") }] = at_least(&self.static_view_rotation, 45.0);
        x[const { unit("speed_gain_flight_share") }] = at_least(&self.frozen_view_speed_gain, 25.0);
        x[const { unit("static_rot_max") }] = highest(&self.static_view_rotation);
        x[const { unit("frozen_gain_max") }] = highest(&self.frozen_view_speed_gain);

        let rotation = sort_numbers(&mut self.static_view_rotation);
        x[const { unit("static_rot_med") }] = Some(sorted_quantile(rotation, 0.5));
        x[const { unit("static_rot_p10") }] = Some(sorted_quantile(rotation, 0.1));
        x[const { unit("static_rot_p90") }] = Some(sorted_quantile(rotation, 0.9));
        let speed_gain = sort_numbers(&mut self.frozen_view_speed_gain);
        x[const { unit("frozen_gain_med") }] = Some(sorted_quantile(speed_gain, 0.5));
        x[const { unit("frozen_gain_p10") }] = Some(sorted_quantile(speed_gain, 0.1));
        x[const { unit("frozen_gain_p90") }] = Some(sorted_quantile(speed_gain, 0.9));
        let view_static = sort_numbers(&mut self.view_static_ratio);
        x[const { unit("view_static_med") }] = Some(sorted_quantile(view_static, 0.5));
        x[const { unit("view_static_p90") }] = Some(sorted_quantile(view_static, 0.9));
        let turn_diff = sort_numbers(&mut self.ideal_turn_diff);
        x[const { unit("turn_diff_med") }] = Some(sorted_quantile(turn_diff, 0.5));
        x[const { unit("turn_diff_p10") }] = Some(sorted_quantile(turn_diff, 0.1));
        let speed_maintained = sort_numbers(&mut self.speed_maintained_ratio);
        x[const { unit("speed_maint_med") }] = Some(sorted_quantile(speed_maintained, 0.5));
        x[const { unit("speed_maint_p90") }] = Some(sorted_quantile(speed_maintained, 0.9));

        x[const { unit("total_zigzag_flips") }] = Some(total_flips as f32);
        x[const { unit("total_zigzag_samples") }] = Some(total_samples as f32);
        x[const { unit("overall_zigzag_rate") }] =
            Some(if total_samples > 0 { total_flips as f32 / total_samples as f32 } else { 0.0 });
        x[const { unit("max_flight_flips") }] = Some(self.max_flight_flips);
        x[const { unit("max_consecutive_flips") }] = Some(self.max_consecutive_flips);
        x[const { unit("n_flights") }] = Some(n_flights);

        let gain = &self.gain;
        x[const { unit("gain_rate") }] = share(gain.sum, gain.ticks);
        x[const { unit("gain_match_share") }] = share(gain.match_ticks, gain.theory_ticks);
        x[const { unit("gain_match_shrunk") }] = Some(gain.match_ticks / (gain.theory_ticks + 60.0));
        x[const { unit("gain_match_ticks") }] = Some(gain.match_ticks);
        x[const { unit("gain_over_share") }] = share(gain.over_ticks, gain.theory_ticks);
        x[const { unit("gain_theory_ticks") }] = Some(gain.theory_ticks);
        x
    }
}

/// Parameters, read once.
#[derive(Clone, Copy)]
struct Config {
    enabled: bool,
    min_flights: usize,
    max_detections: usize,
    min_score: f32,
}

impl Config {
    fn new(params: &Parameters) -> Self {
        Config {
            enabled: get_parameter_value(params, "enabled"),
            min_flights: get_parameter_value::<i32>(params, "min_flights") as usize,
            max_detections: get_parameter_value::<i32>(params, "max_detections") as usize,
            min_score: get_parameter_value(params, "min_score"),
        }
    }
}

pub struct MlAutoStrafe {
    params: Parameters,
    player_trackers: PerPlayer<PlayerTracker>,
    flight: Box<Flight>,
    /// The frames of all usable flights
    kept_frames: Vec<KeptFrame>,
    /// All usable flights and scored players. Computing them is slow, so `finish` only fills them for
    /// the training data (`keeps_training_data`).
    pub flights: Vec<FlightRecord>,
    pub units: Vec<UnitRecord>,
    /// Training only: keep every n-th sim tick of a player, which is what a low cl_cmdrate looks like.
    pub sample_every: i64,
}

impl MlAutoStrafe {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_score".to_string(), Parameter::Float(0.8)),
                ("min_flights".to_string(), Parameter::Int(3)),
                ("max_detections".to_string(), Parameter::Int(10)),
            ]),
            player_trackers: PerPlayer::default(),
            flight: Box::new(Flight::new()),
            kept_frames: Vec::new(),
            flights: Vec::new(),
            units: Vec::new(),
            sample_every: 1,
        }
    }

    /// `BLAST_JUMPING` and `EXTERNAL_MOVEMENT` of a player.
    #[inline(always)]
    fn cond_flags(player: &Player) -> u8 {
        const EXTERNAL: [u32; 4] = {
            let mut masks = [0; 4];
            let mut i = 0;
            while i < EXTERNAL_MOVEMENT_CONDS.len() {
                masks[(EXTERNAL_MOVEMENT_CONDS[i] / 32) as usize] |= 1 << (EXTERNAL_MOVEMENT_CONDS[i] % 32);
                i += 1;
            }
            masks
        };
        let external = (player.cond & EXTERNAL[0])
            | (player.cond_ex & EXTERNAL[1])
            | (player.cond_ex2 & EXTERNAL[2])
            | (player.cond_ex3 & EXTERNAL[3]);
        let blast_jumping = player.cond_ex2 & (1 << (BLAST_JUMPING_COND - 64));
        (if blast_jumping != 0 { BLAST_JUMPING } else { 0 }) | (if external != 0 { EXTERNAL_MOVEMENT } else { 0 })
    }

    /// Adds a flight of at least `MIN_AIRBORNE_TICKS` samples to the player's data if it is usable.
    #[inline(never)]
    fn landed(&mut self, pid: u16, sid: u64) {
        let tracker = self.player_trackers.entry(pid);
        let samples = &tracker.samples;
        let (Some(first), Some(last)) = (samples.first(), samples.last()) else {
            return;
        };
        let dx = last.position.x - first.position.x;
        let dy = last.position.y - first.position.y;
        let dz = last.position.z - first.position.z;
        // Standing on a lift or platform. The original also looks for 50+ samples within 100 units of
        // the first one, but the last sample is one of them, so those flights already end here.
        if samples.len() >= 40 && (dx * dx + dy * dy).sqrt() < 120.0 {
            return;
        }
        let flags = samples.iter().fold(0, |flags, sample| flags | sample.flags);
        let is_blast_jumping = flags & BLAST_JUMPING != 0;
        let flight = &mut *self.flight;
        if flags & EXTERNAL_MOVEMENT != 0
            || flight.is_ramp_or_stair_motion(samples, tracker.first_vz, is_blast_jumping, (dx, dy, dz))
        {
            return;
        }

        let first_sim_tick = flight.load_samples(samples, tracker.last_sim_tick, is_blast_jumping);
        let (flips, zigzag_samples, max_consecutive_flips) = flight.zigzag_stats(true);
        tracker.total_flips += flips;
        tracker.total_samples += zigzag_samples;
        if flight.len < MIN_AIRBORNE_TICKS {
            return;
        }
        flight.compute_velocity_yaws();
        tracker.screen.add(flight, flips, max_consecutive_flips);
        let start = self.kept_frames.len();
        self.kept_frames.extend(flight.kept_frames());
        tracker.sid = sid;
        tracker.flights.push(KeptFlight {
            start_tick: first.tick,
            end_tick: last.tick,
            is_blast_jumping,
            first_sim_tick,
            frames: start..self.kept_frames.len(),
        });
    }
}

impl Default for MlAutoStrafe {
    fn default() -> Self {
        Self::new()
    }
}

/// Sorts the column and returns the values that aren't NaN.
fn sort_numbers(values: &mut Vec<f32>) -> &[f32] {
    values.retain(|value| !value.is_nan());
    values.sort_unstable_by(f32::total_cmp);
    values
}

fn quantile(values: &mut [f32], q: f32) -> f32 {
    let mut clean = values.to_vec();
    sorted_quantile(sort_numbers(&mut clean), q)
}

fn sorted_quantile(clean: &[f32], q: f32) -> f32 {
    if clean.is_empty() {
        return f32::NAN;
    }
    let n = clean.len();
    if n == 1 {
        return clean[0];
    }
    let pos = q * (n - 1) as f32;
    let base = pos.floor() as usize;
    let rest = pos - base as f32;
    if base + 1 < n {
        clean[base] + rest * (clean[base + 1] - clean[base])
    } else {
        clean[base]
    }
}

fn binom_score(x: u32, n: u32, p: f64) -> f64 {
    if x == 0 || n == 0 {
        return 0.0;
    }
    // ln C(n, i) is the sum of the first i terms. It is accumulated once, term by term in the
    // same order a fresh `.sum()` over `0..i` adds them (bit-identical), instead of being
    // recomputed for every i, which was quadratic in the player's sample count.
    let term = |j: u32| f64::from(n - j).ln() - f64::from(j + 1).ln();
    let mut terms: Vec<f64> = Vec::new();
    if x <= n {
        let mut lc: f64 = std::iter::empty::<f64>().sum();
        for j in 0..x {
            lc += term(j);
        }
        terms.reserve((n - x + 1) as usize);
        for i in x..=n {
            terms.push(lc + f64::from(i) * p.ln() + f64::from(n - i) * (1.0 - p).ln());
            if i < n {
                lc += term(i);
            }
        }
    }
    let m = terms.iter().cloned().fold(f64::MIN, f64::max);
    let ln_tail = m + terms.iter().map(|t| (t - m).exp()).sum::<f64>().ln();
    (-ln_tail / std::f64::consts::LN_10).clamp(0.0, 50.0)
}

pub fn unit_features(flights: &[FlightRecord], total_flips: u32, total_samples: u32) -> Vec<f32> {
    let n_flights = flights.len() as f32;
    let col = |idx: usize| flights.iter().map(|f| f.features[idx]).collect::<Vec<f32>>();

    let mut rot = col(4);
    let mut gain = col(5);
    let mut z_rate = col(8);
    let mut opt = col(10);
    let mut perf = col(11);
    let mut desync = col(12);
    let mut sync = col(13);
    let mut v_stat = col(14);
    let mut spd_maint = col(15);
    let mut diff = col(19);
    let mut m_spd = col(1);
    let mut max_spd = col(2);

    let overall_zigzag_rate = if total_samples > 0 {
        total_flips as f32 / total_samples as f32
    } else {
        0.0
    };

    let max_flight_flips = flights.iter().map(|f| f.features[6]).fold(0.0f32, f32::max);
    let max_consecutive_flips = flights.iter().map(|f| f.features[9]).fold(0.0f32, f32::max);

    let circle_flight_share = flights.iter().filter(|f| f.features[4] >= 45.0).count() as f32 / n_flights;
    let zigzag_flight_share = flights.iter().filter(|f| f.features[6] >= 3.0 && f.features[8] >= 0.25).count() as f32 / n_flights;
    let speed_gain_flight_share = flights.iter().filter(|f| f.features[5] >= 25.0).count() as f32 / n_flights;
    let high_desync_share = flights.iter().filter(|f| f.features[12] >= 0.70).count() as f32 / n_flights;
    let high_sync_share = flights.iter().filter(|f| f.features[13] >= 0.40).count() as f32 / n_flights;

    let zigzag_binom = binom_score(total_flips, total_samples, 0.02) as f32;

    let total = |idx: usize| flights.iter().map(|f| f.features[idx]).sum::<f32>();
    let share = |a: f32, b: f32| if b > 0.0 { a / b } else { f32::NAN };
    let (theory_ticks, match_ticks, over_ticks, gain_ticks, gain_sum, rot_match) =
        (total(21), total(22), total(23), total(24), total(25), total(26));
    let (any_flips, any_samples, key_ticks, key_error, key_bad, key_switches, key_fast) =
        (total(27), total(28), total(29), total(30), total(31), total(32), total(33));
    let frozen_flips = flights.iter().filter(|f| f.features[20] == 0.0).map(|f| f.features[6]).sum::<f32>();
    let frozen_samples = flights.iter().filter(|f| f.features[20] == 0.0).map(|f| f.features[7]).sum::<f32>();

    vec![
        quantile(&mut rot, 0.5),
        quantile(&mut rot, 0.1),
        quantile(&mut rot, 0.9),
        rot.iter().copied().fold(0.0f32, f32::max),
        quantile(&mut gain, 0.5),
        quantile(&mut gain, 0.1),
        quantile(&mut gain, 0.9),
        gain.iter().copied().fold(0.0f32, f32::max),
        quantile(&mut z_rate, 0.5),
        quantile(&mut z_rate, 0.9),
        quantile(&mut opt, 0.5),
        quantile(&mut opt, 0.9),
        quantile(&mut perf, 0.5),
        quantile(&mut perf, 0.9),
        quantile(&mut desync, 0.5),
        quantile(&mut desync, 0.9),
        quantile(&mut sync, 0.5),
        quantile(&mut sync, 0.9),
        quantile(&mut v_stat, 0.5),
        quantile(&mut v_stat, 0.9),
        quantile(&mut diff, 0.5),
        quantile(&mut diff, 0.1),
        quantile(&mut spd_maint, 0.5),
        quantile(&mut spd_maint, 0.9),
        quantile(&mut m_spd, 0.5),
        quantile(&mut max_spd, 0.9),
        total_flips as f32,
        total_samples as f32,
        overall_zigzag_rate,
        max_flight_flips,
        max_consecutive_flips,
        circle_flight_share,
        zigzag_flight_share,
        speed_gain_flight_share,
        high_desync_share,
        high_sync_share,
        zigzag_binom,
        n_flights,
        share(gain_sum, gain_ticks),
        share(match_ticks, theory_ticks),
        match_ticks / (theory_ticks + 60.0),
        match_ticks,
        share(over_ticks, theory_ticks),
        theory_ticks,
        share(rot_match, theory_ticks),
        rot_match / (theory_ticks + 60.0),
        share(any_flips, any_samples),
        binom_score(any_flips as u32, any_samples as u32, 0.02) as f32,
        share((any_flips - frozen_flips).max(0.0), (any_samples - frozen_samples).max(0.0)),
        share(key_error, key_ticks).sqrt(),
        share(key_bad, key_ticks),
        share(key_switches, key_ticks),
        share(key_fast, key_ticks),
        binom_score(key_fast as u32, key_ticks as u32, 0.02) as f32,
        key_ticks,
        share(total(35), total(36)),
    ]
}

impl<'a> CheatAlgorithm<'a> for MlAutoStrafe {
    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn algorithm_name(&self) -> &str {
        ALGORITHM_NAME
    }

    fn tooltip(&self) -> &'static str {
        "Scores each player's flights over the whole demo with a learned model of autostrafe: speed gain and turning under a still view at the rate of a perpendicular wish direction, tick by tick velocity kicks, and whether the movement keys can explain the velocity at the eye angles."
    }

    // Never hidden by the global sliding window: aggregates its evidence per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![])
    }

    fn init(&mut self) -> Result<(), Error> {
        self.player_trackers.clear();
        self.kept_frames.clear();
        self.flights.clear();
        self.units.clear();
        Ok(())
    }

    fn on_tick(
        &mut self,
        state: &CheatAnalyserState,
        _parser_state: &ParserState,
    ) -> Result<Vec<Detection>, Error> {
        let tick = u32::from(state.tick);

        for (player, fast) in state.fast_players() {
            if fast.pid == NO_PID {
                continue;
            }

            let tracker = self.player_trackers.entry(fast.pid);
            if !tracker.can_sample(player) {
                continue;
            }
            if player.flags & 1 == 1 {
                if tracker.last_sim_tick == NO_SIM_TICK {
                    continue;
                }
                // Skip landings in the first 30 ticks of the demo.
                if tracker.samples.len() >= MIN_AIRBORNE_TICKS && tick > 30 {
                    self.landed(fast.pid, fast.sid);
                }
                self.player_trackers.entry(fast.pid).clear_flight(NO_SIM_TICK);
                continue;
            }

            let sim_tick = state.fast_sim_tick(player, fast);
            if sim_tick == tracker.last_sim_tick
                || (self.sample_every != 1 && sim_tick.rem_euclid(self.sample_every) != 0)
            {
                continue;
            }
            let dt = if tracker.last_sim_tick == NO_SIM_TICK {
                1
            } else {
                let delta = sim_tick - tracker.last_sim_tick;
                if delta <= 0 {
                    continue;
                }
                if delta > MAX_SAMPLE_GAP {
                    tracker.clear_flight(sim_tick);
                    continue;
                }
                delta as u8
            };
            tracker.last_sim_tick = sim_tick;
            tracker.samples.push(Sample {
                position: player.position,
                view_yaw: player.view_angle,
                tick,
                dt,
                flags: Self::cond_flags(player),
            });
            if tracker.samples.len() > MAX_SAMPLES {
                tracker.drop_oldest_samples();
            }
        }

        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let config = Config::new(&self.params);
        // The training data needs all features of all players
        let keep_records = keeps_training_data(&self.params);
        let mut detections = Vec::new();
        let Some(model) = model().filter(|_| config.enabled || keep_records) else {
            return Ok(detections);
        };

        for (_, tracker) in self.player_trackers.iter_mut() {
            if tracker.flights.is_empty() || tracker.flights.len() < config.min_flights {
                continue;
            }
            if !keep_records {
                let known = tracker.screen.unit_features(tracker.total_flips, tracker.total_samples);
                // The margin covers the rounding of `exp`
                if model.screen.highest_probability(&known) + 1e-5 < config.min_score {
                    continue;
                }
            }

            let mut flights: Vec<FlightRecord> = Vec::with_capacity(tracker.flights.len());
            for kept in &tracker.flights {
                self.flight.load_kept(kept, &self.kept_frames);
                self.flight.compute_velocity_yaws();
                flights.push(FlightRecord {
                    start_tick: kept.start_tick,
                    end_tick: kept.end_tick,
                    player: tracker.sid,
                    features: self.flight.features(),
                    score: f32::NAN,
                });
            }
            let features = unit_features(&flights, tracker.total_flips, tracker.total_samples);
            let player_score = model.unit.probability(&features);
            let reported = config.enabled && !player_score.is_nan() && !(player_score < config.min_score);
            if reported || keep_records {
                for flight in &mut flights {
                    flight.score = model.flight.probability(&flight.features);
                }
            }
            if keep_records {
                self.flights.extend_from_slice(&flights);
                self.units.push(UnitRecord {
                    player: tracker.sid,
                    n_flights: flights.len() as u32,
                    total_flips: tracker.total_flips,
                    total_samples: tracker.total_samples,
                    score: player_score,
                    features,
                });
            }
            if !reported {
                continue;
            }

            flights.sort_by(|a, b| b.score.total_cmp(&a.score));
            for flight in flights.into_iter().take(config.max_detections) {
                detections.push(Detection {
                    tick: flight.start_tick,
                    algorithm: ALGORITHM_NAME.to_string(),
                    player: tracker.sid,
                    data: json!({
                        "player_score": player_score,
                        "flight_score": flight.score,
                        "start_tick": flight.start_tick,
                        "end_tick": flight.end_tick,
                        "static_view_rotation": flight.features[4],
                        "frozen_view_speed_gain": flight.features[5],
                        "zigzag_flips": flight.features[6] as u32,
                        "zigzag_rate": flight.features[8],
                        "desync_ratio": flight.features[12],
                        "sync_ratio": flight.features[13],
                        "perfect_ratio": flight.features[11],
                        "gain_match_ticks": flight.features[22],
                        "key_bad_ticks": flight.features[31],
                        "key_fast_switches": flight.features[33],
                        "total_flips": tracker.total_flips,
                        "total_samples": tracker.total_samples,
                    }),
                });
            }
        }

        detections.sort_by_key(|d| d.tick);
        Ok(detections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn death_discards_pending_flight_before_respawn() {
        let mut player = Player { team: Team::Blue, state: PlayerState::Alive, ..Player::default() };
        let mut tracker = PlayerTracker::default();
        let sample = Sample { position: player.position, view_yaw: 0.0, tick: 40, dt: 1, flags: 0 };
        for state in [PlayerState::Dying, PlayerState::Death, PlayerState::Respawnable] {
            tracker.samples.resize(MIN_AIRBORNE_TICKS, sample);
            tracker.last_sim_tick = 40;
            tracker.first_vz = 200.0;
            player.state = state;
            player.flags = 1;
            assert!(!tracker.can_sample(&player));
            player.state = PlayerState::Alive;
            assert!(tracker.can_sample(&player));
            assert!(tracker.samples.is_empty());
            assert_eq!(tracker.last_sim_tick, NO_SIM_TICK);
            assert_eq!(tracker.first_vz, 0.0);
        }
    }

    /// The original quadratic `binom_score`, kept to check the linear one gives identical bits.
    fn binom_score_reference(x: u32, n: u32, p: f64) -> f64 {
        if x == 0 || n == 0 {
            return 0.0;
        }
        let ln_pmf = |i: u32| {
            let lc: f64 = (0..i).map(|j| f64::from(n - j).ln() - f64::from(j + 1).ln()).sum();
            lc + f64::from(i) * p.ln() + f64::from(n - i) * (1.0 - p).ln()
        };
        let terms: Vec<f64> = (x..=n).map(ln_pmf).collect();
        let m = terms.iter().cloned().fold(f64::MIN, f64::max);
        let ln_tail = m + terms.iter().map(|t| (t - m).exp()).sum::<f64>().ln();
        (-ln_tail / std::f64::consts::LN_10).clamp(0.0, 50.0)
    }

    #[test]
    fn test_binom_score_matches_reference() {
        for &p in &[0.01, 0.05, 0.2, 0.5, 0.9] {
            for n in (0..400).step_by(7).chain([1, 2, 3, 1000, 2500]) {
                for x in (0..=n + 2).step_by(((n / 25) as usize).max(1)) {
                    let (fast, slow) = (binom_score(x, n, p), binom_score_reference(x, n, p));
                    assert_eq!(fast.to_bits(), slow.to_bits(), "x={x} n={n} p={p}: {fast} vs {slow}");
                }
            }
        }
    }

    #[test]
    fn test_feature_counts() {
        assert_eq!(flight_feature_names().len(), FLIGHT_FEATURES.len());
        assert_eq!(unit_feature_names().len(), UNIT_FEATURES.len());
    }

    #[test]
    fn test_model_loaded_and_valid() {
        let m = model().expect("ml_autostrafe model should be embedded and parseable");
        assert!(!m.screen.trees.is_empty());
    }

    /// A flight at one sample per tick under a still view.
    fn flight(velocities: &[(f32, f32)]) -> Flight {
        let mut flight = Flight::new();
        flight.len = velocities.len();
        for (i, &(vx, vy)) in velocities.iter().enumerate() {
            (flight.vx[i], flight.vy[i], flight.dt[i]) = (vx, vy, 1.0);
        }
        flight.compute_steps(0);
        flight.compute_velocity_yaws();
        flight
    }

    /// A flight with the wish direction chosen per tick by `wish`, simulated with AirAccelerate.
    fn simulate(ticks: i64, wish: impl Fn(i64, (f32, f32)) -> Option<f32>) -> Flight {
        let (mut vx, mut vy) = (320.0f32, 0.0f32);
        let velocities: Vec<(f32, f32)> = (0..ticks)
            .map(|t| {
                if let Some(a) = wish(t, (vx, vy)) {
                    let (wx, wy) = (a.to_radians().cos(), a.to_radians().sin());
                    let add = AIR_SPEED_CAP - (vx * wx + vy * wy);
                    if add > 0.0 {
                        vx += add * wx;
                        vy += add * wy;
                    }
                }
                (vx, vy)
            })
            .collect();
        flight(&velocities)
    }

    fn cheat_wish(t: i64, v: (f32, f32)) -> Option<f32> {
        let side = if t % 2 == 0 { 90.0 } else { -90.0 };
        Some(v.1.atan2(v.0).to_degrees() + side)
    }

    #[test]
    fn test_gain_matches_perpendicular_wish_only() {
        let cheat = simulate(60, cheat_wish).gain_stats(true);
        assert!(cheat.theory_ticks >= 50.0);
        assert_eq!(cheat.match_ticks, cheat.theory_ticks);

        // a still view: one strafe key saturates after a single kick
        let keys = simulate(60, |_, _| Some(90.0)).gain_stats(true);
        assert!(keys.theory_ticks >= 50.0);
        assert_eq!(keys.match_ticks, 0.0);
    }

    #[test]
    fn test_key_fit_explains_keys_not_cheat() {
        let mut keys = KeyFit::default();
        simulate(60, |t, _| Some(if t < 30 { 90.0 } else { -90.0 })).key_fit_segment(0..60, &mut keys);
        assert!(keys.switches <= 1 && keys.fast == 0, "{} {}", keys.switches, keys.fast);
        assert_eq!(keys.bad, 0);

        let mut cheat = KeyFit::default();
        simulate(60, cheat_wish).key_fit_segment(0..60, &mut cheat);
        assert!(cheat.fast + cheat.bad >= 30, "{} {}", cheat.fast, cheat.bad);
    }

    #[test]
    fn test_zigzag_flips_detected() {
        // Alternating kicks under frozen view: +15 HU/s to the left, then 30 HU/s to the right
        let frames = flight(&[(300.0, 0.0), (300.0, 15.0), (300.0, -15.0)]);
        let (flips, samples, max_consec) = frames.zigzag_stats(true);
        assert_eq!(samples, 1);
        assert_eq!(flips, 1);
        assert_eq!(max_consec, 1);
    }

    /// The plain search over all pairs of frames, for a flight that is one static stretch.
    fn rotation_reference(flight: &Flight) -> f32 {
        let len = flight.len;
        let mut rotation = vec![0.0f32];
        for i in 1..len {
            rotation.push(rotation[i - 1] + flight.velocity_yaw_delta[i] - flight.view_delta[i]);
        }
        let speeds: Vec<f32> = (0..len)
            .map(|i| {
                let window = &flight.speed[i.saturating_sub(1)..(i + 2).min(len)];
                window.iter().sum::<f32>() / window.len() as f32
            })
            .collect();
        let mut best = 0.0f32;
        for i in 0..len {
            for j in i + 1..len {
                if speeds[j] >= speeds[i] * MIN_ROTATION_SPEED_KEPT {
                    best = best.max((rotation[j] - rotation[i]).abs());
                }
            }
        }
        best
    }

    #[test]
    fn test_static_view_rotation_matches_reference() {
        for seed in 0..500u32 {
            let mut random = seed.wrapping_mul(0x9E37_79B9) | 1;
            let mut next = |range: f32| {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                (random % 2001) as f32 / 1000.0 * range - range
            };
            // Turning while speeding up or braking, so the speed limit excludes some pairs
            let (mut angle, mut speed) = (0.0f32, 700.0f32);
            let (turn, gain) = (next(4.0), next(25.0));
            let velocities: Vec<(f32, f32)> = (0..10 + seed as usize % 50)
                .map(|_| {
                    angle += (turn + next(3.0)).to_radians();
                    speed = (speed + gain + next(20.0)).clamp(260.0, 1500.0);
                    (speed * angle.cos(), speed * angle.sin())
                })
                .collect();
            let mut flight = flight(&velocities);
            if (1..flight.len).all(|i| flight.is_free_air_step(i)) {
                assert_eq!(flight.static_view_rotation().to_bits(), rotation_reference(&flight).to_bits(), "{seed}");
            }
        }
    }

    /// The screen knows the same values as `unit_features`, and never rules out a player by mistake.
    #[test]
    fn test_screen_matches_the_full_features() {
        let model = model().expect("model");
        let mut screen = ScreenColumns::default();
        let mut flights = Vec::new();
        let (mut total_flips, mut total_samples) = (0, 0);
        for n in 0..12i64 {
            let mut flight = simulate(20 + n * 3, |t, v| if n % 3 == 0 { cheat_wish(t, v) } else { Some(90.0 - (t / n) as f32) });
            flight.is_blast_jumping = n == 5;
            let (flips, samples, consecutive) = flight.zigzag_stats(true);
            total_flips += flips;
            total_samples += samples;
            screen.add(&mut flight, flips, consecutive);
            flights.push(FlightRecord { start_tick: 0, end_tick: 0, player: 0, features: flight.features(), score: 0.0 });
        }
        let full = unit_features(&flights, total_flips, total_samples);
        let known = screen.unit_features(total_flips, total_samples);
        for ((name, full), known) in UNIT_FEATURES.iter().zip(&full).zip(&known) {
            if let Some(known) = known {
                assert!(known.to_bits() == full.to_bits() || (known.is_nan() && full.is_nan()), "{name}: {known} {full}");
            }
        }
        let score = model.unit.probability(&full);
        assert!(model.screen.highest_probability(&known) >= score);
        let everything: UnitScreen = std::array::from_fn(|i| Some(full[i]));
        assert_eq!(model.screen.highest_probability(&everything).to_bits(), score.to_bits());
    }
}
