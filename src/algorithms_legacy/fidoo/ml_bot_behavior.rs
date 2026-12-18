//! Legacy version of `src/algorithms/fidoo/ml_bot_behavior.rs` for builds with the `legacy` feature, frozen on 2026-12-18.
//! See docs/fast_parser.md. standard-hash: a68113b0a97b9002
//!
//! Learned detection of robotic players (navbots, follow bots, idle farm bots). See docs/ml_bot_behavior.md.
//!
//! Every player's alive time in the PVS is cut into windows of about 15 s. Each window only keeps raw counters
//! (`COUNTERS`): how the ground movement fits the eight movement key directions or only a free world direction,
//! how the view moves (pinned pitch, eased turns, constant rate turns, frozen view), jumps in place against
//! geometry, and how exactly earlier paths are walked again. Features are ratios of counters, so the same code
//! describes one window and the whole demo. Every name a player used gets its own score.
//!
//! `examples/dump_ml_bot_behavior_features.rs` dumps the counters for `scripts/ml_bot_behavior_train.py`.

use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::ParserState;

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{player_steamid64, resolve_recorder_sid, FxHashMap};

const ALGORITHM_NAME: &str = "fidoo/ml_bot_behavior";

const TICKRATE: f32 = 200.0 / 3.0;
const WINDOW_TICKS: f32 = 1000.0;
const MAX_SAMPLE_GAP: i64 = 9;
const MAX_STEP_PER_TICK: f32 = 24.0;
const MAX_SEGMENT: usize = 1024;

/// Ground movement fit: window length, sv_friction * dt, sv_accelerate * dt, sv_stopspeed * sv_friction * dt.
const FIT_TICKS: i64 = 12;
const FRICTION: f32 = 0.06;
const ACCELERATE: f32 = 0.15;
const STOP_DROP: f32 = 6.0;
const KEY_OK_RMS: f32 = 0.5;
const KEY_BAD_RMS: f32 = 1.0;
const WORLD_OK_RMS: f32 = 0.45;
const OFFGRID_MIN_DEG: f32 = 8.0;
/// Looser limits for stretches with a change inside: a key may miss by this, a world direction must be this much better.
const LOOSE_KEY_RMS: f32 = 1.0;
const LOOSE_OFF_KEY_RMS: f32 = 2.0;
const LOOSE_WORLD_RMS: f32 = 1.2;
const LOOSE_RATIO: f32 = 2.5;
const PITCH_BINS: usize = 260;

macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        enum C { $($name),*, COUNT }
        /// Names of the raw per-window sums, in order.
        pub const COUNTERS: [&str; C::COUNT as usize] = [$(stringify!($name)),*];
    };
}

counters!(
    obs, steps, step1, batched, ground, moving, still, still_view_static, dist,
    // view
    yaw_travel, yaw_travel_moving, turn_n, turn_pitch_flat, turn_travel, turn_travel_p0, turn_travel_pitch_flat,
    p0, p0_moving, pitch_extreme, pitch_sum, pitch_sq, view_static, view_static_moving, frozen_long, frozen_long_active,
    yaw_nonzero, yaw_reversal, jitter, spin, small_moves, const_ticks, const_travel, const_moving, const_off_path, const_spin, turn_steps, smooth_steps,
    ease_n, ease_travel, ease_ratio_sum, ease_ratio_sq, ease_candidates_travel,
    pitch_mode_travel,
    // view against the movement direction
    head_n, head_3, head_10, head_25, head_90,
    // ground movement fit
    fit_n, fit_key, fit_key_fwd, fit_key_side, fit_key_diag, fit_key_back, fit_off, fit_off_steady, fit_coast, fit_none,
    fit_wall, fit_loose_key, fit_loose_off, fit_loose_steady, fit_loose_long, fit_off_dev, fit_turning, fit_turning_key, fit_turning_off, fit_full_speed,
    // straight walking
    straight, straight_view_moving, straight_yaw_travel, kink, kink_view_static,
    // jumps
    jumps, jump_inplace, jump_inplace_duck, jump_blocked, jump_duck, jump_interval_n, jump_interval_regular,
    stuck, stuck_jumping,
    // walking the same path again
    path_n, rep_n, rep_exact, rep_near, rep_exp, rep_heading, pingpong,
);

pub const N: usize = C::COUNT as usize;
type Counters = [f32; N];

macro_rules! add {
    ($c:ident, $name:ident, $v:expr) => {
        $c[C::$name as usize] += $v
    };
}

/// Model inputs: (name, numerator, denominator, offset) = numerator / (denominator + offset), where a denominator may be
/// a sum. The training script reads this table, so keep one entry per line.
pub const FEATURES: &[(&str, &str, &str, f32)] = &[
    ("ground", "ground", "obs", 0.0),
    ("moving", "moving", "obs", 0.0),
    ("still", "still", "obs", 0.0),
    ("still_static", "still_view_static", "still", 100.0),
    ("speed", "dist", "obs", 0.0),
    ("low_fps", "batched", "obs", 0.0),
    ("travel", "yaw_travel", "obs", 0.0),
    ("travel_moving", "yaw_travel_moving", "moving", 100.0),
    ("pitch_flat", "turn_pitch_flat", "turn_n", 5.0),
    ("pitch_flat_travel", "turn_travel_pitch_flat", "turn_travel", 30.0),
    ("pitch_mode", "pitch_mode_travel", "turn_travel", 30.0),
    ("p0", "p0", "obs", 0.0),
    ("p0_moving", "p0_moving", "moving", 30.0),
    ("p0_travel", "turn_travel_p0", "turn_travel", 30.0),
    ("pitch_extreme", "pitch_extreme", "obs", 0.0),
    ("pitch_mean", "pitch_sum", "obs", 0.0),
    ("pitch_square", "pitch_sq", "obs", 0.0),
    ("view_static", "view_static", "obs", 0.0),
    ("view_static_moving", "view_static_moving", "moving", 30.0),
    ("frozen", "frozen_long", "obs", 0.0),
    ("frozen_active", "frozen_long_active", "obs", 0.0),
    ("reversals", "yaw_reversal", "yaw_nonzero", 10.0),
    ("jitter", "jitter", "steps", 0.0),
    ("spin", "spin", "obs", 0.0),
    ("small_moves", "small_moves", "yaw_nonzero", 10.0),
    ("smooth", "smooth_steps", "turn_steps", 10.0),
    ("constant_turn", "const_travel", "yaw_travel", 30.0),
    ("constant_off_path", "const_off_path", "const_moving", 50.0),
    ("ease_travel", "ease_travel", "yaw_travel", 30.0),
    ("ease_share", "ease_travel", "ease_candidates_travel", 30.0),
    ("ease_ratio", "ease_ratio_sum", "ease_n", 0.0),
    ("heading_3", "head_3", "head_n", 30.0),
    ("heading_10", "head_10", "head_n", 30.0),
    ("heading_25", "head_25", "head_n", 30.0),
    ("heading_90", "head_90", "head_n", 30.0),
    ("key", "fit_key", "fit_n", 3.0),
    ("key_forward", "fit_key_fwd", "fit_n", 3.0),
    ("key_side", "fit_key_side", "fit_n", 3.0),
    ("key_diagonal", "fit_key_diag", "fit_n", 3.0),
    ("key_back", "fit_key_back", "fit_n", 3.0),
    ("off", "fit_off", "fit_n", 3.0),
    ("off_steady", "fit_off_steady", "fit_n", 3.0),
    ("off_against_key", "fit_off", "fit_off+fit_key", 5.0),
    ("off_turning", "fit_turning_off", "fit_turning_off+fit_turning_key", 3.0),
    ("off_deviation", "fit_off_dev", "fit_off", 0.0),
    ("wall", "fit_wall", "fit_n", 3.0),
    ("full_speed", "fit_full_speed", "fit_n", 3.0),
    ("loose_off", "fit_loose_off", "fit_n", 3.0),
    ("loose_against_key", "fit_loose_off", "fit_loose_off+fit_loose_key", 5.0),
    ("loose_steady", "fit_loose_steady", "fit_n", 3.0),
    ("loose_long", "fit_loose_long", "fit_n", 3.0),
    ("turning", "fit_turning", "fit_n", 3.0),
    ("straight", "straight", "fit_n", 3.0),
    ("straight_turning", "straight_view_moving", "fit_turning", 3.0),
    ("straight_travel", "straight_yaw_travel", "straight", 3.0),
    ("kink", "kink", "fit_n", 3.0),
    ("kink_static", "kink_view_static", "kink", 3.0),
    ("jumps", "jumps", "obs", 0.0),
    ("jumps_in_place", "jump_inplace", "obs", 0.0),
    ("jump_in_place_share", "jump_inplace", "jumps", 2.0),
    ("jump_in_place_duck", "jump_inplace_duck", "jump_inplace", 2.0),
    ("jump_blocked", "jump_blocked", "obs", 0.0),
    ("jump_duck", "jump_duck", "jumps", 2.0),
    ("jump_regular", "jump_interval_regular", "jump_interval_n", 3.0),
    ("stuck", "stuck", "obs", 0.0),
    ("stuck_jumping", "stuck_jumping", "obs", 0.0),
    ("repeated", "rep_n", "path_n", 5.0),
    ("repeated_exact", "rep_exact", "rep_n", 5.0),
    ("repeated_near", "rep_near", "rep_n", 5.0),
    ("repeated_against_chance", "rep_exact", "rep_exp", 2.0),
    ("repeated_heading", "rep_heading", "rep_n", 5.0),
    ("pingpong", "pingpong", "rep_n", 5.0),
];

type Formula = (usize, Vec<usize>, f32);
static FORMULAS: OnceLock<Vec<Formula>> = OnceLock::new();

fn counter(name: &str) -> usize {
    COUNTERS.iter().position(|c| *c == name).expect("unknown counter in FEATURES")
}

/// The model inputs of one window, or of all windows of a player added up.
pub fn features_of(c: &[f32; N]) -> Vec<f32> {
    FORMULAS
        .get_or_init(|| FEATURES.iter().map(|(_, a, b, k)| (counter(a), b.split('+').map(counter).collect(), *k)).collect())
        .iter()
        .map(|(a, b, k)| {
            let den = b.iter().map(|i| c[*i]).sum::<f32>() + k;
            if den > 0.0 {
                c[*a] / den
            } else {
                f32::NAN
            }
        })
        .collect()
}

/// Everything in this window can be done with held keys or console commands (`+forward; +left`, an AFK player, a player
/// turning with the keyboard): the view is untouched or turns at one rate, and the movement follows the view.
pub fn console_like(c: &[f32; N]) -> bool {
    let v = |k: C| c[k as usize];
    let free_turn = v(C::yaw_travel) - v(C::const_travel);
    let walks_free = v(C::fit_loose_off) >= 3.0 && v(C::fit_loose_off) > 0.1 * v(C::fit_n);
    let spins_off_path = v(C::const_off_path) > 0.15 * v(C::const_moving) + 10.0;
    let fake_pitch = v(C::pitch_extreme) > 0.5 * v(C::obs);
    // over a full turn the arc alone proves a held key, and its slides along walls look like free directions
    let held_spin = v(C::const_spin) > 0.8 * v(C::yaw_travel) && v(C::const_spin) > 0.0;
    (!walks_free || held_spin) && !spins_off_path && !fake_pitch && (free_turn < 30.0 || (v(C::const_travel) > 60.0 && free_turn < 0.5 * v(C::yaw_travel)))
}

static MODEL: OnceLock<Option<Model>> = OnceLock::new();

#[derive(Deserialize)]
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
            let left = if go_default { self.default_left[n] } else { v <= self.threshold[n] };
            node = if left { self.left[n] } else { self.right[n] };
        }
        self.leaf[!node as usize]
    }
}

#[derive(Deserialize)]
struct Booster {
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
    features: Vec<String>,
    player: Booster,
    window: Booster,
}

/// None when the embedded model was trained on other features.
fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            let m: Model = serde_json::from_str(include_str!("../../../assets/legacy/ml_bot_behavior_model.json")).ok()?;
            m.features.iter().map(String::as_str).eq(FEATURES.iter().map(|f| f.0)).then_some(m)
        })
        .as_ref()
}

#[derive(Clone, Copy)]
struct Sample {
    sim: i64,
    tick: u32,
    x: f32,
    y: f32,
    z: f32,
    yaw: f32,
    pitch: f32,
    ground: bool,
    duck: bool,
}

#[derive(Clone, Debug)]
pub struct WindowRecord {
    pub start_tick: u32,
    pub end_tick: u32,
    pub player: u64,
    pub name: String,
    pub counters: [f32; N],
    pub score: f32,
}

#[derive(Clone, Copy)]
struct PathPoint {
    sim: i64,
    x: f32,
    y: f32,
    z: f32,
    heading: f32,
}

/// One player under one name.
#[derive(Default)]
struct Tracker {
    name: String,
    segment: Vec<Sample>,
    current: Option<WindowRecord>,
    /// Yaw travel per pitch step (0.7 degrees) in the current window.
    pitch_travel: Vec<f32>,
    windows: Vec<WindowRecord>,
    path: FxHashMap<(i32, i32), Vec<PathPoint>>,
    last_path: Option<(f32, f32)>,
    last_inplace_jump: Option<i64>,
    last_interval: Option<i64>,
    last_sim: Option<i64>,
}

fn wrap(a: f32) -> f32 {
    let a = a % 360.0;
    if a > 180.0 {
        a - 360.0
    } else if a <= -180.0 {
        a + 360.0
    } else {
        a
    }
}

/// Distance to the closest multiple of 45 degrees.
fn off_grid(a: f32) -> f32 {
    let m = a.rem_euclid(45.0);
    m.min(45.0 - m)
}

fn direction(deg: f32) -> (f32, f32) {
    let r = deg.to_radians();
    (r.cos(), r.sin())
}

/// One tick of CTFGameMovement::WalkMove (friction, Accelerate, speed clamps) towards `wish`.
fn ground_tick(v: &mut (f32, f32), wish: Option<(f32, f32)>, max_speed: f32, forward: (f32, f32)) {
    let speed = v.0.hypot(v.1);
    if speed > 0.1 {
        let drop = (speed * FRICTION).max(STOP_DROP);
        let k = (speed - drop).max(0.0) / speed;
        v.0 *= k;
        v.1 *= k;
    }
    let Some(w) = wish else { return };
    let add = max_speed - (v.0 * w.0 + v.1 * w.1);
    if add > 0.0 {
        let a = add.min(ACCELERATE * max_speed);
        v.0 += a * w.0;
        v.1 += a * w.1;
    }
    let speed = v.0.hypot(v.1);
    if speed > max_speed {
        v.0 *= max_speed / speed;
        v.1 *= max_speed / speed;
    }
    // tf_clamp_back_speed
    let back = -(v.0 * forward.0 + v.1 * forward.1);
    if back > 0.9 * max_speed && max_speed > 100.0 {
        let cut = back - 0.9 * max_speed;
        v.0 += cut * forward.0;
        v.1 += cut * forward.1;
    }
}

struct Start {
    from: usize,
    to: usize,
    velocity: (f32, f32),
    /// Ticks between the moment `velocity` was measured and the sample `from`.
    lead: f32,
    max_speed: f32,
}

/// Root mean square distance between the observed positions after `from` and the simulated ones.
fn simulate(s: &[Sample], start: &Start, wish: impl Fn(f32) -> Option<(f32, f32)>) -> f32 {
    let mut v = start.velocity;
    let (mut x, mut y) = (s[start.from].x, s[start.from].y);
    let mut lead = start.lead;
    while lead > 0.01 {
        let mut next = v;
        ground_tick(&mut next, wish(s[start.from].yaw), start.max_speed, direction(s[start.from].yaw));
        let f = lead.min(1.0);
        v.0 += (next.0 - v.0) * f;
        v.1 += (next.1 - v.1) * f;
        lead -= 1.0;
    }
    let (mut sse, mut n) = (0.0f32, 0.0f32);
    for i in start.from + 1..=start.to {
        let forward = direction(s[i].yaw);
        let w = wish(s[i].yaw);
        for _ in 0..(s[i].sim - s[i - 1].sim) {
            ground_tick(&mut v, w, start.max_speed, forward);
            x += v.0 / TICKRATE;
            y += v.1 / TICKRATE;
        }
        sse += (x - s[i].x).powi(2) + (y - s[i].y).powi(2);
        n += 1.0;
    }
    (sse / n.max(1.0)).sqrt()
}

/// The common ratio of a decreasing series of turn steps, if every step follows it within the angle precision.
fn geometric_ratio(steps: &[f32]) -> Option<f32> {
    const QUANTUM: f32 = 360.0 / 1023.0;
    let d: Vec<f32> = steps.iter().map(|v| v.abs()).take_while(|v| *v > 0.6).collect();
    if d.len() < 4 || d[0] < 2.0 {
        return None;
    }
    let (num, den) = d.windows(2).fold((0.0, 0.0), |(a, b), w| (a + w[0] * w[1], b + w[0] * w[0]));
    let r: f32 = num / den;
    if !(0.3..0.965).contains(&r) {
        return None;
    }
    let (mut a, mut b, mut p) = (0.0, 0.0, 1.0);
    for v in &d {
        a += v * p;
        b += p * p;
        p *= r;
    }
    let mut p = a / b;
    for v in &d {
        if (v - p).abs() > QUANTUM * 1.2 + 0.04 * p {
            return None;
        }
        p *= r;
    }
    Some(r)
}

impl Tracker {
    fn close_window(&mut self) {
        if let Some(mut w) = self.current.take() {
            w.counters[C::pitch_mode_travel as usize] = self.pitch_travel.iter().copied().fold(0.0, f32::max);
            self.windows.push(w);
        }
        self.pitch_travel.clear();
    }

    fn push(&mut self, player: u64, s: Sample) {
        if let Some(last) = self.segment.last() {
            let dt = s.sim - last.sim;
            let teleported = (s.x - last.x).hypot(s.y - last.y) > MAX_STEP_PER_TICK * dt.max(1) as f32;
            if dt <= 0 || dt > MAX_SAMPLE_GAP || teleported {
                self.flush(player);
            }
        }
        self.segment.push(s);
        if self.segment.len() >= MAX_SEGMENT {
            self.flush(player);
        }
    }

    fn flush(&mut self, player: u64) {
        let mut s = std::mem::take(&mut self.segment);
        if s.len() >= 12 {
            self.process(player, &s);
        }
        s.clear();
        self.segment = s;
    }

    fn process(&mut self, player: u64, s: &[Sample]) {
        let n = s.len();
        let mut c: Counters = [0.0; N];

        // velocity over a baseline of about 4 ticks
        let mut speed = vec![0.0f32; n];
        let mut heading = vec![0.0f32; n];
        let mut back = 0;
        for i in 1..n {
            while s[i].sim - s[back].sim > 4 && back + 1 < i {
                back += 1;
            }
            let dt = (s[i].sim - s[back].sim) as f32;
            let (dx, dy) = (s[i].x - s[back].x, s[i].y - s[back].y);
            speed[i] = dx.hypot(dy) / dt * TICKRATE;
            heading[i] = dy.atan2(dx).to_degrees();
        }
        speed[0] = speed[1];
        heading[0] = heading[1];

        view_counters(s, &speed, &heading, &mut c);
        fit_counters(s, &speed, &mut c);
        self.jump_counters(s, &mut c);
        self.path_counters(s, &speed, &heading, &mut c);
        stuck_counters(s, &mut c);
        self.pitch_travel.resize(PITCH_BINS, 0.0);
        for w in s.windows(2) {
            let turn = wrap(w[1].yaw - w[0].yaw).abs();
            if turn / (w[1].sim - w[0].sim) as f32 > 1.0 {
                let bin = ((w[1].pitch + 90.0) / 0.7).round().clamp(0.0, (PITCH_BINS - 1) as f32);
                self.pitch_travel[bin as usize] += turn;
            }
        }
        add!(c, obs, (s[n - 1].sim - s[0].sim) as f32);

        let w = self.current.get_or_insert_with(|| WindowRecord {
            start_tick: s[0].tick,
            end_tick: s[0].tick,
            player,
            name: self.name.clone(),
            counters: [0.0; N],
            score: f32::NAN,
        });
        for k in 0..N {
            w.counters[k] += c[k];
        }
        w.end_tick = s[n - 1].tick;
        if w.counters[C::obs as usize] >= WINDOW_TICKS {
            self.close_window();
        }
    }

    fn jump_counters(&mut self, s: &[Sample], c: &mut Counters) {
        let n = s.len();
        let mut i = 1;
        while i < n {
            if !(s[i - 1].ground && !s[i].ground) {
                i += 1;
                continue;
            }
            let take = i - 1;
            let mut j = i;
            let (mut rise, mut reach, mut duck) = (0.0f32, 0.0f32, false);
            while j < n && !s[j].ground {
                rise = rise.max(s[j].z - s[take].z);
                reach = reach.max((s[j].x - s[take].x).hypot(s[j].y - s[take].y));
                duck |= s[j].duck;
                j += 1;
            }
            i = j.max(i + 1);
            // walking off a ledge does not rise
            if rise < 20.0 {
                continue;
            }
            add!(c, jumps, 1.0);
            let ducked = duck && !s[take].duck;
            if ducked {
                add!(c, jump_duck, 1.0);
            }
            if j >= n {
                continue;
            }
            reach = reach.max((s[j].x - s[take].x).hypot(s[j].y - s[take].y));
            if reach > 12.0 {
                continue;
            }
            add!(c, jump_inplace, 1.0);
            if ducked {
                add!(c, jump_inplace_duck, 1.0);
            }
            let before = (0..take).rev().find(|&k| s[take].sim - s[k].sim >= 12);
            if before.is_some_and(|k| (s[k].x - s[take].x).hypot(s[k].y - s[take].y) < 2.0) {
                add!(c, jump_blocked, 1.0);
            }
            if let Some(last) = self.last_inplace_jump {
                let interval = s[take].sim - last;
                if (70..700).contains(&interval) {
                    add!(c, jump_interval_n, 1.0);
                    if self.last_interval.is_some_and(|l| (l - interval).abs() <= 8) {
                        add!(c, jump_interval_regular, 1.0);
                    }
                    self.last_interval = Some(interval);
                } else {
                    self.last_interval = None;
                }
            }
            self.last_inplace_jump = Some(s[take].sim);
        }
    }

    /// How exactly the player walks along a line walked earlier in the demo, against what a random offset between
    /// the two lines would give (`rep_exp`).
    fn path_counters(&mut self, s: &[Sample], speed: &[f32], heading: &[f32], c: &mut Counters) {
        const CELL: f32 = 48.0;
        const REACH: f32 = 40.0;
        for i in 4..s.len() {
            if !s[i].ground || speed[i] < 80.0 || !s[i - 4].ground {
                continue;
            }
            if self.last_path.is_some_and(|(x, y)| (x - s[i].x).hypot(y - s[i].y) < 14.0) {
                continue;
            }
            self.last_path = Some((s[i].x, s[i].y));
            add!(c, path_n, 1.0);
            let h = heading[i];
            let cell = ((s[i].x / CELL).floor() as i32, (s[i].y / CELL).floor() as i32);
            let (mut same, mut opposite, mut best, mut best_turn) = (0i32, 0i32, f32::MAX, 0.0f32);
            for cx in cell.0 - 1..=cell.0 + 1 {
                for cy in cell.1 - 1..=cell.1 + 1 {
                    for p in self.path.get(&(cx, cy)).into_iter().flatten() {
                        if s[i].sim - p.sim < 330 || (p.z - s[i].z).abs() > 40.0 {
                            continue;
                        }
                        let turn = wrap(p.heading - h).abs();
                        let (ux, uy) = direction(p.heading);
                        let (dx, dy) = (s[i].x - p.x, s[i].y - p.y);
                        let lateral = (dy * ux - dx * uy).abs();
                        if (dx * ux + dy * uy).abs() > 7.5 || lateral > REACH {
                            continue;
                        }
                        if turn > 155.0 {
                            opposite += 1;
                        }
                        if turn > 25.0 {
                            continue;
                        }
                        same += 1;
                        if lateral + turn * 0.5 < best {
                            best = lateral + turn * 0.5;
                            best_turn = turn;
                        }
                    }
                }
            }
            if same > 0 {
                add!(c, rep_n, 1.0);
                if opposite > 0 {
                    add!(c, pingpong, 1.0);
                }
                if best < 3.0 {
                    add!(c, rep_exact, 1.0);
                }
                if best < 8.0 {
                    add!(c, rep_near, 1.0);
                }
                add!(c, rep_exp, 1.0 - (1.0 - 3.0 / REACH).powi(same.min(40)));
                add!(c, rep_heading, best_turn);
            }
            let points = self.path.entry(cell).or_default();
            if points.len() < 400 {
                points.push(PathPoint { sim: s[i].sim, x: s[i].x, y: s[i].y, z: s[i].z, heading: h });
            }
        }
    }
}

/// Long stretches inside one 40 HU circle, and those with jumps.
fn stuck_counters(s: &[Sample], c: &mut Counters) {
    let n = s.len();
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && (s[j + 1].x - s[i].x).hypot(s[j + 1].y - s[i].y) < 40.0 {
            j += 1;
        }
        let t = (s[j].sim - s[i].sim) as f32;
        if t >= 200.0 {
            add!(c, stuck, t);
            if (i + 1..=j).any(|k| s[k - 1].ground && !s[k].ground) {
                add!(c, stuck_jumping, t);
            }
        }
        i = j + 1;
    }
}

/// Turns at one exact rate: `+left` / `+right` held by a key or the console. `cl_yawspeed` can be anything, so a run is
/// every stretch where the yaw stays on one straight line over time, whatever its slope. The angle advances once per
/// rendered frame, so it may be off by a bit more than a tick of turning.
fn constant_turns(s: &[Sample], speed: &[f32], heading: &[f32], c: &mut Counters) {
    let mut start = 0;
    while start + 1 < s.len() {
        let (mut lo, mut hi) = (f32::MIN, f32::MAX);
        let (mut turned, mut end) = (0.0f32, start);
        for i in start + 1..s.len() {
            let t = (s[i].sim - s[start].sim) as f32;
            let total = turned + wrap(s[i].yaw - s[i - 1].yaw);
            let tolerance = 0.5 + 1.3 * (total / t).abs();
            let (l, h) = (lo.max((total - tolerance) / t), hi.min((total + tolerance) / t));
            if l > h {
                break;
            }
            (lo, hi, turned, end) = (l, h, total, i);
        }
        let ticks = (s[end].sim - s[start].sim) as f32;
        if ticks >= 33.0 {
            if turned.abs() >= 3.0 {
                add!(c, const_ticks, ticks);
                add!(c, const_travel, turned.abs());
                if turned.abs() >= 360.0 {
                    add!(c, const_spin, turned.abs());
                }
                // a held movement key turns with the view: the walking direction lags behind it or slides along a wall
                // within 90 degrees of the key, so it stays inside an arc, while a path goes on in every direction
                let mut sectors = [0.0f32; 8];
                for i in start + 1..=end {
                    if speed[i] > 80.0 && s[i].ground && s[i - 1].ground {
                        let sector = (heading[i] - s[i].yaw).rem_euclid(360.0) / 45.0;
                        sectors[(sector as usize).min(7)] += (s[i].sim - s[i - 1].sim) as f32;
                    }
                }
                let moving: f32 = sectors.iter().sum();
                let arc = (0..8).map(|k| (k..k + 5).map(|j| sectors[j % 8]).sum::<f32>()).fold(0.0, f32::max);
                add!(c, const_moving, moving);
                add!(c, const_off_path, moving - arc);
            }
            start = end;
        } else {
            start += 1;
        }
    }
}

fn view_counters(s: &[Sample], speed: &[f32], heading: &[f32], c: &mut Counters) {
    let n = s.len();
    let mut frozen = (0.0f32, false);
    let mut last_turn = 0.0f32;
    constant_turns(s, speed, heading, c);
    let mut last_dy = 0.0f32;
    let mut spin_run = (0.0f32, 0.0f32);
    let mut ease: Vec<f32> = Vec::new();
    for i in 1..=n {
        let end = i == n;
        let (dt, dy, dp) = if end {
            (1.0, 0.0, 0.0)
        } else {
            ((s[i].sim - s[i - 1].sim) as f32, wrap(s[i].yaw - s[i - 1].yaw), s[i].pitch - s[i - 1].pitch)
        };
        let rate = dy / dt;
        let moving = !end && speed[i] > 80.0;
        let is_static = !end && dy.abs() < 0.1 && dp.abs() < 0.1;

        if is_static {
            frozen.0 += dt;
            frozen.1 |= moving || !s[i].ground;
        } else {
            if frozen.0 >= 66.0 {
                add!(c, frozen_long, frozen.0);
                if frozen.1 {
                    add!(c, frozen_long_active, frozen.0);
                }
            }
            frozen = (0.0, false);
        }

        // mouse turns change speed from tick to tick, a programmed turn does not
        if !end && rate.abs() > 0.5 && last_dy * dy > 0.0 {
            add!(c, turn_steps, 1.0);
            if (dy - last_dy).abs() < 0.1 * dy.abs() + 0.4 {
                add!(c, smooth_steps, 1.0);
            }
        }
        last_dy = dy;

        if !end && rate.abs() > 10.0 && rate * spin_run.1 >= 0.0 {
            spin_run = (spin_run.0 + dt, rate);
        } else {
            if spin_run.0 >= 24.0 {
                add!(c, spin, spin_run.0);
            }
            spin_run = (0.0, 0.0);
        }

        // eased turns: every step is the same fraction of the remaining angle
        let same_dt = i < 2 || end || s[i].sim - s[i - 1].sim == s[i - 1].sim - s[i - 2].sim;
        if !end && same_dt && ease.last().is_some_and(|l| l * dy > 0.0 && dy.abs() <= l.abs() + 0.2) {
            ease.push(dy);
        } else {
            let travel: f32 = ease.iter().map(|d| d.abs()).sum();
            if ease.len() >= 4 && travel >= 8.0 {
                add!(c, ease_candidates_travel, travel);
                if let Some(r) = geometric_ratio(&ease) {
                    let r = r.powf(1.0 / (s[i - 1].sim - s[i - 2].sim) as f32);
                    add!(c, ease_n, 1.0);
                    add!(c, ease_travel, travel);
                    add!(c, ease_ratio_sum, r);
                    add!(c, ease_ratio_sq, r * r);
                }
            }
            ease.clear();
            if !end && dy.abs() >= 1.5 {
                ease.push(dy);
            }
        }
        if end {
            break;
        }

        add!(c, steps, 1.0);
        if dt == 1.0 {
            add!(c, step1, 1.0);
        } else if dt >= 5.0 {
            add!(c, batched, dt);
        }
        if s[i].ground {
            add!(c, ground, dt);
        }
        add!(c, dist, (s[i].x - s[i - 1].x).hypot(s[i].y - s[i - 1].y));
        add!(c, pitch_sum, s[i].pitch * dt);
        add!(c, pitch_sq, s[i].pitch * s[i].pitch * dt);
        let p0 = s[i].pitch.abs() < 0.75;
        if p0 {
            add!(c, p0, dt);
        }
        if s[i].pitch.abs() > 85.0 {
            add!(c, pitch_extreme, dt);
        }
        if moving {
            add!(c, moving, dt);
            add!(c, yaw_travel_moving, dy.abs());
            if p0 {
                add!(c, p0_moving, dt);
            }
            if is_static {
                add!(c, view_static_moving, dt);
            }
        } else if speed[i] < 3.0 {
            add!(c, still, dt);
            if is_static {
                add!(c, still_view_static, dt);
            }
        }
        if is_static {
            add!(c, view_static, dt);
        }
        add!(c, yaw_travel, dy.abs());
        if dy.abs() > 0.1 {
            add!(c, yaw_nonzero, 1.0);
            if dy * last_turn < 0.0 {
                add!(c, yaw_reversal, 1.0);
                if dy.abs() > 20.0 && last_turn.abs() > 20.0 {
                    add!(c, jitter, 1.0);
                }
            }
            last_turn = dy;
            if dy.abs() < 0.8 {
                add!(c, small_moves, 1.0);
            }
        }
        if rate.abs() > 1.0 {
            add!(c, turn_n, 1.0);
            add!(c, turn_travel, dy.abs());
            if dp.abs() < 0.1 {
                add!(c, turn_pitch_flat, 1.0);
                add!(c, turn_travel_pitch_flat, dy.abs());
            }
            if p0 {
                add!(c, turn_travel_p0, dy.abs());
            }
        }
        if speed[i] > 150.0 && s[i].ground {
            let rel = wrap(heading[i] - s[i].yaw).abs();
            add!(c, head_n, dt);
            if rel < 3.0 {
                add!(c, head_3, dt);
            }
            if rel < 10.0 {
                add!(c, head_10, dt);
            }
            if rel < 25.0 {
                add!(c, head_25, dt);
            }
            if rel > 90.0 {
                add!(c, head_90, dt);
            }
        }
    }
}

/// Explains stretches of `FIT_TICKS` on flat ground with one of the eight movement keys held (relative to the eye
/// yaw of every tick), with no key, or with a free world direction as written by `WalkTo` of a navbot.
fn fit_counters(s: &[Sample], speed: &[f32], c: &mut Counters) {
    let n = s.len();
    // the player's current maximum speed: the fastest walking around this moment
    let reference: Vec<f32> = (0..n)
        .map(|i| {
            (i.saturating_sub(40)..(i + 41).min(n))
                .step_by(2)
                .filter(|&k| s[k].ground && speed[k] < 560.0)
                .map(|k| speed[k])
                .fold(0.0, f32::max)
        })
        .collect();

    let mut last_off: Option<(usize, f32)> = None;
    let mut last_loose: Option<(usize, f32, u32)> = None;
    let mut last_dir: Option<(usize, f32, f32)> = None;
    let mut i = 2;
    while i + 3 < n {
        let from = i;
        let mut to = i;
        while to + 1 < n && s[to].sim - s[i].sim < FIT_TICKS && s[to + 1].ground {
            to += 1;
        }
        let ticks = s[to].sim - s[from].sim;
        let before = if s[i].sim - s[i - 1].sim < 2 { i - 2 } else { i - 1 };
        if !s[i].ground || !s[i - 1].ground || !s[before].ground || ticks < FIT_TICKS || to - from < 2 {
            i = to.max(i + 1);
            continue;
        }
        i = to;
        let moved = (s[to].x - s[from].x).hypot(s[to].y - s[from].y);
        let max_speed = reference[from];
        if moved < 12.0 || max_speed < 60.0 || s[from].duck != s[to].duck {
            continue;
        }
        // slopes and steps turn and slow down the velocity
        if s[before..=to].windows(2).any(|w| (w[1].z - w[0].z).abs() > 0.3) {
            continue;
        }
        let lead = (s[from].sim - s[before].sim) as f32;
        let start = Start {
            from,
            to,
            velocity: ((s[from].x - s[before].x) / lead * TICKRATE, (s[from].y - s[before].y) / lead * TICKRATE),
            lead: lead * 0.5,
            max_speed,
        };
        add!(c, fit_n, 1.0);
        if speed[to] > 0.97 * max_speed {
            add!(c, fit_full_speed, 1.0);
        }
        let yaw_travel: f32 = (from + 1..=to).map(|k| wrap(s[k].yaw - s[k - 1].yaw).abs()).sum();
        let turning = yaw_travel > 4.0;
        if turning {
            add!(c, fit_turning, 1.0);
        }

        // abrupt changes of the walking direction between two stretches
        let half = (from..to).rev().find(|&k| s[to].sim - s[k].sim >= 6).unwrap_or(from);
        let walk = (s[to].y - s[half].y).atan2(s[to].x - s[half].x).to_degrees();
        if let Some((at, last, yaw)) = last_dir {
            if at == from && wrap(walk - last).abs() > 15.0 {
                add!(c, kink, 1.0);
                if wrap(s[to].yaw - yaw).abs() < 1.0 {
                    add!(c, kink_view_static, 1.0);
                }
            }
        }
        last_dir = Some((to, walk, s[to].yaw));
        let (ux, uy) = direction((s[to].y - s[from].y).atan2(s[to].x - s[from].x).to_degrees());
        let on_line = s[from..=to].iter().all(|p| ((p.x - s[from].x) * uy - (p.y - s[from].y) * ux).abs() < 0.3);
        if on_line && moved > 0.9 * max_speed * ticks as f32 / TICKRATE {
            add!(c, straight, 1.0);
            add!(c, straight_yaw_travel, yaw_travel);
            if turning {
                add!(c, straight_view_moving, 1.0);
            }
        }

        let mut best = (f32::MAX, 0usize);
        for k in 0..8 {
            let rms = simulate(s, &start, |yaw| Some(direction(yaw + k as f32 * 45.0)));
            if rms < best.0 {
                best = (rms, k);
            }
        }
        if best.0 < LOOSE_KEY_RMS {
            add!(c, fit_loose_key, 1.0);
        }
        if best.0 < KEY_OK_RMS {
            add!(c, fit_key, 1.0);
            match best.1 {
                0 => add!(c, fit_key_fwd, 1.0),
                2 | 6 => add!(c, fit_key_side, 1.0),
                4 => add!(c, fit_key_back, 1.0),
                _ => add!(c, fit_key_diag, 1.0),
            }
            if turning {
                add!(c, fit_turning_key, 1.0);
            }
            continue;
        }
        if simulate(s, &start, |_| None) < KEY_OK_RMS {
            add!(c, fit_coast, 1.0);
            continue;
        }
        let (mut rms, mut angle) = (f32::MAX, 0.0f32);
        let consider = |a: f32, rms: &mut f32, angle: &mut f32| {
            let r = simulate(s, &start, |_| Some(direction(a)));
            if r < *rms {
                (*rms, *angle) = (r, a);
            }
        };
        for k in 0..24 {
            consider(k as f32 * 15.0, &mut rms, &mut angle);
        }
        for step in [7.5, 3.75, 1.9, 1.0] {
            let center = angle;
            consider(center - step, &mut rms, &mut angle);
            consider(center + step, &mut rms, &mut angle);
        }
        let dev = off_grid(angle - s[to].yaw).min(off_grid(angle - s[from].yaw));
        // sliding along a wall with a key held moves at the key direction's projection on the wall
        let wall = speed[to] < (1.0 - 0.5 * (1.0 - dev.to_radians().cos())) * max_speed && (speed[to] - speed[from]).abs() < 0.03 * max_speed;
        if rms < LOOSE_WORLD_RMS && best.0 > LOOSE_OFF_KEY_RMS && best.0 > LOOSE_RATIO * rms && dev > OFFGRID_MIN_DEG && !wall {
            add!(c, fit_loose_off, 1.0);
            let run = match last_loose {
                Some((at, a, run)) if at == from && wrap(a - angle).abs() < 5.0 => run + 1,
                _ => 0,
            };
            if run >= 1 {
                add!(c, fit_loose_steady, 1.0);
            }
            if run >= 2 {
                add!(c, fit_loose_long, 1.0);
            }
            last_loose = Some((to, angle, run));
        }
        if rms >= WORLD_OK_RMS || best.0 <= KEY_BAD_RMS || dev <= OFFGRID_MIN_DEG {
            add!(c, fit_none, 1.0);
            continue;
        }
        if wall {
            add!(c, fit_wall, 1.0);
            continue;
        }
        add!(c, fit_off, 1.0);
        add!(c, fit_off_dev, dev);
        if turning {
            add!(c, fit_turning_off, 1.0);
        }
        if last_off.is_some_and(|(at, a)| at == from && wrap(a - angle).abs() < 4.0) {
            add!(c, fit_off_steady, 1.0);
        }
        last_off = Some((to, angle));
    }
}

/// Readable signs for the reviewer. They explain a flag, the score comes from the model only.
fn evidence(c: &Counters) -> Vec<String> {
    let v = |k: C| c[k as usize];
    let percent = |a: f32, b: f32| (100.0 * a / b.max(1.0)).round();
    let mut signs = Vec::new();
    let mut sign = |found: bool, text: String| {
        if found {
            signs.push(text);
        }
    };
    let walked = v(C::fit_loose_off) + v(C::fit_loose_key);
    sign(
        v(C::fit_loose_off) >= 4.0 && v(C::fit_loose_off) > 0.2 * walked,
        format!("{}% of the walking is in directions no movement key gives", percent(v(C::fit_loose_off), walked)),
    );
    sign(
        v(C::turn_travel) >= 60.0 && v(C::turn_travel_p0) > 0.7 * v(C::turn_travel),
        format!("view turns with the pitch at exactly 0 ({}% of the turning)", percent(v(C::turn_travel_p0), v(C::turn_travel))),
    );
    sign(
        v(C::ease_n) >= 3.0 && v(C::ease_travel) > 0.5 * v(C::ease_candidates_travel),
        format!("{} turns slow down by one exact factor per tick", v(C::ease_n)),
    );
    sign(
        v(C::rep_n) >= 15.0 && v(C::rep_exact) > 1.8 * v(C::rep_exp),
        format!("walks {}% of a repeated path within 3 units of the earlier line", percent(v(C::rep_exact), v(C::rep_n))),
    );
    sign(
        v(C::jump_inplace) >= 3.0 && v(C::stuck_jumping) > 0.15 * v(C::obs),
        format!("stuck on geometry: {} jumps in place", v(C::jump_inplace)),
    );
    sign(
        v(C::frozen_long_active) > 0.3 * v(C::obs),
        format!("view frozen while moving for {}% of the time", percent(v(C::frozen_long_active), v(C::obs))),
    );
    sign(v(C::pitch_extreme) > 0.5 * v(C::obs), "fake pitch (antiaim)".to_string());
    sign(v(C::spin) > 0.3 * v(C::obs), "spinning view".to_string());
    sign(v(C::jitter) > 0.25 * v(C::steps), "jittering view".to_string());
    if signs.is_empty() {
        signs.push("no single clear sign, the combination looks like a bot".to_string());
    }
    signs
}

fn sum(windows: &[&mut WindowRecord]) -> Counters {
    let mut total: Counters = [0.0; N];
    for w in windows {
        for k in 0..N {
            total[k] += w.counters[k];
        }
    }
    total
}

/// What gets a score of its own: the windows of every name the player used for at least `min_ticks`, and those of all
/// shorter names together. Some community servers add "AFK" to the name and let a bot play until the player is back.
fn parts(names: &mut [Tracker], min_ticks: f32) -> Vec<Vec<&mut WindowRecord>> {
    let mut parts = Vec::new();
    let mut short = Vec::new();
    for t in names {
        let kept: Vec<&mut WindowRecord> = t.windows.iter_mut().filter(|w| !console_like(&w.counters)).collect();
        if sum(&kept)[C::obs as usize] >= min_ticks {
            parts.push(kept);
        } else {
            short.extend(kept);
        }
    }
    if !short.is_empty() {
        parts.push(short);
    }
    parts
}

pub struct MlBotBehavior {
    params: Parameters,
    trackers: FxHashMap<u64, Vec<Tracker>>,
    recorder: Option<u64>,
    pub windows: Vec<WindowRecord>,
}

impl MlBotBehavior {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(false)),
                ("min_score".to_string(), Parameter::Float(0.6)),
                ("min_observed_ticks".to_string(), Parameter::Int(600)),
                ("max_detections".to_string(), Parameter::Int(5)),
            ]),
            trackers: FxHashMap::default(),
            recorder: None,
            windows: Vec::new(),
        }
    }

    pub fn recorder(&self) -> Option<u64> {
        self.recorder
    }

    /// Movement that is not explained by walking on the player's own keys.
    fn skipped(p: &Player) -> bool {
        const SHIELD_CHARGE: u32 = 1 << 17;
        p.is_taunting() || p.is_stunned() || p.has_special_movement_cond() || p.cond & SHIELD_CHARGE != 0 || p.is_in_water()
    }
}

impl Default for MlBotBehavior {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> CheatAlgorithm<'a> for MlBotBehavior {
    fn algorithm_name(&self) -> &str {
        ALGORITHM_NAME
    }

    fn tooltip(&self) -> &'static str {
        "Detects bots by their movement: walking in directions no movement key gives, eased or frozen views, exactly repeated paths and timed jumps when stuck on geometry. Scores the whole demo, separately for every name the player used; the detections are the most robotic moments."
    }

    // Never hidden by the global sliding window: aggregates its evidence per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        if self.recorder.is_none() {
            self.recorder = resolve_recorder_sid(state);
        }
        let tick = u32::from(state.tick);
        for p in &state.players {
            let Some(sid) = player_steamid64(p) else { continue };
            if !p.in_pvs || p.state != PlayerState::Alive || Self::skipped(p) {
                for t in self.trackers.get_mut(&sid).into_iter().flatten() {
                    t.flush(sid);
                }
                continue;
            }
            let sim = state.sim_tick(p);
            let name = p.info.as_ref().map_or("", |i| i.name.as_str());
            let names = self.trackers.entry(sid).or_default();
            let k = names.iter().position(|t| t.name == name).unwrap_or_else(|| {
                names.push(Tracker { name: name.to_string(), ..Default::default() });
                names.len() - 1
            });
            let t = &mut names[k];
            if t.last_sim == Some(sim) {
                continue;
            }
            t.last_sim = Some(sim);
            t.push(
                sid,
                Sample {
                    sim,
                    tick,
                    x: p.position.x,
                    y: p.position.y,
                    z: p.position.z,
                    yaw: p.view_angle,
                    pitch: p.pitch_angle,
                    ground: p.is_on_ground(),
                    duck: p.is_ducking(),
                },
            );
        }
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let mut players: Vec<(u64, Vec<Tracker>)> = self.trackers.drain().collect();
        players.sort_unstable_by_key(|p| p.0);
        let min_score: f32 = get_parameter_value(&self.params, "min_score");
        let min_ticks: i32 = get_parameter_value(&self.params, "min_observed_ticks");
        let max_detections: i32 = get_parameter_value(&self.params, "max_detections");
        let mut detections = Vec::new();
        for (sid, mut names) in players {
            for t in &mut names {
                t.flush(sid);
                t.close_window();
            }
            if let Some(m) = model() {
                for mut kept in parts(&mut names, min_ticks as f32) {
                    let total = sum(&kept);
                    let observed = total[C::obs as usize];
                    let score = m.player.probability(&features_of(&total));
                    for w in kept.iter_mut() {
                        w.score = m.window.probability(&features_of(&w.counters));
                    }
                    if observed < min_ticks as f32 || score < min_score {
                        continue;
                    }
                    kept.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.start_tick.cmp(&b.start_tick)));
                    kept.truncate(max_detections.max(1) as usize);
                    kept.sort_by_key(|w| w.start_tick);
                    let overall = evidence(&total);
                    for w in kept {
                        detections.push(Detection {
                            tick: w.start_tick,
                            algorithm: ALGORITHM_NAME.to_string(),
                            player: sid,
                            data: json!({
                                "player_score": score,
                                "window_score": w.score,
                                "start_tick": w.start_tick,
                                "end_tick": w.end_tick,
                                "name": w.name,
                                "observed_seconds": (observed / TICKRATE).round(),
                                "signs": evidence(&w.counters),
                                "overall_signs": overall,
                            }),
                        });
                    }
                }
            }
            for t in &mut names {
                self.windows.append(&mut t.windows);
            }
        }
        Ok(detections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Walks with one key held (an offset to the view) or towards `world`, while the view turns `rate` degrees per tick.
    fn walk(ticks: usize, rate: f32, key: f32, world: Option<f32>) -> [f32; N] {
        walk_in_box(ticks, rate, key, world, f32::MAX)
    }

    /// The same between walls at `wall` units from the start on every side.
    fn walk_in_box(ticks: usize, rate: f32, key: f32, world: Option<f32>, wall: f32) -> [f32; N] {
        let (mut x, mut y, mut v) = (0.0f32, 0.0f32, (0.0f32, 0.0f32));
        let mut t = Tracker::default();
        for i in 0..ticks {
            let yaw = wrap(i as f32 * rate);
            ground_tick(&mut v, Some(direction(world.unwrap_or(yaw + key))), 300.0, direction(yaw));
            x += v.0 / TICKRATE;
            y += v.1 / TICKRATE;
            if x.abs() > wall {
                (x, v.0) = (wall * x.signum(), 0.0);
            }
            if y.abs() > wall {
                (y, v.1) = (wall * y.signum(), 0.0);
            }
            let yaw = (yaw / (360.0 / 1023.0)).round() * (360.0 / 1023.0);
            let (sim, tick) = (i as i64, i as u32);
            t.push(1, Sample { sim, tick, x: (x * 8.0).round() / 8.0, y: (y * 8.0).round() / 8.0, z: 0.0, yaw, pitch: 3.5, ground: true, duck: false });
        }
        t.flush(1);
        t.close_window();
        t.windows[0].counters
    }

    #[test]
    fn model_matches_features() {
        assert!(model().is_some_and(|m| !m.player.trees.is_empty() && !m.window.trees.is_empty()));
    }

    #[test]
    fn names_are_scored_separately() {
        let window = |obs: f32, name: &str| {
            let mut counters = [0.0; N];
            counters[C::obs as usize] = obs;
            counters[C::pitch_extreme as usize] = obs;
            WindowRecord { start_tick: 0, end_tick: 0, player: 1, name: name.to_string(), counters, score: f32::NAN }
        };
        let tracker = |name: &str, obs: &[f32]| Tracker { windows: obs.iter().map(|o| window(*o, name)).collect(), ..Default::default() };
        let mut names = [tracker("a", &[1000.0, 500.0]), tracker("a AFK", &[700.0]), tracker("b", &[300.0]), tracker("c", &[400.0])];
        let sizes: Vec<f32> = parts(&mut names, 600.0).iter().map(|p| sum(p)[C::obs as usize]).collect();
        assert_eq!(sizes, [1500.0, 700.0, 700.0]);
    }

    #[test]
    fn console_turning_is_dropped_at_any_yaw_speed() {
        for rate in [0.05, 0.4, 1.0, 3.15, -3.15, 7.0, 15.0] {
            for key in [0.0, 90.0, 180.0] {
                assert!(console_like(&walk(1000, rate, key, None)), "rate {rate} key {key}");
            }
        }
    }

    #[test]
    fn held_key_spin_along_walls_is_dropped() {
        for rate in [0.8, 3.15, -5.0] {
            assert!(console_like(&walk_in_box(1000, rate, 0.0, None, 40.0)), "rate {rate}");
        }
    }

    #[test]
    fn spinning_view_on_a_path_is_kept() {
        for rate in [1.0, 3.15, 7.0] {
            assert!(!console_like(&walk(1000, rate, 0.0, Some(20.0))), "rate {rate}");
        }
    }
}
