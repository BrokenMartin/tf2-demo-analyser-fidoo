//! Learned detection of robotic players (navbots, follow bots, idle farm bots). See docs/ml_bot_behavior.md.
//!
//! Every player's alive time in the PVS is cut into windows of about 15 s. Each window only keeps raw counters
//! (`COUNTERS`): how the ground movement fits the eight movement key directions or only a free world direction,
//! how the view moves (pinned pitch, eased turns, constant rate turns, frozen view), jumps in place against
//! geometry, and how exactly earlier paths are walked again. Features are ratios of counters, so the same code
//! describes one window and the whole demo. Every name a player used gets its own score.
//!
//! The samples of a player are collected into segments and only looked at when a segment ends. The segment is
//! split into one array per value, the movement fit simulates eight directions at the same time.
//!
//! `examples/dump_ml_bot_behavior_features.rs` dumps the counters for `scripts/ml_bot_behavior_train.py`.

use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::ParserState;

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{wrap_360, BoosterJson, Compare, Forest, Memo, PerPlayer, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{resolve_recorder_sid, FxHashMap};

const ALGORITHM_NAME: &str = "fidoo/ml_bot_behavior";

const TICKRATE: f32 = 200.0 / 3.0;
const WINDOW_TICKS: f32 = 1000.0;
const MAX_SAMPLE_GAP: i64 = 9;
const MAX_STEP_PER_TICK: f32 = 24.0;
const MAX_SEGMENT: usize = 1024;

/// Ground movement fit: window length, sv_friction * dt, sv_accelerate * dt, sv_stopspeed * sv_friction * dt.
const FIT_TICKS: i32 = 12;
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
    // Supplemental evidence only. Keep the trained model's feature order and formulas unchanged.
    cadence, cadence_held, cadence_turns, ramps,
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
struct ModelJson {
    features: Vec<String>,
    player: BoosterJson,
    window: BoosterJson,
}

struct Model {
    player: Forest,
    window: Forest,
}

/// None when the embedded model was trained on other features.
fn model() -> Option<&'static Model> {
    MODEL
        .get_or_init(|| {
            let m: ModelJson = serde_json::from_str(include_str!("../../../assets/ml_bot_behavior_model.json")).ok()?;
            if !m.features.iter().map(String::as_str).eq(FEATURES.iter().map(|f| f.0)) {
                return None;
            }
            let forest = |booster: &BoosterJson| Forest::new(&booster.trees, FEATURES.len(), Compare::F32);
            Some(Model { player: forest(&m.player)?, window: forest(&m.window)? })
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
    /// NaN unless the player's whole demo reached the minimum score
    pub score: f32,
}

const NONE: u32 = u32::MAX;
const BLOCK: usize = 8;

/// Up to eight points of a cell where the player walked.
struct PathBlock {
    x: [f32; BLOCK],
    y: [f32; BLOCK],
    /// `direction(heading)`
    ux: [f32; BLOCK],
    uy: [f32; BLOCK],
    z: [f32; BLOCK],
    heading: [f32; BLOCK],
    sim: [i64; BLOCK],
    /// The cell's next block
    next: u32,
}

struct PathCell {
    key: (i32, i32),
    /// The 3x3 cells around this one, x first, itself in the middle
    around: [u32; 9],
    first: u32,
    last: u32,
    points: usize,
}

/// Points where the player walked, in square cells that know their neighbours.
#[derive(Default)]
struct PathGrid {
    index: FxHashMap<(i32, i32), u32>,
    cells: Vec<PathCell>,
    blocks: Vec<PathBlock>,
    /// The cell used last
    current: u32,
}

impl PathGrid {
    /// The cell, created when needed.
    fn cell(&mut self, key: (i32, i32)) -> usize {
        if let Some(current) = self.cells.get(self.current as usize) {
            let (dx, dy) = (key.0.wrapping_sub(current.key.0), key.1.wrapping_sub(current.key.1));
            if (-1..=1).contains(&dx) && (-1..=1).contains(&dy) {
                let near = current.around[((dx + 1) * 3 + dy + 1) as usize];
                if near != NONE {
                    self.current = near;
                    return near as usize;
                }
            }
        }
        if let Some(&found) = self.index.get(&key) {
            self.current = found;
            return found as usize;
        }
        let id = self.cells.len() as u32;
        let mut around = [NONE; 9];
        for (k, slot) in around.iter_mut().enumerate() {
            let neighbour = (key.0.wrapping_add(k as i32 / 3 - 1), key.1.wrapping_add(k as i32 % 3 - 1));
            if k == 4 {
                *slot = id;
            } else if let Some(&other) = self.index.get(&neighbour) {
                *slot = other;
                self.cells[other as usize].around[8 - k] = id;
            }
        }
        self.index.insert(key, id);
        self.cells.push(PathCell { key, around, first: NONE, last: NONE, points: 0 });
        self.current = id;
        id as usize
    }

    fn add(&mut self, cell: usize, p: &Sample, heading: f32) {
        let cell = &mut self.cells[cell];
        let lane = cell.points % BLOCK;
        if lane == 0 {
            let id = self.blocks.len() as u32;
            // NaN: the empty places are never close to anything
            self.blocks.push(PathBlock {
                x: [f32::NAN; BLOCK],
                y: [f32::NAN; BLOCK],
                ux: [0.0; BLOCK],
                uy: [0.0; BLOCK],
                z: [0.0; BLOCK],
                heading: [0.0; BLOCK],
                sim: [0; BLOCK],
                next: NONE,
            });
            match self.blocks.get_mut(cell.last as usize) {
                Some(last) => last.next = id,
                None => cell.first = id,
            }
            cell.last = id;
        }
        cell.points += 1;
        let block = &mut self.blocks[cell.last as usize];
        (block.x[lane], block.y[lane], block.z[lane]) = (p.x, p.y, p.z);
        (block.ux[lane], block.uy[lane]) = direction(heading);
        (block.heading[lane], block.sim[lane]) = (heading, p.sim);
    }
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
    path: PathGrid,
    last_path: Option<(f32, f32)>,
    last_inplace_jump: Option<i64>,
    last_interval: Option<i64>,
    last_sim: Option<i64>,
}

#[inline(always)]
fn wrap(a: f32) -> f32 {
    let a = if a.abs() < 360.0 { a } else { a % 360.0 };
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

/// `f32::hypot` is the C runtime's double precision `hypot` rounded to f32. The plain formula gives the same f32 except
/// when the result lies within a few double precision steps of the middle between two f32 (`near_middle`).
#[inline(always)]
fn hypot_f64(x: f32, y: f32) -> f64 {
    let (x, y) = (f64::from(x), f64::from(y));
    (x * x + y * y).sqrt()
}

/// Not safe to round to f32, see `hypot_f64`.
#[inline(always)]
fn near_middle(h: f64) -> bool {
    (h.to_bits() as u32 & 0x1FFF_FFFF).wrapping_sub(0x0FFF_FFF8) <= 16
}

/// `x.hypot(y)`
#[inline(always)]
fn hypot(x: f32, y: f32) -> f32 {
    let h = hypot_f64(x, y);
    if near_middle(h) {
        x.hypot(y)
    } else {
        h as f32
    }
}

/// `x.hypot(y) < limit`, mostly without the square root.
#[inline(always)]
fn shorter(x: f32, y: f32, limit: f32) -> bool {
    let square = f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y);
    let limit_square = f64::from(limit) * f64::from(limit);
    if square < limit_square * (1.0 - 1e-6) {
        true
    } else if square > limit_square * (1.0 + 1e-6) {
        false
    } else {
        hypot(x, y) < limit
    }
}

/// `x.hypot(y) > limit`, mostly without the square root.
#[inline(always)]
fn longer(x: f32, y: f32, limit: f32) -> bool {
    let square = f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y);
    let limit_square = f64::from(limit) * f64::from(limit);
    if square > limit_square * (1.0 + 1e-6) {
        true
    } else if square < limit_square * (1.0 - 1e-6) {
        false
    } else {
        hypot(x, y) > limit
    }
}

/// One tick of CTFGameMovement::WalkMove (friction, Accelerate, speed clamps) towards `wish`.
fn ground_tick(v: &mut (f32, f32), wish: Option<(f32, f32)>, max_speed: f32, forward: (f32, f32)) {
    let speed = hypot(v.0, v.1);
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
    let speed = hypot(v.0, v.1);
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

/// `ground_tick` for several wish directions. Returns whether a speed wasn't safe to round (`near_middle`).
#[inline(always)]
fn ground_ticks<const L: usize>(v: &mut [[f32; L]; 2], wish: [&[f32; L]; 2], max_speed: f32, forward: (f32, f32)) -> bool {
    let acceleration = ACCELERATE * max_speed;
    let back_limit = 0.9 * max_speed;
    let clamp_back = max_speed > 100.0;
    let mut unsafe_rounding = 0u32;
    let [vx, vy] = v;
    let [wx, wy] = wish;
    for l in 0..L {
        let (mut x, mut y) = (vx[l], vy[l]);
        let h = hypot_f64(x, y);
        unsafe_rounding |= u32::from(near_middle(h));
        let speed = h as f32;
        let drop = speed * FRICTION;
        let drop = if drop > STOP_DROP { drop } else { STOP_DROP };
        let left = speed - drop;
        let k = (if left > 0.0 { left } else { 0.0 }) / speed;
        let k = if speed > 0.1 { k } else { 1.0 };
        x *= k;
        y *= k;

        let add = max_speed - (x * wx[l] + y * wy[l]);
        let a = if add < acceleration { add } else { acceleration };
        let a = if add > 0.0 { a } else { 0.0 };
        x += a * wx[l];
        y += a * wy[l];

        let h = hypot_f64(x, y);
        unsafe_rounding |= u32::from(near_middle(h));
        let speed = h as f32;
        let k = if speed > max_speed { max_speed / speed } else { 1.0 };
        x *= k;
        y *= k;

        // tf_clamp_back_speed
        let back = -(x * forward.0 + y * forward.1);
        let cut = if clamp_back & (back > back_limit) { back - back_limit } else { 0.0 };
        x += cut * forward.0;
        y += cut * forward.1;
        vx[l] = x;
        vy[l] = y;
    }
    unsafe_rounding != 0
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

/// `simulate` without a key: only friction, the view doesn't matter.
fn simulate_coasting(st: &Stretch) -> f32 {
    let mut v = st.velocity;
    let (mut x, mut y) = (st.x[0], st.y[0]);
    let mut lead = st.lead;
    while lead > 0.01 {
        let mut next = v;
        ground_tick(&mut next, None, st.max_speed, (0.0, 0.0));
        let f = lead.min(1.0);
        v.0 += (next.0 - v.0) * f;
        v.1 += (next.1 - v.1) * f;
        lead -= 1.0;
    }
    let (mut sse, mut n) = (0.0f32, 0.0f32);
    for i in 1..st.len {
        for _ in 0..st.ticks[i] {
            ground_tick(&mut v, None, st.max_speed, (0.0, 0.0));
            x += v.0 / TICKRATE;
            y += v.1 / TICKRATE;
        }
        sse += (x - st.x[i]).powi(2) + (y - st.y[i]).powi(2);
        n += 1.0;
    }
    (sse / n.max(1.0)).sqrt()
}

const KEYS: usize = 8;

/// The eight key directions at one yaw: `direction(yaw + k * 45)`, the first one is the view itself.
#[derive(Clone, Copy, Default)]
struct Keys {
    x: [f32; KEYS],
    y: [f32; KEYS],
}

fn key_directions(yaw: f32) -> Keys {
    let mut keys = Keys::default();
    for k in 0..KEYS {
        (keys.x[k], keys.y[k]) = direction(yaw + k as f32 * 45.0);
    }
    keys
}

/// A stretch of `FIT_TICKS` ticks has at most that many samples after the first one.
const MAX_STRETCH: usize = FIT_TICKS as usize + 1;

/// The samples of a stretch as `simulate_lanes` needs them, the first one is where the simulation starts.
struct Stretch {
    len: usize,
    ticks: [i32; MAX_STRETCH],
    x: [f32; MAX_STRETCH],
    y: [f32; MAX_STRETCH],
    keys: [Keys; MAX_STRETCH],
    velocity: (f32, f32),
    lead: f32,
    max_speed: f32,
}

/// `simulate` for several wishes at once; `wish` gives their directions at a sample of the stretch. Stops when all of
/// them are clearly worse than a root mean square of `limit` and returns infinity then.
/// None when a speed wasn't safe to round (`near_middle`).
#[inline(always)]
fn simulate_lanes<'w, const L: usize>(st: &Stretch, wish: impl Fn(usize) -> [&'w [f32; L]; 2], limit: f32) -> Option<[f32; L]> {
    let mut v = [[st.velocity.0; L], [st.velocity.1; L]];
    let (mut x, mut y) = ([st.x[0]; L], [st.y[0]; L]);
    let mut unsafe_rounding = false;
    let mut lead = st.lead;
    while lead > 0.01 {
        let mut next = v;
        unsafe_rounding |= ground_ticks(&mut next, wish(0), st.max_speed, (st.keys[0].x[0], st.keys[0].y[0]));
        let f = lead.min(1.0);
        for l in 0..L {
            v[0][l] += (next[0][l] - v[0][l]) * f;
            v[1][l] += (next[1][l] - v[1][l]) * f;
        }
        lead -= 1.0;
    }
    let mut sse = [0.0f32; L];
    let len = st.len.min(MAX_STRETCH);
    let n = (len as f32 - 1.0).max(1.0);
    let sse_limit = limit * limit * n * 1.000_01;
    for i in 1..len {
        let keys = &st.keys[i];
        for _ in 0..st.ticks[i] {
            unsafe_rounding |= ground_ticks(&mut v, wish(i), st.max_speed, (keys.x[0], keys.y[0]));
            for l in 0..L {
                x[l] += v[0][l] / TICKRATE;
                y[l] += v[1][l] / TICKRATE;
            }
        }
        let mut close = 0u32;
        for l in 0..L {
            let (dx, dy) = (x[l] - st.x[i], y[l] - st.y[i]);
            sse[l] += dx * dx + dy * dy;
            close |= u32::from(sse[l] <= sse_limit);
        }
        if close == 0 {
            return (!unsafe_rounding).then_some([f32::INFINITY; L]);
        }
    }
    for value in &mut sse {
        *value = (*value / n).sqrt();
    }
    (!unsafe_rounding).then_some(sse)
}

/// `simulate_lanes` for the eight keys.
#[inline(always)]
fn simulate_keys(st: &Stretch) -> Option<[f32; KEYS]> {
    simulate_lanes(st, |i| [&st.keys[i].x, &st.keys[i].y], f32::INFINITY)
}

/// `simulate_lanes` for world directions that don't change during the stretch.
#[inline(always)]
fn simulate_world<const L: usize>(st: &Stretch, wish: &[[f32; L]; 2], limit: f32) -> Option<[f32; L]> {
    simulate_lanes(st, |_| [&wish[0], &wish[1]], limit)
}

/// The common ratio of a decreasing series of turn steps, if every step follows it within the angle precision.
fn geometric_ratio(steps: &[f32]) -> Option<f32> {
    const QUANTUM: f32 = 360.0 / 1023.0;
    let len = steps.iter().take_while(|v| v.abs() > 0.6).count();
    let d = &steps[..len];
    if d.len() < 4 || d[0].abs() < 2.0 {
        return None;
    }
    let (num, den) = d.windows(2).fold((0.0, 0.0), |(a, b), w| (a + w[0].abs() * w[1].abs(), b + w[0] * w[0]));
    let r: f32 = num / den;
    if !(0.3..0.965).contains(&r) {
        return None;
    }
    let (mut a, mut b, mut p) = (0.0, 0.0, 1.0);
    for v in d {
        a += v.abs() * p;
        b += p * p;
        p *= r;
    }
    let mut p = a / b;
    for v in d {
        if (v.abs() - p).abs() > QUANTUM * 1.2 + 0.04 * p {
            return None;
        }
        p *= r;
    }
    Some(r)
}

const KEY_CACHE: usize = 2048;

/// Buffers for the segment that is looked at, one entry per sample. Steps belong to the later sample, entry 0 is 0.
struct Work {
    /// Simulation ticks since the first sample and since the previous one
    sim: Vec<i32>,
    dt: Vec<i32>,
    /// Steps of the view and the yaw turned since the first sample
    dyaw: Vec<f32>,
    dpitch: Vec<f32>,
    turned: Vec<f64>,
    pitch: Vec<f32>,
    /// All bits set on the ground
    ground: Vec<i32>,
    /// Movement over a baseline of about 4 ticks, the speed from it, and the length of the step since the last sample
    back_x: Vec<f32>,
    back_y: Vec<f32>,
    back_ticks: Vec<f32>,
    step_x: Vec<f32>,
    step_y: Vec<f32>,
    speed: Vec<f32>,
    step: Vec<f32>,
    /// All bits set where a turn goes on in the same direction and not faster
    easing: Vec<i32>,
    ease_ends: Vec<usize>,
    /// Yaw steps above 0.1 degrees
    turns: Vec<f32>,
    key_cache: Box<[(u32, Keys)]>,
    directions: Memo<(f32, f32)>,
}

impl Default for Work {
    fn default() -> Self {
        Work {
            sim: Vec::new(),
            dt: Vec::new(),
            dyaw: Vec::new(),
            dpitch: Vec::new(),
            turned: Vec::new(),
            pitch: Vec::new(),
            ground: Vec::new(),
            back_x: Vec::new(),
            back_y: Vec::new(),
            back_ticks: Vec::new(),
            step_x: Vec::new(),
            step_y: Vec::new(),
            speed: Vec::new(),
            step: Vec::new(),
            easing: Vec::new(),
            ease_ends: Vec::new(),
            turns: Vec::new(),
            // The bits of a NaN that no yaw has
            key_cache: vec![(u32::MAX, Keys::default()); KEY_CACHE].into_boxed_slice(),
            directions: Memo::new(12),
        }
    }
}

/// `hypot` of every pair.
fn hypots(xs: &[f32], ys: &[f32], out: &mut Vec<f32>) {
    out.clear();
    out.resize(xs.len(), 0.0);
    let mut unsafe_rounding = 0u32;
    for ((out, &x), &y) in out.iter_mut().zip(xs).zip(ys) {
        let h = hypot_f64(x, y);
        unsafe_rounding |= u32::from(near_middle(h));
        *out = h as f32;
    }
    if unsafe_rounding != 0 {
        for ((out, &x), &y) in out.iter_mut().zip(xs).zip(ys) {
            *out = hypot(x, y);
        }
    }
}

impl Work {
    #[inline(always)]
    fn load(&mut self, s: &[Sample]) {
        let n = s.len();
        let first = s[0].sim;
        self.sim.clear();
        self.sim.extend(s.iter().map(|p| (p.sim - first) as i32));
        self.pitch.clear();
        self.pitch.extend(s.iter().map(|p| p.pitch));
        self.ground.clear();
        self.ground.extend(s.iter().map(|p| -i32::from(p.ground)));
        self.dt.clear();
        self.dt.push(0);
        self.dt.extend(self.sim.windows(2).map(|w| w[1] - w[0]));
        self.dpitch.clear();
        self.dpitch.push(0.0);
        self.dpitch.extend(self.pitch.windows(2).map(|w| w[1] - w[0]));
        self.dyaw.clear();
        self.dyaw.push(0.0);
        self.dyaw.extend(s.windows(2).map(|w| wrap(w[1].yaw - w[0].yaw)));
        self.turned.clear();
        let mut turned = 0.0f64;
        self.turned.extend(self.dyaw.iter().map(|&d| {
            turned += f64::from(d);
            turned
        }));
        self.step_x.clear();
        self.step_x.push(0.0);
        self.step_x.extend(s.windows(2).map(|w| w[1].x - w[0].x));
        self.step_y.clear();
        self.step_y.push(0.0);
        self.step_y.extend(s.windows(2).map(|w| w[1].y - w[0].y));

        // velocity over a baseline of about 4 ticks
        self.back_x.clear();
        self.back_y.clear();
        self.back_ticks.clear();
        // the first sample has no earlier one and gets the values of the second
        self.back_x.push(s[1].x - s[0].x);
        self.back_y.push(s[1].y - s[0].y);
        self.back_ticks.push(self.dt[1] as f32);
        let mut back = 0;
        for i in 1..n {
            while self.sim[i] - self.sim[back] > 4 && back + 1 < i {
                back += 1;
            }
            self.back_x.push(s[i].x - s[back].x);
            self.back_y.push(s[i].y - s[back].y);
            self.back_ticks.push((self.sim[i] - self.sim[back]) as f32);
        }
        hypots(&self.back_x, &self.back_y, &mut self.speed);
        for (speed, &ticks) in self.speed.iter_mut().zip(&self.back_ticks) {
            *speed = *speed / ticks * TICKRATE;
        }
        hypots(&self.step_x, &self.step_y, &mut self.step);
    }

    /// Walking direction, degrees
    fn heading(&self, i: usize) -> f32 {
        self.back_y[i].atan2(self.back_x[i]).to_degrees()
    }

    #[inline]
    fn keys(&mut self, yaw: f32) -> &Keys {
        let bits = yaw.to_bits();
        let entry = &mut self.key_cache[(bits.wrapping_mul(0x9E37_79B1) >> 21) as usize % KEY_CACHE];
        if entry.0 != bits {
            *entry = (bits, key_directions(yaw));
        }
        &entry.1
    }
}

impl Tracker {
    fn close_window(&mut self) {
        if let Some(mut w) = self.current.take() {
            w.counters[C::pitch_mode_travel as usize] = self.pitch_travel.iter().copied().fold(0.0, f32::max);
            self.windows.push(w);
        }
        self.pitch_travel.clear();
    }

    #[inline]
    fn push(&mut self, player: u64, s: Sample, work: &mut Work) {
        if let Some(last) = self.segment.last() {
            let dt = s.sim - last.sim;
            let teleported = longer(s.x - last.x, s.y - last.y, MAX_STEP_PER_TICK * dt.max(1) as f32);
            if dt <= 0 || dt > MAX_SAMPLE_GAP || teleported {
                self.flush(player, work);
            }
        }
        self.segment.push(s);
        if self.segment.len() >= MAX_SEGMENT {
            self.flush(player, work);
        }
    }

    fn flush(&mut self, player: u64, work: &mut Work) {
        if self.segment.len() >= 12 {
            let s = std::mem::take(&mut self.segment);
            self.process(player, &s, work);
            self.segment = s;
        }
        self.segment.clear();
    }

    fn process(&mut self, player: u64, s: &[Sample], work: &mut Work) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, the function has no other requirements
            return unsafe { self.process_avx2(player, s, work) };
        }
        self.process_portable(player, s, work);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn process_avx2(&mut self, player: u64, s: &[Sample], work: &mut Work) {
        self.process_portable(player, s, work);
    }

    #[inline(always)]
    fn process_portable(&mut self, player: u64, s: &[Sample], work: &mut Work) {
        let n = s.len();
        let mut c: Counters = [0.0; N];
        work.load(s);

        view_counters(s, work, &mut c);
        fit_counters(s, work, &mut c);
        self.jump_counters(s, &mut c);
        self.path_counters(s, work, &mut c);
        stuck_counters(s, &mut c);
        self.pitch_travel.resize(PITCH_BINS, 0.0);
        for i in 1..n {
            let turn = work.dyaw[i].abs();
            if turn / work.dt[i] as f32 > 1.0 {
                // Rounds to the closest bin. Below -90 degrees everything ends up in the first one
                let bin = (work.pitch[i] + 90.0) / 0.7;
                let whole = bin as i32;
                let bin = whole.saturating_add(i32::from(bin - whole as f32 >= 0.5));
                self.pitch_travel[bin.clamp(0, PITCH_BINS as i32 - 1) as usize] += turn;
            }
        }
        add!(c, obs, work.sim[n - 1] as f32);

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
            let first = i;
            let mut j = i;
            let (mut rise, mut duck) = (0.0f32, false);
            while j < n && !s[j].ground {
                rise = rise.max(s[j].z - s[take].z);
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
            // in place: never more than 12 units away
            if s[first..=j].iter().any(|p| longer(p.x - s[take].x, p.y - s[take].y, 12.0)) {
                continue;
            }
            add!(c, jump_inplace, 1.0);
            if ducked {
                add!(c, jump_inplace_duck, 1.0);
            }
            let before = (0..take).rev().find(|&k| s[take].sim - s[k].sim >= 12);
            if before.is_some_and(|k| shorter(s[k].x - s[take].x, s[k].y - s[take].y, 2.0)) {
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
    #[inline(always)]
    fn path_counters(&mut self, s: &[Sample], work: &Work, c: &mut Counters) {
        const CELL: f32 = 48.0;
        const REACH: f32 = 40.0;
        for i in 4..s.len() {
            if !s[i].ground || work.speed[i] < 80.0 || !s[i - 4].ground {
                continue;
            }
            if self.last_path.is_some_and(|(x, y)| shorter(x - s[i].x, y - s[i].y, 14.0)) {
                continue;
            }
            self.last_path = Some((s[i].x, s[i].y));
            add!(c, path_n, 1.0);
            let h = work.heading(i);
            let cell = self.path.cell(((s[i].x / CELL).floor() as i32, (s[i].y / CELL).floor() as i32));
            let (mut same, mut opposite, mut best, mut best_turn) = (0i32, 0i32, f32::MAX, 0.0f32);
            for &near in &self.path.cells[cell].around {
                let Some(near) = self.path.cells.get(near as usize) else { continue };
                let mut next = near.first;
                while let Some(block) = self.path.blocks.get(next as usize) {
                    next = block.next;
                    let (mut hits, mut laterals, mut any) = ([0i32; BLOCK], [0.0f32; BLOCK], 0i32);
                    for l in 0..BLOCK {
                        let (dx, dy) = (s[i].x - block.x[l], s[i].y - block.y[l]);
                        let along = (dx * block.ux[l] + dy * block.uy[l]).abs();
                        let lateral = (dy * block.ux[l] - dx * block.uy[l]).abs();
                        laterals[l] = lateral;
                        hits[l] = -i32::from((along <= 7.5) & (lateral <= REACH));
                        any |= hits[l];
                    }
                    if any == 0 {
                        continue;
                    }
                    for l in 0..BLOCK {
                        if hits[l] == 0 || s[i].sim - block.sim[l] < 330 || (block.z[l] - s[i].z).abs() > 40.0 {
                            continue;
                        }
                        let lateral = laterals[l];
                        let turn = wrap(block.heading[l] - h).abs();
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
            if self.path.cells[cell].points < 400 {
                self.path.add(cell, &s[i], h);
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
        while j + 1 < n && shorter(s[j + 1].x - s[i].x, s[j + 1].y - s[i].y, 40.0) {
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
#[inline(always)]
fn constant_turns(s: &[Sample], work: &Work, c: &mut Counters) {
    const MIN_TICKS: i32 = 33;
    let n = s.len();
    let (sim, dyaw, turned_to) = (&work.sim[..n], &work.dyaw[..n], &work.turned[..n]);
    let mut start = 0;
    let (mut reach, mut middle) = (0, 0);
    while start + 1 < n {
        // Samples that a run of the minimum length from here includes
        while reach < n && sim[reach] - sim[start] < MIN_TICKS {
            reach += 1;
        }
        if reach == n {
            break;
        }
        while sim[middle] - sim[start] < MIN_TICKS / 2 {
            middle += 1;
        }
        // A run ends at the latest where two of its samples ask for different slopes, so two that do within the
        // minimum length are enough to skip it. The margins cover the rounding of the exact sums below.
        let slope = |i: usize| {
            let t = f64::from(sim[i] - sim[start]);
            let slope = (turned_to[i] - turned_to[start]) / t;
            (slope, (0.52 + 1.3013 * slope.abs()) / t)
        };
        let ((a, a_tolerance), (b, b_tolerance)) = (slope(middle), slope(reach));
        if (a - b).abs() > a_tolerance + b_tolerance {
            start += 1;
            continue;
        }
        let (mut lo, mut hi) = (f32::MIN, f32::MAX);
        let (mut turned, mut end) = (0.0f32, start);
        for i in start + 1..n {
            let t = (sim[i] - sim[start]) as f32;
            let total = turned + dyaw[i];
            let tolerance = 0.5 + 1.3 * (total / t).abs();
            let (l, h) = (lo.max((total - tolerance) / t), hi.min((total + tolerance) / t));
            if l > h {
                break;
            }
            (lo, hi, turned, end) = (l, h, total, i);
        }
        if sim[end] - sim[start] < MIN_TICKS {
            start += 1;
            continue;
        }
        let ticks = (sim[end] - sim[start]) as f32;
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
                if work.speed[i] > 80.0 && s[i].ground && s[i - 1].ground {
                    let sector = wrap_360(work.heading(i) - s[i].yaw) / 45.0;
                    sectors[(sector as usize).min(7)] += work.dt[i] as f32;
                }
            }
            let moving: f32 = sectors.iter().sum();
            let arc = (0..8).map(|k| (k..k + 5).map(|j| sectors[j % 8]).sum::<f32>()).fold(0.0, f32::max);
            add!(c, const_moving, moving);
            add!(c, const_off_path, moving - arc);
        }
        start = end;
    }
}

const MIN_SPIN: i32 = 24;

/// The view counters that are sums of ticks or steps over independent samples. Returns the ticks with a turn rate above
/// 10 degrees per tick.
#[inline(always)]
fn view_sums(work: &Work, n: usize, c: &mut Counters) -> i32 {
    let m = n - 1;
    let dt = &work.dt[1..][..m];
    let dyaw = &work.dyaw[1..][..m];
    let before = &work.dyaw[..m];
    let dpitch = &work.dpitch[1..][..m];
    let pitch = &work.pitch[1..][..m];
    let speed = &work.speed[1..][..m];
    let ground = &work.ground[1..][..m];
    let mask = |condition: bool| -i32::from(condition);

    let (mut step1, mut batched, mut grounded, mut p0, mut extreme) = (0i32, 0i32, 0i32, 0i32, 0i32);
    let (mut moving, mut p0_moving, mut static_moving) = (0i32, 0i32, 0i32);
    let (mut still, mut still_static, mut view_static) = (0i32, 0i32, 0i32);
    for i in 0..m {
        let flat = mask(pitch[i].abs() < 0.75);
        let fast = mask(speed[i] > 80.0);
        let slow = mask(speed[i] < 3.0);
        let fixed = mask(dyaw[i].abs() < 0.1) & mask(dpitch[i].abs() < 0.1);
        step1 -= mask(dt[i] == 1);
        batched += dt[i] & mask(dt[i] >= 5);
        grounded += dt[i] & ground[i];
        p0 += dt[i] & flat;
        extreme += dt[i] & mask(pitch[i].abs() > 85.0);
        moving += dt[i] & fast;
        p0_moving += dt[i] & fast & flat;
        static_moving += dt[i] & fast & fixed;
        still += dt[i] & slow;
        still_static += dt[i] & slow & fixed;
        view_static += dt[i] & fixed;
    }
    let (mut turns, mut small, mut turn_n, mut turn_flat) = (0i32, 0i32, 0i32, 0i32);
    let (mut turn_steps, mut smooth, mut spinning) = (0i32, 0i32, 0i32);
    for i in 0..m {
        let size = dyaw[i].abs();
        let rate = size / dt[i] as f32;
        let turned = mask(size > 0.1);
        let turning = mask(rate > 1.0);
        // mouse turns change speed from tick to tick, a programmed turn does not
        let step = mask(rate > 0.5) & mask(before[i] * dyaw[i] > 0.0);
        spinning += dt[i] & mask(rate > 10.0);
        turns -= turned;
        small -= turned & mask(size < 0.8);
        turn_n -= turning;
        turn_flat -= turning & mask(dpitch[i].abs() < 0.1);
        turn_steps -= step;
        smooth -= step & mask((dyaw[i] - before[i]).abs() < 0.1 * size + 0.4);
    }
    add!(c, steps, m as f32);
    add!(c, step1, step1 as f32);
    add!(c, batched, batched as f32);
    add!(c, ground, grounded as f32);
    add!(c, p0, p0 as f32);
    add!(c, pitch_extreme, extreme as f32);
    add!(c, moving, moving as f32);
    add!(c, p0_moving, p0_moving as f32);
    add!(c, view_static_moving, static_moving as f32);
    add!(c, still, still as f32);
    add!(c, still_view_static, still_static as f32);
    add!(c, view_static, view_static as f32);
    add!(c, yaw_nonzero, turns as f32);
    add!(c, small_moves, small as f32);
    add!(c, turn_n, turn_n as f32);
    add!(c, turn_pitch_flat, turn_flat as f32);
    add!(c, turn_steps, turn_steps as f32);
    add!(c, smooth_steps, smooth as f32);
    spinning
}

/// Time spent walking faster than 150 HU/s on the ground, and how long the angle between the walking direction and the
/// view was below 3, 10, 25 and above 90 degrees.
#[inline(always)]
fn heading_counters(s: &[Sample], work: &mut Work, c: &mut Counters) {
    const TANGENTS: [f32; 3] = [0.052_407_78, 0.176_326_98, 0.466_307_66];
    let mut ticks = [0i32; 5];
    let (mut yaw, mut cos, mut sin) = (f32::NAN, 0.0f32, 0.0f32);
    for i in 1..s.len() {
        if !(work.speed[i] > 150.0 && s[i].ground) {
            continue;
        }
        if s[i].yaw != yaw {
            yaw = s[i].yaw;
            (cos, sin) = work.directions.get(yaw, direction);
        }
        let dt = work.dt[i];
        let (x, y) = (work.back_x[i], work.back_y[i]);
        let along = x * cos + y * sin;
        let across = (y * cos - x * sin).abs();
        let sides = TANGENTS.map(|tangent| along * tangent - across);
        // Both ways of computing the angle are exact to some 1e-6 radians
        let margin = 1e-5 * (x.abs() + y.abs());
        let clear = sides.iter().fold(along.abs() > margin, |clear, side| clear & (side.abs() > margin));
        let hits = if clear {
            [sides[0] > 0.0, sides[1] > 0.0, sides[2] > 0.0, along < 0.0]
        } else {
            let rel = wrap(work.heading(i) - yaw).abs();
            [rel < 3.0, rel < 10.0, rel < 25.0, rel > 90.0]
        };
        ticks[0] += dt;
        for (ticks, hit) in ticks[1..].iter_mut().zip(hits) {
            *ticks += dt & -i32::from(hit);
        }
    }
    add!(c, head_n, ticks[0] as f32);
    add!(c, head_3, ticks[1] as f32);
    add!(c, head_10, ticks[2] as f32);
    add!(c, head_25, ticks[3] as f32);
    add!(c, head_90, ticks[4] as f32);
}

/// View counters that add up f32 values in the order of the samples.
#[inline(always)]
fn travel_sums(work: &Work, n: usize, c: &mut Counters) {
    let (dt, dyaw, dpitch) = (&work.dt[..n], &work.dyaw[..n], &work.dpitch[..n]);
    let (pitch, speed, step) = (&work.pitch[..n], &work.speed[..n], &work.step[..n]);
    let when = |condition: bool, value: f32| if condition { value } else { 0.0 };
    let mut sums = [0.0f32; 8];
    for i in 1..n {
        let ticks = dt[i] as f32;
        let size = dyaw[i].abs();
        let turn = when(size / ticks > 1.0, size);
        let values = [
            step[i],
            pitch[i] * ticks,
            pitch[i] * pitch[i] * ticks,
            size,
            when(speed[i] > 80.0, size),
            turn,
            when(dpitch[i].abs() < 0.1, turn),
            when(pitch[i].abs() < 0.75, turn),
        ];
        for k in 0..8 {
            sums[k] += values[k];
        }
    }
    add!(c, dist, sums[0]);
    add!(c, pitch_sum, sums[1]);
    add!(c, pitch_sq, sums[2]);
    add!(c, yaw_travel, sums[3]);
    add!(c, yaw_travel_moving, sums[4]);
    add!(c, turn_travel, sums[5]);
    add!(c, turn_travel_pitch_flat, sums[6]);
    add!(c, turn_travel_p0, sums[7]);
}

/// Eased turns: every step is the same fraction of the remaining angle. Every step of `first + 1..=last` goes on in the
/// direction of the one before and isn't faster, the ones around them don't.
fn eased_turns(work: &Work, first: usize, last: usize, c: &mut Counters) {
    let mut start: Option<usize> = None;
    for i in first..=last + 1 {
        if start.is_some() && i <= last {
            continue;
        }
        if let Some(steps) = start.take().map(|start| &work.dyaw[start..i]).filter(|steps| steps.len() >= 4) {
            let travel: f32 = steps.iter().map(|d| d.abs()).sum();
            if travel >= 8.0 {
                add!(c, ease_candidates_travel, travel);
                if let Some(r) = geometric_ratio(steps) {
                    let r = r.powf(1.0 / work.dt[i - 1] as f32);
                    add!(c, ease_n, 1.0);
                    add!(c, ease_travel, travel);
                    add!(c, ease_ratio_sum, r);
                    add!(c, ease_ratio_sq, r * r);
                }
            }
        }
        if i <= last && work.dyaw[i].abs() >= 1.5 {
            start = Some(i);
        }
    }
}

/// Counters of runs: a frozen view, turns in one direction that get slower, changes of the turning direction.
#[inline(always)]
fn run_counters(s: &[Sample], work: &mut Work, c: &mut Counters) {
    const MIN_FROZEN: i32 = 66;
    let n = s.len();
    let Work { dt, dyaw, dpitch, speed, easing, ease_ends, turns, .. } = &mut *work;
    let (dt, dyaw, dpitch) = (&dt[..n], &dyaw[..n], &dpitch[..n]);
    let mask = |condition: bool| -i32::from(condition);
    easing.clear();
    easing.resize(n, 0);
    for i in 1..n {
        let (last, dy) = (dyaw[i - 1], dyaw[i]);
        easing[i] = mask(last * dy > 0.0) & mask(dy.abs() <= last.abs() + 0.2) & mask(dt[i] == dt[i - 1]);
    }
    turns.clear();
    turns.resize(n, 0.0);
    let mut turn_count = 0;
    let (mut frozen, mut longest, mut eased) = (0i32, 0i32, 0i32);
    ease_ends.clear();
    for i in 1..n {
        let size = dyaw[i].abs();
        turns[turn_count] = dyaw[i];
        turn_count += usize::from(size > 0.1);
        frozen = (frozen + dt[i]) & mask(size < 0.1) & mask(dpitch[i].abs() < 0.1);
        longest = longest.max(frozen);
        eased = (eased + 1) & easing[i];
        // four steps
        if eased == 3 {
            ease_ends.push(i);
        }
    }
    let (mut reversals, mut jitter) = (0i32, 0i32);
    for pair in turns[..turn_count].windows(2) {
        let reversed = mask(pair[1] * pair[0] < 0.0);
        reversals -= reversed;
        jitter -= reversed & mask(pair[1].abs() > 20.0) & mask(pair[0].abs() > 20.0);
    }
    add!(c, yaw_reversal, reversals as f32);
    add!(c, jitter, jitter as f32);

    if longest >= MIN_FROZEN {
        let mut run = (0i32, false);
        for i in 1..=n {
            if i < n && dyaw[i].abs() < 0.1 && dpitch[i].abs() < 0.1 {
                run.0 += dt[i];
                run.1 |= speed[i] > 80.0 || !s[i].ground;
                continue;
            }
            if run.0 >= MIN_FROZEN {
                add!(c, frozen_long, run.0 as f32);
                if run.1 {
                    add!(c, frozen_long_active, run.0 as f32);
                }
            }
            run = (0, false);
        }
    }
    for k in 0..work.ease_ends.len() {
        let i = work.ease_ends[k];
        let last = (i..n).take_while(|&i| work.easing[i] != 0).last().unwrap_or(i);
        eased_turns(work, i - 3, last, c);
    }
}

/// Time spent spinning faster than 10 degrees per tick in one direction.
fn spin_counter(work: &Work, n: usize, c: &mut Counters) {
    let mut run = (0i32, 0.0f32);
    for i in 1..=n {
        if i < n {
            let rate = work.dyaw[i] / work.dt[i] as f32;
            if rate.abs() > 10.0 && rate * run.1 >= 0.0 {
                run = (run.0 + work.dt[i], rate);
                continue;
            }
        }
        if run.0 >= MIN_SPIN {
            add!(c, spin, run.0 as f32);
        }
        run = (0, 0.0);
    }
}

/// A one-tick pause between batches. Count how often both axes hold exactly still
/// through that update, then change together on the next one.
fn cadence_counters(work: &Work, c: &mut Counters) {
    if c[C::batched as usize] == 0.0 || c[C::step1 as usize] == 0.0 {
        return;
    }
    for (start, gaps) in work.dt.windows(6).enumerate() {
        if gaps != [4, 4, 1, 5, 4, 4] {
            continue;
        }
        add!(c, cadence, 1.0);
        let hold = start + 2;
        if work.dyaw[hold].abs() < 0.1 && work.dpitch[hold].abs() < 0.1 {
            add!(c, cadence_held, 1.0);
            if work.dyaw[hold + 1].abs() > 1.0 && work.dpitch[hold + 1].abs() > 0.1 {
                add!(c, cadence_turns, 1.0);
            }
        }
    }
}

/// A turn accelerating from near rest at 0.1 degrees/tick². Fit the initial
/// speed from the endpoints, then check every intermediate yaw within about
/// one network bin. Use unwrapped angles and actual simulation time.
fn ramp_counters(work: &Work, c: &mut Counters) {
    let n = work.sim.len();
    let mut i = 0;
    while i + 8 < n {
        let start = i;
        i += 1;
        let first = work.dyaw[i];
        if first.abs() < 0.1 || first.abs() > work.dt[i] as f32 {
            continue;
        }
        let mut end = start + 8;
        while end < n && work.sim[end] - work.sim[start] < 22 {
            end += 1;
        }
        if end == n {
            break;
        }
        let elapsed = (work.sim[end] - work.sim[start]) as f64;
        let direction = first.signum() as f64;
        let yaw = |k: usize| direction * (work.turned[k] - work.turned[start]);
        let speed = yaw(end) / elapsed - 0.05 * elapsed;
        if !(-0.1..=0.8).contains(&speed) {
            continue;
        }
        if (start + 1..end).all(|k| {
            let t = (work.sim[k] - work.sim[start]) as f64;
            (yaw(k) - t * (speed + 0.05 * t)).abs() <= 0.36
        }) {
            add!(c, ramps, 1.0);
            // Count a long sweep only once.
            i = end;
            while i + 1 < n && work.dyaw[i + 1] * first > 0.0 {
                i += 1;
            }
        }
    }
}

#[inline(always)]
fn view_counters(s: &[Sample], work: &mut Work, c: &mut Counters) {
    let n = s.len();
    constant_turns(s, work, c);
    if view_sums(work, n, c) >= MIN_SPIN {
        spin_counter(work, n, c);
    }
    travel_sums(work, n, c);
    cadence_counters(work, c);
    ramp_counters(work, c);
    run_counters(s, work, c);
    heading_counters(s, work, c);
}

/// The player's current maximum speed: the fastest walking around this moment.
fn walking_speed_around(s: &[Sample], speed: &[f32], i: usize) -> f32 {
    (i.saturating_sub(40)..(i + 41).min(s.len()))
        .step_by(2)
        .filter(|&k| s[k].ground && speed[k] < 560.0)
        .map(|k| speed[k])
        .fold(0.0, |best, v| if v > best { v } else { best })
}

/// Best free world direction for the stretch: (rms, angle). Tried every 15 degrees, then refined. `guess` is a direction
/// that should be close. The result is only exact when its rms is below `useful`.
#[inline(always)]
fn best_world_direction(s: &[Sample], start: &Start, st: &Stretch, work: &mut Work, guess: f32, useful: f32) -> (f32, f32) {
    const COARSE: usize = 24;
    #[inline(always)]
    fn batch<const L: usize>(s: &[Sample], start: &Start, st: &Stretch, work: &mut Work, angles: &[f32; L], limit: f32) -> [f32; L] {
        let mut wish = [[0.0; L]; 2];
        for l in 0..L {
            (wish[0][l], wish[1][l]) = work.directions.get(angles[l], direction);
        }
        simulate_world(st, &wish, limit).unwrap_or_else(|| angles.map(|a| simulate(s, start, |_| Some(direction(a)))))
    }
    // The directions around the guess give a limit that the others soon exceed
    let first = (guess / 15.0).round() as i32 - 4;
    let index = |l: usize| (first + l as i32).rem_euclid(COARSE as i32) as usize;
    let angles = |from: usize, l: usize| index(from + l) as f32 * 15.0;
    let mut results = [f32::INFINITY; COARSE];
    let mut limit = f32::INFINITY;
    for (l, r) in batch::<8>(s, start, st, work, &std::array::from_fn(|l| angles(0, l)), limit).into_iter().enumerate() {
        results[index(l)] = r;
        limit = limit.min(r);
    }
    for (l, r) in batch::<16>(s, start, st, work, &std::array::from_fn(|l| angles(8, l)), limit).into_iter().enumerate() {
        results[index(8 + l)] = r;
    }
    let (mut rms, mut angle) = (f32::MAX, 0.0f32);
    for (k, r) in results.into_iter().enumerate() {
        if r < rms {
            (rms, angle) = (r, k as f32 * 15.0);
        }
    }
    // Two refinement steps at a time: the second one from every place where the first one can end up
    for ([near, nearer], limit) in [([7.5, 3.75], f32::INFINITY), ([1.9, 1.0], useful)] {
        let centers = [angle, angle - near, angle + near];
        let angles = [
            centers[1],
            centers[2],
            centers[0] - nearer,
            centers[0] + nearer,
            centers[1] - nearer,
            centers[1] + nearer,
            centers[2] - nearer,
            centers[2] + nearer,
        ];
        let results = batch(s, start, st, work, &angles, rms.min(limit));
        let mut center = 0;
        for l in 0..2 {
            if results[l] < rms {
                (rms, angle) = (results[l], angles[l]);
                center = l + 1;
            }
        }
        for l in 2 + center * 2..4 + center * 2 {
            if results[l] < rms {
                (rms, angle) = (results[l], angles[l]);
            }
        }
    }
    (rms, angle)
}

/// All samples lie less than 0.3 units beside the line from the first to the last one, which is `(x, y)` away.
fn on_line(s: &[Sample], x: f32, y: f32, length: f32) -> bool {
    const LIMIT: f32 = 0.3;
    let (ux, uy) = (x / length, y / length);
    let mut widest = 0.0f32;
    for p in s {
        let distance = ((p.x - s[0].x) * uy - (p.y - s[0].y) * ux).abs();
        widest = if distance > widest { distance } else { widest };
    }
    // The samples are at most some 300 units apart, so the rounding of the directions is worth less than 1e-3
    if (widest - LIMIT).abs() > 1e-3 {
        return widest < LIMIT;
    }
    let (ux, uy) = direction(y.atan2(x).to_degrees());
    s.iter().all(|p| ((p.x - s[0].x) * uy - (p.y - s[0].y) * ux).abs() < LIMIT)
}

/// Explains stretches of `FIT_TICKS` on flat ground with one of the eight movement keys held (relative to the eye
/// yaw of every tick), with no key, or with a free world direction as written by `WalkTo` of a navbot.
#[inline(always)]
fn fit_counters(s: &[Sample], work: &mut Work, c: &mut Counters) {
    let n = s.len();
    let mut last_off: Option<(usize, f32)> = None;
    let mut last_loose: Option<(usize, f32, u32)> = None;
    let mut last_dir: Option<(usize, f32, f32)> = None;
    let mut i = 2;
    while i + 3 < n {
        let from = i;
        let mut to = i;
        while to + 1 < n && work.sim[to] - work.sim[i] < FIT_TICKS && s[to + 1].ground {
            to += 1;
        }
        let ticks = work.sim[to] - work.sim[from];
        let before = if work.dt[i] < 2 { i - 2 } else { i - 1 };
        if !s[i].ground || !s[i - 1].ground || !s[before].ground || ticks < FIT_TICKS || to - from < 2 {
            i = to.max(i + 1);
            continue;
        }
        i = to;
        let (moved_x, moved_y) = (s[to].x - s[from].x, s[to].y - s[from].y);
        if shorter(moved_x, moved_y, 12.0) || s[from].duck != s[to].duck {
            continue;
        }
        // slopes and steps turn and slow down the velocity
        if s[before..=to].windows(2).any(|w| (w[1].z - w[0].z).abs() > 0.3) {
            continue;
        }
        let max_speed = walking_speed_around(s, &work.speed, from);
        if max_speed < 60.0 {
            continue;
        }
        let moved = hypot(moved_x, moved_y);
        let lead = (work.sim[from] - work.sim[before]) as f32;
        let start = Start {
            from,
            to,
            velocity: ((s[from].x - s[before].x) / lead * TICKRATE, (s[from].y - s[before].y) / lead * TICKRATE),
            lead: lead * 0.5,
            max_speed,
        };
        add!(c, fit_n, 1.0);
        if work.speed[to] > 0.97 * max_speed {
            add!(c, fit_full_speed, 1.0);
        }
        let yaw_travel: f32 = work.dyaw[from + 1..=to].iter().map(|d| d.abs()).sum();
        let turning = yaw_travel > 4.0;
        if turning {
            add!(c, fit_turning, 1.0);
        }

        // abrupt changes of the walking direction between two stretches
        let half = (from..to).rev().find(|&k| work.sim[to] - work.sim[k] >= 6).unwrap_or(from);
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
        if moved > 0.9 * max_speed * ticks as f32 / TICKRATE && on_line(&s[from..=to], moved_x, moved_y, moved) {
            add!(c, straight, 1.0);
            add!(c, straight_yaw_travel, yaw_travel);
            if turning {
                add!(c, straight_view_moving, 1.0);
            }
        }

        let mut st = Stretch {
            len: to - from + 1,
            ticks: [0; MAX_STRETCH],
            x: [0.0; MAX_STRETCH],
            y: [0.0; MAX_STRETCH],
            keys: [Keys::default(); MAX_STRETCH],
            velocity: start.velocity,
            lead: start.lead,
            max_speed,
        };
        for (k, p) in s[from..=to].iter().enumerate().take(MAX_STRETCH) {
            st.ticks[k] = work.dt[from + k];
            (st.x[k], st.y[k]) = (p.x, p.y);
            st.keys[k] = *work.keys(p.yaw);
        }
        let by_key = simulate_keys(&st)
            .unwrap_or_else(|| std::array::from_fn(|k| simulate(s, &start, |yaw| Some(direction(yaw + k as f32 * 45.0)))));
        let mut best = (f32::MAX, 0usize);
        for (k, rms) in by_key.into_iter().enumerate() {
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
        if simulate_coasting(&st) < KEY_OK_RMS {
            add!(c, fit_coast, 1.0);
            continue;
        }
        // Too close to a key for any world direction to count
        if best.0 <= KEY_BAD_RMS {
            add!(c, fit_none, 1.0);
            continue;
        }
        let useful = if best.0 > LOOSE_OFF_KEY_RMS { WORLD_OK_RMS.max(LOOSE_WORLD_RMS) } else { WORLD_OK_RMS };
        let guess = s[(from + to) / 2].yaw + best.1 as f32 * 45.0;
        let (rms, angle) = best_world_direction(s, &start, &st, work, guess, useful);
        let dev = off_grid(angle - s[to].yaw).min(off_grid(angle - s[from].yaw));
        // sliding along a wall with a key held moves at the key direction's projection on the wall
        let wall = (work.speed[to] - work.speed[from]).abs() < 0.03 * max_speed
            && work.speed[to] < (1.0 - 0.5 * (1.0 - dev.to_radians().cos())) * max_speed;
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
        if rms >= WORLD_OK_RMS || dev <= OFFGRID_MIN_DEG {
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
/// Two repeatable turn patterns poorly represented in the original labels.
/// A timing pattern by itself or a single smooth turn is not enough.
#[derive(Clone, Copy)]
enum TurnPattern {
    Batched,
    Accelerating,
}

impl TurnPattern {
    fn score(total: &Counters, windows: &[&mut WindowRecord]) -> Option<(Self, f32)> {
        let v = |k: C| total[k as usize];
        let pattern = if v(C::cadence) >= 60.0
            && v(C::cadence) >= 0.075 * v(C::steps)
            && v(C::cadence_held) >= 0.99 * v(C::cadence)
            && v(C::cadence_turns) >= 0.25 * v(C::cadence)
            && v(C::turn_n) >= 60.0
            && v(C::turn_pitch_flat) <= 0.18 * v(C::turn_n)
        {
            Self::Batched
        // A controller can explain both accelerating turns and free walking.
        // Also require frequent jumps against geometry and long view freezes.
        } else if v(C::ramps) >= 10.0
            && v(C::ramps) >= v(C::obs) / WINDOW_TICKS
            && v(C::fit_loose_off) >= 10.0
            && v(C::fit_loose_off) >= 0.06 * v(C::fit_n)
            && v(C::frozen_long_active) >= 0.2 * v(C::obs)
            && v(C::jump_blocked) >= 5.0
            && 3.0 * v(C::jump_blocked) >= v(C::jumps)
            && windows.iter().filter(|w| w.counters[C::jump_blocked as usize] > 0.0).count() >= 2
        {
            Self::Accelerating
        } else {
            return None;
        };
        // Coverage, discounted by two windows for short sightings. This is
        // a review score, not a probability from the trained model.
        let support = windows.iter().filter(|w| pattern.hits(&w.counters) > 0.0).count();
        (support >= 3).then_some((pattern, support as f32 / (windows.len() as f32 + 2.0)))
    }

    fn hits(self, c: &Counters) -> f32 {
        match self {
            Self::Batched if c[C::cadence_turns as usize] >= 5.0 => c[C::cadence_turns as usize],
            Self::Batched => 0.0,
            Self::Accelerating => c[C::ramps as usize],
        }
    }
}

fn evidence(c: &Counters, pattern: Option<TurnPattern>) -> Vec<String> {
    let v = |k: C| c[k as usize];
    let percent = |a: f32, b: f32| (100.0 * a / b.max(1.0)).round();
    let mut signs = Vec::new();
    match pattern {
        Some(TurnPattern::Batched) => signs.push(format!(
            "{} two-axis turns after a frozen one-tick update in a repeating 4/4/1/5/4/4 tick sequence",
            v(C::cadence_turns)
        )),
        Some(TurnPattern::Accelerating) => {
            signs.push(format!("Turns accelerating at 0.1 degrees per tick squared for at least 22 ticks: {}", v(C::ramps)));
            if v(C::jump_blocked) > 0.0 {
                signs.push(format!("Jumps in place after being stationary: {}", v(C::jump_blocked)));
            }
        }
        None => {}
    }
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

/// All names of a player.
#[derive(Default)]
struct Names {
    trackers: Vec<Tracker>,
    /// The tracker of the last sample
    current: usize,
    /// Some tracker may have an open segment
    open: bool,
}

impl Names {
    #[inline]
    fn current(&mut self, name: &str) -> &mut Tracker {
        if self.trackers.get(self.current).is_none_or(|t| t.name != name) {
            self.current = self.trackers.iter().position(|t| t.name == name).unwrap_or_else(|| {
                self.trackers.push(Tracker { name: name.to_string(), ..Default::default() });
                self.trackers.len() - 1
            });
        }
        &mut self.trackers[self.current]
    }
}

pub struct MlBotBehavior {
    params: Parameters,
    players: PerPlayer<Names>,
    /// SteamIDs by pid
    sids: Vec<u64>,
    work: Work,
    recorder: Option<u64>,
    pub windows: Vec<WindowRecord>,
}

impl MlBotBehavior {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_score".to_string(), Parameter::Float(0.6)),
                ("min_observed_ticks".to_string(), Parameter::Int(600)),
                ("max_detections".to_string(), Parameter::Int(5)),
            ]),
            players: PerPlayer::default(),
            sids: Vec::new(),
            work: Work::default(),
            recorder: None,
            windows: Vec::new(),
        }
    }

    pub fn recorder(&self) -> Option<u64> {
        self.recorder
    }

    /// Movement that is not explained by walking on the player's own keys.
    #[inline]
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
    fn needs_command_queues(&self) -> bool {
        false // Only networked player state is sampled.
    }

    fn algorithm_name(&self) -> &str {
        ALGORITHM_NAME
    }

    fn tooltip(&self) -> &'static str {
        "Looks for bot movement, including repeated paths, timed jumps, unusual walking directions, frozen views and precisely timed or accelerating turns. Scores the whole demo separately for each name and marks moments to review."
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
        if self.sids.len() != state.fast.sids.len() {
            self.sids.clone_from(&state.fast.sids);
        }
        let tick = u32::from(state.tick);
        for (p, fast) in state.fast_players() {
            if fast.pid == NO_PID || fast.sid == 0 {
                continue;
            }
            let names = self.players.entry(fast.pid);
            if !p.in_pvs || p.state != PlayerState::Alive || Self::skipped(p) {
                if names.open {
                    names.open = false;
                    for t in &mut names.trackers {
                        t.flush(fast.sid, &mut self.work);
                    }
                }
                continue;
            }
            let sim = state.fast_sim_tick(p, fast);
            let t = names.current(p.info.as_ref().map_or("", |i| i.name.as_str()));
            if t.last_sim == Some(sim) {
                continue;
            }
            t.last_sim = Some(sim);
            t.push(
                fast.sid,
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
                &mut self.work,
            );
            names.open = true;
        }
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let mut players: Vec<(u64, Vec<Tracker>)> = self
            .players
            .iter_mut()
            .filter(|(_, names)| !names.trackers.is_empty())
            .map(|(pid, names)| (self.sids.get(usize::from(pid)).copied().unwrap_or(0), std::mem::take(&mut names.trackers)))
            .collect();
        self.players.clear();
        players.sort_unstable_by_key(|p| p.0);
        let min_score: f32 = get_parameter_value(&self.params, "min_score");
        let min_ticks: i32 = get_parameter_value(&self.params, "min_observed_ticks");
        let max_detections: i32 = get_parameter_value(&self.params, "max_detections");
        let mut detections = Vec::new();
        for (sid, mut names) in players {
            for t in &mut names {
                t.flush(sid, &mut self.work);
                t.close_window();
            }
            if let Some(m) = model() {
                for mut kept in parts(&mut names, min_ticks as f32) {
                    let total = sum(&kept);
                    let observed = total[C::obs as usize];
                    if observed < min_ticks as f32 {
                        continue;
                    }
                    let model_score = m.player.probability(&features_of(&total));
                    let pattern = TurnPattern::score(&total, &kept).filter(|(_, score)| *score > model_score);
                    let score = pattern.map_or(model_score, |(_, score)| score);
                    if score < min_score {
                        continue;
                    }
                    let pattern = pattern.map(|(p, _)| p);
                    if let Some(p) = pattern {
                        kept.retain(|w| p.hits(&w.counters) > 0.0);
                    }
                    for w in kept.iter_mut() {
                        w.score = m.window.probability(&features_of(&w.counters));
                    }
                    // For a controller-like turn, show the blocked jumps first.
                    let rank = |w: &WindowRecord| match pattern {
                        Some(p @ TurnPattern::Accelerating) => (w.counters[C::jump_blocked as usize] as u32, p.hits(&w.counters) as u32),
                        Some(p) => (0, p.hits(&w.counters) as u32),
                        None => (0, 0),
                    };
                    kept.sort_by(|a, b| rank(b).cmp(&rank(a)).then(b.score.total_cmp(&a.score)).then(a.start_tick.cmp(&b.start_tick)));
                    kept.truncate(max_detections.max(1) as usize);
                    kept.sort_by_key(|w| w.start_tick);
                    let overall = evidence(&total, pattern);
                    for w in kept {
                        detections.push(Detection {
                            tick: w.start_tick,
                            algorithm: ALGORITHM_NAME.to_string(),
                            player: sid,
                            data: json!({
                                "player_score": score,
                                "model_score": model_score,
                                "window_score": w.score,
                                "start_tick": w.start_tick,
                                "end_tick": w.end_tick,
                                "name": w.name,
                                "observed_seconds": (observed / TICKRATE).round(),
                                "signs": evidence(&w.counters, pattern),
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
        let mut work = Work::default();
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
            let (x, y) = ((x * 8.0).round() / 8.0, (y * 8.0).round() / 8.0);
            t.push(1, Sample { sim, tick, x, y, z: 0.0, yaw, pitch: 3.5, ground: true, duck: false }, &mut work);
        }
        t.flush(1, &mut work);
        t.close_window();
        t.windows[0].counters
    }

    #[test]
    fn model_matches_features() {
        assert!(model().is_some());
    }

    fn turn_samples(steps: &[i32], mut angles: impl FnMut(i32, i32) -> (f32, f32)) -> Counters {
        let mut sim = 0;
        let samples: Vec<_> = steps.iter().map(|&dt| {
            sim += dt;
            let (yaw, pitch) = angles(sim, dt);
            let bin = 360.0 / 1023.0;
            Sample {
                sim: sim as i64, tick: sim as u32, x: 0.0, y: 0.0, z: 0.0,
                yaw: wrap((yaw / bin).round() * bin), pitch, ground: true, duck: false,
            }
        }).collect();
        let mut work = Work::default();
        work.load(&samples);
        let mut c = [0.0; N];
        view_counters(&samples, &mut work, &mut c);
        c[C::obs as usize] = sim as f32;
        c
    }

    fn repeated_score(counters: Counters, copies: usize) -> Option<(TurnPattern, f32)> {
        let window = WindowRecord { start_tick: 0, end_tick: 0, name: String::new(), player: 1, counters, score: f32::NAN };
        let mut windows = vec![window; copies];
        let kept: Vec<_> = windows.iter_mut().collect();
        TurnPattern::score(&sum(&kept), &kept)
    }

    #[test]
    fn batches_require_repeated_holds_and_two_axis_turns() {
        let steps = [4, 4, 1, 5, 4, 4].repeat(45);
        let simulate = |hold: bool, both: bool| {
            let mut turns = 0;
            turn_samples(&steps, |_, dt| {
                if !hold || dt != 1 {
                    turns += 1;
                }
                (turns as f32 * 7.0, if both { (turns % 2) as f32 } else { 0.0 })
            })
        };
        let c = simulate(true, true);
        assert_eq!(c[C::cadence_turns as usize], 44.0);
        assert!(matches!(repeated_score(c, 3), Some((TurnPattern::Batched, score)) if score == 0.6));
        assert!(repeated_score(c, 2).is_none());
        assert!(repeated_score(simulate(false, true), 10).is_none());
        assert!(repeated_score(simulate(true, false), 10).is_none());
    }

    #[test]
    fn acceleration_requires_a_precise_curve_and_independent_walking_evidence() {
        for direction in [-1.0, 1.0] {
            let curve = |accel: f32| turn_samples(&[2, 3].repeat(20), |sim, _| {
                let t = (sim - 2) as f32;
                (direction * (175.0 + 0.3 * t + 0.5 * accel * t * t), 2.0)
            });
            let mut c = curve(0.1);
            assert_eq!(c[C::ramps as usize], 1.0);
            assert_eq!(curve(0.0)[C::ramps as usize], 0.0);
            assert_eq!(curve(0.08)[C::ramps as usize], 0.0);
            assert!(repeated_score(c, 12).is_none());
            c[C::fit_n as usize] = 10.0;
            c[C::fit_loose_off as usize] = 1.0;
            assert!(repeated_score(c, 12).is_none());
            c[C::frozen_long_active as usize] = 30.0;
            assert!(repeated_score(c, 12).is_none());
            c[C::jumps as usize] = 2.0;
            c[C::jump_blocked as usize] = 1.0;
            assert!(matches!(repeated_score(c, 12), Some((TurnPattern::Accelerating, _))));
        }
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

    fn random(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }

    /// The C runtime's `hypot` stays within the steps that `near_middle` allows for.
    #[test]
    fn hypot_is_exact() {
        let mut seed = 0x9E37_79B9_7F4A_7C15;
        for round in 0..3_000_000 {
            let scale = [1.0, 900.0, 1e-3, 30000.0][round % 4];
            let (x, y) = (random(&mut seed) * scale, random(&mut seed) * if round % 8 < 4 { scale } else { 0.01 * scale });
            let steps = (f64::from(x).hypot(f64::from(y)).to_bits() as i64 - hypot_f64(x, y).to_bits() as i64).abs();
            assert!(steps <= 3, "{x} {y}: {steps} steps");
            assert_eq!(x.hypot(y).to_bits(), hypot(x, y).to_bits(), "{x} {y}");
            for limit in [x.hypot(y), x.hypot(y).next_up(), x.hypot(y).next_down()] {
                assert_eq!(x.hypot(y) < limit, shorter(x, y, limit));
                assert_eq!(x.hypot(y) > limit, longer(x, y, limit));
            }
        }
    }

    /// Eight directions at once give the same f32 as one after the other.
    #[test]
    fn lanes_match_the_plain_simulation() {
        let mut seed = 0x1234_5678_9ABC_DEF1;
        let mut compared = 0;
        for round in 0..4000 {
            let max_speed = [80.0, 230.0, 300.0, 400.0][round % 4];
            let mut sim = 0;
            let s: Vec<Sample> = (0..9)
                .map(|i| {
                    let dt = 1 + (random(&mut seed) + 0.5 > 0.7) as i64;
                    sim += dt;
                    let (x, y) = (i as f32 * 4.0 * random(&mut seed), i as f32 * 5.0 * random(&mut seed));
                    Sample { sim, tick: 0, x, y, z: 0.0, yaw: random(&mut seed) * 360.0, pitch: 0.0, ground: true, duck: false }
                })
                .collect();
            let velocity = (random(&mut seed) * 2.0 * max_speed, random(&mut seed) * 2.0 * max_speed);
            let start = Start { from: 0, to: 8, velocity, lead: [0.5, 1.0, 1.5, 4.5][round / 4 % 4], max_speed };
            let mut st = Stretch {
                len: 9,
                ticks: [0; MAX_STRETCH],
                x: [0.0; MAX_STRETCH],
                y: [0.0; MAX_STRETCH],
                keys: [Keys::default(); MAX_STRETCH],
                velocity,
                lead: start.lead,
                max_speed,
            };
            for (k, p) in s.iter().enumerate() {
                st.ticks[k] = if k == 0 { 0 } else { (p.sim - s[k - 1].sim) as i32 };
                (st.x[k], st.y[k], st.keys[k]) = (p.x, p.y, key_directions(p.yaw));
            }
            let world = key_directions(17.0);
            let world = [world.x, world.y];
            for (wish, lanes) in [(None, simulate_keys(&st)), (Some(17.0), simulate_world(&st, &world, f32::INFINITY))] {
                let Some(lanes) = lanes else { continue };
                for (k, lane) in lanes.into_iter().enumerate() {
                    let plain = simulate(&s, &start, |yaw| Some(direction(wish.unwrap_or(yaw) + k as f32 * 45.0)));
                    assert_eq!(plain.to_bits(), lane.to_bits(), "round {round} lane {k}: {plain} {lane}");
                    compared += 1;
                }
            }
            assert_eq!(simulate(&s, &start, |_| None).to_bits(), simulate_coasting(&st).to_bits());
        }
        assert!(compared > 60_000, "{compared}");
    }
}
