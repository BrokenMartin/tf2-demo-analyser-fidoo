// Detection of flame thrower aimbot (pyro) in POV demos.
//
// Amalgam and RijiN treat the flame thrower as a projectile weapon: the target is extrapolated by the
// flame travel time and the aim angle is written into the usercmd on every tick the aimbot has a
// target, not only on attack ticks. In silent mode the angles are not applied to the local view, but
// they "show up anyways" in the networked eye angles (Amalgam comment). The networked view then
// switches between the cheater's real view and the aim angles whenever the aimbot acquires or loses
// its target, which produces sharp corners: two consecutive large view steps in opposite directions.
// A hand has to slow down to reverse, so a legit pyro reverses at a few degrees per tick, while the
// switch between the two streams happens within one tick.
//
// Every detection is a corner: two consecutive view steps whose directions differ by at least
// `min_turn` degrees, while the pyro holds a flame thrower, an enemy is within flame range in front
// of it and at most `max_enemies_in_range` enemies are around (spinning in a group is legit).
// Speeds are degrees per simulated tick, so choked usercmds (lag) don't look faster than they are.
// Signatures (see docs/pyro_aimbot.md):
// - corner:      both steps at least `min_speed` °/tick (`min_anchored_speed` if one of the three
//                samples is on the target, aimed at directly or at the flame lead point), the view
//                returns within `fast_max_return`, and the pyro dealt flame damage around it.
// - oscillation: the neighbouring sample is a corner too (aim, real, aim, ...), a sample is on the
//                target and the view returns close to where it was. No flame damage needed.
//
// Eye angles of other players are networked with ~0.35° precision and only change when the player's
// simulation time advances, so all checks run on simtime samples.

use std::collections::{HashMap, VecDeque};

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::{GameEventMessage, Message};
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{wrap_360, PerPlayer, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};

const SAMPLE_HISTORY: usize = 8;
const POSITION_HISTORY: usize = 48;
/// Ring buffer size for `POSITION_HISTORY` records
const POSITION_RING: usize = 64;
const HURT_HISTORY: usize = 64;
const TELEPORT_DIST_SQ: f32 = 256.0 * 256.0;
const FL_DUCKING: u32 = 1 << 1;
/// `TF_WEAPON_FLAMETHROWER` in player_hurt events
const WEAPON_ID_FLAMETHROWER: u16 = 25;
const TICKS_PER_SECOND: f32 = 66.67;
/// Flame particle speed (Amalgam's projectile model of the flame thrower)
const FLAME_SPEED: f32 = 1000.0;
/// Flames are spawned this far in front of the eye
const FLAME_START: f32 = 40.0;
const VELOCITY_TICKS: i64 = 6;
const BODY_BOTTOM: f32 = 5.0;
const BODY_TOP_STANDING: f32 = 80.0;
const BODY_TOP_DUCKING: f32 = 60.0;

#[derive(Clone, Copy, Debug)]
struct Sample {
    tick: u32,
    sim_tick: i64,
    yaw: f32,
    pitch: f32,
    eye: Vector,
    /// Holds a flame thrower and is not taunting / spawning. The other values are only filled in for players with a
    /// flame thrower.
    flame: bool,
    /// Square of an upper limit for the length of the step from the sample before, 0 when one of them isn't `flame`
    step_square: f32,
}

const NO_SAMPLE: Sample = Sample {
    tick: 0,
    sim_tick: 0,
    yaw: 0.0,
    pitch: 0.0,
    eye: Vector { x: 0.0, y: 0.0, z: 0.0 },
    flame: false,
    step_square: 0.0,
};

#[derive(Clone, Copy)]
struct PositionRecord {
    tick: u32,
    position: Vector,
    team: u8,
    ducking: bool,
}

/// Corner waiting for the flame hits around it.
struct PendingCorner {
    corner_tick: u32,
    data: serde_json::Value,
}

struct PlayerData {
    /// The last `SAMPLE_HISTORY` of `sample_count` samples, number n at index n % `SAMPLE_HISTORY`. They start again
    /// when the player holds another weapon.
    samples: [Sample; SAMPLE_HISTORY],
    sample_count: usize,
    last_sample_tick: Option<u32>,
    /// The last `POSITION_HISTORY` of `position_count` records, number n at index n % `POSITION_RING`
    positions: Box<[PositionRecord; POSITION_RING]>,
    position_count: usize,
    /// The newest one of `positions`
    last_position: PositionRecord,
    last_sim_tick: Option<i64>,
    last_seen_tick: u32,
    last_detection: Option<u32>,
    pending: VecDeque<PendingCorner>,
}

impl Default for PlayerData {
    fn default() -> Self {
        let none = PositionRecord { tick: 0, position: Vector { x: 0.0, y: 0.0, z: 0.0 }, team: 0, ducking: false };
        PlayerData {
            samples: [NO_SAMPLE; SAMPLE_HISTORY],
            sample_count: 0,
            last_sample_tick: None,
            positions: Box::new([none; POSITION_RING]),
            position_count: 0,
            last_position: none,
            last_sim_tick: None,
            last_seen_tick: 0,
            last_detection: None,
            pending: VecDeque::new(),
        }
    }
}

impl PlayerData {
    #[inline(always)]
    fn reset(&mut self) {
        self.sample_count = 0;
        self.last_sample_tick = None;
        self.position_count = 0;
        self.last_sim_tick = None;
    }

    /// The newest sample is 0, the one before it 1 and so on.
    #[inline(always)]
    fn sample(&self, age: usize) -> &Sample {
        &self.samples[self.sample_count.wrapping_sub(1 + age) % SAMPLE_HISTORY]
    }

    #[inline(always)]
    fn add_sample(&mut self, sample: Sample) {
        self.samples[self.sample_count % SAMPLE_HISTORY] = sample;
        self.sample_count += 1;
    }

    /// The newest record is 0, the one before it 1 and so on.
    #[inline(always)]
    fn record(&self, age: usize) -> &PositionRecord {
        &self.positions[self.position_count.wrapping_sub(1 + age) % POSITION_RING]
    }

    #[inline(always)]
    fn last_record(&self) -> Option<&PositionRecord> {
        (self.position_count > 0).then_some(&self.last_position)
    }

    /// Position of the player at `tick`, linearly interpolated between records.
    fn position_at(&self, tick: i64) -> Option<PositionRecord> {
        let count = self.position_count.min(POSITION_HISTORY);
        if i64::from(self.last_record()?.tick) < tick {
            return None;
        }
        let mut age = 0;
        while age + 1 < count && i64::from(self.record(age + 1).tick) >= tick {
            age += 1;
        }
        let newer = *self.record(age);
        if i64::from(newer.tick) == tick {
            return Some(newer);
        }
        if age + 1 == count {
            return None;
        }
        let older = self.record(age + 1);
        let span = newer.tick.saturating_sub(older.tick);
        if span == 0 || span > 8 {
            return None;
        }
        let f = (tick - older.tick as i64) as f32 / span as f32;
        Some(PositionRecord {
            tick: tick as u32,
            position: Vector {
                x: older.position.x + (newer.position.x - older.position.x) * f,
                y: older.position.y + (newer.position.y - older.position.y) * f,
                z: older.position.z + (newer.position.z - older.position.z) * f,
            },
            team: newer.team,
            ducking: newer.ducking,
        })
    }
}

#[derive(Default)]
pub struct PyroAimbot {
    params: Parameters,
    settings: Option<Settings>,
    players: PerPlayer<PlayerData>,
    /// Ticks of the flame thrower damage dealt per attacker
    flame_hits: PerPlayer<VecDeque<u32>>,
    /// Index of the player with each pid this tick
    chosen: Vec<u16>,
    /// Players whose newest sample may complete a corner
    updated: Vec<u16>,
    /// Corners in `PlayerData::pending` of all players
    pending: usize,
    /// Whether a server class is the flame thrower, as far as known
    flame_classes: Vec<Option<bool>>,
}

fn view_dir(yaw: f32, pitch: f32) -> (f32, f32, f32) {
    let (y, p) = (yaw.to_radians(), pitch.to_radians());
    (p.cos() * y.cos(), p.cos() * y.sin(), -p.sin())
}

fn angle_between(a: (f32, f32, f32), b: (f32, f32, f32)) -> f32 {
    let la = (a.0 * a.0 + a.1 * a.1 + a.2 * a.2).sqrt();
    let lb = (b.0 * b.0 + b.1 * b.1 + b.2 * b.2).sqrt();
    if la < 1e-6 || lb < 1e-6 {
        return 180.0;
    }
    let cross = (a.1 * b.2 - a.2 * b.1, a.2 * b.0 - a.0 * b.2, a.0 * b.1 - a.1 * b.0);
    let c = (cross.0 * cross.0 + cross.1 * cross.1 + cross.2 * cross.2).sqrt();
    let d = a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
    c.atan2(d).to_degrees()
}

fn view_step(a: &Sample, b: &Sample) -> f32 {
    angle_between(view_dir(a.yaw, a.pitch), view_dir(b.yaw, b.pitch))
}

#[inline(always)]
fn wrap(a: f32) -> f32 {
    wrap_360(a + 180.0) - 180.0
}

fn eye_position(player: &Player) -> Vector {
    let height = if player.flags & FL_DUCKING != 0 { 45.0 } else { 68.0 };
    Vector { x: player.position.x, y: player.position.y, z: player.position.z + height }
}

/// Angular error between the view ray and the closest point of the target's body column.
fn column_error(eye: Vector, yaw: f32, pitch: f32, target: Vector, top: f32) -> f32 {
    let dir = view_dir(yaw, pitch);
    let dx = target.x - eye.x;
    let dy = target.y - eye.y;
    let horizontal = dx.hypot(dy);
    let dir_h = dir.0.hypot(dir.1);
    if horizontal < 16.0 || dir_h < 1e-4 {
        return 180.0;
    }
    let ray_z = eye.z + dir.2 / dir_h * horizontal;
    let z = ray_z.clamp(target.z + BODY_BOTTOM, target.z + top);
    angle_between(dir, (dx, dy, z - eye.z))
}

/// Smallest aim error of a sample against a target seen `0..=max_lag` ticks ago, aimed at directly
/// (`lead = false`) or at the position extrapolated by the flame travel time (`lead = true`).
fn aim_error(sample: &Sample, target: &PlayerData, max_lag: u32, lead: bool) -> f32 {
    let mut best = 180.0f32;
    for lag in (0..=max_lag as i64).step_by(2) {
        let at = sample.tick as i64 - lag;
        let Some(rec) = target.position_at(at) else { continue };
        let top = if rec.ducking { BODY_TOP_DUCKING } else { BODY_TOP_STANDING };
        let mut aim = rec.position;
        if lead {
            let Some(older) = target.position_at(at - VELOCITY_TICKS) else { continue };
            let span = (rec.tick as i64 - older.tick as i64).max(1) as f32;
            let d = rec.position - sample.eye;
            let flight = ((d.x * d.x + d.y * d.y).sqrt() - FLAME_START).max(0.0) / FLAME_SPEED * TICKS_PER_SECOND;
            aim.x += (rec.position.x - older.position.x) / span * flight;
            aim.y += (rec.position.y - older.position.y) / span * flight;
        }
        best = best.min(column_error(sample.eye, sample.yaw, sample.pitch, aim, top));
    }
    best
}

impl PyroAimbot {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("spawn_grace_ticks".to_string(), Parameter::Int(60)),
                ("max_sample_gap".to_string(), Parameter::Int(3)),
                ("max_simtime_gap".to_string(), Parameter::Int(4)),
                ("min_step".to_string(), Parameter::Float(4.0)),
                ("max_step".to_string(), Parameter::Float(120.0)),
                ("min_speed".to_string(), Parameter::Float(10.0)),
                ("min_anchored_speed".to_string(), Parameter::Float(8.0)),
                ("max_anchor_error".to_string(), Parameter::Float(1.0)),
                ("min_oscillation_speed".to_string(), Parameter::Float(5.0)),
                ("oscillation_max_return".to_string(), Parameter::Float(10.0)),
                ("oscillation_max_return_rel".to_string(), Parameter::Float(0.7)),
                ("max_enemies_in_range".to_string(), Parameter::Int(2)),
                ("fast_max_return".to_string(), Parameter::Float(20.0)),
                ("min_turn".to_string(), Parameter::Float(100.0)),
                ("max_distance".to_string(), Parameter::Float(400.0)),
                ("max_target_angle".to_string(), Parameter::Float(35.0)),
                ("require_hit".to_string(), Parameter::Bool(true)),
                ("hit_window_ticks".to_string(), Parameter::Int(12)),
                ("max_lag_ticks".to_string(), Parameter::Int(16)),
                ("min_detection_spacing".to_string(), Parameter::Int(66)),
            ]),
            ..Default::default()
        }
    }

    /// The player holds a flame thrower.
    #[inline]
    fn has_flame_thrower(classes: &mut Vec<Option<bool>>, state: &CheatAnalyserState, player: &Player) -> bool {
        let Some(entity) = player.active_weapon else { return false };
        let Some(weapon) = state.fast.weapon(entity) else { return false };
        let class = usize::from(weapon.class);
        if let Some(&Some(known)) = classes.get(class) {
            return known;
        }
        let flame = state.weapons.get(&entity).is_some_and(|w| w.class_name == "CTFFlameThrower");
        if weapon.class != u16::MAX {
            if classes.len() <= class {
                classes.resize(class + 1, None);
            }
            classes[class] = Some(flame);
        }
        flame
    }
}

struct Settings {
    enabled: bool,
    spawn_grace: u32,
    max_sample_gap: u32,
    max_simtime_gap: i64,
    min_step: f32,
    max_step: f32,
    min_speed: f32,
    min_anchored_speed: f32,
    max_anchor_error: f32,
    min_oscillation_speed: f32,
    oscillation_max_return: f32,
    oscillation_max_return_rel: f32,
    max_enemies_in_range: usize,
    fast_max_return: f32,
    min_turn: f32,
    max_distance: f32,
    max_target_angle: f32,
    require_hit: bool,
    hit_window: u32,
    max_lag: u32,
    spacing: u32,
}

impl Settings {
    fn from(params: &Parameters) -> Self {
        let i = |n: &str| get_parameter_value::<i32>(params, n).max(0) as u32;
        let f = |n: &str| get_parameter_value::<f32>(params, n);
        Self {
            enabled: get_parameter_value::<bool>(params, "enabled"),
            spawn_grace: i("spawn_grace_ticks"),
            max_sample_gap: i("max_sample_gap").max(1),
            max_simtime_gap: i("max_simtime_gap").max(1) as i64,
            min_step: f("min_step"),
            max_step: f("max_step"),
            min_speed: f("min_speed"),
            min_anchored_speed: f("min_anchored_speed"),
            max_anchor_error: f("max_anchor_error"),
            min_oscillation_speed: f("min_oscillation_speed"),
            oscillation_max_return: f("oscillation_max_return"),
            oscillation_max_return_rel: f("oscillation_max_return_rel"),
            max_enemies_in_range: i("max_enemies_in_range") as usize,
            fast_max_return: f("fast_max_return"),
            min_turn: f("min_turn"),
            max_distance: f("max_distance"),
            max_target_angle: f("max_target_angle"),
            require_hit: get_parameter_value::<bool>(params, "require_hit"),
            hit_window: i("hit_window_ticks"),
            max_lag: i("max_lag_ticks"),
            spacing: i("min_detection_spacing"),
        }
    }
}

/// An enemy that can be aimed at, with its recent position records.
struct Target<'p> {
    sid: u64,
    data: &'p PlayerData,
}

impl PyroAimbot {
    /// Corner shape of X -> Y -> Z: both steps (yaw scaled to arc length) and the turn between them
    /// are large. Returns (step1, step2, turn, speed), speed being the slower step in degrees per
    /// simulated tick (choked usercmds cover several ticks).
    fn corner_shape(cfg: &Settings, x: &Sample, y: &Sample, z: &Sample) -> Option<(f32, f32, f32, f32)> {
        if !(x.flame && y.flame && z.flame) {
            return None;
        }
        for (p, q) in [(x, y), (y, z)] {
            if q.tick.wrapping_sub(p.tick) > cfg.max_sample_gap || !(1..=cfg.max_simtime_gap).contains(&(q.sim_tick - p.sim_tick)) {
                return None;
            }
        }
        let step = |p: &Sample, q: &Sample| {
            let dyaw = wrap(q.yaw - p.yaw);
            (dyaw * ((p.pitch + q.pitch) * 0.5).to_radians().cos(), q.pitch - p.pitch)
        };
        let (v1, v2) = (step(x, y), step(y, z));
        let (m1, m2) = (v1.0.hypot(v1.1), v2.0.hypot(v2.1));
        if m1.min(m2) < cfg.min_step || m1.max(m2) > cfg.max_step {
            return None;
        }
        let turn = ((v1.0 * v2.0 + v1.1 * v2.1) / (m1 * m2)).clamp(-1.0, 1.0).acos().to_degrees();
        if turn < cfg.min_turn {
            return None;
        }
        let speed = (m1 / (y.sim_tick - x.sim_tick) as f32).min(m2 / (z.sim_tick - y.sim_tick) as f32);
        Some((m1, m2, turn, speed))
    }

    /// Sharp corner A -> B -> C over the samples before the newest one (D) while engaging an enemy.
    fn check_corner(cfg: &Settings, player: &PlayerData, targets: &[Target]) -> Option<serde_json::Value> {
        let n = player.sample_count;
        if n < 4 {
            return None;
        }
        let (a, b, c, d) = (player.sample(3), player.sample(2), player.sample(1), player.sample(0));
        let before = (n >= 5).then(|| player.sample(4));
        let (m1, m2, turn, speed) = Self::corner_shape(cfg, a, b, c)?;
        if speed < cfg.min_speed.min(cfg.min_anchored_speed).min(cfg.min_oscillation_speed) {
            return None;
        }
        // Engaged: the closest enemy within flame range in front of the pyro
        let mut engaged: Option<(&Target, f32, f32)> = None;
        let mut in_range = 0;
        for target in targets {
            let Some(rec) = target.data.position_at(b.tick as i64) else { continue };
            let dx = rec.position.x - b.eye.x;
            let dy = rec.position.y - b.eye.y;
            let distance = dx.hypot(dy);
            if distance > cfg.max_distance {
                continue;
            }
            in_range += 1;
            let off = wrap(b.yaw - dy.atan2(dx).to_degrees()).abs();
            if off > cfg.max_target_angle {
                continue;
            }
            if engaged.is_none_or(|e| distance < e.1) {
                engaged = Some((target, distance, off));
            }
        }
        // Spinning around in a group of enemies produces fast corners too
        if in_range > cfg.max_enemies_in_range {
            return None;
        }
        let (target, distance, off) = engaged?;
        let errors = |s: &Sample| {
            (aim_error(s, target.data, cfg.max_lag, false), aim_error(s, target.data, cfg.max_lag, true))
        };
        let (err_a, lead_a) = errors(a);
        let (err_b, lead_b) = errors(b);
        let (err_c, lead_c) = errors(c);
        // One of the samples is on the target (aimed at directly or at the flame lead point)
        let anchor = [err_a, lead_a, err_b, lead_b, err_c, lead_c].into_iter().fold(180.0f32, f32::min);
        let anchored = anchor <= cfg.max_anchor_error;
        let returned = view_step(a, c);
        // Oscillation: the neighbouring sample is a corner too (aim, real, aim, ...), and the view
        // returns close to where it was
        let train = before.is_some_and(|x| Self::corner_shape(cfg, x, a, b).is_some())
            || Self::corner_shape(cfg, b, c, d).is_some();
        let oscillation = train
            && anchored
            && speed >= cfg.min_oscillation_speed
            && (returned <= cfg.oscillation_max_return || returned <= cfg.oscillation_max_return_rel * m1.max(m2));
        // Fast corner: the view comes back close to where it was. A legit swing through a fight
        // reverses only part of the way.
        let fast = (speed >= cfg.min_speed || (anchored && speed >= cfg.min_anchored_speed))
            && returned <= cfg.fast_max_return;
        if !oscillation && !fast {
            return None;
        }
        Some(json!({
            "type": if oscillation { "oscillation" } else { "corner" },
            "tick": b.tick,
            "target": target.sid,
            "step1_deg": m1,
            "step2_deg": m2,
            "turn_deg": turn,
            "speed_deg_per_tick": speed,
            "anchor_error_deg": anchor,
            "return_deg": returned,
            "train": train,
            "distance": distance,
            "target_angle_deg": off,
            "enemies_in_range": in_range,
            "aim_error_deg": [err_a, err_b, err_c],
            "lead_error_deg": [lead_a, lead_b, lead_c],
            "gap_ticks": [b.tick - a.tick, c.tick - b.tick],
            "sim_gap_ticks": [b.sim_tick - a.sim_tick, c.sim_tick - b.sim_tick],
        }))
    }

    /// Ticks from the corner to the closest flame hit of `attacker` within the hit window.
    fn hit_offset(&self, attacker: u16, corner_tick: u32, window: u32) -> Option<i64> {
        self.flame_hits
            .get(attacker)?
            .iter()
            .map(|&t| t as i64 - corner_tick as i64)
            .filter(|dt| dt.unsigned_abs() <= window as u64)
            .min_by_key(|dt| dt.abs())
    }
}

impl<'a> CheatAlgorithm<'a> for PyroAimbot {
    fn algorithm_name(&self) -> &str {
        "fidoo/pyro_aimbot"
    }

    fn tooltip(&self) -> &'static str {
        "Detects Flame Thrower aimbots by tracking rapid alternating viewangle snaps between mouse aim and target lead positions."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.settings = None;
        Some(&mut self.params)
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::GameEvent])
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        _: &ParserState,
        tick: tf_demo_parser::demo::data::DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        if let Message::GameEvent(GameEventMessage { event: GameEvent::PlayerHurt(hurt), .. }) = message {
            if hurt.weapon_id == WEAPON_ID_FLAMETHROWER && hurt.attacker != hurt.user_id {
                if let (Some(attacker), Some(_)) = (state.fast.pid_of_userid(hurt.attacker), state.fast.pid_of_userid(hurt.user_id)) {
                    let hits = self.flame_hits.entry(attacker);
                    hits.push_back(u32::from(tick));
                    if hits.len() > HURT_HISTORY {
                        hits.pop_front();
                    }
                }
            }
        }
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        let cfg = self.settings.take().unwrap_or_else(|| Settings::from(&self.params));
        let detections = if cfg.enabled { self.tick(&cfg, state) } else { Vec::new() };
        self.settings = Some(cfg);
        Ok(detections)
    }
}

const NOT_CHOSEN: u16 = u16::MAX;

impl PyroAimbot {
    fn tick(&mut self, cfg: &Settings, state: &CheatAnalyserState) -> Vec<Detection> {
        let tick = u32::from(state.tick);

        // 1. Record positions and new eye angle samples. A SteamID can belong to several entities after a reconnect,
        // the first live one counts.
        let live = |p: &Player| p.in_pvs && p.state == PlayerState::Alive;
        self.chosen.clear();
        self.chosen.resize(state.fast.sids.len(), NOT_CHOSEN);
        for (index, (player, fast)) in state.fast_players().enumerate() {
            if fast.pid == NO_PID || fast.is_bot {
                continue;
            }
            let Some(chosen) = self.chosen.get_mut(usize::from(fast.pid)) else { continue };
            if state.players.get(usize::from(*chosen)).is_none_or(|old| !live(old) && live(player)) {
                *chosen = index as u16;
            }
        }
        // A view step is at most this short when it is too short for a corner
        let min_step_square = cfg.min_step.max(0.0) * cfg.min_step.max(0.0) * 0.9999;
        self.updated.clear();
        for pid in 0..self.chosen.len() as u16 {
            let index = usize::from(self.chosen[usize::from(pid)]);
            let (Some(player), Some(fast)) = (state.players.get(index), state.fast.players.get(index)) else { continue };
            let pdata = self.players.entry(pid);
            if !live(player) {
                pdata.reset();
                continue;
            }
            if pdata.last_seen_tick > 0 && tick.saturating_sub(pdata.last_seen_tick) > 16 {
                pdata.reset();
            }
            if let Some(last) = pdata.last_record() {
                let d = player.position - last.position;
                if d.x * d.x + d.y * d.y + d.z * d.z > TELEPORT_DIST_SQ {
                    pdata.reset();
                }
            }
            pdata.last_seen_tick = tick;
            let sim_tick = state.fast_sim_tick(player, fast);
            if pdata.last_sim_tick == Some(sim_tick) {
                continue;
            }
            pdata.last_sim_tick = Some(sim_tick);
            if pdata.last_record().is_none_or(|r| r.tick < tick) {
                pdata.last_position = PositionRecord {
                    tick,
                    position: player.position,
                    team: player.team as u8,
                    ducking: player.flags & FL_DUCKING != 0,
                };
                pdata.positions[pdata.position_count % POSITION_RING] = pdata.last_position;
                pdata.position_count += 1;
            }
            if pdata.last_sample_tick == Some(tick) {
                continue;
            }
            pdata.last_sample_tick = Some(tick);
            if !Self::has_flame_thrower(&mut self.flame_classes, state, player) {
                pdata.sample_count = 0;
                continue;
            }
            let guard = &state.fast.guard;
            let since_spawn = guard.spawned(pid, tick).min(guard.teleported(pid, tick));
            let flame = since_spawn >= cfg.spawn_grace && !player.is_taunting();
            let (yaw, pitch) = (player.view_angle, player.pitch_angle);
            let last = pdata.sample(0);
            let step_square = if flame && pdata.sample_count > 0 && last.flame {
                // The yaw is scaled down by the pitch later
                let (dyaw, dpitch) = (wrap(yaw - last.yaw), pitch - last.pitch);
                dyaw * dyaw + dpitch * dpitch
            } else {
                0.0
            };
            pdata.add_sample(Sample { tick, sim_tick, yaw, pitch, eye: eye_position(player), flame, step_square });
            if pdata.sample_count >= 4 && pdata.sample(1).step_square.min(pdata.sample(2).step_square) >= min_step_square {
                self.updated.push(pid);
            }
        }

        // 2. Look for corners of pyros with a new sample
        for k in 0..self.updated.len() {
            let pid = self.updated[k];
            let Some(pdata) = self.players.get(pid) else { continue };
            let player = self.chosen.get(usize::from(pid)).and_then(|&index| state.players.get(usize::from(index)));
            let team = player.map_or(0, |player| player.team as u8);
            let targets: Vec<Target> = self
                .players
                .iter()
                .filter_map(|(other, data)| {
                    let r = data.last_record()?;
                    (other != pid && r.team != team && tick.saturating_sub(r.tick) <= 8)
                        .then(|| Target { sid: state.fast.sid(other), data })
                })
                .collect();
            if let Some(data) = Self::check_corner(cfg, pdata, &targets) {
                let corner_tick = data["tick"].as_u64().unwrap_or(tick as u64) as u32;
                self.players.entry(pid).pending.push_back(PendingCorner { corner_tick, data });
                self.pending += 1;
            }
        }
        if self.pending == 0 {
            return Vec::new();
        }

        // 3. Finalize corners once the flame hits after them have arrived
        let mut out = Vec::new();
        for pid in 0..state.fast.sids.len() as u16 {
            while self.players.get(pid).and_then(|p| p.pending.front()).is_some_and(|front| tick >= front.corner_tick + cfg.hit_window) {
                let Some(PendingCorner { corner_tick, mut data }) = self.players.entry(pid).pending.pop_front() else { break };
                self.pending -= 1;
                let hit = self.hit_offset(pid, corner_tick, cfg.hit_window);
                // Oscillations show the aim stream itself and need no hit
                if cfg.require_hit && hit.is_none() && data["type"] == "corner" {
                    continue;
                }
                let pdata = self.players.entry(pid);
                if pdata.last_detection.is_some_and(|last| corner_tick.saturating_sub(last) < cfg.spacing) {
                    continue;
                }
                pdata.last_detection = Some(corner_tick);
                let sid = state.fast.sid(pid);
                let (class, weapon) = state.get_player_class_and_weapon_by_sid(sid);
                data["hit_offset_ticks"] = json!(hit);
                data["class"] = json!(class);
                data["weapon"] = json!(weapon);
                out.push(Detection { tick: corner_tick, algorithm: "fidoo/pyro_aimbot".to_string(), player: sid, data });
            }
        }
        out
    }
}
