//! Learned plain aimbot detection on projectile classes and pyros. See docs/ml_plain_projectile.md.
//!
//! Plain aimbot on projectile weapons and flamethrowers locks or snaps onto the enemy player's
//! predicted/extrapolated position to lead the projectile, elevated along ballistic arcs (pipes, stickies,
//! arrows, crossbow) and instantly snapping when targets counterstrafe.
//!
//! This algorithm tracks projectile launches (from PacketEntities) and flamethrower damage bursts,
//! computes kinematic and ballistic lead features for each event, groups them by player and weapon type,
//! and scores each group with its family’s LightGBM models (`assets/ml_plain_projectile_model.json`).

use std::collections::BTreeMap;
use std::sync::OnceLock;

use anyhow::Error;
use serde::Deserialize;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::packetentities::UpdateType;
use tf_demo_parser::demo::message::{GameEventMessage, Message};
use tf_demo_parser::demo::packet::stringtable::StringTableEntry;
use tf_demo_parser::demo::sendprop::SendPropIdentifier;
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{
    BoosterJson, ClassMap, Compare, Forest, Frame, PerPlayer, Prop, PropInterest, PropPattern, PropValue, TempFrame,
    WeaponMap, NO_PID,
};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{handle_to_entid, resolve_recorder_sid, FxHashMap};

const TICKS_PER_SECOND: f32 = 66.67;
const WORLD_GRAVITY: f32 = 800.0;
const MAX_FLIGHT_TICKS: f32 = 100.0;
const FL_DUCKING: u32 = 1 << 1;
/// View samples and position records kept per player
const HISTORY: usize = 64;
const POST_EVENT_SAMPLES: usize = 6;
const VELOCITY_TICKS: i64 = 6;
const BODY_BOTTOM: f32 = 5.0;
const BODY_TOP_STANDING: f32 = 80.0;
const BODY_TOP_DUCKING: f32 = 60.0;
const SPLASH_BOTTOM: f32 = -24.0;
const WEAPON_ID_FLAMETHROWER: u16 = 25;
const FLAME_SPEED: f32 = 1000.0;
const FLAME_START: f32 = 40.0;
const MIN_STEP: f32 = 0.18;
const MIN_DISTANCE: f32 = 60.0;
const MAX_DISTANCE: f32 = 2500.0;
/// A projectile key seen this many ticks ago belongs to an earlier projectile (Delete events can be missed)
const KEY_EXPIRY_TICKS: u32 = 4000;
/// A projectile first seen farther than this from its owner's eye is mid-flight (fired outside the
/// snapshots we have, or re-entering the PVS), not a launch on this tick
const MAX_LAUNCH_DISTANCE: f32 = 250.0;
/// Events of one player against the same target with gaps up to this many ticks form one incident
/// (one detection per incident instead of one per projectile / flame burst)
const INCIDENT_GAP_TICKS: u32 = 200;
/// For comparing tangents of angles instead of the angles: far above the rounding error of `atan2`
const TANGENT_MARGIN: f32 = 1.0001;

static MODEL: OnceLock<Option<BTreeMap<WeaponFamily, Model>>> = OnceLock::new();

pub const EVENT_FEATURES: [&str; 25] = [
    "err_lead",
    "err_direct_scaled",
    "err_lead_rel",
    "err_lead_hu",
    "lead_gain",
    "err_lead_m1",
    "err_lead_m2",
    "err_lead_m4",
    "err_lead_p1",
    "err_lead_p2",
    "ballistic_pitch_diff",
    "step_event",
    "step_pre_med",
    "stillness",
    "jerk",
    "max_step_pre",
    "post_step",
    "t_on_lead",
    "tgt_accel_lat",
    "counterstrafe_detected",
    "reaction_ticks",
    "trk_lead_resid",
    "dist",
    "tgt_speed",
    "err_direct_deg",
];

const AGGREGATED: usize = 22;
const UNIT_FEATURES: usize = AGGREGATED * 3 + 5 + 6;
const IDX_ERR_LEAD_REL: usize = 2;
const IDX_LEAD_GAIN: usize = 4;
const IDX_STEP_EVENT: usize = 11;
const IDX_STILLNESS: usize = 13;
const IDX_JERK: usize = 14;
const IDX_CS_DETECTED: usize = 19;
const IDX_REACTION_TICKS: usize = 20;
/// step_event, step_pre_med, stillness, jerk, max_step_pre, post_step
const KINEMATIC: std::ops::RangeInclusive<usize> = 11..=16;
const IDX_POST_STEP: usize = 16;
/// The event model sees the view kinematics only for shots within this many target widths of the lead, or
/// whose view stops after the shot (post_step <= KINEMATIC_HOLD_STEP, deg / sim tick: an aimbot snap holds,
/// and the cheat's aim point is often a few widths from our lead estimate). A fast flick that misses the
/// lead and keeps turning through the shot is high-sensitivity style, not aimbot evidence.
const KINEMATIC_GATE_REL: f32 = 1.5;
const KINEMATIC_HOLD_STEP: f32 = 4.0;

/// Event model input: the aggregated features, with the kinematics blanked (NaN) on flicks through the shot
/// that miss the lead
fn event_model_input(features: &[f32]) -> [f32; AGGREGATED] {
    let mut x = [0.0f32; AGGREGATED];
    x.copy_from_slice(&features[..AGGREGATED]);
    if features[IDX_ERR_LEAD_REL] > KINEMATIC_GATE_REL && !(features[IDX_POST_STEP] <= KINEMATIC_HOLD_STEP) {
        for i in KINEMATIC {
            x[i] = f32::NAN;
        }
    }
    x
}

pub fn unit_feature_names() -> Vec<String> {
    let mut names = Vec::new();
    for suffix in ["med", "p10", "p90"] {
        names.extend(EVENT_FEATURES[..AGGREGATED].iter().map(|f| format!("{f}_{suffix}")));
    }
    names.push("snap_lead_share".to_string());
    names.push("precise_lead_share".to_string());
    names.push("lead_dominance_share".to_string());
    names.push("instant_reaction_share".to_string());
    names.push("corner_oscillation_share".to_string());
    // stacked: aggregates of the event model's scores (all events, and per incident of 2+ events)
    for n in ["es_med", "es_p90", "es_mean", "es_top3", "inc_es_max", "inc_es_med"] {
        names.push(n.to_string());
    }
    names
}

/// Features of the event model: the aggregated event features (no distance / target speed context)
pub fn event_model_feature_names() -> Vec<String> {
    EVENT_FEATURES[..AGGREGATED].iter().map(|f| f.to_string()).collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
pub enum WeaponKind {
    Rocket,
    DirectHit,
    LibertyLauncher,
    Pipe,
    LochNLoad,
    LooseCannon,
    Sticky,
    Flare,
    Crossbow,
    Huntsman,
    RescueRanger,
    Syringe,
    Flame,
    #[default]
    Other,
}

/// Shared classifiers. WeaponKind still determines physics and owns its evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
pub enum WeaponFamily {
    Rockets,
    Grenades,
    Stickies,
    Cannon,
    Flames,
    Flares,
    Bolts,
    Bows,
    Syringes,
}

#[derive(Clone, Copy, Debug)]
pub struct ProjectilePhysics {
    pub speed: f32,
    pub gravity: f32,
    pub splash: bool,
    pub heals_team: bool,
}

impl WeaponKind {
    pub fn family(self) -> Option<WeaponFamily> {
        use WeaponFamily::*;
        use WeaponKind::*;
        Some(match self {
            Rocket | DirectHit | LibertyLauncher => Rockets,
            Pipe | LochNLoad => Grenades,
            Sticky => Stickies,
            LooseCannon => Cannon,
            Flame => Flames,
            Flare => Flares,
            Crossbow | RescueRanger => Bolts,
            Huntsman => Bows,
            Syringe => Syringes,
            Other => return None,
        })
    }

    // A projectile may enter visibility after a weapon switch. Its class alone
    // cannot tell us whether the current view angles describe the launch.
    fn matches_launch(self, projectile: Self) -> bool {
        use WeaponKind::*;
        match self {
            Rocket | DirectHit | LibertyLauncher => projectile == Rocket,
            Pipe | LochNLoad | LooseCannon | Sticky => projectile == Pipe,
            RescueRanger => projectile == Huntsman,
            Flame | Other => false,
            _ => self == projectile,
        }
    }

    pub fn physics(self) -> Option<ProjectilePhysics> {
        match self {
            WeaponKind::Rocket => Some(ProjectilePhysics { speed: 1100.0, gravity: 0.0, splash: true, heals_team: false }),
            WeaponKind::DirectHit => Some(ProjectilePhysics { speed: 1980.0, gravity: 0.0, splash: true, heals_team: false }),
            WeaponKind::LibertyLauncher => Some(ProjectilePhysics { speed: 1540.0, gravity: 0.0, splash: true, heals_team: false }),
            WeaponKind::Pipe => Some(ProjectilePhysics { speed: 1200.0, gravity: WORLD_GRAVITY, splash: true, heals_team: false }),
            WeaponKind::LochNLoad => Some(ProjectilePhysics { speed: 1500.0, gravity: WORLD_GRAVITY, splash: true, heals_team: false }),
            WeaponKind::LooseCannon => Some(ProjectilePhysics { speed: 1440.0, gravity: WORLD_GRAVITY, splash: true, heals_team: false }),
            WeaponKind::Sticky => Some(ProjectilePhysics { speed: 900.0, gravity: WORLD_GRAVITY, splash: true, heals_team: false }),
            WeaponKind::Flare => Some(ProjectilePhysics { speed: 2000.0, gravity: 0.3 * WORLD_GRAVITY, splash: false, heals_team: false }),
            WeaponKind::Crossbow => Some(ProjectilePhysics { speed: 2400.0, gravity: 0.2 * WORLD_GRAVITY, splash: false, heals_team: true }),
            WeaponKind::Huntsman | WeaponKind::RescueRanger => Some(ProjectilePhysics { speed: 2400.0, gravity: 0.2 * WORLD_GRAVITY, splash: false, heals_team: false }),
            WeaponKind::Syringe => Some(ProjectilePhysics { speed: 1000.0, gravity: 0.3 * WORLD_GRAVITY, splash: false, heals_team: false }),
            WeaponKind::Flame => Some(ProjectilePhysics { speed: FLAME_SPEED, gravity: 0.0, splash: false, heals_team: false }),
            WeaponKind::Other => None,
        }
    }
}

/// Rocket Jumper / Sticky Jumper: their projectiles deal no damage, so they are not aimed at enemies
pub fn is_jumper_weapon(name: &str) -> bool {
    name.to_lowercase().contains("jumper")
}

pub fn classify_weapon(name: &str) -> WeaponKind {
    if is_jumper_weapon(name) {
        return WeaponKind::Other;
    }
    let lw = name.to_lowercase();
    let any = |words: &[&str]| words.iter().any(|w| lw.contains(w));
    if any(&["direct hit"]) {
        WeaponKind::DirectHit
    } else if any(&["liberty launcher"]) {
        WeaponKind::LibertyLauncher
    } else if any(&["rocket launcher", "black box", "air strike", "beggar", "mangler", "original", "particlecannon"]) {
        WeaponKind::Rocket
    } else if any(&["loch-n-load"]) {
        WeaponKind::LochNLoad
    } else if any(&["loose cannon"]) {
        WeaponKind::LooseCannon
    } else if any(&["grenade launcher", "iron bomber"]) {
        WeaponKind::Pipe
    } else if any(&["stickybomb", "scottish resistance", "quickiebomb"]) {
        WeaponKind::Sticky
    } else if any(&["flare gun", "flaregun", "detonator", "scorch shot", "manmelter"]) {
        WeaponKind::Flare
    } else if any(&["crusader's crossbow", "crossbow"]) {
        WeaponKind::Crossbow
    } else if any(&["huntsman", "fortified compound", "compound bow"]) {
        WeaponKind::Huntsman
    } else if any(&["shotgunbuildingrescue", "rescue ranger"]) {
        WeaponKind::RescueRanger
    } else if any(&["syringe gun", "blutsauger", "overdose"]) {
        WeaponKind::Syringe
    } else if any(&["flame thrower", "flamethrower", "degreaser", "backburner", "phlog", "rainblower", "nostromo", "dragon's fury"]) {
        WeaponKind::Flame
    } else {
        WeaponKind::Other
    }
}

/// One update of a player's view.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub sim_tick: i64,
    pub tick: u32,
    pub pitch: f32,
    /// View direction (x, y, z)
    pub dir: (f32, f32, f32),
    pub eye: Vector,
    pub team: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PositionRecord {
    pub tick: u32,
    pub position: Vector,
    pub team: u8,
    pub ducking: bool,
}

#[derive(Clone, Debug)]
pub struct EventRecord {
    pub tick: u32,
    pub attacker: u64,
    pub target: u64,
    pub weapon: String,
    pub kind: WeaponKind,
    pub features: [f32; EVENT_FEATURES.len()],
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub kind: WeaponKind,
    pub player: u64,
    pub n_events: usize,
    pub features: Vec<f32>,
    pub score: f32,
}

#[derive(Clone, Copy)]
struct PendingEvent {
    tick: u32,
    attacker: u16,
    /// Index in `FastState::weapon_names`
    weapon: u16,
    kind: WeaponKind,
    target_hint: Option<u16>,
}

trait Ticked: Copy + Default {
    fn tick(&self) -> u32;
}

impl Ticked for Sample {
    #[inline(always)]
    fn tick(&self) -> u32 {
        self.tick
    }
}

impl Ticked for PositionRecord {
    #[inline(always)]
    fn tick(&self) -> u32 {
        self.tick
    }
}

/// The last `HISTORY` records of a player; index 0 is the oldest one.
struct Ring<T> {
    items: Box<[T; HISTORY]>,
    /// Records pushed so far
    pushed: usize,
    /// Records pushed before the ticks restarted the last time: they never decrease after that. Signon
    /// frames carry the server tick, so the ticks of the first records can be higher than those of the demo.
    restart: usize,
}

impl<T: Ticked> Default for Ring<T> {
    fn default() -> Self {
        Ring { items: Box::new([T::default(); HISTORY]), pushed: 0, restart: 0 }
    }
}

impl<T: Ticked> Ring<T> {
    #[inline(always)]
    fn push(&mut self, item: T) {
        self.items[self.pushed % HISTORY] = item;
        self.pushed += 1;
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.pushed.min(HISTORY)
    }

    #[inline(always)]
    fn at(&self, index: usize) -> &T {
        &self.items[(self.pushed - self.len() + index) % HISTORY]
    }

    #[inline(always)]
    fn last(&self) -> Option<&T> {
        (self.pushed > 0).then(|| &self.items[(self.pushed - 1) % HISTORY])
    }

    /// Index of the first record at or after `tick`.
    #[inline]
    fn first_from(&self, tick: i64) -> Option<usize> {
        let len = self.len();
        if self.pushed - self.restart < len {
            return (0..len).find(|&index| i64::from(self.at(index).tick()) >= tick);
        }
        let mut first = len;
        while first > 0 && i64::from(self.at(first - 1).tick()) >= tick {
            first -= 1;
        }
        (first < len).then_some(first)
    }
}

#[derive(Default)]
struct PlayerHistory {
    samples: Ring<Sample>,
    /// Empty for a SteamID that was never seen in the PVS
    positions: Ring<PositionRecord>,
    last_sim_tick: Option<i64>,
    last_tick: u32,
    last_flame_hit: u32,
}

#[derive(Default)]
pub struct MlPlainProjectile {
    params: Parameters,
    /// SteamID of every player in `CheatAnalyserState::players` (see `player_pid`), rebuilt when
    /// `pids_outdated` is set or the number of players changes
    pids: Vec<u16>,
    pids_outdated: bool,
    players: PerPlayer<PlayerHistory>,
    pending: Vec<PendingEvent>,
    /// (entity index, serial) of projectiles already seen: projectiles re-Enter the snapshot every
    /// tick while flickering at the PVS edge
    seen_projectiles: FxHashMap<(u32, u16), u32>,
    /// Some key in `seen_projectiles` has the serial number 0, the one of every Delete update
    seen_serial_zero: bool,
    projectiles: ClassMap<WeaponKind>,
    weapon_kinds: WeaponMap<WeaponKind>,
    recorder: Option<u64>,
    recorder_pid: u16,
    pub events: Vec<EventRecord>,
    pub units: Vec<UnitRecord>,
}

fn angle_between(a: (f32, f32, f32), b: (f32, f32, f32)) -> f32 {
    let la = (a.0 * a.0 + a.1 * a.1 + a.2 * a.2).sqrt();
    let lb = (b.0 * b.0 + b.1 * b.1 + b.2 * b.2).sqrt();
    if la < 1e-6 || lb < 1e-6 {
        return 180.0;
    }
    let (c, d) = cross_and_dot(a, b);
    c.atan2(d).to_degrees()
}

/// Length of the cross product, and the dot product
#[inline(always)]
fn cross_and_dot(a: (f32, f32, f32), b: (f32, f32, f32)) -> (f32, f32) {
    let cross = (a.1 * b.2 - a.2 * b.1, a.2 * b.0 - a.0 * b.2, a.0 * b.1 - a.1 * b.0);
    let c = (cross.0 * cross.0 + cross.1 * cross.1 + cross.2 * cross.2).sqrt();
    let d = a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
    (c, d)
}

fn eye_position(player: &Player) -> Vector {
    let height = if player.flags & FL_DUCKING != 0 {
        45.0
    } else {
        match player.class as u8 {
            1 => 65.0,
            2 | 5 | 6 | 8 => 75.0,
            _ => 68.0,
        }
    };
    Vector {
        x: player.position.x,
        y: player.position.y,
        z: player.position.z + height,
    }
}

fn position_at(positions: &Ring<PositionRecord>, tick: i64) -> Option<PositionRecord> {
    let newer_idx = positions.first_from(tick)?;
    let newer = *positions.at(newer_idx);
    if i64::from(newer.tick) == tick {
        return Some(newer);
    }
    if newer_idx == 0 {
        return None;
    }
    let older = positions.at(newer_idx - 1);
    let span = newer.tick.saturating_sub(older.tick);
    if span == 0 || span > 8 {
        return None;
    }
    let f = (tick - i64::from(older.tick)) as f32 / span as f32;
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

/// Launch pitch that hits the target, and the flight time in ticks
fn solve_ballistic_arc(eye: Vector, target: Vector, speed: f32, gravity: f32) -> Option<(f32, f32)> {
    let dx = target.x - eye.x;
    let dy = target.y - eye.y;
    let x = dx.hypot(dy);
    if x < 16.0 {
        return None;
    }
    let y = target.z - eye.z;
    if gravity <= 1e-4 {
        let dist = (x * x + y * y).sqrt();
        let pitch = (-y).atan2(x).to_degrees();
        let flight_time = (dist / speed * TICKS_PER_SECOND).min(MAX_FLIGHT_TICKS);
        return Some((pitch, flight_time));
    }
    let v2 = speed * speed;
    let disc = v2 * v2 - gravity * (gravity * x * x + 2.0 * y * v2);
    if disc < 0.0 {
        return None;
    }
    let theta = ((v2 - disc.sqrt()) / (gravity * x)).atan();
    let pitch = -theta.to_degrees();
    let v_h = speed * theta.cos();
    let flight_time = if v_h > 1.0 { (x / v_h * TICKS_PER_SECOND).min(MAX_FLIGHT_TICKS) } else { MAX_FLIGHT_TICKS };
    Some((pitch, flight_time))
}

/// Angle between the view and the closest point of the target's vertical axis
fn column_error(eye: Vector, dir: (f32, f32, f32), target: Vector, bottom: f32, top: f32) -> Option<f32> {
    let dx = target.x - eye.x;
    let dy = target.y - eye.y;
    let horizontal = dx.hypot(dy);
    let dir_h = dir.0.hypot(dir.1);
    if horizontal < 16.0 || dir_h < 1e-4 {
        return None;
    }
    let ray_z = eye.z + dir.2 / dir_h * horizontal;
    let (low, high) = (target.z + bottom, target.z + top);
    let z = if ray_z < low {
        low
    } else if ray_z > high {
        high
    } else {
        ray_z
    };
    Some(angle_between(dir, (dx, dy, z - eye.z)))
}

fn quantile(v: &mut [f32], q: f32) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted_quantile(v, q)
}

fn sorted_quantile(v: &[f32], q: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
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

/// The player's SteamID: the one of the user id, else the one in the user info. Not for bots.
fn player_pid(index: usize, player: &Player, state: &CheatAnalyserState) -> u16 {
    let Some(info) = player.info.as_ref() else {
        return NO_PID;
    };
    if info.steam_id == "BOT" {
        return NO_PID;
    }
    match state.fast.pid_of_userid(u16::from(info.user_id)) {
        Some(pid) if state.fast.sid(pid) != 0 => pid,
        _ => state.fast.players.get(index).map_or(NO_PID, |fast| fast.pid),
    }
}

const THROWER: SendPropIdentifier = SendPropIdentifier::new("DT_BaseGrenade", "m_hThrower");
const OWNER: SendPropIdentifier = SendPropIdentifier::new("DT_BaseEntity", "m_hOwnerEntity");
const PIPEBOMB_LAUNCHER: SendPropIdentifier = SendPropIdentifier::new("DT_TFProjectile_Pipebomb", "m_hLauncher");
const ROCKET_LAUNCHER: SendPropIdentifier = SendPropIdentifier::new("DT_TFBaseRocket", "m_hLauncher");
const ROCKET_ORIGIN: SendPropIdentifier = SendPropIdentifier::new("DT_TFBaseRocket", "m_vecOrigin");
const GRENADE_ORIGIN: SendPropIdentifier = SendPropIdentifier::new("DT_TFWeaponBaseGrenadeProj", "m_vecOrigin");
const ENTITY_ORIGIN: SendPropIdentifier = SendPropIdentifier::new("DT_BaseEntity", "m_vecOrigin");

const PROPS: &[PropPattern] = &[
    PropPattern::Id(THROWER),
    PropPattern::Id(OWNER),
    PropPattern::Id(PIPEBOMB_LAUNCHER),
    PropPattern::Id(ROCKET_LAUNCHER),
    PropPattern::Id(ROCKET_ORIGIN),
    PropPattern::Id(GRENADE_ORIGIN),
    PropPattern::Id(ENTITY_ORIGIN),
];

/// The weapon of a projectile's server class (pipebombs can also be stickies), `Other` for all other entities
fn projectile_kind(class: &str) -> WeaponKind {
    match class {
        "CTFBaseRocket" | "CTFProjectile_Rocket" | "CTFProjectile_EnergyBall" => WeaponKind::Rocket,
        "CTFGrenadePipebombProjectile" | "CTFWeaponBaseGrenadeProj" | "CTFProjectile_Pipebomb" => WeaponKind::Pipe,
        "CTFProjectile_Flare" => WeaponKind::Flare,
        "CTFProjectile_Arrow" => WeaponKind::Huntsman,
        "CTFProjectile_HealingBolt" => WeaponKind::Crossbow,
        "CTFProjectile_Syringe" => WeaponKind::Syringe,
        _ => WeaponKind::Other,
    }
}

/// The value of the first of the props that exists with the right type
fn find_prop<T>(props: &[Prop], ids: &[SendPropIdentifier], value: impl Fn(PropValue) -> Option<T>) -> Option<T> {
    ids.iter()
        .find_map(|id| props.iter().find(|prop| prop.identifier == *id).and_then(|prop| value(prop.value)))
}

/// Index of the projectile's owner in `CheatAnalyserState::players`
fn owner_of(props: &[Prop], state: &CheatAnalyserState) -> Option<usize> {
    let owners: [&[SendPropIdentifier]; 3] = [&[THROWER], &[OWNER], &[PIPEBOMB_LAUNCHER, ROCKET_LAUNCHER]];
    owners.into_iter().find_map(|ids| {
        let handle = find_prop(props, ids, PropValue::int)?;
        state.fast.player_index(handle_to_entid(handle as u32))
    })
}

/// Angles between the shooter's view and the predicted target position, computed when first needed
struct LeadErrors<'a> {
    samples: &'a Ring<Sample>,
    predicted: Vector,
    /// Index of the first sample in `errors`
    first: usize,
    known: u32,
    errors: [f32; LEAD_ERRORS],
}

/// Samples up to 13 before and 2 after the event
const LEAD_ERRORS: usize = 16;

impl LeadErrors<'_> {
    #[inline]
    fn get(&mut self, index: usize) -> f32 {
        let slot = (index - self.first) % LEAD_ERRORS;
        if self.known & (1 << slot) == 0 {
            let sample = self.samples.at(index);
            let to = (
                self.predicted.x - sample.eye.x,
                self.predicted.y - sample.eye.y,
                self.predicted.z - sample.eye.z,
            );
            self.known |= 1 << slot;
            self.errors[slot] = angle_between(sample.dir, to);
        }
        self.errors[slot]
    }
}

/// Compare like points: current center vs predicted center. A perfect lead
/// gains one full offset, independently of flight time. Below one target
/// radius the two aim points are hard to distinguish, so downweight the gain.
fn scaled_lead_errors(direct_column: f32, direct_center: f32, lead: f32, offset: f32, radius: f32) -> (f32, f32) {
    let scale = offset.max(radius).max(0.2);
    (direct_column / scale, ((direct_center - lead) / scale).clamp(-1.0, 1.0))
}

/// `at_idx` is the shooter's first sample at or after the event.
fn evaluate_event(
    kind: WeaponKind,
    at_idx: usize,
    shooter_samples: &Ring<Sample>,
    target_positions: &Ring<PositionRecord>,
) -> Option<[f32; EVENT_FEATURES.len()]> {
    let physics = kind.physics()?;
    if at_idx < 3 {
        return None;
    }
    let s0 = *shooter_samples.at(at_idx);
    let p0 = position_at(target_positions, i64::from(s0.tick))?;
    let top = if p0.ducking { BODY_TOP_DUCKING } else { BODY_TOP_STANDING };
    let bottom = if physics.splash { SPLASH_BOTTOM } else { BODY_BOTTOM };
    let target_center = Vector { x: p0.position.x, y: p0.position.y, z: p0.position.z + (top + bottom) * 0.5 };
    let dist = ((target_center.x - s0.eye.x).powi(2) + (target_center.y - s0.eye.y).powi(2) + (target_center.z - s0.eye.z).powi(2)).sqrt();
    if dist < MIN_DISTANCE || dist > MAX_DISTANCE {
        return None;
    }
    let err_direct = column_error(s0.eye, s0.dir, p0.position, bottom, top)?;

    // Target velocity estimation
    let p_old = position_at(target_positions, i64::from(s0.tick) - VELOCITY_TICKS).unwrap_or(p0);
    let dt = (p0.tick.saturating_sub(p_old.tick)).max(1) as f32;
    let vel = Vector {
        x: (p0.position.x - p_old.position.x) / dt * TICKS_PER_SECOND,
        y: (p0.position.y - p_old.position.y) / dt * TICKS_PER_SECOND,
        z: (p0.position.z - p_old.position.z) / dt * TICKS_PER_SECOND,
    };
    let tgt_speed = (vel.x * vel.x + vel.y * vel.y).sqrt();

    // Lead prediction with 2 iterations
    let mut predicted = target_center;
    let mut ballistic_pitch = None;
    for _ in 0..2 {
        let flight_ticks;
        if kind == WeaponKind::Flame {
            let d = (predicted.x - s0.eye.x).hypot(predicted.y - s0.eye.y);
            flight_ticks = ((d - FLAME_START).max(0.0) / FLAME_SPEED * TICKS_PER_SECOND).min(MAX_FLIGHT_TICKS);
        } else {
            let (pitch, flight_time) = solve_ballistic_arc(s0.eye, predicted, physics.speed, physics.gravity)?;
            flight_ticks = flight_time;
            ballistic_pitch = Some(pitch);
        }
        let flight_sec = flight_ticks / TICKS_PER_SECOND;
        predicted = Vector {
            x: target_center.x + vel.x * flight_sec,
            y: target_center.y + vel.y * flight_sec,
            z: target_center.z + (if physics.gravity > 0.0 { 0.0 } else { vel.z * flight_sec }),
        };
    }

    let len = shooter_samples.len();
    let mut lead = LeadErrors {
        samples: shooter_samples,
        predicted,
        first: at_idx.saturating_sub(13),
        known: 0,
        errors: [0.0; LEAD_ERRORS],
    };
    let err_lead = lead.get(at_idx);
    let target_angular_size = (24.0f32 / dist).atan().to_degrees().max(0.2);
    let err_lead_rel = err_lead / target_angular_size;
    let err_lead_hu = (err_lead.to_radians().sin() * dist).abs();
    let to = |v: Vector| (v.x - s0.eye.x, v.y - s0.eye.y, v.z - s0.eye.z);
    let offset = angle_between(to(target_center), to(predicted));
    let (direct_scaled, lead_gain) = scaled_lead_errors(
        err_direct, angle_between(s0.dir, to(target_center)), err_lead, offset, target_angular_size,
    );

    let err_lead_m1 = lead.get(at_idx - 1);
    let err_lead_m2 = lead.get(at_idx - 2);
    let err_lead_m4 = if at_idx >= 4 { lead.get(at_idx - 4) } else { err_lead_m2 };
    let err_lead_p1 = if at_idx + 1 < len { lead.get(at_idx + 1) } else { err_lead };
    let err_lead_p2 = if at_idx + 2 < len { lead.get(at_idx + 2) } else { err_lead_p1 };

    let ballistic_pitch_diff = ballistic_pitch.map_or(0.0, |pitch: f32| (s0.pitch - pitch).abs());

    // View steps (degrees, sim ticks) into each sample from 9 before to 2 after the event
    let pre_start = at_idx.saturating_sub(10);
    let end = (at_idx + 3).min(len);
    let mut angles = [0.0f32; 13];
    let mut steps = [0.0f32; 13];
    let mut previous = shooter_samples.at(pre_start);
    for index in pre_start + 1..end {
        let sample = shooter_samples.at(index);
        // Equal directions: the cross product is exactly 0
        let angle = if sample.dir == previous.dir { 0.0 } else { angle_between(previous.dir, sample.dir) };
        let gap = (sample.sim_tick - previous.sim_tick).max(1) as f32;
        angles[index - pre_start] = angle;
        steps[index - pre_start] = angle / gap;
        previous = sample;
    }
    let event = at_idx - pre_start;

    // Kinematics around event
    let step_event = steps[event];
    let mut pre_steps = [0.0f32; 13];
    let pre_steps = &mut pre_steps[..event - 1];
    pre_steps.copy_from_slice(&steps[1..event]);
    let step_pre_med = median(pre_steps);
    let stillness = step_event / step_pre_med.max(MIN_STEP);
    let max_step_pre = pre_steps.iter().copied().fold(0.0f32, f32::max);
    let post_step = steps[event + 1..end - pre_start].iter().copied().fold(0.0f32, f32::max);

    // Jerk: max 2nd difference of view direction
    let mut jerk = 0.0f32;
    let jerk_start = at_idx.saturating_sub(6) - pre_start;
    for pair in angles[jerk_start + 1..end - pre_start].windows(2) {
        jerk = jerk.max((pair[1] - pair[0]).abs());
    }

    // Ticks view stayed locked on lead
    let mut t_on_lead = 0.0f32;
    for i in (at_idx.saturating_sub(13)..=at_idx).rev() {
        if lead.get(i) <= target_angular_size * 1.5 {
            t_on_lead += (s0.tick.saturating_sub(shooter_samples.at(i).tick)).min(4) as f32;
        } else {
            break;
        }
    }

    // Counterstrafe & reaction detection
    let mut counterstrafe_detected = 0.0f32;
    let mut reaction_ticks = f32::NAN;
    let mut tgt_accel_lat = 0.0f32;
    let cs_window_start = i64::from(s0.tick) - 16;
    if let (Some(p_cs_old), Some(p_cs_mid)) = (position_at(target_positions, cs_window_start), position_at(target_positions, i64::from(s0.tick) - 8)) {
        let v_old = (p_cs_mid.position.x - p_cs_old.position.x, p_cs_mid.position.y - p_cs_old.position.y);
        let v_curr = (p0.position.x - p_cs_mid.position.x, p0.position.y - p_cs_mid.position.y);
        let l_old = (v_old.0 * v_old.0 + v_old.1 * v_old.1).sqrt();
        let l_curr = (v_curr.0 * v_curr.0 + v_curr.1 * v_curr.1).sqrt();
        if l_old > 40.0 && l_curr > 40.0 {
            let dot = (v_old.0 * v_curr.0 + v_old.1 * v_curr.1) / (l_old * l_curr);
            if dot < -0.2 {
                counterstrafe_detected = 1.0;
                tgt_accel_lat = (l_curr + l_old) / 8.0;
                // Find how many ticks before event the shooter view stepped sharply towards new lead
                let mut r_ticks = 16.0f32;
                for i in (at_idx.saturating_sub(8)..=at_idx).rev() {
                    if lead.get(i) < target_angular_size * 2.0 {
                        r_ticks = (s0.tick.saturating_sub(shooter_samples.at(i).tick)) as f32;
                    }
                }
                reaction_ticks = r_ticks;
            }
        }
    }

    // Tracking residual vs predicted motion
    let trk_lead_resid = (err_lead - err_lead_m2).abs();

    Some([
        err_lead,
        direct_scaled,
        err_lead_rel,
        err_lead_hu,
        lead_gain,
        err_lead_m1,
        err_lead_m2,
        err_lead_m4,
        err_lead_p1,
        err_lead_p2,
        ballistic_pitch_diff,
        step_event,
        step_pre_med,
        stillness,
        jerk,
        max_step_pre,
        post_step,
        t_on_lead,
        tgt_accel_lat,
        counterstrafe_detected,
        reaction_ticks,
        trk_lead_resid,
        dist,
        tgt_speed,
        err_direct,
    ])
}

impl MlPlainProjectile {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_score".to_string(), Parameter::Float(0.69)),
                ("min_events".to_string(), Parameter::Int(5)),
                ("max_detections".to_string(), Parameter::Int(20)),
            ]),
            pids_outdated: true,
            recorder_pid: NO_PID,
            ..Default::default()
        }
    }

    /// Notes the recorder as soon as the state knows who it is.
    #[inline]
    fn find_recorder(&mut self, state: &CheatAnalyserState) {
        if self.recorder.is_none() && !state.is_stv {
            self.recorder = match state.local_entity {
                // `resolve_recorder_sid` without parsing the SteamID
                Some(local) => state
                    .fast
                    .player_index(local)
                    .and_then(|index| state.fast.players.get(index))
                    .map(|fast| fast.sid)
                    .filter(|&sid| sid >= 76561197960265728),
                None => resolve_recorder_sid(state),
            };
        }
        if self.recorder_pid == NO_PID {
            if let Some(sid) = self.recorder {
                self.recorder_pid = state.fast.pid(sid);
            }
        }
    }

    #[inline]
    fn update_pids(&mut self, state: &CheatAnalyserState) {
        if self.pids_outdated || self.pids.len() != state.players.len() {
            self.pids_outdated = false;
            self.pids.clear();
            self.pids.extend(state.players.iter().enumerate().map(|(index, player)| player_pid(index, player, state)));
        }
    }

    /// The player an event is aimed at: the one who was hit, else the closest to the view direction.
    fn find_target(&self, pending: &PendingEvent, s0: &Sample, state: &CheatAnalyserState) -> Option<u16> {
        if let Some(hint) = pending.target_hint.filter(|&hint| hint != pending.attacker) {
            if self.players.get(hint).is_some_and(|history| history.positions.pushed > 0) {
                return Some(hint);
            }
        }
        // Exact angle ties are common (players stay in `players` at their last position, and two players
        // can share one), so they are broken by the fresher position record, then the lower SteamID.
        let mut best_target = None;
        let mut best_angle = 45.0f32;
        let mut best_tie_key = (0u32, 0u64);
        // Tangent of the best angle with a margin: above it the exact angle can't matter
        let mut max_tangent = TANGENT_MARGIN;
        for (pid, history) in self.players.iter() {
            let Some(p) = history.positions.last() else { continue };
            if pid == pending.attacker || (p.team == s0.team && pending.kind != WeaponKind::Crossbow) {
                continue;
            }
            let to = (p.position.x - s0.eye.x, p.position.y - s0.eye.y, p.position.z - s0.eye.z);
            let dist = (to.0 * to.0 + to.1 * to.1 + to.2 * to.2).sqrt();
            if dist > MAX_DISTANCE || dist < MIN_DISTANCE {
                continue;
            }
            let (cross, dot) = cross_and_dot(s0.dir, to);
            if dot <= 0.0 || cross > max_tangent * dot {
                continue;
            }
            let ang = angle_between(s0.dir, to);
            let tie_key = (p.tick, state.fast.sid(pid));
            let wins_tie = best_target.is_some()
                && ang == best_angle
                && (tie_key.0 > best_tie_key.0 || (tie_key.0 == best_tie_key.0 && tie_key.1 < best_tie_key.1));
            if ang < best_angle || wins_tie {
                best_angle = ang;
                best_target = Some(pid);
                best_tie_key = tie_key;
                max_tangent = cross / dot * TANGENT_MARGIN;
            }
        }
        best_target
    }

    fn flush_pending(&mut self, state: &CheatAnalyserState) {
        let current_tick = u32::from(state.tick);
        let mut remaining = 0;
        for index in 0..self.pending.len() {
            let pending = self.pending[index];
            let Some(shooter) = self.players.get(pending.attacker).filter(|history| history.positions.pushed > 0) else {
                continue;
            };
            let has_post = shooter
                .samples
                .last()
                .is_some_and(|s| s.tick >= pending.tick.wrapping_add(POST_EVENT_SAMPLES as u32));
            if !has_post && current_tick.saturating_sub(pending.tick) < 30 {
                self.pending[remaining] = pending;
                remaining += 1;
                continue;
            }
            let Some(at_idx) = shooter.samples.first_from(i64::from(pending.tick)) else {
                continue;
            };
            let Some(target) = self.find_target(&pending, shooter.samples.at(at_idx), state) else {
                continue;
            };
            let Some(target_history) = self.players.get(target) else {
                continue;
            };
            if let Some(features) = evaluate_event(pending.kind, at_idx, &shooter.samples, &target_history.positions) {
                let weapon = state.fast.weapon_names.get(usize::from(pending.weapon));
                let record = EventRecord {
                    tick: pending.tick,
                    attacker: state.fast.sid(pending.attacker),
                    target: state.fast.sid(target),
                    weapon: weapon.cloned().unwrap_or_default(),
                    kind: pending.kind,
                    features,
                    score: f32::NAN,
                };
                self.events.push(record);
            }
        }
        self.pending.truncate(remaining);
    }

    /// A projectile entered the snapshot.
    fn projectile_entered(
        &mut self,
        class_kind: WeaponKind,
        key: (u32, u16),
        own_props: &[Prop],
        props: &[Prop],
        state: &CheatAnalyserState,
        tick: u32,
    ) {
        let Some(owner) = owner_of(own_props, state) else {
            return;
        };
        self.update_pids(state);
        let (Some(player), Some(fast), Some(&pid)) = (state.players.get(owner), state.fast.players.get(owner), self.pids.get(owner)) else {
            return;
        };
        if pid == NO_PID || pid == self.recorder_pid || !player.in_pvs || player.state != PlayerState::Alive {
            return;
        }
        // a key seen recently: the projectile re-entered the PVS
        if self.seen_projectiles.get(&key).is_some_and(|&first| tick.saturating_sub(first) < KEY_EXPIRY_TICKS) {
            return;
        }
        self.seen_projectiles.insert(key, tick);
        self.seen_serial_zero |= key.1 == 0;
        let origin = find_prop(props, &[ROCKET_ORIGIN, GRENADE_ORIGIN, ENTITY_ORIGIN], PropValue::vector);
        let eye = eye_position(player);
        if origin.is_some_and(|o| ((o.x - eye.x).powi(2) + (o.y - eye.y).powi(2) + (o.z - eye.z).powi(2)).sqrt() > MAX_LAUNCH_DISTANCE) {
            return;
        }
        let actual_kind = self.weapon_kinds.get(state, fast.weapon, classify_weapon);
        if !actual_kind.matches_launch(class_kind) {
            return;
        }
        self.pending.push(PendingEvent { tick, attacker: pid, weapon: fast.weapon, kind: actual_kind, target_hint: None });
    }
}

impl<'a> CheatAlgorithm<'a> for MlPlainProjectile {
    fn algorithm_name(&self) -> &str {
        "fidoo/ml_plain_projectile"
    }

    // Never hidden by the global sliding window: aggregates its evidence per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn tooltip(&self) -> &'static str {
        "Scores projectile aim and flamethrower tracking separately for each weapon type. The event minimum applies to each type."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }

    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn needs_command_queues(&self) -> bool {
        false
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        // TempEntities only for `find_recorder`
        Ok(vec![
            MessageType::PacketEntities,
            MessageType::GameEvent,
            MessageType::TempEntities,
        ])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![PropInterest { class: |name| projectile_kind(name) != WeaponKind::Other, props: PROPS }])
    }

    fn init(&mut self) -> Result<(), Error> {
        let params = std::mem::take(&mut self.params);
        *self = Self::new();
        self.params = params;
        Ok(())
    }

    fn on_string_entry(&mut self, table: &str, _: usize, _: &StringTableEntry, _: &CheatAnalyserState) -> Result<Vec<Detection>, Error> {
        self.pids_outdated |= table == "userinfo";
        Ok(Vec::new())
    }

    fn on_entities(&mut self, frame: &Frame, state: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        self.find_recorder(state);
        self.projectiles.sync(frame.tables, projectile_kind);
        for entity in frame.entities {
            match entity.update {
                UpdateType::Preserve | UpdateType::Leave => {}
                UpdateType::Enter => {
                    let kind = self.projectiles.get(entity.class);
                    if kind != WeaponKind::Other {
                        let key = (entity.index, entity.serial);
                        self.projectile_entered(kind, key, frame.own_props(entity), frame.props(entity), state, u32::from(tick));
                    }
                }
                UpdateType::Delete => {
                    if self.seen_serial_zero {
                        self.seen_projectiles.remove(&(entity.index, entity.serial));
                    }
                }
            }
        }
        Ok(Vec::new())
    }

    fn on_temp_entities(&mut self, _: &TempFrame, state: &CheatAnalyserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        self.find_recorder(state);
        Ok(Vec::new())
    }

    fn on_message(&mut self, message: &Message, state: &CheatAnalyserState, _: &ParserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        self.find_recorder(state);
        let Message::GameEvent(GameEventMessage { event, .. }) = message else {
            return Ok(Vec::new());
        };
        match event {
            GameEvent::PlayerConnectClient(_) => self.pids_outdated = true,
            GameEvent::PlayerHurt(hurt) if hurt.weapon_id == WEAPON_ID_FLAMETHROWER && hurt.attacker != hurt.user_id => {
                let (Some(attacker), Some(victim)) = (state.fast.pid_of_userid(hurt.attacker), state.fast.pid_of_userid(hurt.user_id)) else {
                    return Ok(Vec::new());
                };
                if attacker == self.recorder_pid {
                    return Ok(Vec::new());
                }
                let tick = u32::from(tick);
                // Afterburn may continue long after the attacker has switched weapons.
                self.update_pids(state);
                let Some(player) = self.pids.iter().position(|&pid| pid == attacker).and_then(|index| state.fast.players.get(index)) else {
                    return Ok(Vec::new());
                };
                if self.weapon_kinds.get(state, player.weapon, classify_weapon) != WeaponKind::Flame {
                    return Ok(Vec::new());
                }
                let history = self.players.entry(attacker);
                if tick.saturating_sub(history.last_flame_hit) >= 8 {
                    history.last_flame_hit = tick;
                    self.pending.push(PendingEvent {
                        tick,
                        attacker,
                        weapon: player.weapon,
                        kind: WeaponKind::Flame,
                        target_hint: Some(victim),
                    });
                }
            }
            _ => {}
        }
        Ok(Vec::new())
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        let tick = u32::from(state.tick);
        self.update_pids(state);

        for ((player, fast), &pid) in state.fast_players().zip(&self.pids) {
            if !player.in_pvs || pid == NO_PID {
                continue;
            }
            let history = self.players.entry(pid);
            if tick < history.last_tick {
                history.positions.restart = history.positions.pushed;
                history.samples.restart = history.samples.pushed;
            }
            history.last_tick = tick;
            let team = player.team as u8;
            history.positions.push(PositionRecord {
                tick,
                position: player.position,
                team,
                ducking: player.flags & FL_DUCKING != 0,
            });

            let sim_tick = state.fast_sim_tick(player, fast);
            if history.last_sim_tick == Some(sim_tick) {
                continue;
            }
            history.last_sim_tick = Some(sim_tick);
            history.samples.push(Sample {
                sim_tick,
                tick,
                pitch: player.pitch_angle,
                dir: (fast.eye.2, fast.eye.0, -fast.eye.1),
                eye: eye_position(player),
                team,
            });
        }

        if !self.pending.is_empty() {
            self.flush_pending(state);
        }
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let enabled: bool = get_parameter_value(&self.params, "enabled");
        let min_score: f32 = get_parameter_value(&self.params, "min_score");
        let min_events: i32 = get_parameter_value(&self.params, "min_events");
        let max_detections: i32 = get_parameter_value(&self.params, "max_detections");

        // Keep the entire pipeline separate, including the minimum evidence
        // requirement. Two short sequences on different weapons cannot combine.
        let models = MODEL.get_or_init(load_model).as_ref();
        let mut groups = BTreeMap::<(u64, WeaponKind), Vec<u32>>::new();
        for (i, ev) in self.events.iter().enumerate() {
            if ev.attacker != 0 && ev.kind != WeaponKind::Other {
                groups.entry((ev.attacker, ev.kind)).or_default().push(i as u32);
            }
        }
        let mut detections = Vec::new();
        for (&(player, kind), event_indices) in &groups {
            if event_indices.len() < min_events.max(1) as usize {
                continue;
            }
            // Still produce raw features for the dumper if this type has no model.
            let Some(family) = kind.family() else { continue };
            let model = models.and_then(|m| m.get(&family));
            for &i in event_indices {
                let ev = &mut self.events[i as usize];
                ev.score = model.map_or(f32::NAN, |m| m.event.probability(&event_model_input(&ev.features)));
            }
            let mut u_features = Vec::with_capacity(UNIT_FEATURES);
            own_unit_features(&self.events, event_indices, &mut u_features);
            let p_events: Vec<&EventRecord> = event_indices.iter().map(|&i| &self.events[i as usize]).collect();
            let mut incidents = group_incidents(&p_events);
            score_unit_features(&p_events, &incidents, &mut u_features);

            let score = model.map_or(f32::NAN, |m| m.unit.probability(&u_features));
            if enabled && score.is_finite() && score >= min_score {
                incidents.sort_by(|a, b| {
                    let (ra, rb) = (if a.rank.is_nan() { f32::NEG_INFINITY } else { a.rank }, if b.rank.is_nan() { f32::NEG_INFINITY } else { b.rank });
                    rb.total_cmp(&ra).then(a.start.cmp(&b.start))
                });
                for inc in incidents.into_iter().take(max_detections.max(0) as usize) {
                    let ev = p_events[inc.best];
                    detections.push((score, Detection {
                        tick: ev.tick,
                        algorithm: self.algorithm_name().to_string(),
                        player,
                        data: json!({
                            "score": score,
                            "events": event_indices.len(),
                            "weapon": ev.weapon,
                            "weapon_type": format!("{kind:?}"),
                            "weapon_family": format!("{family:?}"),
                            "target": ev.target,
                            "incident_start_tick": inc.start,
                            "incident_end_tick": inc.end,
                            "incident_events": inc.n,
                            "incident_score": inc.rank,
                            "event_score": ev.score,
                            "err_lead_deg": ev.features[0],
                            "err_direct_deg": ev.features[24],
                            "lead_adv_deg": ev.features[24] - ev.features[0],
                            "lead_gain": ev.features[IDX_LEAD_GAIN],
                            "stillness": ev.features[13],
                            "jerk": ev.features[14],
                            "reaction_ticks": ev.features[20],
                            "dist": ev.features[22],
                        }),
                    }));
                }
            }
            self.units.push(UnitRecord {
                player,
                kind,
                n_events: event_indices.len(),
                features: u_features,
                score,
            });
        }

        // Preserve the per-player output limit across all qualifying types.
        detections.sort_by(|(a, x), (b, y)| x.player.cmp(&y.player).then_with(|| b.total_cmp(a)));
        let mut counts = FxHashMap::default();
        Ok(detections.into_iter().filter_map(|(_, d)| {
            let count = counts.entry(d.player).or_insert(0);
            *count += 1;
            (*count <= max_detections).then_some(d)
        }).collect())
    }
}

/// Unit features that only need the events' own features: quantiles of the columns and shares of events
fn own_unit_features(events: &[EventRecord], event_indices: &[u32], u_features: &mut Vec<f32>) {
    let mut snap_count = 0;
    let mut precise_count = 0;
    let mut lead_dom_count = 0;
    let mut instant_reaction_count = 0;
    let mut cs_count = 0;
    let mut corner_osc_count = 0;
    for &index in event_indices {
        let features = &events[index as usize].features;
        if features[IDX_STILLNESS] >= 4.0 && features[IDX_STEP_EVENT] >= 2.0 && features[IDX_ERR_LEAD_REL] <= 1.0 {
            snap_count += 1;
        }
        if features[IDX_ERR_LEAD_REL] <= 0.4 {
            precise_count += 1;
        }
        if features[IDX_LEAD_GAIN] >= 0.5 {
            lead_dom_count += 1;
        }
        if features[IDX_CS_DETECTED] > 0.5 {
            cs_count += 1;
            if features[IDX_REACTION_TICKS] <= 3.0 {
                instant_reaction_count += 1;
            }
        }
        if features[IDX_JERK] >= 8.0 && features[0] <= 3.0 {
            corner_osc_count += 1;
        }
    }

    u_features.resize(AGGREGATED * 3, f32::NAN);
    let mut column = Vec::with_capacity(event_indices.len());
    for i in 0..AGGREGATED {
        column.clear();
        column.extend(event_indices.iter().map(|&index| events[index as usize].features[i]).filter(|v| !v.is_nan()));
        column.sort_unstable_by(f32::total_cmp);
        u_features[i] = sorted_quantile(&column, 0.5);
        u_features[AGGREGATED + i] = sorted_quantile(&column, 0.10);
        u_features[AGGREGATED * 2 + i] = sorted_quantile(&column, 0.90);
    }

    let n = event_indices.len() as f32;
    u_features.push(snap_count as f32 / n);
    u_features.push(precise_count as f32 / n);
    u_features.push(lead_dom_count as f32 / n);
    u_features.push(if cs_count > 0 { instant_reaction_count as f32 / cs_count as f32 } else { 0.0 });
    u_features.push(corner_osc_count as f32 / n);
}

/// Unit features made of the event model's scores
fn score_unit_features(events: &[&EventRecord], incidents: &[Incident], u_features: &mut Vec<f32>) {
    let mut es: Vec<f32> = events.iter().map(|ev| ev.score).filter(|v| !v.is_nan()).collect();
    let es_mean = if es.is_empty() { f32::NAN } else { es.iter().sum::<f32>() / es.len() as f32 };
    u_features.push(median(&mut es));
    // `es` is sorted now
    u_features.push(sorted_quantile(&es, 0.90));
    u_features.push(es_mean);
    let top = &es[es.len().saturating_sub(3)..];
    u_features.push(if top.is_empty() { f32::NAN } else { top.iter().sum::<f32>() / top.len() as f32 });
    let mut inc_scores: Vec<f32> = incidents.iter().filter(|i| i.n >= 2).map(|i| i.rank).filter(|v| !v.is_nan()).collect();
    u_features.push(inc_scores.iter().copied().fold(f32::NAN, f32::max));
    u_features.push(median(&mut inc_scores));
}

/// Consecutive events of one player against the same target (gaps up to `INCIDENT_GAP_TICKS`)
struct Incident {
    start: u32,
    end: u32,
    n: usize,
    /// index (into the player's events) of the event with the highest event model score
    best: usize,
    /// mean event model score of the incident's events
    rank: f32,
    sum: f32,
}

/// Groups a player's events (in tick order) into incidents per target
fn group_incidents(events: &[&EventRecord]) -> Vec<Incident> {
    let mut order: Vec<usize> = (0..events.len()).collect();
    order.sort_by_key(|&i| (events[i].tick, i));
    let mut incidents: Vec<Incident> = Vec::new();
    let mut open: FxHashMap<u64, usize> = FxHashMap::default();
    for i in order {
        let ev = events[i];
        match open.get(&ev.target).copied() {
            Some(k) if ev.tick.saturating_sub(incidents[k].end) <= INCIDENT_GAP_TICKS => {
                let inc = &mut incidents[k];
                inc.end = ev.tick;
                inc.n += 1;
                inc.sum += ev.score;
                if ev.score > events[inc.best].score || events[inc.best].score.is_nan() {
                    inc.best = i;
                }
            }
            _ => {
                open.insert(ev.target, incidents.len());
                incidents.push(Incident { start: ev.tick, end: ev.tick, n: 1, best: i, rank: f32::NAN, sum: ev.score });
            }
        }
    }
    for inc in &mut incidents {
        inc.rank = inc.sum / inc.n as f32;
    }
    incidents
}

#[derive(Deserialize)]
struct ModelJson {
    families: BTreeMap<WeaponFamily, WeaponModelJson>,
}

#[derive(Deserialize)]
struct WeaponModelJson {
    unit: BoosterJson,
    event: BoosterJson,
}

struct Model {
    unit: Forest,
    event: Forest,
}

fn load_model() -> Option<BTreeMap<WeaponFamily, Model>> {
    let raw = include_str!("../../../assets/ml_plain_projectile_model.json");
    let parsed: ModelJson = serde_json::from_str(raw).ok()?;
    let mut models = BTreeMap::new();
    for (family, WeaponModelJson { unit, event }) in parsed.families {
        if unit.trees.is_empty() || event.trees.is_empty()
            || unit.features != unit_feature_names() || event.features != event_model_feature_names() {
            return None;
        }
        models.insert(family, Model {
            unit: Forest::new(&unit.trees, UNIT_FEATURES, Compare::F64)?,
            event: Forest::new(&event.trees, AGGREGATED, Compare::F64)?,
        });
    }
    (!models.is_empty()).then_some(models)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(tick: u32, target: u64, score: f32) -> EventRecord {
        EventRecord { tick, attacker: 1, target, weapon: String::new(), kind: WeaponKind::Flame, features: [0.0; EVENT_FEATURES.len()], score }
    }

    #[test]
    fn launches_require_a_compatible_damaging_weapon() {
        use WeaponKind::*;
        for name in ["Battalion's Backup", "Rocket Jumper", "Sticky Jumper", "Shotgun", "unknown", "Flame Thrower"] {
            assert!(!classify_weapon(name).matches_launch(Pipe), "{name}");
            assert!(!classify_weapon(name).matches_launch(Rocket), "{name}");
        }
        assert!(classify_weapon("Direct Hit").matches_launch(Rocket));
        assert!(classify_weapon("Loose Cannon").matches_launch(Pipe));
        assert!(classify_weapon("Stickybomb Launcher").matches_launch(Pipe));
        assert!(classify_weapon("FlareGun").matches_launch(Flare));
        assert!(classify_weapon("ShotgunBuildingRescue").matches_launch(Huntsman));
        assert_ne!(classify_weapon("Rescue Ranger"), classify_weapon("Huntsman"));
        assert!(!classify_weapon("Rocket Launcher").matches_launch(Flare));
        assert_eq!(classify_weapon("Degreaser"), Flame);
    }

    #[test]
    fn families_share_models_without_changing_physics() {
        use WeaponFamily::*;
        use WeaponKind::*;
        for (family, kinds) in [
            (Rockets, &[Rocket, DirectHit, LibertyLauncher][..]),
            (Grenades, &[Pipe, LochNLoad]),
            (Stickies, &[Sticky]),
            (Cannon, &[LooseCannon]),
            (Flames, &[Flame]),
            (Flares, &[Flare]),
            (Bolts, &[Crossbow, RescueRanger]),
            (Bows, &[Huntsman]),
            (Syringes, &[Syringe]),
        ] {
            for kind in kinds {
                assert_eq!(kind.family(), Some(family));
            }
        }
        assert_eq!(Other.family(), None);
        assert!(DirectHit.physics().unwrap().speed > Rocket.physics().unwrap().speed);
        assert!(Crossbow.physics().unwrap().heals_team);
        assert!(!RescueRanger.physics().unwrap().heals_team);
    }

    #[test]
    fn lead_gain_is_scale_invariant_and_small_offsets_are_suppressed() {
        for angle in [5.0, 10.0, 15.0] {
            let scaled = scaled_lead_errors(angle, angle, 0.0, angle, 1.0);
            assert_eq!(scaled, (1.0, 1.0));
            assert_eq!(scaled_lead_errors(0.0, 0.0, angle, angle, 1.0).1, -1.0);
            assert_eq!(scaled_lead_errors(angle, angle, angle, angle, 1.0).1, 0.0);
        }
        assert_eq!(scaled_lead_errors(0.0, 5.0, 5.0, 0.0, 0.0), (0.0, 0.0));
        assert_eq!(scaled_lead_errors(0.25, 0.25, 0.0, 0.25, 1.0).1, 0.25);
    }

    #[test]
    fn shared_rocket_model_keeps_distinct_counts_and_incidents() {
        let run = |n: u32| {
            let mut algo = MlPlainProjectile::new();
            algo.params.insert("min_score".into(), Parameter::Float(0.0));
            for i in 0..n {
                for kind in [WeaponKind::Rocket, WeaponKind::DirectHit] {
                    let mut e = ev(i, 2, 0.0);
                    e.kind = kind;
                    algo.events.push(e);
                }
            }
            algo.finish().unwrap()
        };
        assert!(run(4).is_empty());
        let hits = run(5);
        assert_eq!(hits.len(), 2);
        assert_ne!(hits[0].data["weapon_type"], hits[1].data["weapon_type"]);
        assert_eq!(hits[0].data["score"], hits[1].data["score"]);
        for hit in hits {
            assert_eq!(hit.data["weapon_family"], "Rockets");
            assert_eq!(hit.data["events"], 5);
            assert_eq!(hit.data["incident_events"], 5);
        }
    }

    #[test]
    fn command_storage_is_skipped_only_without_consumers() {
        use crate::base::cheat_analyser_base::CheatAnalyser;
        use tf_demo_parser::demo::packet::consolecmd::ConsoleCmdPacket;
        struct Consumer;
        impl<'a> CheatAlgorithm<'a> for Consumer {
            fn algorithm_name(&self) -> &str { "consumer" }
        }
        let mut solo = CheatAnalyser::new(vec![Box::new(MlPlainProjectile::new())]);
        let mut mixed = CheatAnalyser::new(vec![Box::new(MlPlainProjectile::new()), Box::new(Consumer)]);
        let cmd = ConsoleCmdPacket { tick: 1.into(), command: "test".into() };
        for _ in 0..256 {
            solo.handle_console_cmd(cmd.clone()).unwrap();
            mixed.handle_console_cmd(cmd.clone()).unwrap();
        }
        assert!(solo.state.console_cmds.is_empty());
        assert!(mixed.handle_console_cmd(cmd).is_err());
    }

    #[test]
    fn short_sequences_cannot_combine_across_weapons() {
        let mut algo = MlPlainProjectile::new();
        for i in 0..8 {
            let mut e = ev(i, 2, 0.0);
            if i % 2 == 0 {
                e.kind = WeaponKind::Rocket;
            }
            algo.events.push(e);
        }
        assert!(algo.finish().unwrap().is_empty());
        assert!(algo.units.is_empty());
    }

    #[test]
    fn mixed_weapons_keep_independent_scores_and_incidents() {
        let run = |mixed: bool, cap: i32| {
            let mut algo = MlPlainProjectile::new();
            algo.params.insert("min_score".into(), Parameter::Float(0.0));
            algo.params.insert("max_detections".into(), Parameter::Int(cap));
            for i in 0..6 {
                algo.events.push(ev(2 * i, 2, 0.0));
                if mixed {
                    let mut e = ev(2 * i + 1, 2, 0.0);
                    e.kind = WeaponKind::Rocket;
                    e.features[0] = 45.0;
                    algo.events.push(e);
                }
            }
            algo.finish().unwrap()
        };
        let alone = run(false, 20);
        let both = run(true, 20);
        assert_eq!((alone.len(), both.len()), (1, 2));
        let flame = both.iter().find(|d| d.data["weapon_type"] == "Flame").unwrap();
        assert_eq!(flame.data, alone[0].data);
        assert_eq!(flame.data["incident_events"], 6);
        let rocket = both.iter().find(|d| d.data["weapon_type"] == "Rocket").unwrap();
        assert_eq!(rocket.data["events"], 6);
        assert_eq!(rocket.data["err_lead_deg"], 45.0);
        assert_eq!(run(true, 1).len(), 1);
    }

    #[test]
    fn incidents_group_per_target_and_gap() {
        let events = [ev(100, 2, 0.2), ev(110, 3, 0.9), ev(120, 2, 0.6), ev(120 + INCIDENT_GAP_TICKS + 1, 2, 0.1)];
        let refs: Vec<&EventRecord> = events.iter().collect();
        let inc = group_incidents(&refs);
        assert_eq!(inc.len(), 3);
        // target 2, ticks 100-120: mean of 0.2 and 0.6, best = the 0.6 event
        assert_eq!((inc[0].start, inc[0].end, inc[0].n, inc[0].best), (100, 120, 2, 2));
        assert!((inc[0].rank - 0.4).abs() < 1e-6);
        assert_eq!((inc[1].n, inc[1].best), (1, 1));
        assert_eq!(inc[2].start, 120 + INCIDENT_GAP_TICKS + 1);
    }

    #[test]
    fn feature_name_counts() {
        assert_eq!(unit_feature_names().len(), AGGREGATED * 3 + 5 + 6);
        assert_eq!(event_model_feature_names().len(), AGGREGATED);
    }

    #[test]
    fn kinematics_gated_off_lead() {
        assert_eq!(EVENT_FEATURES[*KINEMATIC.start()], "step_event");
        assert_eq!(EVENT_FEATURES[*KINEMATIC.end()], "post_step");
        let mut f = [1.0f32; EVENT_FEATURES.len()];
        f[IDX_ERR_LEAD_REL] = KINEMATIC_GATE_REL;
        assert_eq!(event_model_input(&f), f[..AGGREGATED], "on the lead: unchanged");
        f[IDX_ERR_LEAD_REL] = 3.0;
        assert_eq!(event_model_input(&f), f[..AGGREGATED], "off the lead but the view holds: unchanged");
        f[IDX_POST_STEP] = KINEMATIC_HOLD_STEP + 1.0;
        let x = event_model_input(&f);
        assert!(KINEMATIC.clone().all(|i| x[i].is_nan()));
        assert!((0..AGGREGATED).filter(|i| !KINEMATIC.contains(i)).all(|i| !x[i].is_nan()));
    }

    #[test]
    fn embedded_model_loads() {
        assert!(MODEL.get_or_init(load_model).is_some(), "model feature names must match the Rust lists");
    }
}
