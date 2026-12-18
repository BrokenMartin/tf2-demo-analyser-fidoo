//! Every snapshot of all players goes into one shared ring of frames. Which of them belong to a
//! player's history (duplicates, expiry) is only worked out when a launch is evaluated, and most
//! launches are settled by the view they were fired with.

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::message::packetentities::EntityId;
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{
    viewangle_delta, wrap_360, ClassMap, FastPlayer, Frame, Memo, PerPlayer, PropCodes, PropInterest, PropPattern,
    PropValue, NO_PID,
};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{angle_delta, angles_to_unit_vec, handle_to_entid, unit_vec_angle_delta, FxHashMap};

const HISTORY_TICKS: u32 = 40;
/// Largest distance (ticks) between a launch and the views it is compared with
const MAX_LOOKAROUND: u32 = 32;
const TELEPORT_THRESHOLD: f32 = 400.0;
/// Fastest view turn (degrees per tick) accepted as evidence of how far a flick can reach.
const MAX_FLICK_SPEED: f32 = 90.0;
/// A hidden launch must continue the incoming mouse motion: cosine to it, or a small sideways
/// offset (degrees) for launches just past the previous view.
const MIN_FLICK_ALIGNMENT: f32 = 0.8;
const MAX_FLICK_SIDEWAYS: f32 = 8.0;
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

/// Upward speed of `CTFGrenadePipebombProjectile::Create`
const PIPE_UP: f32 = 200.0;

// Standard and transition eye heights: ducking (45), intermediate crouch transitions, and standing (68, 72)
const EYE_HEIGHTS: [f32; 6] = [45.0, 50.0, 56.0, 62.0, 68.0, 72.0];

// Candidate target convergence distances in Hammer Units
const CANDIDATE_DISTANCES: [f32; 9] = [
    24.0, 48.0, 96.0, 192.0, 384.0, 768.0, 1536.0, 2000.0, 4000.0,
];

/// The dot product of two directions and the one of their angles converted to unit vectors
/// (`angle_delta(vector_angles(a), vector_angles(b))`) differ by less than this.
const DOT_ERROR: f32 = 4e-6;
/// Views closer than the tolerance of `same_view` change the dot product by less than this.
const VIEW_TOLERANCE_DOT: f32 = 1e-4;

const ROCKET: u8 = 1;
const PIPEBOMB: u8 = 2;
const FIREBALL: u8 = 4;
const ARROW: u8 = 7;
const ORB: u8 = 10;
/// Accepted projectiles; the number of a class is its position here plus one
const PROJECTILES: [&str; 10] = [
    "CTFProjectile_Rocket",
    "CTFGrenadePipebombProjectile",
    "CTFProjectile_Flare",
    "CTFProjectile_BallOfFire",
    "CTFProjectile_HealingBolt",
    "CTFProjectile_Syringe",
    "CTFProjectile_Arrow",
    "CTFProjectile_EnergyBall",
    "CTFProjectile_EnergyRing",
    "CTFProjectile_MechanicalArmOrb",
];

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

    fn integer(&self, codes: &[usize]) -> Option<i64> {
        codes.iter().find_map(|&code| self.0[code].and_then(PropValue::int))
    }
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

#[derive(Default)]
struct AimingTracker {
    /// `NotAiming` right before a run starts makes the run's start exact.
    status: AimingStatus,
    /// Only valid while `status` is `Aiming`
    current: AimingRun,
    last: Option<AimingRun>,
}

impl AimingTracker {
    #[inline(always)]
    fn update(&mut self, tick: u32, status: AimingStatus) {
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

    /// Charge length (ticks) of the aiming run released at `tick`: Some(None) when its start is
    /// unknown, None when no such run was seen.
    fn charge_ticks(&self, tick: u32) -> Option<Option<u32>> {
        let run = if self.status == AimingStatus::Aiming {
            self.current
        } else {
            self.last
                .filter(|run| tick.saturating_sub(run.end) <= BOW_RELEASE_SLACK_TICKS)?
        };
        Some(run.start.map(|start| run.end.max(tick).saturating_sub(start)))
    }
}

/// In PVS, alive and not taunting
const USABLE: u8 = 1;
const TAUNTING: u8 = 2;

#[derive(Clone, Copy)]
struct PlayerSnapshot {
    position: Vector,
    yaw: f32,
    pitch: f32,
    /// Raw 8-bit networked simtime. Only compared between snapshots of the same tick, where raw
    /// equality is exact; decoding needs the server tick, which is stale in on_entities.
    simtime: u16,
    pid: u16,
    flags: u8,
}

impl PlayerSnapshot {
    #[inline(always)]
    fn new(player: &Player, pid: u16) -> Self {
        let taunting = is_taunting(player);
        let usable = player.in_pvs & (player.state == PlayerState::Alive) & !taunting;
        Self {
            position: player.position,
            yaw: player.view_angle,
            pitch: player.pitch_angle,
            simtime: player.simtime,
            pid,
            flags: u8::from(usable) * USABLE | u8::from(taunting) * TAUNTING,
        }
    }

    /// A snapshot of the same tick that adds nothing to this one
    fn repeated_by(&self, next: &Self) -> bool {
        self.simtime == next.simtime && same_view(self.yaw, self.pitch, self.position, next.yaw, next.pitch, next.position)
    }
}

fn same_view(yaw: f32, pitch: f32, position: Vector, next_yaw: f32, next_pitch: f32, next_position: Vector) -> bool {
    (yaw - next_yaw).abs() < 0.001
        && (pitch - next_pitch).abs() < 0.001
        && vector_length(position - next_position) < 0.01
}

#[inline(always)]
fn is_taunting(player: &Player) -> bool {
    player.cond & (1 << 14 | 1 << 7) != 0
}

/// The snapshots of all players at one time, in the order of `CheatAnalyserState::players`
/// (players without a SteamID have `NO_PID`).
#[derive(Clone, Default)]
struct HistoryFrame {
    tick: u32,
    /// A player is in it more than once, or not at the usual index
    scan: bool,
    players: Vec<PlayerSnapshot>,
}

impl HistoryFrame {
    /// The snapshots of a player, who is usually at `index`
    #[inline(always)]
    fn of_player(&self, pid: u16, index: usize) -> impl Iterator<Item = &PlayerSnapshot> {
        let single = match self.players.get(index) {
            Some(snapshot) if !self.scan && snapshot.pid == pid => Some(index..index + 1),
            _ => None,
        };
        let range = single.unwrap_or(0..self.players.len());
        self.players[range].iter().filter(move |snapshot| snapshot.pid == pid)
    }
}

/// The view histories of all players: per player the snapshots of the last `HISTORY_TICKS`, where
/// old ones are only dropped from the front. Signon packets carry unrelated, usually much higher
/// ticks, and their snapshots keep a history from being trimmed until the demo reaches those ticks.
struct History {
    /// Ring with a power-of-two size; `first..end` are the frames since the tick last went back
    ring: Vec<HistoryFrame>,
    first: usize,
    end: usize,
    last_tick: u32,
    /// Frames from before the tick went back that some player's history still starts with
    stale: Vec<HistoryFrame>,
    /// Per player: the first of `stale` in the history
    stale_start: PerPlayer<usize>,
    /// Pids of the latest frame
    pids: Vec<u16>,
    /// Some pid is twice in `pids`: a reconnected player whose old entity still has the userinfo
    shared_pids: bool,
}

impl Default for History {
    fn default() -> Self {
        Self {
            ring: vec![HistoryFrame::default(); 128],
            first: 0,
            end: 0,
            last_tick: 0,
            stale: Vec::new(),
            stale_start: PerPlayer::default(),
            pids: Vec::new(),
            shared_pids: false,
        }
    }
}

impl History {
    /// A frame for `tick` to be filled. `needed` is the first tick a waiting launch looks at.
    #[inline]
    fn push(&mut self, tick: u32, needed: u32) -> &mut HistoryFrame {
        if tick < self.last_tick {
            self.ticks_went_back();
        }
        self.last_tick = tick;
        if self.end - self.first == self.ring.len() {
            // Launches from now on look back at most MAX_LOOKAROUND ticks, untrimmed or not
            let needed = needed.min(tick.saturating_sub(HISTORY_TICKS.max(MAX_LOOKAROUND)));
            if self.ring[self.first % self.ring.len()].tick < needed {
                self.first += 1;
            } else {
                self.grow();
            }
        }
        let index = self.end & (self.ring.len() - 1);
        self.end += 1;
        let frame = &mut self.ring[index];
        frame.tick = tick;
        frame
    }

    #[cold]
    fn grow(&mut self) {
        let size = self.ring.len();
        let mut ring = vec![HistoryFrame::default(); size * 2];
        for index in self.first..self.end {
            ring[index % (size * 2)] = std::mem::take(&mut self.ring[index % size]);
        }
        self.ring = ring;
    }

    fn frame(&self, index: usize) -> &HistoryFrame {
        &self.ring[index & (self.ring.len() - 1)]
    }

    /// Trims the histories with the last tick before the change and starts a new ring. A history
    /// that is still held back by older frames loses those the ring has dropped, which only
    /// matters when ticks that were gone over twice come a third time.
    #[cold]
    fn ticks_went_back(&mut self) {
        let trimmed = (self.first..self.end)
            .position(|index| !self.is_expired(self.frame(index).tick))
            .unwrap_or(self.end - self.first);
        let offset = self.stale.len();
        let mut known = self.pids.iter().copied().filter(|&pid| pid != NO_PID).max().map_or(0, |pid| pid + 1);
        for index in self.first..self.end {
            for snapshot in &self.frame(index).players {
                if snapshot.pid != NO_PID {
                    known = known.max(snapshot.pid + 1);
                }
            }
        }
        for pid in 0..known {
            if !self.is_held_back(pid) {
                *self.stale_start.entry(pid) = offset + trimmed;
            }
        }
        for index in self.first..self.end {
            let frame = self.frame(index).clone();
            self.stale.push(frame);
        }
        self.first = self.end;
    }

    /// Whether every snapshot of the player with the current tick is usable
    fn is_usable_now(&self, pid: u16, index: usize) -> bool {
        (self.first..self.end)
            .rev()
            .map(|index| self.frame(index))
            .take_while(|frame| frame.tick == self.last_tick)
            .all(|frame| frame.of_player(pid, index).all(|snapshot| snapshot.flags & USABLE != 0))
    }

    fn is_expired(&self, tick: u32) -> bool {
        self.last_tick.saturating_sub(tick) > HISTORY_TICKS
    }

    /// Whether the history still starts with one of the `stale` frames
    fn is_held_back(&mut self, pid: u16) -> bool {
        if self.stale.is_empty() {
            return false;
        }
        let mut start = *self.stale_start.entry(pid);
        while let Some(frame) = self.stale.get(start) {
            if !self.is_expired(frame.tick) && frame.players.iter().any(|snapshot| snapshot.pid == pid) {
                break;
            }
            start += 1;
        }
        *self.stale_start.entry(pid) = start;
        start < self.stale.len()
    }

    /// Fills `samples` with the usable views of a player in `ticks`.
    fn collect(&mut self, pid: u16, index: usize, launch_tick: u32, ticks: std::ops::RangeInclusive<u32>, samples: &mut Vec<Sample>) -> Found {
        samples.clear();
        let held_back = self.is_held_back(pid);
        let oldest = if held_back { 0 } else { self.last_tick.saturating_sub(HISTORY_TICKS) };
        let mut start = self.end;
        while start > self.first && self.frame(start - 1).tick >= oldest.max(*ticks.start()) {
            start -= 1;
        }
        let mut found = Found { history: held_back, taunting: false };
        let mut previous: Option<(u32, PlayerSnapshot)> = None;
        let stale_start = *self.stale_start.entry(pid);
        let stale = self.stale.get(stale_start..).unwrap_or(&[]);
        for frame in stale.iter().chain((start..self.end).map(|index| self.frame(index))) {
            for snapshot in frame.of_player(pid, index) {
                found.history = true;
                if previous.is_some_and(|(tick, previous)| tick == frame.tick && previous.repeated_by(snapshot)) {
                    continue;
                }
                previous = Some((frame.tick, *snapshot));
                if snapshot.flags & TAUNTING != 0 && frame.tick.abs_diff(launch_tick) <= 2 {
                    found.taunting = true;
                }
                if snapshot.flags & USABLE != 0 && ticks.contains(&frame.tick) {
                    samples.push(Sample {
                        tick: frame.tick,
                        position: snapshot.position,
                        yaw: snapshot.yaw,
                        pitch: snapshot.pitch,
                    });
                }
            }
        }
        if !found.history {
            // Older than `ticks`
            found.history = (self.first..start)
                .rev()
                .map(|index| self.frame(index))
                .take_while(|frame| frame.tick >= oldest)
                .any(|frame| frame.of_player(pid, index).next().is_some());
        }
        found
    }
}

struct Found {
    /// The player has a history at all
    history: bool,
    /// Taunting around the launch
    taunting: bool,
}

/// A view the launch may have been fired with
#[derive(Clone, Copy, Debug)]
struct Sample {
    tick: u32,
    position: Vector,
    yaw: f32,
    pitch: f32,
}

struct LaunchCandidate {
    tick: u32,
    pid: u16,
    /// Index in `CheatAnalyserState::players`
    player_index: usize,
    player: u64,
    player_class: &'static str,
    weapon_name: String,
    player_ping: u16,
    /// Number of the class in `PROJECTILES`
    projectile: u8,
    projectile_entity: u32,
    serial: u32,
    origin: Vector,
    initial_velocity: Vector,
    launch_direction: Vector,
    owner_distance: f32,
    pipe_type: Option<i64>,
    /// Length (ticks) of the TF_COND_AIMING run released with this launch, see `AimingTracker`.
    charge_ticks: Option<Option<u32>>,
    /// The view at the launch explains it
    explained: bool,
}

struct TentativeDetection {
    detection: Detection,
    projectile_entity: u32,
    serial: u32,
}

#[derive(Clone, Copy)]
struct Config {
    angle_threshold: f32,
    lookaround_ticks: u32,
    max_owner_distance: f32,
    minimum_samples: usize,
    hidden_flick_max_gap: u32,
    bow_overcharge_spread: f32,
}

impl Config {
    fn new(params: &Parameters) -> Self {
        Self {
            angle_threshold: get_parameter_value::<f32>(params, "angle_threshold"),
            lookaround_ticks: get_parameter_value::<i32>(params, "lookaround_ticks").max(0) as u32,
            max_owner_distance: get_parameter_value::<f32>(params, "max_owner_distance"),
            minimum_samples: get_parameter_value::<i32>(params, "minimum_samples").max(1) as usize,
            hidden_flick_max_gap: get_parameter_value::<i32>(params, "hidden_flick_max_gap").max(0) as u32,
            bow_overcharge_spread: get_parameter_value::<f32>(params, "bow_overcharge_spread").max(0.0),
        }
    }

    /// Ticks around a launch whose views are compared with it
    fn lookaround(&self, ping: u16) -> u32 {
        let ping_ticks = ((ping as f32 / 15.0).round() as u32).min(20);
        (self.lookaround_ticks + ping_ticks).max(18).min(MAX_LOOKAROUND)
    }
}

pub struct Psilent5 {
    history: History,
    /// Tick of the latest on_entities since the last on_tick: the state hasn't changed since
    recorded: Option<u32>,
    pending: Vec<LaunchCandidate>,
    tentative: Vec<TentativeDetection>,
    /// Tick of the first update by entity and serial number
    observations: FxHashMap<(u32, u32), u32>,
    aiming: PerPlayer<AimingTracker>,
    codes: PropCodes,
    projectiles: ClassMap<u8>,
    trigonometry: Trigonometry,
    samples: Vec<Sample>,
    views: Vec<(View, f32)>,
    config: Option<Config>,
    params: Parameters,
}

impl Psilent5 {
    pub fn new() -> Self {
        Self {
            history: History::default(),
            recorded: None,
            pending: Vec::new(),
            tentative: Vec::new(),
            observations: FxHashMap::default(),
            aiming: PerPlayer::default(),
            codes: PropCodes::default(),
            projectiles: ClassMap::default(),
            trigonometry: Trigonometry::default(),
            samples: Vec::new(),
            views: Vec::new(),
            config: None,
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("angle_threshold".to_string(), Parameter::Float(6.0)),
                ("lookaround_ticks".to_string(), Parameter::Int(18)),
                ("max_owner_distance".to_string(), Parameter::Float(115.0)),
                ("minimum_samples".to_string(), Parameter::Int(2)),
                ("hidden_flick_max_gap".to_string(), Parameter::Int(12)),
                // Random spread (degrees, on pitch and yaw each) of an overcharged Huntsman arrow
                ("bow_overcharge_spread".to_string(), Parameter::Float(6.0)),
            ]),
        }
    }

    fn config(&mut self) -> Config {
        *self.config.get_or_insert_with(|| Config::new(&self.params))
    }

    /// Adds a frame with all players and updates their aiming runs.
    fn record_state(&mut self, state: &CheatAnalyserState, tick: u32) {
        let pids = &mut self.history.pids;
        if pids.len() != state.fast.players.len() || pids.iter().zip(&state.fast.players).any(|(&pid, fast)| pid != fast.pid) {
            pids.clear();
            pids.extend(state.fast.players.iter().map(|fast| fast.pid));
            self.history.shared_pids = has_duplicates(pids);
        }
        let shared = self.history.shared_pids;
        let frame = self.history.push(tick, first_needed_tick(&self.pending));
        frame.scan = shared;
        frame.players.clear();
        let aiming = &mut self.aiming;
        frame.players.extend(state.fast_players().map(|(player, fast)| {
            let pid = fast.pid;
            if pid != NO_PID {
                let status = if !player.in_pvs || player.state != PlayerState::Alive {
                    AimingStatus::Unseen
                } else if player.cond & TF_COND_AIMING != 0 {
                    AimingStatus::Aiming
                } else {
                    AimingStatus::NotAiming
                };
                aiming.entry(pid).update(tick, status);
            }
            PlayerSnapshot::new(player, pid)
        }));
    }

    /// `props` are those of a projectile that entered the PVS.
    fn launch(&mut self, props: &ProjectileProps, projectile: u8, entity: (u32, u32), state: &CheatAnalyserState, tick: u32) {
        // 100% Reliable Networked Owner Verification
        let Some(pid) = resolve_owner(props, state) else {
            return;
        };
        let Some(player_index) = state.fast.players.iter().position(|fast| fast.pid == pid) else {
            return;
        };
        let (Some(player), Some(fast)) = (state.players.get(player_index), state.fast.players.get(player_index)) else {
            return;
        };
        if !player.in_pvs || player.state != PlayerState::Alive || is_taunting(player) {
            return;
        }

        // Projectile spawn origin
        let Some(origin) = props.vector(ORIGIN) else {
            return;
        };
        // Projectile launch velocity / direction
        let Some(initial_velocity) = extract_initial_velocity(projectile, props) else {
            return;
        };
        // Filter out deflected or bounced projectiles
        if props.integer(DEFLECTED).is_some_and(|count| count > 0) || props.integer(TOUCHED).is_some_and(|touched| touched > 0) {
            return;
        }
        let Some(launch_direction) = normalized(initial_velocity) else {
            return;
        };

        // The projectile's launcher weapon is the authoritative attribution. If it is not the
        // weapon the owner is holding now, the projectile was not just fired by this player:
        // it entered our view late (e.g. a sticky laid earlier coming into PVS) while the
        // owner has since switched to another weapon.
        if let Some(launcher) = projectile_launcher(props) {
            if player.active_weapon != Some(launcher) {
                return;
            }
        }
        let weapon_name = state.weapon_name(fast);
        if is_excluded_weapon(weapon_name) {
            return;
        }

        let config = self.config();
        let owner_distance = vector_length(origin - player.position);
        if !owner_distance.is_finite() || owner_distance > config.max_owner_distance {
            return;
        }

        match self.observations.get(&entity) {
            None => {
                self.observations.insert(entity, tick);
            }
            Some(&first_tick) if tick.saturating_sub(first_tick) <= 2 => {
                // Refine candidate within same initial spawn burst across adjacent ticks
            }
            Some(_) => {
                // Re-entering PVS long after initial spawn (e.g. arrow stuck in wall), ignore
                return;
            }
        }

        if self.history.shared_pids {
            // The latest snapshot of this SteamID may be the one of its other entity
            let frame = self.history.push(tick, first_needed_tick(&self.pending));
            frame.scan = true;
            frame.players.clear();
            frame.players.push(PlayerSnapshot::new(player, pid));
        }
        let mut candidate = LaunchCandidate {
            tick,
            pid,
            player_index,
            player: state.fast.sid(pid),
            player_class: player.class_name(),
            weapon_name: weapon_name.to_string(),
            player_ping: player.ping,
            projectile,
            projectile_entity: entity.0,
            serial: entity.1,
            origin,
            initial_velocity,
            launch_direction,
            owner_distance,
            pipe_type: props.integer(PIPE_TYPE),
            charge_ticks: self.aiming.get(pid).and_then(|tracker| tracker.charge_ticks(tick)),
            explained: false,
        };
        candidate.explained = self.history.is_usable_now(pid, player_index) && fired_along_the_view(&candidate, player, fast, &config);
        self.pending.push(candidate);
    }

    fn resolve_pending(&mut self, current_tick: u32, flush: bool) {
        let config = self.config();
        let mut pending = std::mem::take(&mut self.pending);
        pending.retain(|candidate| {
            let lookaround = config.lookaround(candidate.player_ping);
            if !flush && current_tick < candidate.tick.saturating_add(lookaround) {
                return true;
            }
            // The snapshot of the launch is still in the history
            if candidate.explained && !self.history.is_expired(candidate.tick) {
                return false;
            }
            let ticks = candidate.tick.saturating_sub(lookaround)..=candidate.tick.saturating_add(lookaround);
            let found = self.history.collect(candidate.pid, candidate.player_index, candidate.tick, ticks, &mut self.samples);
            if !found.history {
                return !flush;
            }
            if self.samples.len() >= config.minimum_samples && !found.taunting {
                let detection = evaluate_candidate(&config, &self.samples, candidate, &mut self.trigonometry, &mut self.views);
                self.tentative.extend(detection);
            }
            false
        });
        self.pending = pending;
    }
}

impl Default for Psilent5 {
    fn default() -> Self {
        Self::new()
    }
}

impl CheatAlgorithm<'_> for Psilent5 {
    fn algorithm_name(&self) -> &str {
        "fidoo/psilent5"
    }

    fn tooltip(&self) -> &'static str {
        "Detects Projectile Silent Aim by measuring angular differences between projectile launch vectors and view angles."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.config = None;
        Some(&mut self.params)
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::PacketEntities])
    }

    fn on_message(&mut self, message: &tf_demo_parser::demo::message::Message, _: &CheatAnalyserState, _: &ParserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        Ok(Vec::new())
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![PropInterest { class: |name| PROJECTILES.contains(&name), props: PROPS }])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        let tick = u32::from(state.tick);
        // Nothing changed since on_entities, so a second snapshot would only repeat the first. Not
        // so for two entities of one SteamID, whose snapshots alternate.
        if self.recorded.take() != Some(tick) || self.history.shared_pids {
            self.record_state(state, tick);
        }
        if !self.pending.is_empty() {
            self.resolve_pending(tick, false);
        }
        Ok(Vec::new())
    }

    fn on_entities(&mut self, frame: &Frame, state: &CheatAnalyserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        let tick = u32::from(state.tick);
        self.record_state(state, tick);
        self.recorded = Some(tick);

        self.codes.sync(frame.tables, PROPS);
        self.projectiles.sync(frame.tables, |name| {
            PROJECTILES.iter().position(|projectile| *projectile == name).map_or(0, |index| index as u8 + 1)
        });
        for entity in frame.entities {
            if !entity.is_enter() {
                continue;
            }
            let projectile = self.projectiles.get(entity.class);
            if projectile == 0 {
                continue;
            }
            let mut props = ProjectileProps([None; PROPS.len() + 1]);
            for prop in frame.props(entity) {
                let value = &mut props.0[usize::from(self.codes.get(prop))];
                if value.is_none() {
                    *value = Some(prop.value);
                }
            }
            self.launch(&props, projectile, (entity.index, u32::from(entity.serial)), state, tick);
        }
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        self.resolve_pending(u32::MAX, true);

        // Several candidates of one projectile (spawn burst) count as one launch, the largest delta wins.
        // Single launches are reported as well: the global sliding window decides how many a player needs.
        let mut unique: FxHashMap<(u64, u32, u32), TentativeDetection> = FxHashMap::default();
        for tentative in self.tentative.drain(..) {
            let key = (
                tentative.detection.player,
                tentative.projectile_entity,
                tentative.serial,
            );
            let new_delta = detection_delta(&tentative.detection);
            match unique.get(&key) {
                Some(existing) if detection_delta(&existing.detection) >= new_delta => {}
                _ => {
                    unique.insert(key, tentative);
                }
            }
        }

        let mut detections: Vec<_> = unique.into_iter().collect();
        detections.sort_by_key(|((player, entity, serial), tentative)| (tentative.detection.tick, *player, *entity, *serial));
        Ok(detections.into_iter().map(|(_, tentative)| tentative.detection).collect())
    }
}

/// First tick whose views a waiting launch is compared with
fn first_needed_tick(pending: &[LaunchCandidate]) -> u32 {
    pending.iter().map(|candidate| candidate.tick.saturating_sub(MAX_LOOKAROUND)).min().unwrap_or(u32::MAX)
}

/// Whether the launch lies along the view of the player's latest snapshot, so that it can't be a
/// detection as long as the snapshot (or one that it repeats) is in the history.
fn fired_along_the_view(candidate: &LaunchCandidate, player: &Player, fast: &FastPlayer, config: &Config) -> bool {
    let launch = Launch::new(candidate, config);
    if launch.overcharge_spread > 0.0 {
        return false;
    }
    let forward = Vector { x: fast.eye.2, y: fast.eye.0, z: -fast.eye.1 };
    let limit = launch.limit + VIEW_TOLERANCE_DOT;
    if dot(launch.direction, forward) >= limit {
        return true;
    }
    launch.arc && {
        let up = angles_to_up_vector(player.view_angle, player.pitch_angle);
        launch.with_arc(forward, up).is_some_and(|expected| dot(launch.direction, expected) >= limit)
    }
}

fn has_duplicates(pids: &[u16]) -> bool {
    pids.iter().enumerate().any(|(index, pid)| *pid != NO_PID && pids[..index].contains(pid))
}

/// Sine and cosine of the networked view angles, which repeat a lot
struct Trigonometry {
    yaw: Memo<(f32, f32)>,
    pitch: Memo<(f32, f32)>,
}

impl Default for Trigonometry {
    fn default() -> Self {
        Self { yaw: Memo::new(10), pitch: Memo::new(10) }
    }
}

fn sin_cos(degrees: f32) -> (f32, f32) {
    let radians = degrees.to_radians();
    (radians.sin(), radians.cos())
}

/// A sampled or interpolated view with its forward and up vector
#[derive(Clone, Copy, Debug)]
struct View {
    sample: Sample,
    forward: Vector,
    up: Vector,
}

impl View {
    fn new(sample: Sample, (yaw_sin, yaw_cos): (f32, f32), (pitch_sin, pitch_cos): (f32, f32)) -> Self {
        Self {
            sample,
            forward: Vector { x: yaw_cos * pitch_cos, y: yaw_sin * pitch_cos, z: -pitch_sin },
            up: Vector { x: pitch_sin * yaw_cos, y: pitch_sin * yaw_sin, z: pitch_cos },
        }
    }

    /// `angles_to_unit_vec` of the view
    fn unit_vec(&self) -> (f32, f32, f32) {
        (self.forward.y, -self.forward.z, self.forward.x)
    }
}

/// What a launch is compared with
struct Launch {
    origin: Vector,
    direction: Vector,
    /// For CTFGrenadePipebombProjectile, Source engine adds vecUp * 200.0f
    /// (CTFGrenadePipebombProjectile::Create). We check both with upward arc and unboosted (e.g. Loose Cannon)
    arc: bool,
    /// Forward part of the speed of a launch with `arc`
    forward_speed: f32,
    threshold: f32,
    overcharge_spread: f32,
    /// Dot product with the launch direction above which the angle is certainly below `threshold`
    limit: f32,
    /// Dot product below which it certainly isn't
    lower_limit: f32,
}

impl Launch {
    fn new(candidate: &LaunchCandidate, config: &Config) -> Self {
        let speed = vector_length(candidate.initial_velocity);
        // A Huntsman held for 5 s or longer fires with a uniform random offset of up to
        // `bow_overcharge_spread` degrees added to both pitch and yaw
        // (CTFCompoundBow::GetProjectileFireSetup). The charge start time is local-only data, but a
        // full-charge arrow whose aiming cond (added at charge start) lasted 5 s may be overcharged:
        // only the deviation outside that box counts.
        let overcharge_spread = if may_be_overcharged_arrow(candidate, speed) { config.bow_overcharge_spread } else { 0.0 };
        let is_downward_rocket = candidate.launch_direction.z < -0.35 && candidate.projectile == ROCKET;
        let threshold = if is_downward_rocket { config.angle_threshold + 1.5 } else { config.angle_threshold };
        let cosine = if threshold >= 180.0 {
            -2.0
        } else if threshold > 0.0 {
            threshold.to_radians().cos()
        } else {
            2.0
        };
        Self {
            origin: candidate.origin,
            direction: candidate.launch_direction,
            arc: candidate.projectile == PIPEBOMB && speed > 210.0,
            forward_speed: (speed * speed - PIPE_UP * PIPE_UP).max(0.0).sqrt(),
            threshold,
            overcharge_spread,
            limit: cosine + DOT_ERROR,
            lower_limit: cosine - DOT_ERROR,
        }
    }

    /// Launch direction of a pipe fired in `direction`
    #[inline(always)]
    fn with_arc(&self, direction: Vector, up: Vector) -> Option<Vector> {
        normalized(Vector {
            x: direction.x * self.forward_speed + up.x * PIPE_UP,
            y: direction.y * self.forward_speed + up.y * PIPE_UP,
            z: direction.z * self.forward_speed + up.z * PIPE_UP,
        })
    }

    /// Calls `f` with every launch direction the view can produce. `f` ends it by returning true.
    #[inline(always)]
    fn expected_directions(&self, view: &View, mut f: impl FnMut(Vector) -> bool) {
        let (v_view, pos) = (view.forward, view.sample.position);
        let arcs: &[bool] = if self.arc { &[true, false] } else { &[false] };

        // 1. Direct view angle alignment (infinite distance target: d -> infinity). It doesn't
        // depend on the eye height, and the order of the checks within one view doesn't change
        // the minimum or the view that reaches it first.
        let mut expected_directs = [v_view; 2];
        for (expected, &arc) in expected_directs.iter_mut().zip(arcs) {
            if arc {
                *expected = self.with_arc(v_view, view.up).unwrap_or(v_view);
            }
            if f(*expected) {
                return;
            }
        }

        for eye_height in EYE_HEIGHTS {
            let eye = Vector { z: pos.z + eye_height, ..pos };
            for (expected_direct, &arc) in expected_directs.iter().zip(arcs) {
                // Launch direction for a target at a distance along the view
                let mut towards = |target: Vector| {
                    let Some(direction) = normalized(target - self.origin) else {
                        return false;
                    };
                    f(if arc { self.with_arc(direction, view.up).unwrap_or(direction) } else { direction })
                };

                // 2. Analytical closest approach distance d* along sightline ray
                let w = eye - self.origin;
                let c = dot(self.direction, *expected_direct);
                let denom = 1.0 - c * c;
                if denom > 1e-6 {
                    let d_star = (c * dot(self.direction, w) - dot(*expected_direct, w)) / denom;
                    if d_star > 10.0 && d_star < 8000.0 && towards(along(eye, v_view, d_star)) {
                        return;
                    }
                }

                // 3. Ground plane impact distance for downward shots / rocket jumps
                if view.sample.pitch > 20.0 && v_view.z < -0.05 {
                    let d_ground = eye_height / (-v_view.z);
                    if d_ground > 10.0 && d_ground < 1500.0 && towards(Vector { z: pos.z, ..along(eye, v_view, d_ground) }) {
                        return;
                    }
                }

                // 4. Candidate engagement distances covering close to far ranges
                for distance in CANDIDATE_DISTANCES {
                    if towards(along(eye, v_view, distance)) {
                        return;
                    }
                }
            }
        }
    }

    /// Largest dot product of the launch with the directions of `expected_directions`, or the first
    /// one above `limit`
    fn best_dot(&self, view: &View) -> f32 {
        let mut best = f32::NEG_INFINITY;
        self.expected_directions(view, |expected| {
            best = best.max(dot(self.direction, expected));
            best >= self.limit
        });
        best
    }

    /// Angle between the launch and a direction, without the spread of an overcharged arrow
    fn delta(&self, launch_angles: (f32, f32), expected: Vector) -> f32 {
        let expected = vector_angles(expected);
        if self.overcharge_spread > 0.0 {
            spread_box_residual(launch_angles, expected, self.overcharge_spread)
        } else {
            angle_delta(launch_angles, expected)
        }
    }

    /// Whether the view explains the launch (`delta` below the threshold), and its `best_dot`
    fn explained_by(&self, view: &View, launch_angles: (f32, f32)) -> (bool, f32) {
        if self.overcharge_spread > 0.0 {
            let mut explained = false;
            self.expected_directions(view, |expected| {
                explained = self.delta(launch_angles, expected) < self.threshold;
                explained
            });
            return (explained, 0.0);
        }
        let best = self.best_dot(view);
        if best >= self.limit {
            return (true, best);
        }
        if best <= self.lower_limit {
            return (false, best);
        }
        let mut explained = false;
        self.expected_directions(view, |expected| {
            explained = self.delta(launch_angles, expected) < self.threshold;
            explained
        });
        (explained, best)
    }
}

#[inline(always)]
fn along(eye: Vector, view: Vector, distance: f32) -> Vector {
    Vector {
        x: eye.x + view.x * distance,
        y: eye.y + view.y * distance,
        z: eye.z + view.z * distance,
    }
}

/// `samples` are the usable views around the launch, at least `minimum_samples`.
fn evaluate_candidate(
    config: &Config,
    samples: &[Sample],
    candidate: &LaunchCandidate,
    trigonometry: &mut Trigonometry,
    views: &mut Vec<(View, f32)>,
) -> Option<TentativeDetection> {
    let launch = Launch::new(candidate, config);
    let launch_angles = vector_angles(candidate.launch_direction);

    // A launch that any view explains is no detection, so the views around it come first
    views.clear();
    views.extend(samples.iter().map(|&sample| {
        (View::new(sample, trigonometry.yaw.get(sample.yaw, sin_cos), trigonometry.pitch.get(sample.pitch, sin_cos)), 0.0)
    }));
    let after = samples.partition_point(|sample| sample.tick <= candidate.tick);
    for index in (0..after).rev().chain(after..samples.len()) {
        let (view, best) = &mut views[index];
        let explained;
        (explained, *best) = launch.explained_by(view, launch_angles);
        if explained {
            return None;
        }
    }

    for window in samples.windows(2) {
        if vector_length(window[1].position - window[0].position) > TELEPORT_THRESHOLD {
            return None;
        }
    }
    if hidden_flick_explains(samples, launch_angles, candidate.tick, config.hidden_flick_max_gap) {
        return None;
    }

    // Interpolated sub-tick views between the samples
    for window in samples.windows(2) {
        let (s1, s2) = (window[0], window[1]);
        let tick_gap = s2.tick.saturating_sub(s1.tick);
        if tick_gap > 16 {
            continue;
        }

        let steps = if tick_gap == 0 {
            4
        } else {
            (tick_gap.min(8) * 2).max(4)
        };
        let (va_diff, pa_diff) = viewangle_delta(s2.yaw, s2.pitch, s1.yaw, s1.pitch, 1);
        for step in 1..steps {
            let fraction = step as f32 / steps as f32;
            let tick = s1.tick as f32 + (s2.tick as f32 - s1.tick as f32) * fraction;
            let sample = Sample {
                tick: tick.round() as u32,
                position: Vector {
                    x: s1.position.x + (s2.position.x - s1.position.x) * fraction,
                    y: s1.position.y + (s2.position.y - s1.position.y) * fraction,
                    z: s1.position.z + (s2.position.z - s1.position.z) * fraction,
                },
                yaw: wrap_360(s1.yaw + va_diff * fraction),
                pitch: (s1.pitch + pa_diff * fraction).clamp(-89.0, 89.0),
            };
            let view = View::new(sample, sin_cos(sample.yaw), sin_cos(sample.pitch));
            let (explained, best) = launch.explained_by(&view, launch_angles);
            if explained {
                return None;
            }
            views.push((view, best));
        }
    }

    // Only views whose best dot product is as large as any can have the smallest angle
    let best_dot = views.iter().map(|(_, best)| *best).fold(f32::NEG_INFINITY, f32::max);
    let launch_unit = angles_to_unit_vec(launch_angles.0, launch_angles.1);
    let mut raw_delta = f32::INFINITY;
    let mut compensated_delta = f32::INFINITY;
    let mut best_view = (0.0, 0.0);
    let mut best_tick = candidate.tick;
    for (view, best) in views.iter() {
        let raw = unit_vec_angle_delta(view.unit_vec(), launch_unit);
        if raw < raw_delta {
            raw_delta = raw;
        }
        if *best < best_dot - 2.0 * DOT_ERROR {
            continue;
        }
        launch.expected_directions(view, |expected| {
            let delta = launch.delta(launch_angles, expected);
            if delta < compensated_delta {
                compensated_delta = delta;
                best_view = (view.sample.yaw, view.sample.pitch);
                best_tick = view.sample.tick;
            }
            false
        });
    }
    if !compensated_delta.is_finite() {
        return None;
    }

    let yaw_diff = (launch_angles.0 - best_view.0).rem_euclid(360.0);
    let yaw_delta = if yaw_diff > 180.0 {
        360.0 - yaw_diff
    } else {
        yaw_diff
    };
    let pitch_delta = (launch_angles.1 - best_view.1).abs();

    Some(TentativeDetection {
        projectile_entity: candidate.projectile_entity,
        serial: candidate.serial,
        detection: Detection {
            tick: candidate.tick,
            algorithm: "fidoo/psilent5".to_string(),
            player: candidate.player,
            data: json!({
                "class": candidate.player_class,
                "weapon": candidate.weapon_name,
                "projectile": PROJECTILES[usize::from(candidate.projectile) - 1],
                "projectile_entity": candidate.projectile_entity,
                "projectile_serial": candidate.serial,
                "origin": candidate.origin,
                "initial_velocity": candidate.initial_velocity,
                "launch_angles": launch_angles,
                "view_angles": best_view,
                "view_tick": best_tick,
                "raw_angle_delta": raw_delta,
                "compensated_angle_delta": compensated_delta,
                "yaw_delta": yaw_delta,
                "pitch_delta": pitch_delta,
                "owner_distance": candidate.owner_distance,
                "pipe_type": candidate.pipe_type,
                "samples": samples.len(),
                "overcharge_spread": launch.overcharge_spread,
                "charge_ticks": candidate.charge_ticks.map(|ticks| ticks.map_or(json!("unknown"), |t| json!(t))),
            }),
        },
    })
}

/// A player whose client sends usercmds in batches (low cmdrate, packet loss, choke) only has the
/// last cmd of each batch's view networked. A rocket-jump flick (down, fire, back up) that fits
/// inside one batch never shows up in the eye angles, so the launch lies off the sampled path.
///
/// The shot cmd belongs to the batch delivered together with the projectile. Its hidden cmds can
/// reach the launch angle only if going there from the previous view and on to the batch's
/// networked view fits within the gap at the turn speed the player shows around it, and the
/// launch continues the incoming mouse motion (a flick overshoot). A silent aim view stays still,
/// so its local speed cannot cover the out-and-back detour; Amalgam's auto rocket jump fires at a
/// fixed pitch while the view is pinned to the pitch clamp, which goes against the incoming motion.
fn hidden_flick_explains(
    samples: &[Sample],
    launch_angles: (f32, f32),
    launch_tick: u32,
    max_gap: u32,
) -> bool {
    let mut updates: Vec<&Sample> = Vec::with_capacity(samples.len());
    for sample in samples {
        if let Some(last) = updates.last() {
            if same_view(last.yaw, last.pitch, last.position, sample.yaw, sample.pitch, sample.position) {
                continue;
            }
        }
        updates.push(sample);
    }

    // Turns faster than a human flick (spinbot, jitter anti-aim) are no evidence of reach
    let turn_speed = |pair: &[&Sample]| {
        let gap = pair[1].tick.saturating_sub(pair[0].tick).max(1);
        if gap > max_gap {
            return 0.0;
        }
        let speed = angle_delta((pair[0].yaw, pair[0].pitch), (pair[1].yaw, pair[1].pitch)) / gap as f32;
        if speed > MAX_FLICK_SPEED {
            0.0
        } else {
            speed
        }
    };

    updates.windows(2).enumerate().any(|(index, pair)| {
        let (before, after) = (pair[0], pair[1]);
        let gap = after.tick.saturating_sub(before.tick);
        // At least one hidden cmd, and the batch must arrive with the projectile
        if index == 0
            || gap < 2
            || gap > max_gap
            || after.tick + 3 < launch_tick
            || after.tick > launch_tick + 1
        {
            return false;
        }
        let local_speed = updates[index.saturating_sub(2)..(index + 4).min(updates.len())]
            .windows(2)
            .map(turn_speed)
            .fold(0.0, f32::max);
        let detour = angle_delta((before.yaw, before.pitch), launch_angles)
            + angle_delta(launch_angles, (after.yaw, after.pitch));
        if detour >= local_speed * gap as f32 {
            return false;
        }

        let previous = updates[index - 1];
        let incoming = mouse_delta((previous.yaw, previous.pitch), (before.yaw, before.pitch));
        let onward = mouse_delta((before.yaw, before.pitch), launch_angles);
        let incoming_len = incoming.0.hypot(incoming.1);
        let onward_len = onward.0.hypot(onward.1);
        if incoming_len < 0.001 || onward_len < 0.001 {
            return false;
        }
        let alignment = (incoming.0 * onward.0 + incoming.1 * onward.1) / (incoming_len * onward_len);
        let sideways = onward_len * (1.0 - alignment * alignment).max(0.0).sqrt();
        alignment >= MIN_FLICK_ALIGNMENT
            || (alignment > 0.0 && sideways < MAX_FLICK_SIDEWAYS)
    })
}

/// View change in mouse space: wrapped yaw scaled to arc length at the mean pitch, and pitch.
fn mouse_delta(from: (f32, f32), to: (f32, f32)) -> (f32, f32) {
    let yaw = (to.0 - from.0 + 540.0).rem_euclid(360.0) - 180.0;
    let scale = ((from.1 + to.1) * 0.5).to_radians().cos();
    (yaw * scale, to.1 - from.1)
}

fn detection_delta(detection: &Detection) -> f64 {
    detection.data["compensated_angle_delta"]
        .as_f64()
        .unwrap_or_default()
}

/// Entity of the weapon that launched the projectile, if networked and valid.
fn projectile_launcher(props: &ProjectileProps) -> Option<EntityId> {
    let entid = handle_to_entid(props.integer(LAUNCHER)? as u32);
    (u32::from(entid) != 0 && u32::from(entid) != 0x7FF).then_some(entid)
}

fn is_bow(weapon_name: &str) -> bool {
    weapon_name.contains("Huntsman") || weapon_name.contains("Compound")
}

fn may_be_overcharged_arrow(candidate: &LaunchCandidate, speed: f32) -> bool {
    candidate.projectile == ARROW
        && is_bow(&candidate.weapon_name)
        && speed >= BOW_FULL_CHARGE_SPEED - BOW_SPEED_TOLERANCE
        && match candidate.charge_ticks {
            // Start not seen: may have been held long enough.
            Some(None) => true,
            Some(Some(ticks)) => ticks >= BOW_OVERCHARGE_TICKS,
            // No aiming run seen at all.
            None => false,
        }
}

/// Angular deviation left after allowing up to `spread` degrees of independent pitch and yaw
/// offset, the way the engine adds overcharge spread to the fire angles.
fn spread_box_residual(launch: (f32, f32), expected: (f32, f32), spread: f32) -> f32 {
    let yaw_diff = (launch.0 - expected.0 + 180.0).rem_euclid(360.0) - 180.0;
    let pitch_diff = launch.1 - expected.1;
    let explained = (
        expected.0 + yaw_diff.clamp(-spread, spread),
        expected.1 + pitch_diff.clamp(-spread, spread),
    );
    angle_delta(launch, explained)
}

/// Random spread weapons (Beggar's Bazooka) and zero-damage practice weapons (Rocket Jumper, Sticky Jumper)
fn is_excluded_weapon(weapon_name: &str) -> bool {
    weapon_name.contains("Beggar")
        || weapon_name.contains("Rocket Jumper")
        || weapon_name.contains("Sticky Jumper")
}

// 100% Reliable Owner Resolution:
// Resolves entity handles from m_hThrower (grenade/sticky priority) and m_hOwnerEntity (rockets/flares/arrows/etc.)
// Maps to player entity and SteamID64
fn resolve_owner(props: &ProjectileProps, state: &CheatAnalyserState) -> Option<u16> {
    // Priority 1: m_hThrower (pipes, stickies)
    // Priority 2: m_hOwnerEntity (rockets, flares, crossbow bolts, syringes, arrows, energy orbs)
    [THROWER, OWNER].into_iter().find_map(|codes| {
        let handle = props.integer(codes)?;
        pid_from_entid(handle_to_entid(handle as u32), state)
    })
}

fn pid_from_entid(entid: EntityId, state: &CheatAnalyserState) -> Option<u16> {
    if u32::from(entid) >= 2047 || u32::from(entid) == 0 {
        return None;
    }
    // Direct match in state.players, else the entid_to_userid -> userid_to_id64 mapping
    state
        .fast
        .player_index(entid)
        .and_then(|index| state.fast.players.get(index))
        .map(|fast| fast.pid)
        .filter(|&pid| pid != NO_PID)
        .or_else(|| state.fast.pid_of_entity(entid))
}

fn extract_initial_velocity(projectile: u8, props: &ProjectileProps) -> Option<Vector> {
    let from_rotation = |speed: f32| {
        props.vector(ROTATION).map(|rotation| {
            let dir = angles_to_vector(rotation.y, rotation.x);
            Vector {
                x: dir.x * speed,
                y: dir.y * speed,
                z: dir.z * speed,
            }
        })
    };
    if projectile == ORB || projectile == FIREBALL {
        let speed = if projectile == FIREBALL { 3000.0 } else { 1100.0 };
        if let Some(velocity) = from_rotation(speed) {
            return Some(velocity);
        }
    }

    if let Some(velocity) = props.vector(INITIAL_VELOCITY) {
        if vector_length(velocity) > 1.0 {
            return Some(velocity);
        }
    }

    // Fallback to m_angRotation if initial velocity is missing/zero
    from_rotation(1100.0)
}

#[inline(always)]
fn normalized(vector: Vector) -> Option<Vector> {
    let length = vector_length(vector);
    if !length.is_finite() || length < 100.0 * f32::EPSILON {
        return None;
    }
    Some(Vector {
        x: vector.x / length,
        y: vector.y / length,
        z: vector.z / length,
    })
}

fn vector_angles(vector: Vector) -> (f32, f32) {
    let horizontal = (vector.x * vector.x + vector.y * vector.y).sqrt();
    (
        vector.y.atan2(vector.x).to_degrees(),
        (-vector.z).atan2(horizontal).to_degrees(),
    )
}

#[inline(always)]
fn vector_length(vector: Vector) -> f32 {
    dot(vector, vector).sqrt()
}

#[inline(always)]
fn dot(first: Vector, second: Vector) -> f32 {
    first.x * second.x + first.y * second.y + first.z * second.z
}

fn angles_to_vector(yaw_deg: f32, pitch_deg: f32) -> Vector {
    let yaw_rad = yaw_deg.to_radians();
    let pitch_rad = pitch_deg.to_radians();
    Vector {
        x: yaw_rad.cos() * pitch_rad.cos(),
        y: yaw_rad.sin() * pitch_rad.cos(),
        z: -pitch_rad.sin(),
    }
}

fn angles_to_up_vector(yaw_deg: f32, pitch_deg: f32) -> Vector {
    let yaw_rad = yaw_deg.to_radians();
    let pitch_rad = pitch_deg.to_radians();
    Vector {
        x: pitch_rad.sin() * yaw_rad.cos(),
        y: pitch_rad.sin() * yaw_rad.sin(),
        z: pitch_rad.cos(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tentative(player: u64, entity: u32, tick: u32, delta: f64) -> TentativeDetection {
        TentativeDetection {
            projectile_entity: entity,
            serial: 1,
            detection: Detection {
                tick,
                algorithm: "fidoo/psilent5".to_string(),
                player,
                data: json!({ "compensated_angle_delta": delta }),
            },
        }
    }

    #[test]
    fn test_finish_reports_single_launches() {
        // No minimum number of launches per player
        let mut algo = Psilent5::new();
        algo.tentative.push(tentative(1, 10, 100, 8.0));
        algo.tentative.push(tentative(2, 11, 100, 9.0));
        assert_eq!(algo.finish().unwrap().len(), 2);
    }

    #[test]
    fn test_finish_reports_the_best_candidate_of_a_launch() {
        let mut algo = Psilent5::new();
        algo.tentative.push(tentative(1, 10, 100, 30.0));
        algo.tentative.push(tentative(1, 10, 101, 40.0));
        let detections = algo.finish().unwrap();
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].tick, 101);
    }

    #[test]
    fn test_overcharge_spread_box() {
        // Inside the box: fully explained, also across the yaw wrap.
        assert!(spread_box_residual((5.0, 10.0), (0.0, 5.5), 6.0) < 1e-3);
        assert!(spread_box_residual((-178.0, 0.0), (178.0, 0.0), 6.0) < 1e-3);
        // Corner of the box (8.5 deg diagonal) is explained.
        assert!(spread_box_residual((6.0, 6.0), (0.0, 0.0), 6.0) < 1e-3);
        // Outside: only the excess counts.
        let residual = spread_box_residual((0.0, 16.0), (0.0, 0.0), 6.0);
        assert!((residual - 10.0).abs() < 0.01, "{residual}");
    }

    #[test]
    fn test_angles_roundtrip() {
        let dir = angles_to_vector(45.0, 15.0);
        let (yaw, pitch) = vector_angles(dir);
        assert!((yaw - 45.0).abs() < 0.01);
        assert!((pitch - 15.0).abs() < 0.01);
    }

    #[test]
    fn test_forward_up_orthogonality() {
        let fwd = angles_to_vector(35.0, 20.0);
        let up = angles_to_up_vector(35.0, 20.0);
        let d = dot(fwd, up);
        assert!(d.abs() < 1e-5, "forward and up must be orthogonal");
    }

    #[test]
    fn dot_products_stand_for_angles() {
        // Half of DOT_ERROR as a safety margin
        let mut random = 1u64;
        let mut next = || {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (random >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let mut worst = 0.0f32;
        for round in 0..2_000_000 {
            let Some(a) = normalized(Vector { x: next(), y: next(), z: next() }) else { continue };
            let scale = [2.0, 0.2, 0.02, 0.001][round % 4];
            let Some(b) = normalized(Vector { x: a.x + next() * scale, y: a.y + next() * scale, z: a.z + next() * scale }) else { continue };
            let (a_yaw, a_pitch) = vector_angles(a);
            let (b_yaw, b_pitch) = vector_angles(b);
            let a_unit = angles_to_unit_vec(a_yaw, a_pitch);
            let b_unit = angles_to_unit_vec(b_yaw, b_pitch);
            let exact = a_unit.0 * b_unit.0 + a_unit.1 * b_unit.1 + a_unit.2 * b_unit.2;
            worst = worst.max((exact - dot(a, b)).abs());
        }
        assert!(worst < DOT_ERROR / 2.0, "{worst}");
    }

    fn frame(history: &mut History, tick: u32, players: &[(u16, f32, u16)]) {
        let frame = history.push(tick, u32::MAX);
        frame.players.clear();
        frame.scan = false;
        frame.players.extend(players.iter().map(|&(pid, yaw, simtime)| PlayerSnapshot {
            position: Vector { x: 0.0, y: 0.0, z: 0.0 },
            yaw,
            pitch: 0.0,
            simtime,
            pid,
            flags: USABLE,
        }));
    }

    #[test]
    fn history_keeps_the_last_ticks_without_repetitions() {
        let mut history = History::default();
        for tick in 100..=200 {
            frame(&mut history, tick, &[(NO_PID, 0.0, 0), (0, tick as f32, 1)]);
            frame(&mut history, tick, &[(NO_PID, 0.0, 0), (0, tick as f32, 1)]); // repeated
        }
        let mut samples = Vec::new();
        let found = history.collect(0, 1, 170, 138..=202, &mut samples);
        assert!(found.history && !found.taunting);
        // 138..160 are older than HISTORY_TICKS
        assert_eq!(samples.iter().map(|sample| sample.tick).collect::<Vec<_>>(), (160..=200).collect::<Vec<_>>());
        assert!(!history.collect(5, 1, 170, 138..=202, &mut samples).history);
    }

    #[test]
    fn signon_frames_hold_the_history_back() {
        let mut history = History::default();
        frame(&mut history, 1000, &[(0, 0.0, 0)]);
        for tick in 0..=200 {
            frame(&mut history, tick, &[(0, tick as f32, 1), (1, tick as f32, 1)]);
        }
        let mut samples = Vec::new();
        history.collect(0, 0, 170, 138..=202, &mut samples);
        assert_eq!(samples.len(), 63);
        // This player wasn't there during the signon
        history.collect(1, 1, 170, 138..=202, &mut samples);
        assert_eq!(samples.len(), 41);
        for tick in 201..=1060 {
            frame(&mut history, tick, &[(0, tick as f32, 1), (1, tick as f32, 1)]);
        }
        history.collect(0, 0, 1028, 996..=1060, &mut samples);
        assert_eq!(samples.len(), 41);
    }

    #[test]
    fn aiming_runs_have_a_start_only_when_it_was_seen() {
        use AimingStatus::*;
        let mut tracker = AimingTracker::default();
        tracker.update(10, Aiming);
        tracker.update(500, Aiming);
        assert_eq!(tracker.charge_ticks(500), Some(None));
        tracker.update(501, NotAiming);
        assert_eq!(tracker.charge_ticks(504), Some(None));
        assert_eq!(tracker.charge_ticks(505), None);
        tracker.update(600, Aiming);
        tracker.update(950, Aiming);
        tracker.update(951, NotAiming);
        assert_eq!(tracker.charge_ticks(951), Some(Some(351)));
        tracker.update(960, Unseen);
        tracker.update(961, Aiming);
        assert_eq!(tracker.charge_ticks(970), Some(None));
    }
}
