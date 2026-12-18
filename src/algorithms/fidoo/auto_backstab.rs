use std::collections::{HashMap, HashSet};

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gameevent_gen::{GameEvent, PlayerHurtEvent};
use tf_demo_parser::demo::message::packetentities::UpdateType;
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::parser::analyser::Class;
use tf_demo_parser::demo::sendprop::SendPropIdentifier;
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::entities::MAX_ENTITIES;
use crate::fast::{
    wrap_360, ClassMap, Entity, Frame, PerPlayer, PropCodes, PropInterest, PropPattern, TempFrame, NO_PID,
};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{angles_to_unit_vec, handle_to_entid, unit_vec_angle_delta};

const ATTACK_HISTORY_MAX_TICKS: u32 = 40;
const SNAPSHOT_HISTORY_MAX_TICKS: u32 = 66;
const READY_LOG_MAX_TICKS: u32 = 200;
/// Every stab (and silent flick) is judged on its own; it is reported when its score reaches this.
/// Isolated detections are removed later by the global sliding window.
const DETECTION_SCORE_THRESHOLD: u32 = 100;
const STRONG_EVIDENCE_SCORE: u32 = 100;
const WEAK_EVIDENCE_SCORE: u32 = 50;
/// Knife hits are evaluated this many ticks after the hurt event so the spy's
/// angles around the attack tick are available.
const STAB_EVAL_DELAY_TICKS: u32 = 4;
/// Largest victim lag (in ticks) searched for a geometrically valid backstab.
const MAX_STAB_LAG_TICKS: u32 = 66;
/// Window (ticks before the hurt event) in which a raised `m_bReadyToBackstab` counts.
const READY_WINDOW_LOOKBACK_TICKS: u32 = 60;
/// Pitch samples [attack-6, attack-2] are compared against the attack-tick pitch.
const PITCH_SNAP_LOOKBACK_TICKS: u32 = 6;
/// A silent flick turns at least 40 degrees within a tick, whether an attack is correlated or not.
/// Slightly less, so rounding can't hide one from the exact test.
const MIN_FLICK_TURN: f32 = 39.9;
/// Oldest enemy position, in ticks before the flick, the view may have been aimed at
const MAX_FLICK_TARGET_LAG: u32 = 25;

// CTFKnife swing trace: 48 HU forward ray swept with an 18 HU half-size hull.
const KNIFE_RANGE: f32 = 48.0;
const KNIFE_HULL: f32 = 18.0;
// Slack for position quantization and interpolation of the recorded snapshots.
const KNIFE_HULL_TOLERANCE: f32 = 4.0;
const BACKSTAB_DOT_TOLERANCE: f32 = 0.05;

const ANIM_PLAYER: SendPropIdentifier = SendPropIdentifier::new("DT_TEPlayerAnimEvent", "m_hPlayer");
const KNIFE_PROPS: &[PropPattern] = &[
    PropPattern::Name("m_bReadyToBackstab"),
    PropPattern::Name("m_hOwnerEntity"),
    PropPattern::Name("m_hOwner"),
];
const READY: u8 = 1;
const OWNER_ENTITY: u8 = 2;
const OWNER: u8 = 3;

fn is_knife_class(class_name: &str) -> bool {
    class_name.contains("Knife")
}

fn is_anim_event(class_name: &str) -> bool {
    class_name == "CTEPlayerAnimEvent"
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(align(32))]
struct PlayerSnapshot {
    tick: u32,
    /// Number of the same player's snapshot before this one, 0 = none (see `History`)
    previous: u32,
    position: Vector,
    view_angle: f32, // yaw
    pitch_angle: f32,
}

impl PlayerSnapshot {
    fn eye(&self) -> (f32, f32, f32) {
        angles_to_unit_vec(self.view_angle, self.pitch_angle)
    }
}

/// The snapshots of all players of the last SNAPSHOT_HISTORY_MAX_TICKS ticks, in one ring in the
/// order they were taken. They are numbered from 1; each one knows the previous one of its player.
///
/// Demo ticks jump back once: the signon packets carry a high tick, then the demo starts at 0. A
/// player's history is only shortened from its oldest end, so a snapshot from before the jump keeps
/// all later ones of that player until the ticks have passed it.
struct History {
    /// Snapshot n is at n % len, the length is a power of two
    ring: Vec<PlayerSnapshot>,
    /// Number of the newest snapshot
    newest: u32,
    /// By pid: number of the player's newest snapshot, 0 = none
    latest: Vec<u32>,
    /// The tick being recorded, and `newest` before it
    tick: u32,
    before_tick: u32,
    /// Snapshots up to this number don't overwrite one that is still needed
    room_until: u32,
    /// By pid: snapshots from before the ticks jumped back, oldest first. Empty without a jump.
    before_jump: Vec<Vec<PlayerSnapshot>>,
    /// Number of the last snapshot before the jump
    jump: u32,
}

/// Snapshots for which room is made at once, so most ticks needn't look at the old ones
const ROOM: usize = 128;

impl Default for History {
    fn default() -> Self {
        History {
            ring: vec![PlayerSnapshot::default(); 1024],
            newest: 0,
            latest: Vec::new(),
            tick: 0,
            before_tick: 0,
            room_until: 0,
            before_jump: Vec::new(),
            jump: 0,
        }
    }
}

impl History {
    /// Call before the snapshots of a tick are pushed. `stabs_from` is the tick of the oldest stab
    /// that still has to be evaluated.
    #[inline]
    fn begin_tick(&mut self, tick: u32, state: &CheatAnalyserState, stabs_from: impl Fn() -> u32) {
        if tick != self.tick {
            if tick < self.tick {
                self.ticks_jumped_back();
            }
            self.tick = tick;
            self.before_tick = self.newest;
        }
        if self.latest.len() < state.fast.sids.len() {
            self.latest.resize(state.fast.sids.len(), 0);
        }
        if self.newest as usize + state.players.len() > self.room_until as usize {
            self.make_room(state, stabs_from());
        }
    }

    #[cold]
    fn ticks_jumped_back(&mut self) {
        let mut before_jump: Vec<Vec<PlayerSnapshot>> =
            (0..self.latest.len()).map(|pid| self.of(pid as u16).copied().collect()).collect();
        for snapshots in &mut before_jump {
            snapshots.reverse();
        }
        self.before_jump = before_jump;
        self.latest.fill(0);
        self.jump = self.newest;
        self.room_until = 0;
    }

    /// Enlarges the ring when the next snapshots would overwrite one that is still needed.
    #[inline(never)]
    fn make_room(&mut self, state: &CheatAnalyserState, stabs_from: u32) {
        // A stab needs the spy's snapshots from PITCH_SNAP_LOOKBACK_TICKS before the attack, which is
        // at most 6 ticks before the hurt event
        let mut keep_from = self
            .tick
            .saturating_sub(SNAPSHOT_HISTORY_MAX_TICKS)
            .min(stabs_from.saturating_sub(PITCH_SNAP_LOOKBACK_TICKS + 6));
        // The last view change of a spy who left the PVS is checked until the spy is seen again
        for (player, fast) in state.fast_players() {
            if player.class == Class::Spy && player.state == PlayerState::Alive && fast.pid != NO_PID {
                if let Some([s0, s1, _]) = self.fast_turn(fast.pid) {
                    keep_from = keep_from.min(s0.tick).min(s1.tick.saturating_sub(MAX_FLICK_TARGET_LAG));
                }
            }
        }
        let until = self.newest as usize + ROOM.max(state.players.len());
        while until
            .checked_sub(self.ring.len())
            .is_some_and(|number| number > self.jump as usize && self.at(number as u32).tick >= keep_from)
        {
            self.grow();
        }
        self.room_until = until as u32;
    }

    #[cold]
    fn grow(&mut self) {
        let mut ring = vec![PlayerSnapshot::default(); self.ring.len() * 2];
        let mask = ring.len() - 1;
        for number in self.newest.saturating_sub(self.ring.len() as u32 - 1)..=self.newest {
            ring[number as usize & mask] = *self.at(number);
        }
        self.ring = ring;
    }

    #[inline(always)]
    fn at(&self, number: u32) -> &PlayerSnapshot {
        &self.ring[number as usize & (self.ring.len() - 1)]
    }

    /// A second snapshot of a player in the same tick replaces the first.
    #[inline(always)]
    fn push(&mut self, pid: u16, player: &Player) {
        let Some(latest) = self.latest.get_mut(usize::from(pid)) else {
            return;
        };
        let mask = self.ring.len() - 1;
        let previous = if *latest > self.before_tick {
            self.ring[*latest as usize & mask].previous
        } else {
            let previous = *latest;
            self.newest += 1;
            *latest = self.newest;
            previous
        };
        self.ring[*latest as usize & mask] = PlayerSnapshot {
            tick: self.tick,
            previous,
            position: player.position,
            view_angle: player.view_angle,
            pitch_angle: player.pitch_angle,
        };
    }

    /// The player's snapshots from before the ticks jumped back that still count, oldest first.
    #[inline(always)]
    fn before_jump(&self, pid: u16) -> &[PlayerSnapshot] {
        let snapshots = self.before_jump.get(usize::from(pid)).map_or(&[][..], |snapshots| &snapshots[..]);
        let window_start = self.tick.saturating_sub(SNAPSHOT_HISTORY_MAX_TICKS);
        let passed = snapshots.iter().take_while(|snapshot| snapshot.tick < window_start).count();
        &snapshots[passed..]
    }

    /// The first tick of which the player's snapshots count.
    #[inline(always)]
    fn window_start(&self, pid: u16) -> u32 {
        if self.before_jump(pid).is_empty() {
            self.tick.saturating_sub(SNAPSHOT_HISTORY_MAX_TICKS)
        } else {
            0
        }
    }

    /// The snapshot with this number, unless it is too old.
    #[inline(always)]
    fn get(&self, number: u32, window_start: u32) -> Option<&PlayerSnapshot> {
        if number == 0 || (self.newest - number) as usize >= self.ring.len() {
            return None;
        }
        Some(self.at(number)).filter(|snapshot| snapshot.tick >= window_start)
    }

    /// The player's snapshots, newest first.
    fn of(&self, pid: u16) -> impl Iterator<Item = &PlayerSnapshot> {
        let window_start = self.window_start(pid);
        let latest = self.latest.get(usize::from(pid)).copied().unwrap_or(0);
        std::iter::successors(self.get(latest, window_start), move |snapshot| self.get(snapshot.previous, window_start))
            .chain(self.before_jump(pid).iter().rev())
    }

    /// The last three snapshots of a player (oldest first) when the view may have turned by
    /// MIN_FLICK_TURN from each to the next.
    fn fast_turn(&self, pid: u16) -> Option<[PlayerSnapshot; 3]> {
        let mut snapshots = self.of(pid);
        let s2 = snapshots.next()?;
        let s1 = snapshots.next()?;
        if !may_be_flick(s1, s2) {
            return None;
        }
        let s0 = snapshots.next()?;
        // Must be within 2..=3 ticks (allowing 1 dropped demo packet tick)
        let dt = s2.tick.saturating_sub(s0.tick);
        if dt < 2 || dt > 3 || s1.tick <= s0.tick || s2.tick <= s1.tick || !may_be_flick(s0, s1) {
            return None;
        }
        Some([*s0, *s1, *s2])
    }
}

/// State of a knife entity, 0 = not seen
#[derive(Clone, Copy, Debug, Default)]
struct KnifeInfo {
    known: bool,
    ready_to_backstab: bool,
    /// Entity of the owner, 0 = unknown
    owner_entity: u16,
}

#[derive(Clone, Debug, Default)]
struct SpyBackstabTracker {
    ready_to_backstab: bool,
    ready_start_tick: Option<u32>,
    last_closed_window: Option<(u32, u32)>, // (start_tick, end_tick)
    /// When `m_bReadyToBackstab` was raised last, forgotten when it is lowered more than
    /// READY_LOG_MAX_TICKS later
    last_raised: Option<u32>,
    /// The same before the demo ticks jumped back (see `History`). As the older one it is forgotten first.
    raised_before_jump: Option<u32>,
    /// Ticks with an attack: bit n is set for `last_attack - n`, up to ATTACK_HISTORY_MAX_TICKS
    last_attack: u32,
    attacks: u64,
    /// The same without the attacks before the last spawn or resupply
    attacks_since_reset: u64,
}

impl SpyBackstabTracker {
    fn record_attack(&mut self, tick: u32) {
        let passed = tick.saturating_sub(self.last_attack);
        if passed > ATTACK_HISTORY_MAX_TICKS || tick < self.last_attack {
            self.attacks = 0;
            self.attacks_since_reset = 0;
        } else {
            let kept = (1u64 << (ATTACK_HISTORY_MAX_TICKS + 1)) - 1;
            self.attacks = (self.attacks << passed) & kept;
            self.attacks_since_reset = (self.attacks_since_reset << passed) & kept;
        }
        self.last_attack = tick;
        self.attacks |= 1;
        self.attacks_since_reset |= 1;
    }

    /// Whether `attacks` (one of the two sets) contains a tick of `from..=to`.
    fn attacked_within(&self, attacks: u64, from: u32, to: u32) -> bool {
        (0..=ATTACK_HISTORY_MAX_TICKS)
            .filter(|&ago| attacks >> ago & 1 != 0)
            .filter_map(|ago| self.last_attack.checked_sub(ago))
            .any(|tick| tick >= from && tick <= to)
    }

    /// Start of the final cluster of attack ticks at or before the hurt tick
    /// (the hurt event is usually reported 1-3 ticks after the attack itself).
    fn attack_tick(&self, hurt_tick: u32) -> u32 {
        let mut start = None;
        for tick in (hurt_tick.saturating_sub(6)..=hurt_tick).rev() {
            if !self.attacked_within(self.attacks, tick, tick) {
                continue;
            }
            match start {
                Some(start) if start - tick > 2 => break,
                _ => start = Some(tick),
            }
        }
        start.unwrap_or(hurt_tick)
    }

    #[inline(always)]
    fn update_ready(&mut self, is_ready: bool, tick: u32) {
        if is_ready != self.ready_to_backstab {
            self.ready_changed(is_ready, tick);
        }
    }

    fn ready_changed(&mut self, is_ready: bool, tick: u32) {
        let forgotten = |raised: u32| tick.saturating_sub(raised) > READY_LOG_MAX_TICKS;
        if self.last_raised.is_some_and(|raised| raised > tick) {
            self.raised_before_jump = self.last_raised.take();
        }
        if self.raised_before_jump.is_some_and(forgotten) {
            self.raised_before_jump = None;
        }
        if self.raised_before_jump.is_none() && self.last_raised.is_some_and(forgotten) {
            self.last_raised = None;
        }
        self.ready_to_backstab = is_ready;
        if is_ready {
            self.last_raised = Some(tick);
            self.ready_start_tick = Some(tick);
        } else if let Some(start) = self.ready_start_tick.take() {
            self.last_closed_window = Some((start, tick));
        }
    }

    /// Whether `m_bReadyToBackstab` was raised shortly before (or after) the tick.
    fn raised_near(&self, tick: u32) -> bool {
        let raised = [self.last_raised, self.raised_before_jump];
        raised.into_iter().flatten().any(|raised| raised + READY_WINDOW_LOOKBACK_TICKS >= tick)
    }

    fn reset(&mut self) {
        self.ready_to_backstab = false;
        self.ready_start_tick = None;
        self.last_closed_window = None;
        self.attacks_since_reset = 0;
    }
}

/// A knife hit waiting for STAB_EVAL_DELAY_TICKS before it is evaluated.
#[derive(Clone, Debug)]
struct PendingStab {
    tick: u32,
    spy: u16, // pid
    spy_sid: u64,
    victim_uid: u32,
    victim_class: Class,
    is_backstab: bool,
    damage: u16,
    spy_ping: u16,
    spy_duck: bool,
    victim_duck: bool,
    spy_pos: Vector,
    victim_pos: Vector,
    reaction_ticks: Option<u32>,
    /// Victim snapshots up to 66 ticks before the hurt event, plus the state at the hurt event,
    /// newest first. Only for backstabs.
    victim_hist: Vec<PlayerSnapshot>,
}

struct Config {
    preswing_check_ticks: u32,
    lag_excess_strong_ticks: f32,
    lag_excess_medium_ticks: f32,
    min_victim_history_ticks: usize,
    pitch_snap_max_pitch: f32,
    pitch_snap_min_jump: f32,
}

impl Config {
    fn new(params: &Parameters) -> Self {
        Config {
            preswing_check_ticks: get_parameter_value::<i32>(params, "preswing_check_ticks").max(0) as u32,
            lag_excess_strong_ticks: get_parameter_value::<f32>(params, "lag_excess_strong_ticks"),
            lag_excess_medium_ticks: get_parameter_value::<f32>(params, "lag_excess_medium_ticks"),
            min_victim_history_ticks: get_parameter_value::<i32>(params, "min_victim_history_ticks").max(0) as usize,
            pitch_snap_max_pitch: get_parameter_value::<f32>(params, "pitch_snap_max_pitch"),
            pitch_snap_min_jump: get_parameter_value::<f32>(params, "pitch_snap_min_jump"),
        }
    }
}

pub struct AutoBackstab {
    params: Parameters,
    config: Option<Config>,
    history: History,
    /// By entity index
    knives: Box<[KnifeInfo]>,
    trackers: PerPlayer<SpyBackstabTracker>,
    pending_stabs: Vec<PendingStab>,
    logged_detections: HashSet<(u16, u32)>,
    /// Alive spies of the current tick, indices in `CheatAnalyserState::players`
    spies: Vec<u16>,
    codes: PropCodes,
    knife_classes: ClassMap<bool>,
    anim_classes: ClassMap<bool>,
}

impl Default for AutoBackstab {
    fn default() -> Self {
        Self::new()
    }
}

/// Slab test of the segment `p0 + t * d` (t in [0, 1]) against an AABB.
fn segment_hits_box(p0: [f32; 3], d: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> bool {
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for i in 0..3 {
        if d[i].abs() < 1e-9 {
            if p0[i] < bmin[i] || p0[i] > bmax[i] {
                return false;
            }
        } else {
            let mut a = (bmin[i] - p0[i]) / d[i];
            let mut b = (bmax[i] - p0[i]) / d[i];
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

/// (cos, sin) of a yaw
fn yaw_direction(yaw: f32) -> (f32, f32) {
    let yaw = yaw.to_radians();
    (yaw.cos(), yaw.sin())
}

/// The knife swing of a spy snapshot
struct KnifeSwing {
    position: Vector,
    eye: [f32; 3],
    trace: [f32; 3],
    facing: (f32, f32),
}

impl KnifeSwing {
    fn new(spy: &PlayerSnapshot, spy_duck: bool) -> Self {
        let pitch = spy.pitch_angle.to_radians();
        let (yaw_cos, yaw_sin) = yaw_direction(spy.view_angle);
        let forward = [pitch.cos() * yaw_cos, pitch.cos() * yaw_sin, -pitch.sin()];
        KnifeSwing {
            position: spy.position,
            eye: [spy.position.x, spy.position.y, spy.position.z + if spy_duck { 45.0 } else { 68.0 }],
            trace: [forward[0] * KNIFE_RANGE, forward[1] * KNIFE_RANGE, forward[2] * KNIFE_RANGE],
            facing: (yaw_cos, yaw_sin),
        }
    }

    /// Whether the knife swing trace reaches a victim standing at `victim_pos`.
    /// A hull sweep against an AABB equals a ray against the AABB grown by the hull size.
    fn reaches(&self, victim_pos: &Vector, victim_duck: bool) -> bool {
        let h = KNIFE_HULL + KNIFE_HULL_TOLERANCE;
        let top = if victim_duck { 62.0 } else { 82.0 };
        let bmin = [victim_pos.x - 24.0 - h, victim_pos.y - 24.0 - h, victim_pos.z - h];
        let bmax = [victim_pos.x + 24.0 + h, victim_pos.y + 24.0 + h, victim_pos.z + top + h];
        segment_hits_box(self.eye, self.trace, bmin, bmax)
    }

    /// CTFKnife::IsBehindAndFacingTarget dot products: (behind, facing, view).
    /// The game requires behind > 0, facing > 0.5 and view > -0.3.
    fn backstab_dots(&self, victim_pos: &Vector, victim_facing: (f32, f32)) -> (f32, f32, f32) {
        let (tx, ty) = (victim_pos.x - self.position.x, victim_pos.y - self.position.y);
        let n = (tx * tx + ty * ty).sqrt().max(1e-6);
        let (tx, ty) = (tx / n, ty / n);
        let (vfx, vfy) = victim_facing;
        let (sfx, sfy) = self.facing;
        (tx * vfx + ty * vfy, tx * sfx + ty * sfy, vfx * sfx + vfy * sfy)
    }
}

/// False only when the view turned less than MIN_FLICK_TURN degrees between the snapshots: the
/// angle between two view directions is at most the yaw plus the pitch difference.
#[inline(always)]
fn may_be_flick(a: &PlayerSnapshot, b: &PlayerSnapshot) -> bool {
    let yaw = (a.view_angle - b.view_angle).abs();
    let pitch = (a.pitch_angle - b.pitch_angle).abs();
    // Also true for NaN and angles that aren't in a normal range
    !(yaw.min(360.0 - yaw) + pitch < MIN_FLICK_TURN) || !(yaw <= 360.0)
}

fn round1(value: f32) -> f32 {
    (value * 10.0).round() / 10.0
}

/// Degrees between a yaw and the direction (dx, dy)
fn yaw_error(dx: f32, dy: f32, yaw: f32) -> f32 {
    let aim_yaw = dy.atan2(dx).to_degrees();
    (wrap_360(aim_yaw - yaw + 180.0) - 180.0).abs()
}

impl AutoBackstab {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("preswing_check_ticks".to_string(), Parameter::Int(3)),
                ("lag_excess_strong_ticks".to_string(), Parameter::Float(20.0)),
                ("lag_excess_medium_ticks".to_string(), Parameter::Float(14.0)),
                ("min_victim_history_ticks".to_string(), Parameter::Int(30)),
                ("pitch_snap_max_pitch".to_string(), Parameter::Float(0.5)),
                ("pitch_snap_min_jump".to_string(), Parameter::Float(3.0)),
            ]),
            config: None,
            history: History::default(),
            knives: vec![KnifeInfo::default(); MAX_ENTITIES].into_boxed_slice(),
            trackers: PerPlayer::default(),
            pending_stabs: Vec::new(),
            logged_detections: HashSet::new(),
            spies: Vec::new(),
            codes: PropCodes::default(),
            knife_classes: ClassMap::default(),
            anim_classes: ClassMap::default(),
        }
    }

    /// Report a stab or flick on its own if its score reaches DETECTION_SCORE_THRESHOLD.
    fn emit_record(&mut self, pid: u16, sid: u64, tick: u32, score: u32, data: serde_json::Value) -> Option<Detection> {
        if score < DETECTION_SCORE_THRESHOLD || !self.logged_detections.insert((pid, tick)) {
            return None;
        }
        Some(Detection {
            tick,
            algorithm: "fidoo/auto_backstab".to_string(),
            player: sid,
            data,
        })
    }

    /// Smallest victim lags (ticks before the attack) at which the stab is geometrically possible:
    /// with the backstab angle conditions, and when only the swing trace range is tested.
    fn min_valid_lags(&self, p: &PendingStab, t_attack: u32) -> (Option<u32>, Option<u32>) {
        let swing_at = |tick: u32| {
            let snapshot = self.history.of(p.spy).find(|s| s.tick == tick)?;
            Some(KnifeSwing::new(snapshot, p.spy_duck))
        };
        let swings = [Some(t_attack), t_attack.checked_sub(1), t_attack.checked_add(1)].map(|tick| tick.and_then(swing_at));
        // A snapshot from before the demo ticks jumped back only counts when it is in order
        let in_order = p.victim_hist.windows(2).take_while(|pair| pair[1].tick < pair[0].tick).count() + 1;
        let victim_hist = p.victim_hist.get(..in_order).unwrap_or(&[]);
        // Victim eye angles are not lag compensated, so the victim's current yaw is used.
        let facing_at = |tick: u32| {
            let snapshot = victim_hist.iter().find(|s| s.tick == tick)?;
            Some(yaw_direction(snapshot.view_angle))
        };
        let victim_facings = [t_attack, t_attack.saturating_sub(1), t_attack + 1, p.tick].map(facing_at);
        if swings.iter().all(Option::is_none) || victim_facings.iter().all(Option::is_none) {
            return (None, None);
        }

        let mut range_lag = None;
        for victim in victim_hist.iter().filter(|s| s.tick <= t_attack) {
            let lag = t_attack - victim.tick;
            if lag > MAX_STAB_LAG_TICKS {
                break;
            }
            for swing in swings.iter().flatten() {
                if !swing.reaches(&victim.position, p.victim_duck) {
                    continue;
                }
                range_lag.get_or_insert(lag);
                for &facing in victim_facings.iter().flatten() {
                    let (behind, facing, view) = swing.backstab_dots(&victim.position, facing);
                    if behind > -BACKSTAB_DOT_TOLERANCE
                        && facing > 0.5 - BACKSTAB_DOT_TOLERANCE
                        && view > -0.3 - BACKSTAB_DOT_TOLERANCE
                    {
                        return (Some(lag), range_lag);
                    }
                }
            }
        }
        (None, range_lag)
    }

    /// Melee aimbots (e.g. Amalgam) aim at the victim's origin with the target height clamped
    /// to the spy's eye level, so on level ground the attack tick has a perfectly flat pitch.
    /// Returns (attack pitch, closest preceding pitch delta) when such a snap happened.
    fn level_pitch_snap(&self, config: &Config, spy: u16, t_attack: u32) -> Option<(f32, f32)> {
        let pitch = self.history.of(spy).find(|s| s.tick == t_attack)?.pitch_angle;
        if pitch.abs() >= config.pitch_snap_max_pitch {
            return None;
        }
        let min_delta = self
            .history
            .of(spy)
            .filter(|s| s.tick + PITCH_SNAP_LOOKBACK_TICKS >= t_attack && s.tick + 2 <= t_attack)
            .map(|s| (s.pitch_angle - pitch).abs())
            .fold(f32::MAX, f32::min);
        (min_delta != f32::MAX && min_delta >= config.pitch_snap_min_jump).then_some((pitch, min_delta))
    }

    fn evaluate_stab(&mut self, p: PendingStab) -> Option<Detection> {
        let tracker = self.trackers.entry(p.spy);
        let t_attack = tracker.attack_tick(p.tick);
        let had_ready_window = tracker.raised_near(p.tick);

        // Lag compensation validity: legit stabs are possible against a victim record no older
        // than the spy's latency plus interpolation; backtrack cheats reach much older records.
        let ping_ticks = p.spy_ping as f32 / 15.0;
        let config = self.config.get_or_insert_with(|| Config::new(&self.params));
        let strong = config.lag_excess_strong_ticks;
        let medium = config.lag_excess_medium_ticks;
        let min_hist = config.min_victim_history_ticks;

        let mut score = 0u32;
        let mut types: Vec<&str> = Vec::new();
        let mut valid_lag = None;
        let mut range_lag = None;
        if p.is_backstab && p.victim_hist.len() > min_hist {
            (valid_lag, range_lag) = self.min_valid_lags(&p, t_attack);
            let excess = |lag: Option<u32>| lag.map(|l| l as f32 - ping_ticks);
            match (excess(valid_lag), excess(range_lag)) {
                (None, None) => {
                    score += STRONG_EVIDENCE_SCORE;
                    types.push("impossible_backstab");
                }
                (None, Some(er)) if er > strong => {
                    score += STRONG_EVIDENCE_SCORE;
                    types.push("extended_backtrack_stab");
                }
                (None, Some(_)) => {
                    score += WEAK_EVIDENCE_SCORE;
                    types.push("facestab_backtrack");
                }
                (Some(e), _) if e > strong => {
                    score += STRONG_EVIDENCE_SCORE;
                    types.push("extended_backtrack_stab");
                }
                (Some(e), _) if e > medium => {
                    score += WEAK_EVIDENCE_SCORE;
                    types.push("backtrack_stab");
                }
                _ => {}
            }
        }

        let pitch_snap = self.config.as_ref().and_then(|config| self.level_pitch_snap(config, p.spy, t_attack));
        if pitch_snap.is_some() {
            score += STRONG_EVIDENCE_SCORE;
            types.push("level_pitch_snap");
        }

        if score < DETECTION_SCORE_THRESHOLD {
            return None;
        }

        let lag_excess = valid_lag.map(|l| l as f32 - ping_ticks);
        let victim_now = p.victim_pos;
        let (dx, dy) = (victim_now.x - p.spy_pos.x, victim_now.y - p.spy_pos.y);
        let data = json!({
            "attack_tick": t_attack,
            "reaction_ticks": p.reaction_ticks,
            "had_ready_window": had_ready_window,
            "min_valid_lag": valid_lag,
            "min_range_lag": range_lag,
            "ping_ticks": round1(ping_ticks),
            "lag_excess": lag_excess.map(round1),
            "attack_pitch": pitch_snap.map(|(p, _)| round1(p)),
            "pitch_jump": pitch_snap.map(|(_, j)| round1(j)),
            "victim_id": p.victim_uid,
            "victim_class": format_class_name(p.victim_class),
            "spy_pos": [round1(p.spy_pos.x), round1(p.spy_pos.y), round1(p.spy_pos.z)],
            "victim_pos": [round1(victim_now.x), round1(victim_now.y), round1(victim_now.z)],
            "dist2d": round1((dx * dx + dy * dy).sqrt()),
            "damage": p.damage,
            "detection_types": types,
            "score": score,
        });
        self.emit_record(p.spy, p.spy_sid, p.tick, score, data)
    }

    /// Check for 1-tick silent aimbot flicks in the last three snapshots of an alive spy
    #[inline(always)]
    fn check_silent_flick(&mut self, state: &CheatAnalyserState, player: &Player, pid: u16) -> Option<Detection> {
        let history = &self.history;
        let latest = history.latest.get(usize::from(pid)).copied().unwrap_or(0);
        if let Some(s2) = history.get(latest, 0) {
            if history.get(s2.previous, 0).is_some_and(|s1| !may_be_flick(s1, s2)) {
                return None;
            }
        }
        self.check_fast_turn(state, player, pid)
    }

    #[inline(never)]
    fn check_fast_turn(&mut self, state: &CheatAnalyserState, player: &Player, pid: u16) -> Option<Detection> {
        let [s0, s1, s2] = self.history.fast_turn(pid)?;
        let dt = s2.tick - s0.tick;

        // Pitch safety (exclude clamping / flipping glitches)
        if s0.pitch_angle.abs() >= 87.0
            || s1.pitch_angle.abs() >= 87.0
            || s2.pitch_angle.abs() >= 87.0
        {
            return None;
        }
        if (s1.pitch_angle - s0.pitch_angle).abs() >= 80.0
            || (s2.pitch_angle - s1.pitch_angle).abs() >= 80.0
        {
            return None;
        }

        // Teleport safety
        let p01 = ((s1.position.x - s0.position.x).powi(2)
            + (s1.position.y - s0.position.y).powi(2)
            + (s1.position.z - s0.position.z).powi(2))
        .sqrt();
        let p12 = ((s2.position.x - s1.position.x).powi(2)
            + (s2.position.y - s1.position.y).powi(2)
            + (s2.position.z - s1.position.z).powi(2))
        .sqrt();
        if p01 > 50.0 || p12 > 50.0 {
            return None;
        }
        let guard = &state.fast.guard;
        if guard.spawned(pid, s1.tick) <= 10 || guard.teleported(pid, s1.tick) <= 20 {
            return None;
        }

        if player.is_taunting() || player.health == 0 {
            return None;
        }

        let (eye0, eye1, eye2) = (s0.eye(), s1.eye(), s2.eye());
        let d_in = unit_vec_angle_delta(eye0, eye1);
        let d_out = unit_vec_angle_delta(eye1, eye2);
        let d_base = unit_vec_angle_delta(eye0, eye2);

        if d_in < 30.0 || d_out < 30.0 {
            return None;
        }

        let ratio = if (d_in + d_out) > 0.001 {
            d_base / (d_in + d_out)
        } else {
            1.0
        };

        // Attack correlation: check if an attack happened within [-1, +3] ticks of the flick
        let tracker = self.trackers.entry(pid);
        let had_attack = tracker.attacked_within(tracker.attacks, s1.tick.saturating_sub(1), s1.tick + 3);
        let attack_correlated = had_attack || guard.fired(pid, s1.tick) <= 3;

        // Scale baseline threshold for demo gaps (dt=2: 16.0 deg, dt=3: 24.0 deg)
        let d_base_threshold = 16.0 + (dt.saturating_sub(2)) as f32 * 8.0;

        // If attack correlated, allow standard silent flick drift.
        // If attack was a miss (no damage/anim event), require pristine silent flick snap-back (d_base <= 8 deg, ratio <= 0.10).
        if attack_correlated {
            if ratio > 0.30 || d_base > d_base_threshold || d_in < 40.0 || d_out < 40.0 {
                return None;
            }
        } else if ratio > 0.10 || d_base > 8.0 || d_in < 50.0 || d_out < 50.0 {
            return None;
        }

        let (target_sid, target_dist, target_fov, target_lag) = self.flick_target(state, player, &s1)?;

        let mut flick_score = if (d_in >= 45.0 && d_out >= 45.0) || d_in + d_out >= 110.0 {
            100
        } else if d_in >= 35.0 && d_out >= 35.0 {
            60
        } else {
            40
        };

        if attack_correlated {
            flick_score += 20;
        }
        if target_fov <= 15.0 {
            flick_score += 20;
        }
        if attack_correlated {
            flick_score += 30;
        }

        let data = json!({
            "tick": s1.tick,
            "d_in": (d_in * 10.0).round() / 10.0,
            "d_out": (d_out * 10.0).round() / 10.0,
            "d_base": (d_base * 10.0).round() / 10.0,
            "ratio": (ratio * 100.0).round() / 100.0,
            "target_player": target_sid,
            "target_dist": (target_dist * 10.0).round() / 10.0,
            "target_fov": (target_fov * 10.0).round() / 10.0,
            "target_lag": target_lag,
            "attack_correlated": attack_correlated,
            "detection_types": ["silent_aimbot_flick"],
            "score": flick_score
        });
        self.emit_record(pid, state.fast.sid(pid), s1.tick, flick_score, data)
    }

    /// Target verification: the view ray of the flick tick `s1` must align with an ENEMY within
    /// knife range (current or backtracked). Returns (SteamID, distance, FOV, lag).
    fn flick_target(&self, state: &CheatAnalyserState, player: &Player, s1: &PlayerSnapshot) -> Option<(u64, f32, f32, u32)> {
        let max_fov = 35.0;
        let aimed_at = |position: &Vector| {
            let dx = position.x - s1.position.x;
            let dy = position.y - s1.position.y;
            let dz = position.z - s1.position.z;
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if !(dist <= 380.0) {
                return None;
            }
            let fov = yaw_error(dx, dy, s1.view_angle);
            (fov <= max_fov).then_some((dist, fov))
        };
        for (enemy, fast) in state.fast_players() {
            if enemy.team == player.team || fast.pid == NO_PID {
                continue;
            }
            let target = if self.history.of(fast.pid).next().is_some() {
                // Check enemy backtracked history at or near s1.tick (even if victim died from the stab at current tick)
                self.history
                    .of(fast.pid)
                    .filter_map(|snapshot| {
                        let lag = s1.tick.saturating_sub(snapshot.tick);
                        if lag > MAX_FLICK_TARGET_LAG {
                            return None;
                        }
                        aimed_at(&snapshot.position).map(|(dist, fov)| (fast.sid, dist, fov, lag))
                    })
                    .last() // the oldest one
            } else if enemy.state == PlayerState::Alive {
                aimed_at(&enemy.position).map(|(dist, fov)| (fast.sid, dist, fov, 0))
            } else {
                None
            };
            if target.is_some() {
                return target;
            }
        }
        None
    }

    fn on_knife(&mut self, frame: &Frame, entity: &Entity, state: &CheatAnalyserState, tick: u32) {
        let Some(knife) = self.knives.get_mut(entity.index as usize) else {
            return;
        };
        if entity.update == UpdateType::Delete {
            *knife = KnifeInfo::default();
            return;
        }
        knife.known = true;
        let mut ready = None;
        for prop in frame.props(entity) {
            let code = self.codes.get(prop);
            if code == 0 {
                continue;
            }
            let Some(value) = prop.value.int() else {
                continue;
            };
            match code {
                READY => ready = Some(value != 0),
                OWNER_ENTITY | OWNER => {
                    let owner = u32::from(handle_to_entid(value as u32));
                    if owner != 0x7FF && owner != 0 {
                        knife.owner_entity = owner as u16;
                    }
                }
                _ => {}
            }
        }
        let Some(ready) = ready else {
            return;
        };
        knife.ready_to_backstab = ready;
        if knife.owner_entity == 0 {
            return;
        }
        let owner = state.fast.player_index(u32::from(knife.owner_entity).into());
        if let Some(owner) = owner.and_then(|index| state.fast.players.get(index)).filter(|owner| owner.pid != NO_PID) {
            self.trackers.entry(owner.pid).update_ready(ready, tick);
        }
    }

    /// Queue knife hits by spies for delayed evaluation.
    fn on_player_hurt(&mut self, hurt: &PlayerHurtEvent, state: &CheatAnalyserState, ticknum: u32) {
        let victim_uid = u32::from(hurt.user_id);
        let attacker_uid = u32::from(hurt.attacker);
        let weapon_id = hurt.weapon_id as u16;
        let is_knife_hit = weapon_id == 7 || hurt.custom == 2;
        if attacker_uid == victim_uid || hurt.damage_amount == 0 || !is_knife_hit {
            return;
        }

        let find = |uid: u32| {
            state
                .fast_players()
                .find(|(p, _)| p.info.as_ref().is_some_and(|i| u32::from(i.user_id) == uid))
                .map(|(p, fast)| (p, fast.pid))
        };
        let (Some((attacker, attacker_pid)), Some((victim, victim_pid))) = (find(attacker_uid), find(victim_uid)) else {
            return;
        };
        if attacker_pid == NO_PID || victim_pid == NO_PID {
            return;
        }

        let fresh = |p: &Player, pid: u16| {
            p.in_pvs || self.history.of(pid).next().is_some_and(|s| ticknum.saturating_sub(s.tick) <= 2)
        };
        if !fresh(attacker, attacker_pid) || !fresh(victim, victim_pid) || attacker.is_taunting() {
            return;
        }

        let tracker = self.trackers.entry(attacker_pid);
        tracker.record_attack(ticknum);
        let guard = &state.fast.guard;
        if guard.teleported(attacker_pid, ticknum) <= 15 || guard.teleported(victim_pid, ticknum) <= 15 {
            return;
        }

        // Ready-window reaction time, reported for context.
        let t_ready = if let Some(t_r) = tracker.ready_start_tick {
            Some(t_r)
        } else if let Some((t_r, t_closed)) = tracker.last_closed_window {
            (ticknum.saturating_sub(t_closed) <= 6).then_some(t_r)
        } else {
            None
        };
        tracker.last_closed_window = None;
        let config = self.config.get_or_insert_with(|| Config::new(&self.params));
        let preswing_ticks = config.preswing_check_ticks;
        let was_preswinging = t_ready.is_some_and(|t_r| {
            t_r > 0 && tracker.attacked_within(tracker.attacks_since_reset, t_r.saturating_sub(preswing_ticks), t_r - 1)
        });
        let reaction_ticks = t_ready.filter(|_| !was_preswinging).map(|t_r| ticknum.saturating_sub(t_r));

        let is_backstab = hurt.custom == 2;
        let mut victim_hist = Vec::new();
        if is_backstab {
            victim_hist.reserve_exact(SNAPSHOT_HISTORY_MAX_TICKS as usize + 1);
            victim_hist.push(PlayerSnapshot {
                tick: ticknum,
                previous: 0,
                position: victim.position,
                view_angle: victim.view_angle,
                pitch_angle: victim.pitch_angle,
            });
            victim_hist.extend(
                self.history
                    .of(victim_pid)
                    .filter(|s| s.tick < ticknum && ticknum - s.tick <= SNAPSHOT_HISTORY_MAX_TICKS),
            );
        }

        self.pending_stabs.push(PendingStab {
            tick: ticknum,
            spy: attacker_pid,
            spy_sid: state.fast.sid(attacker_pid),
            victim_uid,
            victim_class: victim.class,
            is_backstab,
            damage: hurt.damage_amount,
            spy_ping: attacker.ping,
            spy_duck: attacker.is_ducking(),
            victim_duck: victim.is_ducking(),
            spy_pos: attacker.position,
            victim_pos: victim.position,
            reaction_ticks,
            victim_hist,
        });
    }
}

impl<'a> CheatAlgorithm<'a> for AutoBackstab {
    fn algorithm_name(&self) -> &str {
        "fidoo/auto_backstab"
    }

    fn tooltip(&self) -> &'static str {
        "Detects suspicious backstabs, including impossible face-stabs and extended backtrack stabs."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.config = None;
        Some(&mut self.params)
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::GameEvent, MessageType::PacketEntities, MessageType::TempEntities])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![
            PropInterest { class: is_knife_class, props: KNIFE_PROPS },
            PropInterest { class: is_anim_event, props: &[PropPattern::Id(ANIM_PLAYER)] },
        ])
    }

    fn on_entities(&mut self, frame: &Frame, state: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        self.codes.sync(frame.tables, KNIFE_PROPS);
        self.knife_classes.sync(frame.tables, is_knife_class);
        for entity in frame.entities {
            if self.knife_classes.get(entity.class) {
                self.on_knife(frame, entity, state, u32::from(tick));
            } else if entity.update == UpdateType::Delete {
                if let Some(knife) = self.knives.get_mut(entity.index as usize) {
                    *knife = KnifeInfo::default();
                }
            }
        }
        Ok(Vec::new())
    }

    fn on_temp_entities(&mut self, frame: &TempFrame, state: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        self.anim_classes.sync(frame.tables, is_anim_event);
        for event in frame.events {
            if !self.anim_classes.get(event.class) {
                continue;
            }
            let pid = frame
                .find(event, ANIM_PLAYER)
                .and_then(|value| value.int())
                .and_then(|handle| u32::try_from(handle).ok())
                .and_then(|handle| state.fast.pid_of_entity(handle_to_entid(handle)));
            if let Some(pid) = pid {
                self.trackers.entry(pid).record_attack(u32::from(tick));
            }
        }
        Ok(Vec::new())
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        _: &ParserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        if let Message::GameEvent(event_msg) = message {
            let respawned = match &event_msg.event {
                GameEvent::PlayerSpawn(spawn) => spawn.user_id,
                GameEvent::PostInventoryApplication(app) => app.user_id,
                GameEvent::PlayerHurt(hurt) => {
                    self.on_player_hurt(hurt, state, u32::from(tick));
                    return Ok(Vec::new());
                }
                _ => return Ok(Vec::new()),
            };
            if let Some(pid) = state.fast.pid_of_userid(respawned) {
                self.trackers.entry(pid).reset();
            }
        }
        Ok(Vec::new())
    }

    fn on_tick(
        &mut self,
        state: &CheatAnalyserState,
        _: &ParserState,
    ) -> Result<Vec<Detection>, Error> {
        let ticknum = u32::from(state.tick);
        // All snapshots first: the flick check of a spy looks at the other players'
        let pending = &self.pending_stabs;
        self.history
            .begin_tick(ticknum, state, || pending.iter().map(|p| p.tick).fold(ticknum, u32::min));
        self.spies.clear();
        for (index, (player, fast)) in state.fast_players().enumerate() {
            if player.state != PlayerState::Alive || fast.pid == NO_PID {
                continue;
            }
            if player.in_pvs {
                self.history.push(fast.pid, player);
            }
            if player.class == Class::Spy {
                self.spies.push(index as u16);
            }
        }

        let mut new_detections = Vec::new();
        for index in 0..self.spies.len() {
            let index = usize::from(self.spies[index]);
            let (Some(player), Some(fast)) = (state.players.get(index), state.fast.players.get(index)) else {
                continue;
            };
            let tracker = self.trackers.entry(fast.pid);
            if let Some(weapon) = player.active_weapon {
                if let Some(knife) = self.knives.get_mut(usize::from(weapon)).filter(|knife| knife.known) {
                    knife.owner_entity = u32::from(player.entity) as u16;
                    tracker.update_ready(knife.ready_to_backstab, ticknum);
                }
            }
            if state.fast.guard.fired(fast.pid, ticknum) <= 1 {
                tracker.record_attack(ticknum);
            }
            if let Some(detection) = self.check_silent_flick(state, player, fast.pid) {
                new_detections.push(detection);
            }
        }

        if !self.pending_stabs.is_empty() {
            let (due, waiting): (Vec<PendingStab>, Vec<PendingStab>) = std::mem::take(&mut self.pending_stabs)
                .into_iter()
                .partition(|p| ticknum >= p.tick + STAB_EVAL_DELAY_TICKS);
            self.pending_stabs = waiting;
            for p in due {
                new_detections.extend(self.evaluate_stab(p));
            }
        }

        Ok(new_detections)
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let mut out = Vec::new();
        for p in std::mem::take(&mut self.pending_stabs) {
            out.extend(self.evaluate_stab(p));
        }
        Ok(out)
    }
}

fn format_class_name(class: Class) -> &'static str {
    match class {
        Class::Scout => "Scout",
        Class::Sniper => "Sniper",
        Class::Soldier => "Soldier",
        Class::Demoman => "Demoman",
        Class::Medic => "Medic",
        Class::Heavy => "Heavy",
        Class::Pyro => "Pyro",
        Class::Spy => "Spy",
        Class::Engineer => "Engineer",
        Class::Other => "Unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use steamid_ng::SteamID;
    use tf_demo_parser::demo::message::gameevent::GameEventMessage;
    use tf_demo_parser::demo::message::packetentities::EntityId;
    use tf_demo_parser::demo::parser::analyser::{Team, UserId, UserInfo};

    const SPY_STEAM: &str = "[U:1:12345678]";
    const VICTIM_STEAM: &str = "[U:1:87654321]";

    fn create_test_player(entity_id: u32, user_id: u32, steam_id: &str, class: Class, team: Team, pos: Vector) -> Player {
        Player {
            entity: EntityId::from(entity_id),
            position: pos,
            health: 125,
            max_health: 125,
            class,
            team,
            view_angle: 0.0,
            pitch_angle: 0.0,
            state: PlayerState::Alive,
            info: Some(UserInfo {
                classes: Default::default(),
                name: "Test".to_string(),
                user_id: UserId::from(user_id as u16),
                steam_id: steam_id.to_string(),
                entity_id: EntityId::from(entity_id),
                team,
            }),
            charge: 0,
            simtime: 0,
            ping: 30,
            in_pvs: true,
            active_weapon: None,
            cond: 0,
            cond_ex: 0,
            cond_ex2: 0,
            cond_ex3: 0,
            invis_change_complete_time: 0.0,
            flags: 1,
        }
    }

    fn hurt_message() -> Message<'static> {
        Message::GameEvent(GameEventMessage {
            event: GameEvent::PlayerHurt(PlayerHurtEvent {
                user_id: 6,
                attacker: 1,
                health: 0,
                damage_amount: 750,
                crit: true,
                weapon_id: 7,
                bonus_effect: 0,
                custom: 2,
                show_disguised_crit: false,
                mini_crit: false,
                all_see_crit: false,
            }),
            event_type_id: unsafe { std::mem::zeroed() },
            event_type: tf_demo_parser::demo::gameevent_gen::GameEventType::PlayerHurt,
        })
    }

    fn spy_sid() -> u64 {
        u64::from(SteamID::from_steam3(SPY_STEAM).unwrap())
    }

    /// Drives the algorithm tick by tick; `setup` positions the spy and victim each tick.
    struct Sim {
        algo: AutoBackstab,
        state: CheatAnalyserState,
        parser_state: ParserState,
        tick: u32,
        detections: Vec<Detection>,
    }

    impl Sim {
        fn new() -> Self {
            let mut state = CheatAnalyserState::default();
            state.set_entid_to_userid(EntityId::from(1u32), UserId::from(1u16));
            state.set_entid_to_userid(EntityId::from(2u32), UserId::from(6u16));
            Sim { algo: AutoBackstab::new(), state, parser_state: ParserState::new(24, |_| false, false), tick: 1000, detections: Vec::new() }
        }

        fn step(&mut self, spy: (Vector, f32, f32), victim: (Vector, f32)) {
            self.tick += 1;
            self.state.tick = self.tick.into();
            let mut s = create_test_player(1, 1, SPY_STEAM, Class::Spy, Team::Blue, spy.0);
            s.view_angle = spy.1;
            s.pitch_angle = spy.2;
            let mut v = create_test_player(2, 6, VICTIM_STEAM, Class::Medic, Team::Red, victim.0);
            v.view_angle = victim.1;
            self.state.players = vec![s, v];
            self.state.refresh_fast();
            let d = self.algo.on_tick(&self.state, &self.parser_state).unwrap();
            self.detections.extend(d);
        }

        fn stab(&mut self) {
            let d = self.algo.on_message(&hurt_message(), &self.state, &self.parser_state, self.tick.into()).unwrap();
            self.detections.extend(d);
        }

        fn finish(&mut self) {
            let d = self.algo.finish().unwrap();
            self.detections.extend(d);
        }
    }

    fn v(x: f32, y: f32, z: f32) -> Vector {
        Vector { x, y, z }
    }

    #[test]
    fn test_geometry_helpers() {
        let snapshot = PlayerSnapshot { position: v(-50.0, 0.0, 0.0), ..PlayerSnapshot::default() };
        let swing = KnifeSwing::new(&snapshot, false);
        assert!(swing.reaches(&v(0.0, 0.0, 0.0), false));
        assert!(!swing.reaches(&v(200.0, 0.0, 0.0), false));

        let (behind, facing, view) = swing.backstab_dots(&v(0.0, 0.0, 0.0), yaw_direction(0.0));
        assert!(behind > 0.99 && facing > 0.99 && view > 0.99);
        // Victim facing the spy: not behind.
        let (behind, _, view) = swing.backstab_dots(&v(0.0, 0.0, 0.0), yaw_direction(180.0));
        assert!(behind < 0.0 && view < -0.3);
    }

    #[test]
    fn test_attack_tick_uses_start_of_final_cluster() {
        let mut tracker = SpyBackstabTracker::default();
        for tick in [80, 97, 98, 100] {
            tracker.record_attack(tick);
        }
        assert_eq!(tracker.attack_tick(100), 97);
        assert_eq!(SpyBackstabTracker::default().attack_tick(100), 100);
    }

    /// The view never turns further than the pre-check of the flick detection assumes.
    #[test]
    fn test_flick_pre_check() {
        let snapshot = |yaw: f32, pitch: f32| PlayerSnapshot { view_angle: yaw, pitch_angle: pitch, ..PlayerSnapshot::default() };
        let mut turns = 0;
        for yaw in (0..=1023).step_by(3).map(|step| step as f32 * (360.0 / 1023.0)) {
            for pitch in (-90..=90).step_by(9).map(|pitch| pitch as f32) {
                for (other_yaw, other_pitch) in [(0.0, 0.0), (350.0, 40.0), (180.0, -85.0)] {
                    let (a, b) = (snapshot(yaw, pitch), snapshot(other_yaw, other_pitch));
                    if unit_vec_angle_delta(a.eye(), b.eye()) >= 40.0 {
                        turns += 1;
                        assert!(may_be_flick(&a, &b) && may_be_flick(&b, &a), "{yaw} {pitch}");
                    }
                }
            }
        }
        assert!(turns > 1000);
        assert!(!may_be_flick(&snapshot(359.0, 0.0), &snapshot(1.0, 5.0)));
    }

    /// The ring keeps every snapshot of the last 66 ticks, also when it has to grow.
    #[test]
    fn test_history_keeps_window() {
        let mut state = CheatAnalyserState::default();
        let ids = ["[U:1:1]", "[U:1:2]", "[U:1:3]"];
        state.players = (0..60u32)
            .map(|i| create_test_player(i + 1, i + 1, ids.get(i as usize).unwrap_or(&"BOT"), Class::Spy, Team::Blue, v(0.0, 0.0, 0.0)))
            .collect();
        state.refresh_fast();
        let mut history = History::default();
        for tick in 1..=500u32 {
            history.begin_tick(tick, &state, || tick);
            for pid in 0..3u16 {
                // Player 1 is only seen on every third tick, player 2 twice per tick
                for repeat in 0..[1, u32::from(tick % 3 == 0), 2][usize::from(pid)] {
                    state.players[0].position.x = (tick * 10 + repeat) as f32;
                    history.push(pid, &state.players[0]);
                }
            }
        }
        let ticks = |pid: u16| history.of(pid).map(|s| s.tick).collect::<Vec<_>>();
        assert_eq!(ticks(0), (434..=500).rev().collect::<Vec<_>>());
        assert_eq!(ticks(1), (435..=498).rev().filter(|tick| tick % 3 == 0).collect::<Vec<_>>());
        assert_eq!(ticks(2), ticks(0));
        assert!(history.of(2).all(|s| s.position.x == (s.tick * 10 + 1) as f32));
    }

    /// A snapshot from the signon packets keeps the player's whole history until its tick has passed.
    #[test]
    fn test_history_after_signon() {
        let mut state = CheatAnalyserState::default();
        state.players = vec![create_test_player(1, 1, SPY_STEAM, Class::Spy, Team::Blue, v(0.0, 0.0, 0.0))];
        state.refresh_fast();
        let mut history = History::default();
        for tick in std::iter::once(200).chain(0..=300) {
            history.begin_tick(tick, &state, || tick);
            history.push(0, &state.players[0]);
            let ticks: Vec<u32> = history.of(0).map(|s| s.tick).collect();
            let expected: Vec<u32> = match tick {
                0..=266 => (0..=tick).rev().chain([200]).collect(),
                _ => (tick - 66..=tick).rev().collect(),
            };
            if history.newest > 1 {
                assert_eq!(ticks, expected);
            }
        }
    }

    #[test]
    fn test_ready_before_signon_jump() {
        let mut tracker = SpyBackstabTracker::default();
        tracker.update_ready(true, 5000);
        tracker.update_ready(false, 10);
        assert!(tracker.raised_near(300));
        tracker.update_ready(true, 400);
        assert!(tracker.raised_near(4000) && tracker.raised_near(5060) && !tracker.raised_near(5061));
        tracker.update_ready(false, 5201);
        assert!(!tracker.raised_near(5060) && !tracker.raised_near(5200));
    }

    #[test]
    fn test_legit_backstab_not_flagged() {
        let mut sim = Sim::new();
        for i in 0..40 {
            sim.step((v(-150.0 + i as f32 * 2.5, 0.0, 0.0), 0.0, 15.0), (v(0.0, 0.0, 0.0), 0.0));
        }
        sim.stab();
        for _ in 0..5 {
            sim.step((v(-50.0, 0.0, 0.0), 0.0, 15.0), (v(0.0, 0.0, 0.0), 0.0));
        }
        sim.finish();
        assert!(sim.detections.is_empty());
    }

    #[test]
    fn test_impossible_backstabs_flagged_individually() {
        let mut sim = Sim::new();
        for _ in 0..2 {
            // Victim never comes within knife reach in the recorded history.
            for _ in 0..40 {
                sim.step((v(0.0, 0.0, 0.0), 0.0, 10.0), (v(300.0, 0.0, 0.0), 0.0));
            }
            sim.stab();
        }
        for _ in 0..5 {
            sim.step((v(0.0, 0.0, 0.0), 0.0, 10.0), (v(300.0, 0.0, 0.0), 0.0));
        }
        let spy_dets: Vec<_> = sim.detections.iter().filter(|d| d.player == spy_sid()).collect();
        assert_eq!(spy_dets.len(), 2);
        assert_eq!(spy_dets[0].data["detection_types"][0], "impossible_backstab");
    }

    #[test]
    fn test_medium_lag_backstab_not_flagged() {
        let mut sim = Sim::new();
        // Victim was within reach 16-18 ticks before the stab (ping 30 ms = 2 ticks),
        // giving a lag excess between the medium and strong thresholds.
        for i in 0..40 {
            let x = if i < 22 { 0.0 } else { 300.0 };
            sim.step((v(-50.0, 0.0, 0.0), 0.0, 10.0), (v(x, 0.0, 0.0), 0.0));
        }
        sim.stab();
        for _ in 0..5 {
            sim.step((v(-50.0, 0.0, 0.0), 0.0, 10.0), (v(300.0, 0.0, 0.0), 0.0));
        }
        sim.finish();
        assert!(sim.detections.is_empty());
    }

    #[test]
    fn test_level_pitch_snaps_flagged() {
        let mut sim = Sim::new();
        for _ in 0..3 {
            for _ in 0..40 {
                sim.step((v(-50.0, 0.0, 0.0), 0.0, 20.0), (v(0.0, 0.0, 0.0), 0.0));
            }
            // Attack tick: pitch snaps to exactly level, then returns.
            sim.step((v(-50.0, 0.0, 0.0), 0.0, 0.0), (v(0.0, 0.0, 0.0), 0.0));
            sim.stab();
        }
        for _ in 0..5 {
            sim.step((v(-50.0, 0.0, 0.0), 0.0, 20.0), (v(0.0, 0.0, 0.0), 0.0));
        }
        let spy_dets: Vec<_> = sim.detections.iter().filter(|d| d.player == spy_sid()).collect();
        assert_eq!(spy_dets.len(), 3);
        assert!(spy_dets.iter().all(|d| d.data["detection_types"].as_array().unwrap().iter().any(|t| t == "level_pitch_snap")));
    }
}
