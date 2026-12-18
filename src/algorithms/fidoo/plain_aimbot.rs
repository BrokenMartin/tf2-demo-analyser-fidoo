//! Detection of plain (visible) aimbot in POV demos.
//!
//! Plain aimbot writes the aim angles into both the usercmd and the engine view angles, so the
//! networked eye angles of the cheater visibly move onto the target and stay there (no snapback,
//! unlike silent aim). Amalgam's "Plain" mode snaps on attack ticks, "Locking" snaps and tracks
//! every tick (including while waiting for headshot/charge), "Smooth" lerps towards the target by
//! a constant fraction every tick, and RijiN lerps by `1 - smoothing / 100`.
//!
//! Signatures (see docs/plain_aimbot.md):
//! - snap:      an impulsive one-update jump of the view (rate-normalized stillness before and
//!              after, gap-aware for 33fps/high-ping demos) with joint (target, lag) landing and
//!              follow verification.
//! - shot_snap: a hitscan hit (`PlayerHurt`) whose victim was acquired by an impulsive snap onto
//!              that exact victim — either on the shot tick (dead-still low-FOV or mouse1-bound
//!              snap-and-leave) or up to ~2 s earlier followed by a tight hold onto the hit
//!              ("wait for headshot" / "wait for charge").
//! - corner:    two consecutive large view steps in sharply different directions landing on a
//!              target, or a sharp switch directly between two distinct targets (including back
//!              and forth between two enemies).
//! - lock:      sustained tight aim on a moving target (gap-resilient): either high view motion
//!              at tiny error (classic lock) or target-correlated tracking with low residual while
//!              firing (long-range / smooth-tracking lock).
//! - hit:       a single hitscan hit that the fidoo/ml_aimbot per-hit model scores as very
//!              aimbot-like.
//!
//! Projectile weapons are aimed at the target's predicted position (extrapolated by the projectile's
//! flight time), splash weapons at the feet, arcing projectiles against the flat ballistic arc.
//!
//! Eye angles of other players are networked with ~0.35° yaw / ~0.71° pitch precision and only
//! change when the player's simulation time advances (typically every 2–5 ticks), so all checks
//! operate on simtime samples.
//!
//! Nearly every sample of nearly every player is uninteresting, so each check first rules that out with a few
//! multiplications: view steps by the distance between the view vectors (`Settings::large_steps`), locks by whether the
//! view points near the area the target moved in (`AimFilter`). What is left is evaluated exactly.
//!
//! Locks are only looked for every few ticks (`PlainAimbot::scan_locks`): a lock that is long enough to be reported is
//! found by one of these scans, before it is. Its samples up to then are evaluated with the positions known at the time
//! of each sample (`past_run`), and the target is followed at every sample from there on (`update_locks`).

use std::collections::HashMap;

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gameevent_gen::PlayerHurtEvent;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::{GameEventMessage, Message};
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::{MessageType, ParserState};

use crate::algorithms::fidoo::ml_aimbot::{self, HitRecord, MlAimbot};
use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{wrap_360, PerPlayer, PropInterest, WeaponMap, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::resolve_recorder_sid;

const SAMPLE_HISTORY: usize = 128;
/// Samples after a jump used to check where the view went next
const FOLLOW_SAMPLES: usize = 3;
const POSITION_HISTORY: usize = 160;
/// Players whose newest record is older than this are no targets
const TARGET_TICKS: u32 = 24;
/// Nothing looks at samples or positions that are older than this
const BACKWARDS_TICKS: u32 = 300;
const TELEPORT_DIST_SQ: f32 = 256.0 * 256.0;
// Vertical extent of the aimable body column above the origin
const BODY_BOTTOM: f32 = 5.0;
const BODY_TOP_STANDING: f32 = 80.0;
const BODY_TOP_DUCKING: f32 = 60.0;
const BODY_HALF_WIDTH: f32 = 24.0;
/// Splash weapons are aimed at the feet / the ground below the target
const SPLASH_BOTTOM: f32 = -24.0;
const FL_DUCKING: u32 = 1 << 1;
const TICKS_PER_SECOND: f32 = 66.67;
/// Ticks over which a target's velocity is estimated for projectile prediction
const VELOCITY_TICKS: i64 = 6;
/// Longest projectile flight time that is extrapolated
const MAX_FLIGHT_TICKS: f32 = 100.0;
const WORLD_GRAVITY: f32 = 800.0;
const MAX_INTERP_SPAN: u32 = 8;
/// Delay after a PlayerHurt before evaluating `shot_snap` so post-shot samples are present
const HIT_FOLLOW_TICKS: u32 = 6;
const MIN_PENDING_HIT_SPACING: u32 = 6;
const TF_DMG_CUSTOM_HEADSHOT: u16 = 1;
const TF_DMG_CUSTOM_HEADSHOT_DECAP: u16 = 51;
const TF_DMG_CUSTOM_BURNING: u16 = 3;
const TF_DMG_CUSTOM_BLEEDING: u16 = 34;

#[derive(Clone, Copy, Debug, PartialEq)]
enum AimModel {
    Hitscan,
    /// Aimed at the predicted position. `gravity`: fraction of world gravity acting on the projectile
    /// (aimed higher, along the ballistic arc). `splash`: aimed at the feet. `heals_team`: also shot
    /// at teammates.
    Projectile { speed: f32, gravity: f32, splash: bool, heals_team: bool },
    /// Flame throwers (legit pyros look the same at this resolution), medi guns, tools, throwables and
    /// grenade launchers (steep arc, aim too ambiguous)
    Excluded,
}

/// View steps of a sample that are large enough to look at (`Sample::steps`), decided without trigonometry
const STEP_SHOT_SNAP: u8 = 1;
const STEP_SNAP: u8 = 2;
const STEP_CORNER: u8 = 4;

#[derive(Clone, Copy, Debug)]
struct Sample {
    /// Decoded simulation tick
    sim_tick: i64,
    tick: u32,
    /// `PlainAimbot::update` when it was new
    update: u32,
    yaw: f32,
    pitch: f32,
    /// `view_dir(yaw, pitch)`, computed once per sample
    dir: (f32, f32, f32),
    eye: Vector,
    model: AimModel,
    team: u8,
    fired: bool,
    /// `fired` when the sample was new; later ticks with the same simulation time can still set `fired`
    fired_first: bool,
    melee: bool,
    /// Which checks the step from the previous sample may be large enough for
    steps: u8,
}

impl Sample {
    #[inline(always)]
    fn heals_team(&self) -> bool {
        matches!(self.model, AimModel::Projectile { heals_team: true, .. })
    }
}

#[derive(Clone, Copy, Debug)]
struct PositionRecord {
    tick: u32,
    /// `PlainAimbot::update` when it was new
    update: u32,
    position: Vector,
    team: u8,
    ducking: bool,
    class: u8,
    life_id: u32,
}

/// The newest `LEN` items, index 0 is the oldest
#[derive(Debug)]
struct Ring<T, const LEN: usize> {
    /// A power of two long once used
    slots: Vec<T>,
    /// Number of items ever pushed; the newest one is in slot `end - 1`
    end: usize,
    len: usize,
}

impl<T, const LEN: usize> Default for Ring<T, LEN> {
    fn default() -> Self {
        Ring { slots: Vec::new(), end: 0, len: 0 }
    }
}

impl<T: Copy, const LEN: usize> Ring<T, LEN> {
    #[inline(always)]
    fn push(&mut self, item: T) {
        if self.slots.is_empty() {
            self.slots = vec![item; LEN.next_power_of_two()];
        }
        let mask = self.slots.len() - 1;
        self.slots[self.end & mask] = item;
        self.end += 1;
        self.len = (self.len + 1).min(LEN);
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    fn back(&self) -> Option<&T> {
        (self.len > 0).then(|| &self[self.len - 1])
    }

    #[inline(always)]
    fn back_mut(&mut self) -> Option<&mut T> {
        let mask = self.slots.len().wrapping_sub(1);
        (self.len > 0).then(|| &mut self.slots[(self.end - 1) & mask])
    }

    #[inline(always)]
    fn get(&self, index: usize) -> Option<&T> {
        (index < self.len).then(|| &self[index])
    }

    fn iter(&self) -> impl DoubleEndedIterator<Item = &T> + ExactSizeIterator {
        (0..self.len).map(|index| &self[index])
    }
}

impl<T, const LEN: usize> std::ops::Index<usize> for Ring<T, LEN> {
    type Output = T;

    #[inline(always)]
    fn index(&self, index: usize) -> &T {
        assert!(index < self.len);
        &self.slots[(self.end - self.len + index) & (self.slots.len() - 1)]
    }
}

type Samples = Ring<Sample, SAMPLE_HISTORY>;

/// Largest lag the `Window`s cover; with more, every lag of every target is evaluated
const MAX_SHORTCUT_LAG: u32 = 41;

/// Position records of a player, strictly increasing in tick
#[derive(Debug)]
struct Positions {
    records: Ring<PositionRecord, POSITION_HISTORY>,
    /// Copy of the newest record
    newest: PositionRecord,
}

impl Default for Positions {
    fn default() -> Self {
        Positions {
            records: Ring::default(),
            newest: PositionRecord {
                tick: 0,
                update: 0,
                position: Vector { x: 0.0, y: 0.0, z: 0.0 },
                team: 0,
                ducking: false,
                class: 0,
                life_id: 0,
            },
        }
    }
}

impl Positions {
    fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The newest record
    #[inline(always)]
    fn back(&self) -> Option<&PositionRecord> {
        (!self.records.is_empty()).then_some(&self.newest)
    }

    fn clear(&mut self) {
        self.records.clear();
    }

    /// `record` is newer than the newest one
    #[inline(always)]
    fn push(&mut self, record: PositionRecord) {
        self.newest = record;
        self.records.push(record);
    }

    /// What was the newest record at an earlier update
    fn newest_until(&self, update: u32) -> Option<&PositionRecord> {
        self.records.iter().rev().find(|record| record.update <= update)
    }

    /// Index of the first record at or after `tick`, `None` when all are older
    #[inline]
    fn first_at_or_after(&self, tick: i64) -> Option<usize> {
        let mut index = self.records.len();
        if index == 0 || i64::from(self.newest.tick) < tick {
            return None;
        }
        // Mostly one of the newest records
        let near = index.saturating_sub(16);
        while index > near && i64::from(self.records[index - 1].tick) >= tick {
            index -= 1;
        }
        if index == near {
            let mut low = 0;
            while low < index {
                let middle = (low + index) / 2;
                if i64::from(self.records[middle].tick) < tick {
                    low = middle + 1;
                } else {
                    index = middle;
                }
            }
        }
        Some(index)
    }
}

/// Ticks in a `Window`
const WINDOW: usize = (MAX_SHORTCUT_LAG as usize + VELOCITY_TICKS as usize + 1).next_multiple_of(8);

/// Positions of one target at every `stride`-th tick back from `tick` (index * stride = lag), NaN where `position_at`
/// has none
struct Window {
    /// `PlainAimbot::update` it was filled for
    update: u32,
    x: [f32; WINDOW],
    y: [f32; WINDOW],
    z: [f32; WINDOW],
}

impl Default for Window {
    fn default() -> Self {
        Window { update: 0, x: [f32::NAN; WINDOW], y: [f32::NAN; WINDOW], z: [f32::NAN; WINDOW] }
    }
}

impl Window {
    /// `position_at(positions, tick - index * stride)` for the indices `0..count`, `until`: like for
    /// `position_at`. The newest record of that update is at or before `tick`.
    fn fill(&mut self, positions: &Positions, tick: u32, until: u32, stride: usize, count: usize) {
        let (x, y, z) = (&mut self.x[..count], &mut self.y[..count], &mut self.z[..count]);
        x.fill(f32::NAN);
        y.fill(f32::NAN);
        z.fill(f32::NAN);
        // The next index to fill, and its lag
        let (mut index, mut next) = (0, 0);
        let mut newer: Option<&PositionRecord> = None;
        for record in positions.records.iter().rev().skip_while(|record| record.update > until) {
            let lag = (tick - record.tick) as usize;
            if next < lag {
                // Between this record and the newer one, or after the newest one
                let between = newer.filter(|newer| {
                    newer.tick - record.tick <= MAX_INTERP_SPAN && record.life_id == newer.life_id
                });
                while next < lag && index < count {
                    if let Some(newer) = between {
                        let (from, to) = (record.position, newer.position);
                        let f = (lag - next) as f32 / (newer.tick - record.tick) as f32;
                        x[index] = from.x + (to.x - from.x) * f;
                        y[index] = from.y + (to.y - from.y) * f;
                        z[index] = from.z + (to.z - from.z) * f;
                    }
                    index += 1;
                    next += stride;
                }
            }
            if index >= count {
                break;
            }
            if next == lag {
                x[index] = record.position.x;
                y[index] = record.position.y;
                z[index] = record.position.z;
                index += 1;
                next += stride;
            }
            newer = Some(record);
        }
    }
}

/// Margin (HU) and (degrees) of the shortcuts below, far above the f32 rounding of positions and angles
const FILTER_MARGIN_HU: f32 = 2.0;
const FILTER_MARGIN_DEG: f32 = 0.02;

/// Finds the targets and lags a view can be within a small error of, without trigonometry and for several of them at
/// a time. It only has to be sure about those it rejects: the others are evaluated exactly (`model_error_full`).
#[derive(Clone, Copy)]
struct AimFilter {
    eye: Vector,
    dir: (f32, f32, f32),
    /// Slope of the view ray, and the slopes of rays that are the allowed error lower and higher
    slope: f32,
    slope_low: f32,
    slope_high: f32,
    /// The allowed error in radians, and the square of its tangent
    limit: f32,
    tan_sq: f32,
    /// 0 when the target has to be in front of the view horizontally too, else (straight up or down) huge
    front_slack: f32,
    /// Flight ticks per HU to the target, 0 for hitscan
    ticks_per_hu: f32,
    /// Lowest point of the aimed column
    bottom: f32,
    arcing: bool,
}

/// Any slope is allowed
const STEEP: f32 = 1e9;

impl AimFilter {
    /// `None` when nothing can be ruled out for this sample.
    #[inline]
    fn new(sample: &Sample, limit: f32, limit_tan: f32) -> Option<Self> {
        let dir = sample.dir;
        let horizontal = (dir.0 * dir.0 + dir.1 * dir.1).sqrt();
        let slope = dir.2 / horizontal.max(1e-6);
        let (low, high) = (1.0 + slope * limit_tan, 1.0 - slope * limit_tan);
        let mut filter = AimFilter {
            eye: sample.eye,
            dir,
            slope,
            slope_low: if low > 1e-3 { (slope - limit_tan) / low } else { -STEEP },
            slope_high: if high > 1e-3 { (slope + limit_tan) / high } else { STEEP },
            limit,
            tan_sq: limit_tan * limit_tan,
            front_slack: if horizontal > 2.0 * limit { 0.0 } else { STEEP },
            ticks_per_hu: 0.0,
            bottom: BODY_BOTTOM,
            arcing: false,
        };
        if let AimModel::Projectile { speed, gravity, splash, .. } = sample.model {
            filter.ticks_per_hu = TICKS_PER_SECOND / speed;
            if gravity > 0.0 {
                // Its error is measured from yaw and pitch, which only agrees with `dir` in the normal pitch range
                if !(sample.pitch.abs() <= 90.0) {
                    return None;
                }
                filter.arcing = true;
                filter.slope_low = -STEEP;
                filter.slope_high = STEEP;
            } else if splash {
                filter.bottom = SPLASH_BOTTOM;
            }
        }
        Some(filter)
    }

    /// Marks the targets that the sample may be aimed at at any lag.
    ///
    /// A view within the allowed error of a point differs from its elevation, and from the vertical plane through it,
    /// by at most that error. Both are tested for the whole extent of the target's positions (and, for projectiles,
    /// how far it can get during the flight).
    #[inline]
    fn mark_targets(&self, targets: &Targets, marks: &mut Vec<u32>) {
        let n = targets.pid.len();
        marks.clear();
        marks.resize(n, 0);
        let (x, y, radius) = (&targets.x[..n], &targets.y[..n], &targets.radius[..n]);
        let (z_min, z_max, speed) = (&targets.z_min[..n], &targets.z_max[..n], &targets.speed[..n]);
        let (dx, dy, _) = self.dir;
        for (i, mark) in marks[..n].iter_mut().enumerate() {
            let (vx, vy) = (x[i] - self.eye.x, y[i] - self.eye.y);
            let horizontal = (vx * vx + vy * vy).sqrt();
            let (below, above) = (z_min[i] - self.eye.z, z_max[i] - self.eye.z);
            let distance = horizontal + radius[i] + below.abs() + above.abs() + 100.0;
            let flight = (distance + speed[i] * MAX_FLIGHT_TICKS) * self.ticks_per_hu;
            let flight = if flight < MAX_FLIGHT_TICKS { flight } else { MAX_FLIGHT_TICKS };
            let radius = radius[i] + speed[i] * flight * 1.001 + FILTER_MARGIN_HU;
            let lateral = (dx * vy - dy * vx).abs() <= self.limit * (horizontal + radius) + radius;
            let front = dx * vx + dy * vy + radius + self.front_slack >= 0.0;
            let not_above = self.slope_low * horizontal - self.slope_low.abs() * radius
                <= above + BODY_TOP_STANDING + FILTER_MARGIN_HU;
            let not_below =
                self.slope_high * horizontal + self.slope_high.abs() * radius >= below + self.bottom - FILTER_MARGIN_HU;
            *mark = u32::from(lateral & front & not_above & not_below);
        }
    }

    /// Bit `index` is set when the error at that index of the window may be within the limit, for the indices
    /// `0..count`. `before`: number of indices that are `VELOCITY_TICKS`
    fn lags(&self, window: &Window, count: usize, before: usize) -> u64 {
        let mut marks = [0u32; WINDOW];
        let (dx, dy, dz) = self.dir;
        let eye = self.eye;
        let marks = &mut marks[..count];
        // The target's position at the lag, moved on to where it is when the projectile arrives
        let velocity = |now: f32, old: f32| if old.is_nan() { 0.0 } else { (now - old) / VELOCITY_TICKS as f32 };
        let predicted = |lag: usize| {
            let (x, y, z) = (window.x[lag], window.y[lag], window.z[lag] - eye.z);
            let vx = velocity(x, window.x[lag + before]);
            let vy = velocity(y, window.y[lag + before]);
            let (x, y) = (x - eye.x, y - eye.y);
            let flight = |x: f32, y: f32| {
                let ticks = (x * x + y * y + z * z).sqrt() * self.ticks_per_hu;
                if ticks < MAX_FLIGHT_TICKS { ticks } else { MAX_FLIGHT_TICKS }
            };
            let first = flight(x, y);
            let second = flight(x + vx * first, y + vy * first);
            (x + vx * second, y + vy * second, z)
        };
        let near_column = |x: f32, y: f32, z: f32| {
            let ray = self.slope * (x * x + y * y).sqrt();
            let (low, high) = (z + self.bottom, z + BODY_TOP_STANDING);
            let ray = if ray < low { low } else { ray };
            let z = if ray > high { high } else { ray };
            let (cx, cy, cz) = (dy * z - dz * y, dz * x - dx * z, dx * y - dy * x);
            let dot = dx * x + dy * y + dz * z;
            u32::from((dot > 0.0) & (cx * cx + cy * cy + cz * cz <= self.tan_sq * (dot * dot)))
        };
        if self.arcing {
            for (lag, mark) in marks.iter_mut().enumerate() {
                let (x, y, _) = predicted(lag);
                let lateral = (dx * y - dy * x).abs() <= self.limit * (x * x + y * y).sqrt();
                *mark = u32::from(lateral & (dx * x + dy * y + self.front_slack > 0.0));
            }
        } else if self.ticks_per_hu > 0.0 {
            for (lag, mark) in marks.iter_mut().enumerate() {
                let (x, y, z) = predicted(lag);
                *mark = near_column(x, y, z);
            }
        } else {
            for (lag, mark) in marks.iter_mut().enumerate() {
                *mark = near_column(window.x[lag] - eye.x, window.y[lag] - eye.y, window.z[lag] - eye.z);
            }
        }
        if marks.iter().fold(0, |any, mark| any | mark) == 0 {
            return 0;
        }
        marks.iter().enumerate().fold(0, |bits, (lag, &mark)| bits | u64::from(mark) << lag)
    }
}

/// Where the possible targets were lately, for `AimFilter::mark_targets`
#[derive(Default)]
struct Targets {
    pid: Vec<u16>,
    /// Extent of the positions: a vertical cylinder with this centre and radius, and the highest horizontal speed (HU
    /// per tick)
    x: Vec<f32>,
    y: Vec<f32>,
    radius: Vec<f32>,
    z_min: Vec<f32>,
    z_max: Vec<f32>,
    speed: Vec<f32>,
}

impl Targets {
    fn clear(&mut self) {
        self.pid.clear();
        for values in [&mut self.x, &mut self.y, &mut self.radius, &mut self.z_min, &mut self.z_max, &mut self.speed] {
            values.clear();
        }
    }

    /// `from`: first tick that matters
    fn add(&mut self, pid: u16, positions: &Positions, from: u32) {
        let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        let mut speed = 0.0f32;
        let mut newer: Option<&PositionRecord> = None;
        for record in positions.records.iter().rev() {
            let at = [record.position.x, record.position.y, record.position.z];
            for i in 0..3 {
                min[i] = if at[i] < min[i] { at[i] } else { min[i] };
                max[i] = if at[i] > max[i] { at[i] } else { max[i] };
            }
            if let Some(newer) = newer {
                let (dx, dy) = (at[0] - newer.position.x, at[1] - newer.position.y);
                let moved = (dx * dx + dy * dy).sqrt() / (newer.tick - record.tick) as f32;
                speed = if moved > speed { moved } else { speed };
            }
            // The first record before `from` still counts: positions are interpolated
            if record.tick < from {
                break;
            }
            newer = Some(record);
        }
        let half = ((max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5);
        self.pid.push(pid);
        self.x.push(min[0] + half.0);
        self.y.push(min[1] + half.1);
        self.radius.push((half.0 * half.0 + half.1 * half.1).sqrt());
        self.z_min.push(min[2]);
        self.z_max.push(max[2]);
        self.speed.push(speed);
    }
}

struct PendingShotHit {
    tick: u32,
    attacker: u16,
    victim: u16,
    victim_sid: u64,
    headshot: bool,
    weapon: String,
    class: &'static str,
}

/// Types of detections, for `PlayerData::last_detection`
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Snap,
    ShotSnap,
    Corner,
    Lock,
    Hit,
}

#[derive(Default)]
struct PlayerData {
    sid: u64,
    last_sim_tick: Option<i64>,
    last_seen_tick: u32,
    /// Incremented whenever samples reset (death, teleport, PVS gap) so `position_at` never
    /// interpolates across a respawn/teleport while keeping pre-death positions for delayed checks
    life_id: u32,
    /// Dead or out of the PVS since the last `reset`, which wouldn't change anything again
    idle: bool,
    /// In `PlainAimbot::recent`
    recent: bool,
    samples: Samples,
    /// `Sample::steps` of the newest samples, the newest one in the lowest byte
    steps: u32,
    positions: Positions,
    /// Lock runs at the newest sample on the targets that are followed, ordered by target (SteamID) and lag. The order keeps tie-breaks between equally
    /// long runs (lowest lag wins) and the order of finished locks the same on every run.
    locks: Vec<LockRun>,
    /// Longest qualifying ended run per target, emitted once no run on that target is alive. Ordered by target.
    pending_locks: Vec<LockRun>,
    /// Last detection tick per detection type
    last_detection: [Option<u32>; 5],
    /// `hit` detections of this player in the demo (capped at `hit_max_detections`, never reset)
    hit_detections: u32,
    /// Last queued `PendingShotHit` tick per victim to merge pellets/sprays
    last_pending_hit: Vec<(u16, u32)>,
}

#[derive(Clone, Copy, Debug)]
struct LockRun {
    target: u16,
    target_sid: u64,
    lag: i8,
    start_tick: u32,
    last_tick: u32,
    samples: u32,
    moving_samples: u32,
    view_path: f32,
    target_path: f32,
    resid_sum: f32,
    last_tdir: Option<(f32, f32, f32)>,
    error_sum: f32,
    max_error: f32,
    distance_sum: f32,
    fired: bool,
}

/// Error, distance and target direction of a sample that is on a target (`model_error_full`)
type OnTarget = (f32, f32, Option<(f32, f32, f32)>);

/// `view_step` and the change of the view direction since the previous sample
type ViewMotion = (f32, (f32, f32, f32));

impl LockRun {
    fn new(target: u16, target_sid: u64, lag: i32, start_tick: u32) -> Self {
        LockRun {
            target,
            target_sid,
            lag: lag as i8,
            start_tick,
            last_tick: 0,
            samples: 0,
            moving_samples: 0,
            view_path: 0.0,
            target_path: 0.0,
            resid_sum: 0.0,
            last_tdir: None,
            error_sum: 0.0,
            max_error: 0.0,
            distance_sum: 0.0,
            fired: false,
        }
    }

    /// Adds the sample `cur`; `motion`: from the sample before it, not used for the first one of the run
    #[inline]
    fn add(&mut self, cur: &Sample, (err, dist, tdir_opt): OnTarget, motion: impl FnOnce() -> ViewMotion) {
        if self.samples > 0 {
            let (step, dv) = motion();
            self.view_path += step;
            if step > 0.0 {
                self.moving_samples += 1;
            }
            if let (Some(prev_td), Some(cur_td)) = (self.last_tdir, tdir_opt) {
                self.target_path += angle_between(prev_td, cur_td);
                let dt = (cur_td.0 - prev_td.0, cur_td.1 - prev_td.1, cur_td.2 - prev_td.2);
                let r = (dv.0 - dt.0, dv.1 - dt.1, dv.2 - dt.2);
                self.resid_sum += (r.0 * r.0 + r.1 * r.1 + r.2 * r.2).sqrt().to_degrees();
            }
        }
        self.last_tdir = tdir_opt;
        self.samples += 1;
        self.error_sum += err;
        self.max_error = self.max_error.max(err);
        self.distance_sum += dist;
        self.fired |= cur.fired_first;
        self.last_tick = cur.tick;
    }
}

fn view_motion(prev: &Sample, cur: &Sample) -> ViewMotion {
    (view_step(prev, cur), (cur.dir.0 - prev.dir.0, cur.dir.1 - prev.dir.1, cur.dir.2 - prev.dir.2))
}

/// A possible target and its recent position records.
#[derive(Clone, Copy)]
struct Target<'p> {
    sid: u64,
    ally: bool,
    positions: &'p Positions,
}

/// Best joint landing + follow match of a snap at one sample.
struct SnapMatch {
    error: f32,
    error_before: f32,
    target: usize,
    lag: i32,
    distance: f32,
    head_miss_hu: f32,
    follow: Vec<f32>,
    score: f32,
}

/// Best `shot_snap` match for a hitscan `PlayerHurt`.
struct ShotSnapMatch {
    tier: &'static str,
    snap_tick: u32,
    dt_to_hit: u32,
    step: f32,
    step_rate: f32,
    pre: f32,
    post: f32,
    err_b: f32,
    err_a: f32,
    err_hit: f32,
    hold_med_err: f32,
    head_miss_hu: f32,
    distance: f32,
    lag: i32,
    tgap: u32,
    sgap: i64,
    rank: f32,
}

#[derive(Default)]
pub struct PlainAimbot {
    params: Parameters,
    /// Read from `params` when needed first; `params()` can change them
    settings: Option<Box<Settings>>,
    players: PerPlayer<PlayerData>,
    /// Aim model and melee flag per weapon name (both depend on the name only)
    weapon_models: WeaponMap<(AimModel, bool)>,
    hitscan: WeaponMap<bool>,
    /// Hit features of fidoo/ml_aimbot (its own hit collection and feature code), for `hit` detections
    hit_source: MlAimbot,
    /// Recent hitscan `PlayerHurt` events waiting `HIT_FOLLOW_TICKS` before `shot_snap` evaluation
    pending_hits: Vec<PendingShotHit>,
    recorder: Option<u64>,
    /// pid of every player entity, and the pids that own several
    pids: Vec<u16>,
    duplicates: Vec<u16>,
    /// SteamID, pid and player index of the players with a new sample that has to be checked this tick
    updated: Vec<(u64, u16, u16)>,
    /// SteamID and pid of (at least) the players with a record in the last `TARGET_TICKS`, ordered so targets are always
    /// tried in the same order (ties keep the first)
    recent: Vec<(u64, u16)>,
    last_tick: u32,
    /// tick / `Settings::scan_ticks` of the last `scan_locks`
    scan: u32,
    /// Counts the `on_tick` calls. More than one can have the same demo tick (recorder stalls)
    update: u32,
    targets: Targets,
    /// Positions of the targets at every lag, filled when somebody aims near one
    windows: Vec<Option<Box<[Window; 2]>>>,
    /// The demo tick ran backwards, see `follow_everybody`
    every_sample: bool,
    /// First tick at which `every_sample` can end
    normal_from: u32,
    // Buffers of `update_locks`
    marks: Vec<u32>,
    candidates: Vec<u16>,
    alive: Vec<LockRun>,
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

/// The window of a target for a sample that was new at `tick` and `update`. Two are kept per target, `which` is 1 for
/// the older samples `scan_locks` looks at.
fn window_of<'w>(
    windows: &'w mut Vec<Option<Box<[Window; 2]>>>,
    cfg: &Settings,
    (target, which): (u16, usize),
    positions: &Positions,
    (tick, update): (u32, u32),
) -> &'w Window {
    let slot = usize::from(target);
    if windows.len() <= slot {
        windows.resize_with(slot + 1, || None);
    }
    let window = &mut windows[slot].get_or_insert_with(Default::default)[which];
    if window.update != update {
        window.update = update;
        let (count, before) = cfg.window_size();
        window.fill(positions, tick, update, cfg.lag_stride as usize, count + before);
    }
    window
}

fn normalize_pitch(pitch: f32) -> f32 {
    if pitch > 180.0 {
        pitch - 360.0
    } else {
        pitch
    }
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
    // atan2 keeps precision for tiny angles, unlike acos
    let cross = (
        a.1 * b.2 - a.2 * b.1,
        a.2 * b.0 - a.0 * b.2,
        a.0 * b.1 - a.1 * b.0,
    );
    let c = (cross.0 * cross.0 + cross.1 * cross.1 + cross.2 * cross.2).sqrt();
    let d = a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
    c.atan2(d).to_degrees()
}

fn view_step(a: &Sample, b: &Sample) -> f32 {
    angle_between(a.dir, b.dir)
}

/// Normalize a neighbouring step `raw` over `sgap` sim ticks to an equivalent 2-tick step so choppy
/// demos (4–6 tick sim gaps) do not artificially inflate pre/post motion while keeping 1–2 tick gaps
/// identical to raw steps.
fn norm_step(raw: f32, sgap: i64) -> f32 {
    let g = sgap.clamp(1, 8) as f32;
    raw * (2.0 / g).min(1.0)
}

/// Eye height of a player class (standing), ducking players use 45 units.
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

fn head_height(class: u8, ducking: bool) -> f32 {
    if ducking {
        return 48.0;
    }
    match class {
        6 => 76.0, // Heavy
        2 => 74.0, // Sniper
        5 => 73.0, // Medic
        8 => 72.0, // Spy
        7 => 67.0, // Pyro
        9 => 66.0, // Engineer
        _ => 68.0,
    }
}

/// Perpendicular miss distance (HU) from the view ray to the target's approximate head point.
fn head_miss_hu(eye: Vector, dir: (f32, f32, f32), rec: &PositionRecord) -> f32 {
    let hx = rec.position.x - eye.x;
    let hy = rec.position.y - eye.y;
    let hz = rec.position.z + head_height(rec.class, rec.ducking) - eye.z;
    let proj = hx * dir.0 + hy * dir.1 + hz * dir.2;
    if proj <= 1.0 {
        return 999.0;
    }
    let cx = hx - proj * dir.0;
    let cy = hy - proj * dir.1;
    let cz = hz - proj * dir.2;
    (cx * cx + cy * cy + cz * cz).sqrt()
}

/// Angular error between the view ray and the closest point of the target's vertical column
/// `[target.z + bottom, target.z + top]`, plus the distance to the target and the unit vector to
/// that aimed point. `dir_h`: `dir.0.hypot(dir.1)`
fn column_error_with_dir(
    eye: Vector,
    dir: (f32, f32, f32),
    dir_h: f32,
    target: Vector,
    bottom: f32,
    top: f32,
) -> Option<(f32, f32, (f32, f32, f32))> {
    let dx = target.x - eye.x;
    let dy = target.y - eye.y;
    let horizontal = dx.hypot(dy);
    if horizontal < 16.0 || dir_h < 1e-4 {
        return None;
    }
    let ray_z = eye.z + dir.2 / dir_h * horizontal;
    let z = ray_z.clamp(target.z + bottom, target.z + top);
    let to = (dx, dy, z - eye.z);
    let dist = (horizontal * horizontal + to.2 * to.2).sqrt();
    if dist < 1e-4 {
        return None;
    }
    let tdir = (to.0 / dist, to.1 / dist, to.2 / dist);
    Some((angle_between(dir, to), dist, tdir))
}

/// Position of a player at `tick`, linearly interpolated between records.
/// `until`: evaluated as it was at this update, without the records that came later
fn position_at(positions: &Positions, tick: i64, until: u32) -> Option<PositionRecord> {
    let newer_idx = positions.first_at_or_after(tick)?;
    let newer = positions.records[newer_idx];
    if newer.update > until {
        return None;
    }
    if newer.tick as i64 == tick {
        return Some(newer);
    }
    if newer_idx == 0 {
        return None;
    }
    let older = positions.records[newer_idx - 1];
    if older.life_id != newer.life_id {
        return None;
    }
    let span = newer.tick.saturating_sub(older.tick);
    if span == 0 || span > MAX_INTERP_SPAN {
        return None;
    }
    let f = (tick - older.tick as i64) as f32 / span as f32;
    Some(PositionRecord {
        tick: tick as u32,
        update: newer.update,
        position: Vector {
            x: older.position.x + (newer.position.x - older.position.x) * f,
            y: older.position.y + (newer.position.y - older.position.y) * f,
            z: older.position.z + (newer.position.z - older.position.z) * f,
        },
        team: newer.team,
        ducking: newer.ducking,
        class: newer.class,
        life_id: newer.life_id,
    })
}

/// Margin (degrees) of the `hitscan_error_exceeds` bound, far above the f32 rounding of the angles.
const HITSCAN_BOUND_MARGIN: f32 = 0.05;

/// Whether `model_error` of a hitscan sample is above `max_error` at every lag `0..=max_lag` (a
/// performance shortcut, it never skips a lag that could pass).
fn hitscan_error_exceeds(sample: &Sample, positions: &Positions, max_lag: u32, max_error: f32) -> bool {
    let first_tick = sample.tick as i64 - max_lag as i64 - MAX_INTERP_SPAN as i64;
    let last_tick = sample.tick as i64 + MAX_INTERP_SPAN as i64;
    let mut min = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut max = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut any = false;
    for record in positions.records.iter().rev().take_while(|r| r.tick as i64 >= first_tick) {
        if record.tick as i64 > last_tick {
            continue;
        }
        let p = record.position;
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return false;
        }
        min = (min.0.min(p.x), min.1.min(p.y), min.2.min(p.z));
        max = (max.0.max(p.x), max.1.max(p.y), max.2.max(p.z));
        any = true;
    }
    let eye = sample.eye;
    if !any || !(eye.x.is_finite() && eye.y.is_finite() && eye.z.is_finite()) {
        return false;
    }
    let (min_z, max_z) = (min.2 + BODY_BOTTOM, max.2 + BODY_TOP_STANDING);
    let half = ((max.0 - min.0) * 0.5, (max.1 - min.1) * 0.5, (max_z - min_z) * 0.5);
    let radius = (half.0 * half.0 + half.1 * half.1 + half.2 * half.2).sqrt();
    let to_centre = (min.0 + half.0 - eye.x, min.1 + half.1 - eye.y, min_z + half.2 - eye.z);
    let distance = (to_centre.0 * to_centre.0 + to_centre.1 * to_centre.1 + to_centre.2 * to_centre.2).sqrt();
    if !(distance > radius + 1.0) {
        return false;
    }
    let lower_bound = angle_between(sample.dir, to_centre) - (radius / distance).asin().to_degrees();
    lower_bound > max_error + HITSCAN_BOUND_MARGIN
}

/// Error of the view against the flat ballistic arcs (projectile `speed`, gravity `g`) that hit the
/// target column `[target.z + 5, target.z + top]`.
fn ballistic_error(sample: &Sample, target: Vector, speed: f32, g: f32, top: f32) -> Option<(f32, f32)> {
    let dx = target.x - sample.eye.x;
    let dy = target.y - sample.eye.y;
    let horizontal = dx.hypot(dy);
    if horizontal < 16.0 {
        return None;
    }
    let elevation = |h: f32| -> Option<f32> {
        let v2 = speed * speed;
        let disc = v2 * v2 - g * (g * horizontal * horizontal + 2.0 * h * v2);
        (disc >= 0.0).then(|| ((v2 - disc.sqrt()) / (g * horizontal)).atan().to_degrees())
    };
    let low = elevation(target.z + BODY_BOTTOM - sample.eye.z)?;
    let high = elevation(target.z + top - sample.eye.z).unwrap_or(low);
    let view_elevation = -sample.pitch;
    let dpitch = if view_elevation < low {
        low - view_elevation
    } else if view_elevation > high {
        view_elevation - high
    } else {
        0.0
    };
    let bearing = dy.atan2(dx).to_degrees();
    let dyaw = (wrap_360(sample.yaw - bearing + 180.0) - 180.0).abs() * sample.pitch.to_radians().cos();
    Some((dyaw.hypot(dpitch), horizontal))
}

/// Aim error of a sample against a target seen `lag` ticks ago, for the sample's weapon.
/// Returns `(error_deg, distance, target_unit_dir_opt, rec)`.
/// `dir_h`: `sample.dir.0.hypot(sample.dir.1)`
fn model_error_full(
    sample: &Sample,
    dir_h: f32,
    positions: &Positions,
    lag: i32,
    until: u32,
) -> Option<(f32, f32, Option<(f32, f32, f32)>, PositionRecord)> {
    let at = sample.tick as i64 - lag as i64;
    let rec = position_at(positions, at, until)?;
    let top = if rec.ducking { BODY_TOP_DUCKING } else { BODY_TOP_STANDING };
    if lag < 0 {
        let bottom = match sample.model {
            AimModel::Projectile { splash: true, .. } => SPLASH_BOTTOM,
            _ => BODY_BOTTOM,
        };
        let (e, d, tdir) = column_error_with_dir(sample.eye, sample.dir, dir_h, rec.position, bottom, top)?;
        return Some((e, d, Some(tdir), rec));
    }
    match sample.model {
        AimModel::Projectile { speed, gravity, splash, .. } => {
            let older = position_at(positions, at - VELOCITY_TICKS, until).unwrap_or(rec);
            let span = (rec.tick as i64 - older.tick as i64).max(1) as f32;
            let vel = rec.position - older.position;
            let vel = Vector { x: vel.x / span, y: vel.y / span, z: 0.0 };
            let mut predicted = rec.position;
            for _ in 0..2 {
                let d = predicted - sample.eye;
                let flight = ((d.x * d.x + d.y * d.y + d.z * d.z).sqrt() / speed * TICKS_PER_SECOND).min(MAX_FLIGHT_TICKS);
                predicted = Vector {
                    x: rec.position.x + vel.x * flight,
                    y: rec.position.y + vel.y * flight,
                    z: rec.position.z,
                };
            }
            if gravity > 0.0 {
                let (e, d) = ballistic_error(sample, predicted, speed, gravity * WORLD_GRAVITY, top)?;
                Some((e, d, None, rec))
            } else {
                let bottom = if splash { SPLASH_BOTTOM } else { BODY_BOTTOM };
                let (e, d, tdir) = column_error_with_dir(sample.eye, sample.dir, dir_h, predicted, bottom, top)?;
                Some((e, d, Some(tdir), rec))
            }
        }
        _ => {
            let (e, d, tdir) = column_error_with_dir(sample.eye, sample.dir, dir_h, rec.position, BODY_BOTTOM, top)?;
            Some((e, d, Some(tdir), rec))
        }
    }
}

fn model_error(sample: &Sample, target: &Target, lag: i32) -> Option<(f32, f32)> {
    model_error_full(sample, sample.dir.0.hypot(sample.dir.1), target.positions, lag, u32::MAX).map(|(e, d, _, _)| (e, d))
}

fn hitscan_column_error(sample: &Sample, positions: &Positions, lag: i32) -> Option<(f32, f32, PositionRecord)> {
    let rec = position_at(positions, sample.tick as i64 - lag as i64, u32::MAX)?;
    let top = if rec.ducking { BODY_TOP_DUCKING } else { BODY_TOP_STANDING };
    let dir_h = sample.dir.0.hypot(sample.dir.1);
    let (e, d, _) = column_error_with_dir(sample.eye, sample.dir, dir_h, rec.position, BODY_BOTTOM, top)?;
    Some((e, d, rec))
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return f32::NAN;
    }
    vals.sort_by(f32::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

impl PlainAimbot {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("max_lag_ticks".to_string(), Parameter::Int(24)),
                ("projectile_model".to_string(), Parameter::Bool(true)),
                ("projectile_lead_ticks".to_string(), Parameter::Int(6)),
                ("lag_step".to_string(), Parameter::Int(2)),
                ("spawn_grace_ticks".to_string(), Parameter::Int(60)),
                ("max_sample_gap".to_string(), Parameter::Int(6)),
                ("max_simtime_gap".to_string(), Parameter::Int(5)),
                // snap
                ("check_snap".to_string(), Parameter::Bool(true)),
                ("snap_min_step".to_string(), Parameter::Float(10.0)),
                ("snap_max_step".to_string(), Parameter::Float(120.0)),
                ("snap_min_rate".to_string(), Parameter::Float(2.5)),
                ("snap_min_ratio".to_string(), Parameter::Float(12.0)),
                ("snap_max_error".to_string(), Parameter::Float(0.25)),
                ("snap_min_error_limit".to_string(), Parameter::Float(0.25)),
                ("snap_max_error_rel".to_string(), Parameter::Float(0.05)),
                ("snap_min_distance".to_string(), Parameter::Float(400.0)),
                ("snap_projectile_max_distance".to_string(), Parameter::Float(2200.0)),
                ("snap_follow_samples".to_string(), Parameter::Int(2)),
                ("snap_max_follow_error".to_string(), Parameter::Float(0.5)),
                ("snap_projectile_follow_samples".to_string(), Parameter::Int(1)),
                ("snap_projectile_max_follow_error".to_string(), Parameter::Float(1.0)),
                // shot_snap (hit-confirmed snap & snap-then-hold)
                ("check_shot_snap".to_string(), Parameter::Bool(true)),
                ("shot_snap_lookback_ticks".to_string(), Parameter::Int(150)),
                ("shot_snap_still_min_step".to_string(), Parameter::Float(7.0)),
                ("shot_snap_headshot_min_step".to_string(), Parameter::Float(3.5)),
                ("shot_snap_still_min_ratio".to_string(), Parameter::Float(10.0)),
                ("shot_snap_leave_min_step".to_string(), Parameter::Float(9.0)),
                ("shot_snap_leave_min_rate".to_string(), Parameter::Float(4.0)),
                ("shot_snap_leave_min_ratio".to_string(), Parameter::Float(14.0)),
                ("shot_snap_hold_min_step".to_string(), Parameter::Float(4.5)),
                ("shot_snap_hold_min_ratio".to_string(), Parameter::Float(12.0)),
                ("shot_snap_max_error".to_string(), Parameter::Float(0.25)),
                ("shot_snap_min_distance".to_string(), Parameter::Float(250.0)),
                // lock
                ("check_lock".to_string(), Parameter::Bool(true)),
                ("lock_max_gap".to_string(), Parameter::Int(8)),
                ("lock_max_error".to_string(), Parameter::Float(0.8)),
                ("lock_max_mean_error".to_string(), Parameter::Float(0.25)),
                ("lock_min_ticks".to_string(), Parameter::Int(20)),
                ("lock_min_view_path".to_string(), Parameter::Float(15.0)),
                ("lock_min_moving_fraction".to_string(), Parameter::Float(0.6)),
                ("lock_min_speed".to_string(), Parameter::Float(0.0)),
                ("lock_prefilter".to_string(), Parameter::Float(45.0)),
                // correlated tracking lock (tight pursuit or long sustained tracking while firing)
                ("check_lock_track".to_string(), Parameter::Bool(true)),
                ("lock_track_min_ticks".to_string(), Parameter::Int(28)),
                ("lock_track_min_target_path".to_string(), Parameter::Float(7.0)),
                ("lock_track_min_view_path".to_string(), Parameter::Float(12.0)),
                ("lock_track_max_mean_error".to_string(), Parameter::Float(0.20)),
                ("lock_track_max_resid_ratio".to_string(), Parameter::Float(0.35)),
                // corner
                ("check_corner".to_string(), Parameter::Bool(true)),
                ("corner_min_step".to_string(), Parameter::Float(10.0)),
                ("corner_max_step".to_string(), Parameter::Float(150.0)),
                ("corner_min_rate".to_string(), Parameter::Float(3.0)),
                ("corner_min_turn".to_string(), Parameter::Float(120.0)),
                ("corner_min_return".to_string(), Parameter::Float(0.3)),
                ("corner_max_target_error".to_string(), Parameter::Float(0.5)),
                ("corner_switch_max_error".to_string(), Parameter::Float(0.25)),
                // hit
                ("check_hit".to_string(), Parameter::Bool(true)),
                ("hit_min_score".to_string(), Parameter::Float(0.8)),
                ("hit_max_detections".to_string(), Parameter::Int(10)),
                ("min_detection_spacing".to_string(), Parameter::Int(66)),
            ]),
            ..Default::default()
        }
    }

    /// Melee weapons are swung around wildly, which produces sharp view corners.
    fn is_melee(name: &str) -> bool {
        let lw = name.to_lowercase();
        ["knife", "wrench", "bat", "bottle", "fist", "gloves", "shovel", "axe", "kukri", "bushwacka", "saw",
         "eyelander", "katana", "pan", "sword", "skullcutter", "equalizer", "escape plan", "jag", "gunslinger",
         "spy-cicle", "spycicle", "eternal reward", "kunai", "sharp dresser", "powerjack", "third degree",
         "candy cane", "sandman", "ubersaw", "vita-saw", "amputator", "persuader", "caber", "zatoichi",
         "claidheamh", "market gardener", "disciplinary", "holiday punch", "eviction notice", "fist of steel",
         "warrior", "big earner", "wrap assassin", "atomizer", "fan o'war", "unarmed combat", "homewrecker",
         "maul", "neon annihilator", "postal pummeler", "back scratcher", "lollichop", "ham shank",
         "conscientious", "freedom staff", "bat outta hell", "memory maker", "black rose", "bread bite",
         "necro smasher", "crossing guard", "prinny machete", "machete", "nessie", "golf club", "saxxy",
         "solemn vow", "southern hospitality", "boston basher", "sun-on-a-stick", "scotsman", "half-zatoichi",
         "tribalman", "shiv", "shahanshah", "melee", "eureka", "mackerel", "rune blade", "batsaber",
         "pain train", "axtinguisher", "volcano", "hot hand", "handshake", "headtaker", "wanga"]
            .iter()
            .any(|w| lw.contains(w))
    }

    fn aim_model(name: &str, projectile_model: bool) -> AimModel {
        let model = Self::projectile_aim_model(name);
        if projectile_model {
            return model;
        }
        let lw = name.to_lowercase();
        let grenade = ["grenade launcher", "iron bomber", "loch-n-load", "loose cannon", "stickybomb",
                       "scottish resistance", "quickiebomb"].iter().any(|w| lw.contains(w));
        match model {
            AimModel::Projectile { heals_team, .. } => AimModel::Projectile { speed: f32::INFINITY, gravity: 0.0, splash: false, heals_team },
            AimModel::Excluded if grenade => AimModel::Hitscan,
            other => other,
        }
    }

    fn projectile_aim_model(name: &str) -> AimModel {
        let lw = name.to_lowercase();
        let any = |words: &[&str]| words.iter().any(|w| lw.contains(w));
        let projectile = |speed: f32, gravity: f32, splash: bool| AimModel::Projectile { speed, gravity, splash, heals_team: false };
        if any(&["builder", "pda", "toolbox", "destruction", "disguise", "sapper", "red-tape", "invis watch",
                 "cloak and dagger", "dead ringer", "wrangler", "giger counter", "medi gun", "medigun", "kritzkrieg",
                 "quick-fix", "vaccinator", "jumper", "jarate", "mad milk", "gas passer", "mutated milk", "self-aware",
                 "grenade launcher", "iron bomber", "loch-n-load", "loose cannon", "stickybomb", "scottish resistance",
                 "quickiebomb", "flame", "degreaser", "backburner", "phlog", "rainblower", "nostromo", "dragon's fury"]) {
            AimModel::Excluded
        } else if any(&["crusader's crossbow", "crossbow"]) {
            AimModel::Projectile { speed: 2400.0, gravity: 0.2, splash: false, heals_team: true }
        } else if any(&["direct hit"]) {
            projectile(1980.0, 0.0, true)
        } else if any(&["liberty launcher"]) {
            projectile(1540.0, 0.0, true)
        } else if any(&["rocket launcher", "black box", "air strike", "beggar", "mangler", "original"]) {
            projectile(1100.0, 0.0, true)
        } else if any(&["righteous bison", "pomson"]) {
            projectile(1200.0, 0.0, false)
        } else if any(&["manmelter"]) {
            projectile(3000.0, 0.0, false)
        } else if any(&["flare gun", "detonator", "scorch shot"]) {
            projectile(2000.0, 0.3, false)
        } else if any(&["rescue ranger", "huntsman", "fortified compound"]) {
            projectile(2400.0, 0.2, false)
        } else if any(&["syringe gun", "blutsauger", "overdose"]) {
            projectile(1000.0, 0.3, false)
        } else {
            AimModel::Hitscan
        }
    }
}

struct Settings {
    enabled: bool,
    max_lag: u32,
    projectile_model: bool,
    projectile_lead: u32,
    lag_step: u32,
    spawn_grace: u32,
    max_sample_gap: u32,
    max_simtime_gap: u16,
    check_snap: bool,
    snap_min_step: f32,
    snap_max_step: f32,
    snap_min_rate: f32,
    snap_min_ratio: f32,
    snap_max_error: f32,
    snap_min_error_limit: f32,
    snap_max_error_rel: f32,
    snap_min_distance: f32,
    snap_projectile_max_distance: f32,
    snap_follow_samples: usize,
    snap_max_follow_error: f32,
    snap_projectile_follow_samples: usize,
    snap_projectile_max_follow_error: f32,
    check_shot_snap: bool,
    shot_snap_lookback: u32,
    shot_snap_still_min_step: f32,
    shot_snap_headshot_min_step: f32,
    shot_snap_still_min_ratio: f32,
    shot_snap_leave_min_step: f32,
    shot_snap_leave_min_rate: f32,
    shot_snap_leave_min_ratio: f32,
    shot_snap_hold_min_step: f32,
    shot_snap_hold_min_ratio: f32,
    shot_snap_max_error: f32,
    shot_snap_min_distance: f32,
    check_corner: bool,
    corner_min_step: f32,
    corner_max_step: f32,
    corner_min_rate: f32,
    corner_min_turn: f32,
    corner_min_return: f32,
    corner_max_target_error: f32,
    corner_switch_max_error: f32,
    check_lock: bool,
    lock_max_gap: u32,
    lock_max_error: f32,
    lock_max_mean_error: f32,
    lock_min_ticks: u32,
    lock_min_view_path: f32,
    lock_min_moving_fraction: f32,
    lock_min_speed: f32,
    lock_prefilter: f32,
    check_lock_track: bool,
    lock_track_min_ticks: u32,
    lock_track_min_target_path: f32,
    lock_track_min_view_path: f32,
    lock_track_max_mean_error: f32,
    lock_track_max_resid_ratio: f32,
    check_hit: bool,
    hit_min_score: f32,
    hit_max_detections: u32,
    spacing: u32,
    /// Squared distance between the view vectors of the smallest steps that matter to `shot_snap` and `snap`
    shot_snap_min_chord_sq: f32,
    snap_min_chord_sq: f32,
    /// Smallest step that matters to `corner`, squared
    corner_min_step_sq: f32,
    /// `AimFilter` can be used for locks, with this error limit in radians and its tangent
    lock_shortcut: bool,
    /// Stride of the `Window`s: `lag_step` if all lags (also those for the velocity) are multiples of it, else 1
    lag_stride: u32,
    lock_limit: f32,
    lock_limit_tan: f32,
    /// Ticks from the first to the last sample of a lock that can qualify (`lock_qualifies`), at least
    lock_min_duration: u32,
    /// New locks are looked for once in every period of this many ticks
    scan_ticks: u32,
}

/// Squared distance between the ends of two unit vectors that are (a little less than) `degrees` apart
fn min_chord_sq(degrees: f32) -> f32 {
    let half = (degrees.clamp(0.0, 180.0) * 0.5).to_radians().sin();
    4.0 * half * half * 0.98
}

impl Settings {
    fn from(params: &Parameters) -> Self {
        let i = |n: &str| get_parameter_value::<i32>(params, n).max(0) as u32;
        let f = |n: &str| get_parameter_value::<f32>(params, n);
        let b = |n: &str| get_parameter_value::<bool>(params, n);
        let shot_snap_min_step = f("shot_snap_still_min_step")
            .min(f("shot_snap_headshot_min_step"))
            .min(f("shot_snap_hold_min_step"))
            .min(4.0);
        // At least the 4 samples `lock_qualifies` asks for. The limit: samples and positions are only kept for some time.
        let mut lock_min_duration = i("lock_min_ticks");
        if b("check_lock_track") {
            lock_min_duration = lock_min_duration.min(i("lock_track_min_ticks")).min(60);
        }
        let lock_min_duration = lock_min_duration.clamp(3, 40);
        let lock_limit = (f("lock_max_error") + FILTER_MARGIN_DEG).to_radians();
        Self {
            enabled: b("enabled"),
            shot_snap_min_chord_sq: min_chord_sq(shot_snap_min_step),
            snap_min_chord_sq: min_chord_sq(f("snap_min_step")),
            corner_min_step_sq: f("corner_min_step").max(0.0).powi(2) * 0.999,
            lock_shortcut: i("max_lag_ticks") <= MAX_SHORTCUT_LAG && (0.0..20.0).contains(&f("lock_max_error")),
            lag_stride: match i("lag_step").max(1) {
                step if i("projectile_lead_ticks") % step == 0 && VELOCITY_TICKS as u32 % step == 0 => step,
                _ => 1,
            },
            lock_limit,
            lock_limit_tan: lock_limit.tan(),
            lock_min_duration,
            scan_ticks: (lock_min_duration * 2 / 3).max(1),
            max_lag: i("max_lag_ticks"),
            projectile_model: b("projectile_model"),
            projectile_lead: i("projectile_lead_ticks"),
            lag_step: i("lag_step").max(1),
            spawn_grace: i("spawn_grace_ticks"),
            max_sample_gap: i("max_sample_gap").max(1),
            max_simtime_gap: i("max_simtime_gap").max(1) as u16,
            check_snap: b("check_snap"),
            snap_min_step: f("snap_min_step"),
            snap_max_step: f("snap_max_step"),
            snap_min_rate: f("snap_min_rate"),
            snap_min_ratio: f("snap_min_ratio"),
            snap_max_error: f("snap_max_error"),
            snap_min_error_limit: f("snap_min_error_limit"),
            snap_max_error_rel: f("snap_max_error_rel"),
            snap_min_distance: f("snap_min_distance"),
            snap_projectile_max_distance: f("snap_projectile_max_distance"),
            snap_follow_samples: (i("snap_follow_samples") as usize).min(FOLLOW_SAMPLES),
            snap_max_follow_error: f("snap_max_follow_error"),
            snap_projectile_follow_samples: (i("snap_projectile_follow_samples") as usize).min(FOLLOW_SAMPLES),
            snap_projectile_max_follow_error: f("snap_projectile_max_follow_error"),
            check_shot_snap: b("check_shot_snap"),
            shot_snap_lookback: i("shot_snap_lookback_ticks"),
            shot_snap_still_min_step: f("shot_snap_still_min_step"),
            shot_snap_headshot_min_step: f("shot_snap_headshot_min_step"),
            shot_snap_still_min_ratio: f("shot_snap_still_min_ratio"),
            shot_snap_leave_min_step: f("shot_snap_leave_min_step"),
            shot_snap_leave_min_rate: f("shot_snap_leave_min_rate"),
            shot_snap_leave_min_ratio: f("shot_snap_leave_min_ratio"),
            shot_snap_hold_min_step: f("shot_snap_hold_min_step"),
            shot_snap_hold_min_ratio: f("shot_snap_hold_min_ratio"),
            shot_snap_max_error: f("shot_snap_max_error"),
            shot_snap_min_distance: f("shot_snap_min_distance"),
            check_corner: b("check_corner"),
            corner_min_step: f("corner_min_step"),
            corner_max_step: f("corner_max_step"),
            corner_min_rate: f("corner_min_rate"),
            corner_min_turn: f("corner_min_turn"),
            corner_min_return: f("corner_min_return"),
            corner_max_target_error: f("corner_max_target_error"),
            corner_switch_max_error: f("corner_switch_max_error"),
            check_lock: b("check_lock"),
            lock_max_gap: i("lock_max_gap").max(2),
            lock_max_error: f("lock_max_error"),
            lock_max_mean_error: f("lock_max_mean_error"),
            lock_min_ticks: i("lock_min_ticks"),
            lock_min_view_path: f("lock_min_view_path"),
            lock_min_moving_fraction: f("lock_min_moving_fraction"),
            lock_min_speed: f("lock_min_speed"),
            lock_prefilter: f("lock_prefilter"),
            check_lock_track: b("check_lock_track"),
            lock_track_min_ticks: i("lock_track_min_ticks"),
            lock_track_min_target_path: f("lock_track_min_target_path"),
            lock_track_min_view_path: f("lock_track_min_view_path"),
            lock_track_max_mean_error: f("lock_track_max_mean_error"),
            lock_track_max_resid_ratio: f("lock_track_max_resid_ratio"),
            check_hit: b("check_hit"),
            hit_min_score: f("hit_min_score"),
            hit_max_detections: i("hit_max_detections"),
            spacing: i("min_detection_spacing"),
        }
    }

    /// For the lags that are tried and not negative, all multiples of `lag_stride`: how many there are in a `Window`, and
    /// how many indices further the position `VELOCITY_TICKS` earlier is
    #[inline(always)]
    fn window_size(&self) -> (usize, usize) {
        ((self.max_lag / self.lag_stride) as usize + 1, (VELOCITY_TICKS as u32 / self.lag_stride) as usize)
    }

    /// `Sample::steps` of `b`, the sample after `a`
    #[inline(always)]
    fn large_steps(&self, a: &Sample, b: &Sample) -> u8 {
        let d = (b.dir.0 - a.dir.0, b.dir.1 - a.dir.1, b.dir.2 - a.dir.2);
        let chord_sq = d.0 * d.0 + d.1 * d.1 + d.2 * d.2;
        // `check_corner` measures steps in the yaw/pitch plane, with the yaw shortened by the pitch
        let dyaw = wrap_360(b.yaw - a.yaw + 180.0) - 180.0;
        let dpitch = b.pitch - a.pitch;
        let flat_sq = dyaw * dyaw + dpitch * dpitch;
        let shot_snap = if chord_sq < self.shot_snap_min_chord_sq { 0 } else { STEP_SHOT_SNAP };
        let snap = if chord_sq < self.snap_min_chord_sq { 0 } else { STEP_SNAP };
        let corner = if flat_sq < self.corner_min_step_sq { 0 } else { STEP_CORNER };
        shot_snap | snap | corner
    }
}

impl PlainAimbot {
    /// Lags to try for a weapon (coarse step for locks/projectiles).
    fn lags(cfg: &Settings, model: &AimModel) -> impl Iterator<Item = i32> {
        let lead = if matches!(model, AimModel::Projectile { .. }) { cfg.projectile_lead as i32 } else { 0 };
        (-lead..=cfg.max_lag as i32).step_by(cfg.lag_step as usize)
    }

    /// Fine lags (step 1 for hitscan, `lag_step` for projectiles) for rare snap/corner candidates.
    fn fine_lags(cfg: &Settings, model: &AimModel) -> impl Iterator<Item = i32> {
        let (lead, step) = if matches!(model, AimModel::Projectile { .. }) {
            (cfg.projectile_lead as i32, cfg.lag_step as usize)
        } else {
            (0, 1)
        };
        (-lead..=cfg.max_lag as i32).step_by(step)
    }

    /// Targets the sample's weapon can be aimed at.
    fn valid_target(sample: &Sample, target: &Target) -> bool {
        match sample.model {
            AimModel::Projectile { heals_team: true, .. } => true,
            _ => !target.ally,
        }
    }

    /// Jointly evaluates landing at `b` and follow-up samples at the SAME `(target, lag)`,
    /// preventing a quantized accidental lag at `b` from discarding the real lag's follow match.
    fn best_snap_match(
        cfg: &Settings,
        samples: &Samples,
        j: usize,
        step: f32,
        max_error: f32,
        targets: &[Target],
    ) -> Option<SnapMatch> {
        let (a, b) = (&samples[j - 1], &samples[j]);
        let projectile = matches!(b.model, AimModel::Projectile { .. });
        let fired = (j - 1..=j + FOLLOW_SAMPLES).any(|idx| samples[idx].fired);
        if projectile && !fired {
            return None;
        }
        let (follow_samples, follow_error) = if projectile {
            (cfg.snap_projectile_follow_samples, cfg.snap_projectile_max_follow_error)
        } else {
            (cfg.snap_follow_samples, cfg.snap_max_follow_error)
        };
        let mut best: Option<SnapMatch> = None;
        let dir_h = b.dir.0.hypot(b.dir.1);

        for (ti, target) in targets.iter().enumerate() {
            if !Self::valid_target(b, target) {
                continue;
            }
            if !projectile && hitscan_error_exceeds(b, target.positions, cfg.max_lag, max_error) {
                continue;
            }
            for lag in Self::fine_lags(cfg, &b.model) {
                let Some((error, distance, _, rec)) = model_error_full(b, dir_h, target.positions, lag, u32::MAX) else { continue };
                if error > max_error || distance < cfg.snap_min_distance {
                    continue;
                }
                if projectile && distance > cfg.snap_projectile_max_distance {
                    continue;
                }
                let Some((error_before, _)) = model_error(a, target, lag) else { continue };
                if error_before < 0.5 * step {
                    continue;
                }
                let follow_limit = follow_error.max(error + 0.36);
                let mut follow = Vec::with_capacity(FOLLOW_SAMPLES);
                let mut ok = true;
                let mut follow_sum = 0.0f32;
                for k in 1..=FOLLOW_SAMPLES {
                    let fe = model_error(&samples[j + k], target, lag).map_or(99.0, |x| x.0);
                    if k <= follow_samples {
                        if fe > follow_limit {
                            ok = false;
                            break;
                        }
                        follow_sum += fe;
                    }
                    follow.push(fe);
                }
                if !ok {
                    continue;
                }
                let follow_mean = if follow_samples > 0 { follow_sum / follow_samples as f32 } else { 0.0 };
                let score = error + 0.5 * follow_mean;
                if best.as_ref().is_none_or(|x| score < x.score) {
                    best = Some(SnapMatch {
                        error,
                        error_before,
                        target: ti,
                        lag,
                        distance,
                        head_miss_hu: head_miss_hu(b.eye, b.dir, &rec),
                        follow,
                        score,
                    });
                }
            }
        }
        best
    }

    /// Impulsive jump into the sample `FOLLOW_SAMPLES` samples ago: gap-aware, rate-normalized
    /// stillness before and after, joint (target, lag) landing and follow check.
    fn check_snap<'p>(cfg: &Settings, samples: &Samples, targets: impl Fn() -> Vec<Target<'p>>) -> Option<serde_json::Value> {
        let n = samples.len();
        if !cfg.check_snap || n < FOLLOW_SAMPLES + 4 {
            return None;
        }
        let j = n - 1 - FOLLOW_SAMPLES;
        if samples[j].steps & STEP_SNAP == 0 {
            return None;
        }
        let (before, a, b, after) = (&samples[j - 2], &samples[j - 1], &samples[j], &samples[j + 1]);
        let tgap = b.tick.saturating_sub(a.tick);
        let sgap = b.sim_tick - a.sim_tick;
        // Reject melee swings and choke/burst packets where simtime advances faster than demo ticks
        if b.melee
            || b.model == AimModel::Excluded
            || tgap > cfg.max_sample_gap
            || !(1..=cfg.max_simtime_gap as i64).contains(&sgap)
            || sgap > tgap as i64 + 1
            || (sgap > 4 && tgap < 4)
        {
            return None;
        }
        let step = view_step(a, b);
        let step_rate = step / sgap as f32;
        if step > cfg.snap_max_step || step < cfg.snap_min_step || step_rate < cfg.snap_min_rate {
            return None;
        }
        let pre_raw = view_step(before, a);
        let post_raw = view_step(b, after);
        let pre = norm_step(pre_raw, a.sim_tick - before.sim_tick);
        let post = norm_step(post_raw, after.sim_tick - b.sim_tick);
        if step < cfg.snap_min_ratio * pre.max(post).max(0.36) {
            return None;
        }
        let max_error = cfg.snap_max_error.min(cfg.snap_min_error_limit.max(cfg.snap_max_error_rel * step));
        let targets = targets();
        let m = Self::best_snap_match(cfg, samples, j, step, max_error, &targets)?;
        let target = &targets[m.target];
        let projectile = matches!(b.model, AimModel::Projectile { .. });
        Some(json!({
            "type": "snap",
            "tick": b.tick,
            "target": target.sid,
            "ally": target.ally,
            "snap_deg": step,
            "snap_rate_deg_per_sim": step_rate,
            "pre_step_deg": pre_raw,
            "post_step_deg": post_raw,
            "error_deg": m.error,
            "error_before_deg": m.error_before,
            "head_miss_hu": m.head_miss_hu,
            "lag_ticks": m.lag,
            "distance": m.distance,
            "sample_gap": tgap,
            "sim_gap": sgap,
            "follow_errors_deg": m.follow,
            "projectile": projectile,
            "fired": (j - 1..=j + FOLLOW_SAMPLES).any(|idx| samples[idx].fired),
        }))
    }

    /// Evaluates a hitscan `PlayerHurt` against the attacker's recent samples and that exact victim's
    /// position history to detect:
    /// - `on_shot_still`: dead-still low/medium-FOV snap right onto the victim at the shot tick,
    /// - `on_shot_leave`: impulsive mouse1-bound snap onto the victim on the shot tick (no post-stillness required),
    /// - `snap_hold`: impulsive snap onto the victim up to `shot_snap_lookback` ticks earlier, held tightly until the hit.
    fn check_shot_snap(
        cfg: &Settings,
        hit: &PendingShotHit,
        samples: &Samples,
        victim_positions: &Positions,
    ) -> Option<ShotSnapMatch> {
        if !cfg.check_shot_snap || samples.len() < 3 || victim_positions.is_empty() {
            return None;
        }
        // Find the attacker sample at or right before the hurt tick
        let h_idx = samples.iter().rposition(|s| s.tick <= hit.tick)?;
        if hit.tick.saturating_sub(samples[h_idx].tick) > 6 {
            return None;
        }
        let h_sample = &samples[h_idx];
        if h_sample.melee || h_sample.model != AimModel::Hitscan {
            return None;
        }

        let mut best: Option<ShotSnapMatch> = None;
        let min_tick = hit.tick.saturating_sub(cfg.shot_snap_lookback);

        for k in (2..=h_idx).rev() {
            let b = &samples[k];
            if b.tick < min_tick {
                break;
            }
            if b.melee || b.model != AimModel::Hitscan {
                continue;
            }
            if b.steps & STEP_SHOT_SNAP == 0 {
                continue;
            }
            let (before, a) = (&samples[k - 2], &samples[k - 1]);
            let tgap = b.tick.saturating_sub(a.tick);
            let sgap = b.sim_tick - a.sim_tick;
            if tgap > cfg.max_sample_gap
                || !(1..=cfg.max_simtime_gap as i64).contains(&sgap)
                || sgap > tgap as i64 + 1
                || (sgap > 4 && tgap < 4)
            {
                continue;
            }
            let step = view_step(a, b);
            let min_any = cfg
                .shot_snap_still_min_step
                .min(cfg.shot_snap_headshot_min_step)
                .min(cfg.shot_snap_hold_min_step)
                .min(4.0);
            if step < min_any || step > cfg.snap_max_step {
                continue;
            }
            let step_rate = step / sgap as f32;
            let pre_raw = view_step(before, a);
            let pre = norm_step(pre_raw, a.sim_tick - before.sim_tick);
            let after = samples.get(k + 1);
            let post_raw = after.map_or(0.0, |af| view_step(b, af));
            let post = after.map_or(0.0, |af| norm_step(post_raw, af.sim_tick - b.sim_tick));
            let dt_to_hit = hit.tick.saturating_sub(b.tick);

            // Pre-check which tiers are even kinematically possible before scanning lags
            let still_min = if hit.headshot { cfg.shot_snap_headshot_min_step } else { cfg.shot_snap_still_min_step };
            let still_min_rate = if hit.headshot { 1.5 } else { 3.0 };
            let can_still = dt_to_hit <= 6
                && step >= still_min
                && step_rate >= still_min_rate
                && pre <= 0.40
                && post <= 0.40
                && pre_raw <= 0.72
                && post_raw <= 0.72
                && step >= cfg.shot_snap_still_min_ratio * pre.max(post).max(0.36);

            let can_leave = dt_to_hit <= 4
                && step >= cfg.shot_snap_leave_min_step
                && step_rate >= cfg.shot_snap_leave_min_rate
                && pre <= 1.2
                && pre_raw <= 1.5
                && step >= cfg.shot_snap_leave_min_ratio * pre.max(0.36);

            let hold_min = if hit.headshot { cfg.shot_snap_hold_min_step.min(4.0) } else { cfg.shot_snap_hold_min_step };
            let can_hold = (7..=cfg.shot_snap_lookback).contains(&dt_to_hit)
                && step >= hold_min
                && step_rate >= 2.0
                && pre_raw <= 1.1
                && post_raw <= 1.1
                && step >= cfg.shot_snap_hold_min_ratio * pre.max(post).max(0.36);

            if !(can_still || can_leave || can_hold) {
                continue;
            }
            if hitscan_error_exceeds(b, victim_positions, cfg.max_lag, cfg.shot_snap_max_error.max(0.35)) {
                continue;
            }

            for lag in 0..=cfg.max_lag as i32 {
                let Some((err_b, dist, rec_b)) = hitscan_column_error(b, victim_positions, lag) else { continue };
                if dist < 150.0 {
                    continue;
                }
                let ang_size = BODY_HALF_WIDTH.atan2(dist).to_degrees();
                let leave_err_lim = (0.20 * ang_size).clamp(0.18, 0.30);
                if err_b > cfg.shot_snap_max_error.max(leave_err_lim) {
                    continue;
                }
                let Some((err_a, _, _)) = hitscan_column_error(a, victim_positions, lag) else { continue };
                if err_a < 0.55 * step {
                    continue;
                }
                let Some((err_hit, _, rec_h)) = hitscan_column_error(h_sample, victim_positions, lag) else { continue };
                let head_hu = head_miss_hu(h_sample.eye, h_sample.dir, &rec_h);

                // Tier A: dead-still on-shot snap
                if can_still && dist >= 400.0 && err_b <= cfg.shot_snap_max_error && err_hit <= 0.35 {
                    let head_ok = !hit.headshot || step >= 5.0 || head_miss_hu(b.eye, b.dir, &rec_b) <= 24.0;
                    if head_ok {
                        let rank = step / pre.max(post).max(0.36) + 5.0;
                        if best.as_ref().is_none_or(|x| rank > x.rank) {
                            best = Some(ShotSnapMatch {
                                tier: "on_shot_still",
                                snap_tick: b.tick,
                                dt_to_hit,
                                step,
                                step_rate,
                                pre: pre_raw,
                                post: post_raw,
                                err_b,
                                err_a,
                                err_hit,
                                hold_med_err: err_b,
                                head_miss_hu: head_hu,
                                distance: dist,
                                lag,
                                tgap,
                                sgap,
                                rank,
                            });
                        }
                    }
                }

                // Tier B: impulsive snap-on-shot without post stillness (mouse1-bound)
                let leave_dist_ok = dist >= cfg.shot_snap_min_distance || (step >= 15.0 && step_rate >= 6.0);
                if can_leave && leave_dist_ok && err_b <= leave_err_lim && err_a >= 0.65 * step && err_hit <= leave_err_lim.max(0.35) {
                    let rank = step / pre.max(0.36);
                    if best.as_ref().is_none_or(|x| rank > x.rank) {
                        best = Some(ShotSnapMatch {
                            tier: "on_shot_leave",
                            snap_tick: b.tick,
                            dt_to_hit,
                            step,
                            step_rate,
                            pre: pre_raw,
                            post: post_raw,
                            err_b,
                            err_a,
                            err_hit,
                            hold_med_err: err_b,
                            head_miss_hu: head_hu,
                            distance: dist,
                            lag,
                            tgap,
                            sgap,
                            rank,
                        });
                    }
                }

                // Tier C: snap-then-hold-then-hit
                if can_hold && dist >= 400.0 && err_b <= cfg.shot_snap_max_error && err_a >= 0.60 * step && err_hit <= 0.35 {
                    let hold_cap = (ang_size * 1.25).max(1.0);
                    let mut hold_errs = Vec::with_capacity(h_idx - k + 1);
                    let mut hold_ok = true;
                    for m in k..=h_idx {
                        let Some((em, _, _)) = hitscan_column_error(&samples[m], victim_positions, lag) else {
                            hold_ok = false;
                            break;
                        };
                        if em > hold_cap {
                            hold_ok = false;
                            break;
                        }
                        hold_errs.push(em);
                    }
                    if hold_ok && !hold_errs.is_empty() {
                        let med = median_f32(&mut hold_errs);
                        if med <= 0.40 {
                            let rank = step / pre.max(post).max(0.36) + 2.0;
                            if best.as_ref().is_none_or(|x| rank > x.rank) {
                                best = Some(ShotSnapMatch {
                                    tier: "snap_hold",
                                    snap_tick: b.tick,
                                    dt_to_hit,
                                    step,
                                    step_rate,
                                    pre: pre_raw,
                                    post: post_raw,
                                    err_b,
                                    err_a,
                                    err_hit,
                                    hold_med_err: med,
                                    head_miss_hu: head_hu,
                                    distance: dist,
                                    lag,
                                    tgap,
                                    sgap,
                                    rank,
                                });
                            }
                        }
                    }
                }
            }
        }
        best
    }

    /// Smallest aim error of a sample against any valid target and lag, returning `(error, sid, pos, dist)`.
    fn nearest_target_info(cfg: &Settings, sample: &Sample, targets: &[Target]) -> (f32, Option<(u64, Vector, f32)>) {
        let mut best = 180.0f32;
        let dir_h = sample.dir.0.hypot(sample.dir.1);
        let mut info = None;
        for target in targets.iter().filter(|t| Self::valid_target(sample, t)) {
            for lag in Self::fine_lags(cfg, &sample.model) {
                if let Some((e, d, _, rec)) = model_error_full(sample, dir_h, target.positions, lag, u32::MAX) {
                    if e < best {
                        best = e;
                        info = Some((target.sid, rec.position, d));
                    }
                }
            }
        }
        (best, info)
    }

    /// Sharp turn at speed over the three newest samples A -> B -> C: both steps are large and point
    /// in very different directions. Normally C must not simply return to A (silent aim snapback),
    /// unless A/C and B land tightly on two distinct enemies (target-to-target ping-pong).
    fn check_corner<'p>(cfg: &Settings, samples: &Samples, targets: impl Fn() -> Vec<Target<'p>>) -> Option<serde_json::Value> {
        let n = samples.len();
        if n < 3 {
            return None;
        }
        let (a, b, c) = (&samples[n - 3], &samples[n - 2], &samples[n - 1]);
        if b.steps & c.steps & STEP_CORNER == 0 {
            return None;
        }
        if b.melee || c.melee || matches!(b.model, AimModel::Excluded) || matches!(c.model, AimModel::Excluded) {
            return None;
        }
        let sgap1 = b.sim_tick - a.sim_tick;
        let sgap2 = c.sim_tick - b.sim_tick;
        for (x, y, sg) in [(a, b, sgap1), (b, c, sgap2)] {
            let tg = y.tick.saturating_sub(x.tick);
            if tg > cfg.max_sample_gap
                || !(1..=cfg.max_simtime_gap as i64).contains(&sg)
                || sg > tg as i64 + 1
                || (sg > 4 && tg < 4)
            {
                return None;
            }
        }
        let fired = a.fired || b.fired || c.fired;
        if matches!(b.model, AimModel::Projectile { .. }) && !fired {
            return None;
        }
        let step = |x: &Sample, y: &Sample| {
            let dyaw = wrap_360(y.yaw - x.yaw + 180.0) - 180.0;
            (dyaw * ((x.pitch + y.pitch) * 0.5).to_radians().cos(), y.pitch - x.pitch)
        };
        let (v1, v2) = (step(a, b), step(b, c));
        let (m1, m2) = (v1.0.hypot(v1.1), v2.0.hypot(v2.1));
        if m1.min(m2) < cfg.corner_min_step || m1.max(m2) > cfg.corner_max_step {
            return None;
        }
        if (m1 / sgap1 as f32).min(m2 / sgap2 as f32) < cfg.corner_min_rate {
            return None;
        }
        let turn = ((v1.0 * v2.0 + v1.1 * v2.1) / (m1 * m2)).clamp(-1.0, 1.0).acos().to_degrees();
        if turn < cfg.corner_min_turn {
            return None;
        }
        let returned = view_step(a, c);
        let targets = targets();
        let (error_b, info_b) = Self::nearest_target_info(cfg, b, &targets);
        let (error_c, info_c) = Self::nearest_target_info(cfg, c, &targets);

        let is_target_switch = if let (Some((sid_b, pos_b, dist_b)), Some((sid_c, pos_c, dist_c))) = (info_b, info_c) {
            let sep = (pos_b.x - pos_c.x).hypot(pos_b.y - pos_c.y);
            sid_b != sid_c
                && sep >= 250.0
                && dist_b >= 400.0
                && dist_c >= 400.0
                && error_b <= cfg.corner_switch_max_error
                && error_c <= cfg.corner_switch_max_error
        } else {
            false
        };

        if !is_target_switch {
            if !fired {
                return None;
            }
            if returned < cfg.corner_min_return * m1.min(m2) {
                return None;
            }
            if error_b.min(error_c) > cfg.corner_max_target_error {
                return None;
            }
        }
        Some(json!({
            "type": "corner",
            "tick": b.tick,
            "step1_deg": m1,
            "step2_deg": m2,
            "turn_deg": turn,
            "return_deg": returned,
            "target_error_corner_deg": error_b,
            "target_error_end_deg": error_c,
            "target_switch": is_target_switch,
            "fired": fired,
        }))
    }

    /// Lock run stats are final once the run ends, so qualifying runs are evaluated when they end.
    fn lock_qualifies(cfg: &Settings, run: &LockRun) -> Option<&'static str> {
        if run.samples < 4 {
            return None;
        }
        let duration = run.last_tick.saturating_sub(run.start_tick);
        let mean_err = run.error_sum / run.samples as f32;
        let moving_frac = run.moving_samples as f32 / (run.samples - 1) as f32;

        // 1. Classic high-motion lock
        if duration >= cfg.lock_min_ticks
            && run.view_path >= cfg.lock_min_view_path
            && run.view_path >= cfg.lock_min_speed * duration as f32
            && moving_frac >= cfg.lock_min_moving_fraction
            && mean_err <= cfg.lock_max_mean_error
        {
            return Some("classic");
        }

        // 2. Correlated tracking lock (tight pursuit or long sustained tracking while firing)
        if cfg.check_lock_track && run.fired && run.target_path > 1e-3 && moving_frac >= 0.55 {
            let resid_ratio = run.resid_sum / run.target_path;
            let tight_track = run.samples >= 8
                && duration >= cfg.lock_track_min_ticks
                && run.target_path >= cfg.lock_track_min_target_path
                && run.view_path >= cfg.lock_track_min_view_path
                && mean_err <= cfg.lock_track_max_mean_error
                && resid_ratio <= cfg.lock_track_max_resid_ratio;
            let sustained_track = run.samples >= 14
                && duration >= 60
                && run.target_path >= 12.0
                && run.view_path >= 13.5
                && mean_err <= 0.27
                && resid_ratio <= 0.40;
            if tight_track || sustained_track {
                return Some("track");
            }
        }
        None
    }

    /// Lock runs go on from sample `a` to `b`, the one after it.
    #[inline]
    fn contiguous(cfg: &Settings, a: &Sample, b: &Sample) -> bool {
        b.tick.saturating_sub(a.tick) <= cfg.lock_max_gap && (1..=6).contains(&(b.sim_tick - a.sim_tick))
    }

    /// The target counts for locks of the sample, as far as this depends on the target's newest record `now`.
    #[inline]
    fn can_lock(cfg: &Settings, sample: &Sample, dir_h: f32, now: &PositionRecord) -> bool {
        if now.team == sample.team && !sample.heals_team() {
            return false;
        }
        let error = column_error_with_dir(sample.eye, sample.dir, dir_h, now.position, SPLASH_BOTTOM, BODY_TOP_STANDING);
        matches!(error, Some((e, _, _)) if e <= cfg.lock_prefilter)
    }

    /// A sample before the newest one on a target, evaluated like when it was new: with the records known then.
    fn past_lock(cfg: &Settings, sample: &Sample, positions: &Positions, lag: i32) -> Option<OnTarget> {
        let lead = if matches!(sample.model, AimModel::Projectile { .. }) { cfg.projectile_lead as i32 } else { 0 };
        if (lag + lead) % cfg.lag_step as i32 != 0 {
            return None;
        }
        let now = positions.newest_until(sample.update)?;
        let dir_h = sample.dir.0.hypot(sample.dir.1);
        if sample.tick.saturating_sub(now.tick) > TARGET_TICKS || !Self::can_lock(cfg, sample, dir_h, now) {
            return None;
        }
        let (err, dist, tdir, _) = model_error_full(sample, dir_h, positions, lag, sample.update)?;
        (!(err > cfg.lock_max_error)).then_some((err, dist, tdir))
    }

    /// The run at the newest sample on a target that was not followed yet.
    fn past_run(cfg: &Settings, samples: &Samples, target: u16, target_data: &PlayerData, lag: i32) -> Option<LockRun> {
        let mut on_target = vec![Self::past_lock(cfg, samples.back()?, &target_data.positions, lag)?];
        let mut first = samples.len() - 1;
        while first > 0 && Self::contiguous(cfg, &samples[first - 1], &samples[first]) {
            let Some(on) = Self::past_lock(cfg, &samples[first - 1], &target_data.positions, lag) else { break };
            on_target.push(on);
            first -= 1;
        }
        let mut run = LockRun::new(target, target_data.sid, lag, samples[first].tick);
        for (index, &on) in (first..samples.len()).zip(on_target.iter().rev()) {
            run.add(&samples[index], on, || view_motion(&samples[index - 1], &samples[index]));
        }
        Some(run)
    }

    /// Looks for locks on targets that are not followed yet, once per `Settings::scan_ticks` and before the first sample
    /// of that period is added, for all players at their newest sample.
    ///
    /// A run that gets at least `lock_min_duration` long before the next scan started at `start` or before. So it is on
    /// the target at all samples since then, and none of the others has to be followed.
    fn scan_locks(&mut self, cfg: &Settings, tick: u32) {
        let next = u64::from(tick / cfg.scan_ticks + 1) * u64::from(cfg.scan_ticks);
        let Some(start) = next.checked_sub(u64::from(1 + cfg.lock_min_duration)) else { return };
        self.targets.clear();
        let reach = cfg.lock_max_gap + cfg.max_lag + VELOCITY_TICKS as u32;
        let (players, targets) = (&mut self.players, &mut self.targets);
        self.recent.retain(|&(_, pid)| {
            let pdata = players.entry(pid);
            let newest = pdata.positions.back().map(|r| r.tick);
            pdata.recent = newest.is_some_and(|newest| tick.saturating_sub(newest) <= TARGET_TICKS + cfg.lock_max_gap);
            if pdata.recent {
                targets.add(pid, &pdata.positions, tick.saturating_sub(reach));
            }
            pdata.recent
        });
        let (count, before) = cfg.window_size();
        let mut runs = std::mem::take(&mut self.alive);
        for index in 0..self.recent.len() {
            let (_, pid) = self.recent[index];
            let Some(pdata) = self.players.get(pid) else { continue };
            let samples = &pdata.samples;
            // The run has to go on with a sample at `tick` or later
            let Some(cur) = samples.back().filter(|s| tick.saturating_sub(s.tick) <= cfg.lock_max_gap) else { continue };
            let mut oldest = samples.len() - 1;
            while u64::from(samples[oldest].tick) > start {
                if oldest == 0 || !Self::contiguous(cfg, &samples[oldest - 1], &samples[oldest]) {
                    break;
                }
                oldest -= 1;
            }
            if u64::from(samples[oldest].tick) > start {
                continue;
            }
            let filter = match cfg.lock_shortcut {
                true => AimFilter::new(cur, cfg.lock_limit, cfg.lock_limit_tan),
                false => None,
            };
            match &filter {
                Some(filter) => filter.mark_targets(&self.targets, &mut self.marks),
                None => {
                    self.marks.clear();
                    self.marks.resize(self.targets.pid.len(), 1);
                }
            }
            let mut oldest_filter = None;
            runs.clear();
            for (&target, _) in self.targets.pid.iter().zip(&self.marks).filter(|(_, &mark)| mark != 0) {
                if target == pid || pdata.follows(target) {
                    continue;
                }
                let Some(target_data) = self.players.get(target) else { continue };
                let positions = &target_data.positions;
                if positions.newest.team == cur.team && !cur.heals_team() && positions.newest.update <= cur.update {
                    continue;
                }
                let mut allowed = u64::MAX;
                if let Some(filter) = &filter {
                    let window = window_of(&mut self.windows, cfg, (target, 0), positions, (cur.tick, cur.update));
                    allowed = filter.lags(window, count, before);
                    if allowed == 0 {
                        continue;
                    }
                }
                // The oldest sample is the least likely one to be on the target at the same lag
                let old = &samples[oldest];
                let filter = match cfg.lock_shortcut {
                    true => *oldest_filter.get_or_insert_with(|| AimFilter::new(old, cfg.lock_limit, cfg.lock_limit_tan)),
                    false => None,
                };
                if let Some(filter) = filter {
                    let window = window_of(&mut self.windows, cfg, (target, 1), positions, (old.tick, old.update));
                    allowed &= filter.lags(window, count, before);
                    if allowed == 0 {
                        continue;
                    }
                }
                let on_target = |lag: i32| {
                    lag >= 0
                        && allowed >> (lag as u32 / cfg.lag_stride).min(63) & 1 != 0
                        && (oldest..samples.len()).all(|k| Self::past_lock(cfg, &samples[k], positions, lag).is_some())
                };
                if Self::lags(cfg, &cur.model).any(on_target) {
                    runs.extend(
                        Self::lags(cfg, &cur.model)
                            .filter_map(|lag| Self::past_run(cfg, samples, target, target_data, lag)),
                    );
                }
            }
            if !runs.is_empty() {
                let locks = &mut self.players.entry(pid).locks;
                locks.append(&mut runs);
                locks.sort_by_key(|run| (run.target_sid, run.lag));
            }
        }
        runs.clear();
        self.alive = runs;
    }

    /// Extends the lock runs of a player with the newest sample, returns the qualifying locks that just ended.
    fn update_locks(&mut self, cfg: &Settings, pid: u16, tick: u32) -> Vec<serde_json::Value> {
        let Some(pdata) = self.players.get(pid) else { return Vec::new() };
        let samples = &pdata.samples;
        let Some(&cur) = samples.back() else { return Vec::new() };
        let mut candidates = std::mem::take(&mut self.candidates);
        candidates.clear();
        if self.every_sample {
            candidates.extend(self.recent.iter().map(|&(_, target)| target));
        } else {
            // The targets that are followed. Both lists are in SteamID order
            let (mut locks, mut pending) = (pdata.locks.iter().peekable(), pdata.pending_locks.iter().peekable());
            while let Some(run) = match (locks.peek(), pending.peek()) {
                (Some(lock), Some(waiting)) if waiting.target_sid < lock.target_sid => pending.next(),
                (Some(_), _) => locks.next(),
                (None, _) => pending.next(),
            } {
                if candidates.last() != Some(&run.target) {
                    candidates.push(run.target);
                }
            }
        }
        let filter = match cfg.lock_shortcut && !self.every_sample {
            true => AimFilter::new(&cur, cfg.lock_limit, cfg.lock_limit_tan),
            false => None,
        };
        let prev = (samples.len() >= 2).then(|| &samples[samples.len() - 2]).filter(|prev| Self::contiguous(cfg, prev, &cur));
        // Only needed for runs that go on
        let mut motion: Option<ViewMotion> = None;
        let mut alive = std::mem::take(&mut self.alive);
        alive.clear();
        let dir_h = cur.dir.0.hypot(cur.dir.1);
        let (count, before) = cfg.window_size();
        for &target in &candidates {
            let Some(target_data) = self.players.get(target).filter(|_| target != pid) else { continue };
            let positions = &target_data.positions;
            let Some(now) = positions.back() else { continue };
            if tick.saturating_sub(now.tick) > TARGET_TICKS || !Self::can_lock(cfg, &cur, dir_h, now) {
                continue;
            }
            let allowed = filter.as_ref().map(|filter| {
                filter.lags(window_of(&mut self.windows, cfg, (target, 0), positions, (tick, self.update)), count, before)
            });
            for lag in Self::lags(cfg, &cur.model) {
                // Positions at negative lags are in the future of the newest sample: there are none
                if allowed.is_some_and(|allowed| lag < 0 || allowed >> (lag as u32 / cfg.lag_stride) & 1 == 0) {
                    continue;
                }
                let Some((err, dist, tdir, _)) = model_error_full(&cur, dir_h, positions, lag, u32::MAX) else { continue };
                if err > cfg.lock_max_error {
                    continue;
                }
                let old = pdata.locks.iter().find(|r| r.target == target && r.lag == lag as i8);
                let mut run = match (old, prev) {
                    (Some(r), Some(p)) if r.last_tick == p.tick => *r,
                    _ => LockRun::new(target, target_data.sid, lag, cur.tick),
                };
                run.add(&cur, (err, dist, tdir), || {
                    *motion.get_or_insert_with(|| view_motion(&samples[samples.len() - 2], &cur))
                });
                alive.push(run);
            }
        }
        self.candidates = candidates;
        let pdata = self.players.entry(pid);
        std::mem::swap(&mut pdata.locks, &mut alive);
        let results = Self::finish_locks(cfg, &alive, &pdata.locks, &mut pdata.pending_locks);
        self.alive = alive;
        results
    }

    /// The demo tick runs backwards: what is known about past positions changes, so for some time every sample is
    /// evaluated when it is new. Up to now, that has to be caught up for the targets that are not followed yet.
    fn follow_everybody(&mut self, cfg: &Settings) {
        if std::mem::replace(&mut self.every_sample, true) {
            return;
        }
        let pids: Vec<u16> = self.players.iter().map(|(pid, _)| pid).collect();
        for &pid in &pids {
            let Some(pdata) = self.players.get(pid) else { continue };
            let Some(cur) = pdata.samples.back() else { continue };
            let mut runs = Vec::new();
            for &target in pids.iter().filter(|&&target| target != pid && !pdata.follows(target)) {
                let Some(target_data) = self.players.get(target) else { continue };
                for lag in Self::lags(cfg, &cur.model) {
                    runs.extend(Self::past_run(cfg, &pdata.samples, target, target_data, lag));
                }
            }
            let locks = &mut self.players.entry(pid).locks;
            locks.extend(runs);
            locks.sort_by_key(|run| (run.target_sid, run.lag));
        }
    }

    /// Evaluates the runs of `before` that are not in `locks` any more and returns the finished locks.
    fn finish_locks(cfg: &Settings, before: &[LockRun], locks: &[LockRun], pending: &mut Vec<LockRun>) -> Vec<serde_json::Value> {
        // Keep the longest qualifying run of each lock episode (runs at several lags overlap)
        for run in before {
            if locks.iter().any(|r| r.target == run.target && r.lag == run.lag) || Self::lock_qualifies(cfg, run).is_none() {
                continue;
            }
            match pending.binary_search_by_key(&run.target_sid, |r| r.target_sid) {
                Ok(index) => {
                    let longest = &mut pending[index];
                    if run.last_tick.saturating_sub(run.start_tick) > longest.last_tick.saturating_sub(longest.start_tick) {
                        *longest = *run;
                    }
                }
                Err(index) => pending.insert(index, *run),
            }
        }
        if pending.is_empty() {
            return Vec::new();
        }
        let mut results = Vec::new();
        pending.retain(|run| {
            if locks.iter().any(|r| r.target == run.target) {
                return true;
            }
            let mode = Self::lock_qualifies(cfg, run).unwrap_or("classic");
            let resid_ratio = if run.target_path > 1e-3 { run.resid_sum / run.target_path } else { 99.0 };
            results.push(json!({
                "type": "lock",
                "lock_mode": mode,
                "tick": run.start_tick,
                "target": run.target_sid,
                "lock_end_tick": run.last_tick,
                "lock_ticks": run.last_tick.saturating_sub(run.start_tick),
                "samples": run.samples,
                "moving_samples": run.moving_samples,
                "view_path_deg": run.view_path,
                "target_path_deg": run.target_path,
                "resid_ratio": resid_ratio,
                "mean_error_deg": run.error_sum / run.samples as f32,
                "max_error_deg": run.max_error,
                "distance": run.distance_sum / run.samples as f32,
                "lag_ticks": run.lag,
                "fired": run.fired,
            }));
            false
        });
        results
    }

    /// Evaluates pending hitscan hits whose follow-up window has elapsed (or all when `flush_all`).
    fn process_pending_hits(&mut self, cfg: &Settings, now: u32, flush_all: bool) -> Vec<Detection> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.pending_hits.len() {
            if !flush_all && self.pending_hits[i].tick + HIT_FOLLOW_TICKS > now {
                i += 1;
                continue;
            }
            let hit = self.pending_hits.swap_remove(i);
            let Some(m) = (|| {
                let att = self.players.get(hit.attacker)?;
                let vic = self.players.get(hit.victim)?;
                Self::check_shot_snap(cfg, &hit, &att.samples, &vic.positions)
            })() else {
                continue;
            };
            let pdata = self.players.entry(hit.attacker);
            // Cross-type spacing against BOTH the snap tick and the hit tick so a `snap` on
            // `snap_tick` and a `shot_snap` on `hit.tick` cannot double-count one engagement.
            if pdata.flagged_near(m.snap_tick, cfg.spacing) || !pdata.can_flag_any(Kind::ShotSnap, hit.tick, cfg.spacing) {
                continue;
            }
            out.push(Detection {
                tick: hit.tick,
                algorithm: "fidoo/plain_aimbot".to_string(),
                player: pdata.sid,
                data: json!({
                    "type": "shot_snap",
                    "tier": m.tier,
                    "tick": hit.tick,
                    "snap_tick": m.snap_tick,
                    "acquired_ticks_before_hit": m.dt_to_hit,
                    "target": hit.victim_sid,
                    "headshot": hit.headshot,
                    "snap_deg": m.step,
                    "snap_rate_deg_per_sim": m.step_rate,
                    "pre_step_deg": m.pre,
                    "post_step_deg": m.post,
                    "error_deg": m.err_b,
                    "error_before_deg": m.err_a,
                    "error_at_hit_deg": m.err_hit,
                    "hold_median_error_deg": m.hold_med_err,
                    "head_miss_hu": m.head_miss_hu,
                    "distance": m.distance,
                    "lag_ticks": m.lag,
                    "sample_gap": m.tgap,
                    "sim_gap": m.sgap,
                    "class": hit.class,
                    "weapon": hit.weapon,
                }),
            });
        }
        out
    }

    /// `hit` detections: finished hits of `hit_source` scored by the ml_aimbot hit model. `state`: `None` at the end.
    fn flag_hits(&mut self, cfg: &Settings, hits: Vec<HitRecord>, state: Option<&CheatAnalyserState>) -> Vec<Detection> {
        let mut out = Vec::new();
        for hit in hits {
            let pid = match state {
                Some(state) => Some(state.fast.pid(hit.attacker)).filter(|&pid| pid != NO_PID),
                None => self.players.iter().find(|(_, pdata)| pdata.sid == hit.attacker).map(|(pid, _)| pid),
            };
            let Some(pid) = pid else { continue };
            let pdata = self.players.entry(pid);
            // The model is the expensive part, so it comes last
            if pdata.hit_detections >= cfg.hit_max_detections || pdata.flagged_near(hit.tick, cfg.spacing) {
                continue;
            }
            let Some(score) = ml_aimbot::hit_probability(&hit.features) else { break };
            if !(score >= cfg.hit_min_score) {
                continue;
            }
            pdata.can_flag_any(Kind::Hit, hit.tick, cfg.spacing);
            pdata.hit_detections += 1;
            let class = state
                .and_then(|state| state.fast_players().find(|(_, fast)| fast.pid == pid))
                .map_or("unknown", |(p, _)| p.class_name());
            let f = &hit.features;
            out.push(Detection {
                tick: hit.tick,
                algorithm: "fidoo/plain_aimbot".to_string(),
                player: hit.attacker,
                data: json!({
                    "type": "hit",
                    "tick": hit.tick,
                    "target": hit.victim,
                    "hit_score": score,
                    "error_deg": f[0],
                    "error_rel": f[ml_aimbot::IDX_ERR0_REL],
                    "snap_deg_per_tick": f[ml_aimbot::IDX_STEP_HIT],
                    "stillness": f[ml_aimbot::IDX_STILLNESS],
                    "jerk_deg": f[ml_aimbot::IDX_JERK],
                    "acquire_deg_per_tick": f[ml_aimbot::IDX_ACQ_STEP],
                    "acquired_ticks_before_hit": f[ml_aimbot::IDX_ACQ_T],
                    "distance": f[ml_aimbot::IDX_DIST].round(),
                    "lag_ticks": f[ml_aimbot::IDX_LAG],
                    "class": class,
                    "weapon": hit.weapon,
                }),
            });
        }
        out
    }

    /// Notes whether a SteamID owns several player entities (reconnects)
    fn find_duplicates(&mut self, state: &CheatAnalyserState) {
        let players = &state.fast.players;
        if self.pids.len() == players.len() && self.pids.iter().zip(players).all(|(pid, fast)| *pid == fast.pid) {
            return;
        }
        self.pids.clear();
        self.pids.extend(players.iter().map(|fast| fast.pid));
        let mut sorted = self.pids.clone();
        sorted.retain(|&pid| pid != NO_PID);
        sorted.sort_unstable();
        self.duplicates = sorted.windows(2).filter(|pair| pair[0] == pair[1]).map(|pair| pair[0]).collect();
    }

    /// Records the positions and eye angles of all players with a new simulation time. Those with a new sample that
    /// has to be checked are in `updated` afterwards, in SteamID order.
    fn record_players(&mut self, cfg: &Settings, state: &CheatAnalyserState, tick: u32) {
        self.updated.clear();
        self.find_duplicates(state);
        let live = |p: &Player| p.in_pvs && p.state == PlayerState::Alive;
        for (index, (player, fast)) in state.fast_players().enumerate() {
            let pid = fast.pid;
            if pid == NO_PID {
                continue;
            }
            if self.duplicates.contains(&pid) {
                // The first live entity, else the first one
                let entities = || state.fast_players().enumerate().filter(|(_, (_, fast))| fast.pid == pid);
                let owner = entities().find(|(_, (p, _))| live(p)).or_else(|| entities().next());
                if owner.is_none_or(|(owner, _)| owner != index) {
                    continue;
                }
            }
            let pdata = self.players.entry(pid);
            if pdata.positions.back().is_some_and(|r| r.tick > tick) {
                pdata.positions.clear();
                pdata.reset();
            }
            if !live(player) {
                if !pdata.idle {
                    pdata.reset();
                    pdata.idle = true;
                }
                continue;
            }
            pdata.idle = false;
            if pdata.last_seen_tick > 0 && tick.saturating_sub(pdata.last_seen_tick) > 16 {
                pdata.reset();
            }
            if let Some(last) = pdata.positions.back() {
                if last.life_id == pdata.life_id {
                    let d = player.position - last.position;
                    if d.x * d.x + d.y * d.y + d.z * d.z > TELEPORT_DIST_SQ {
                        pdata.reset();
                    }
                }
            }
            pdata.last_seen_tick = tick;
            let fired = tick > 0 && state.fast.guard.fired(pid, tick) == 0;
            let sim_tick = state.fast_sim_tick(player, fast);
            if pdata.last_sim_tick == Some(sim_tick) {
                if fired {
                    if let Some(s) = pdata.samples.back_mut() {
                        s.fired = true;
                    }
                }
                continue;
            }
            pdata.last_sim_tick = Some(sim_tick);
            pdata.sid = fast.sid;
            if pdata.positions.back().is_none_or(|r| r.tick < tick) {
                let record = PositionRecord {
                    tick,
                    update: self.update,
                    position: player.position,
                    team: player.team as u8,
                    ducking: player.flags & FL_DUCKING != 0,
                    class: player.class as u8,
                    life_id: pdata.life_id,
                };
                pdata.positions.push(record);
                if !pdata.recent {
                    pdata.recent = true;
                    let at = self.recent.partition_point(|&(sid, _)| sid < fast.sid);
                    self.recent.insert(at, (fast.sid, pid));
                }
            }
            let (model, melee) = self.weapon_models.get(state, fast.weapon, |name| {
                (Self::aim_model(name, cfg.projectile_model), Self::is_melee(name))
            });
            let guard = &state.fast.guard;
            let since_spawn = guard.spawned(pid, tick).min(guard.teleported(pid, tick));
            if since_spawn < cfg.spawn_grace || player.is_taunting() || model == AimModel::Excluded {
                pdata.samples.clear();
                pdata.locks.clear();
                continue;
            }
            if pdata.samples.back().is_some_and(|s| s.tick == tick) {
                continue;
            }
            let pitch = normalize_pitch(player.pitch_angle);
            let mut sample = Sample {
                tick,
                update: self.update,
                sim_tick,
                yaw: player.view_angle,
                pitch,
                // `fast.eye` has the same products in another order
                dir: match pitch == player.pitch_angle {
                    true => (fast.eye.2, fast.eye.0, -fast.eye.1),
                    false => view_dir(player.view_angle, pitch),
                },
                eye: eye_position(player),
                team: player.team as u8,
                fired,
                fired_first: fired,
                model,
                melee,
                steps: 0,
            };
            if let Some(previous) = pdata.samples.back() {
                sample.steps = cfg.large_steps(previous, &sample);
            }
            pdata.samples.push(sample);
            pdata.steps = pdata.steps << 8 | u32::from(sample.steps);
            if self.every_sample || pdata.needs_check() {
                self.updated.push((fast.sid, pid, index as u16));
            }
        }
        self.updated.sort_unstable();
    }

    /// Adds everybody to `recent`: after the demo tick ran backwards, records that were too old can be recent again.
    fn reset_recent(&mut self) {
        self.recent.clear();
        for (pid, pdata) in self.players.iter_mut() {
            pdata.recent = !pdata.positions.is_empty();
            if pdata.recent {
                self.recent.push((pdata.sid, pid));
            }
        }
        self.recent.sort_unstable();
    }

    /// The targets for a sample of player `pid`, for the checks of rare events
    fn target_list(&self, pid: u16, team: u8, tick: u32) -> Vec<Target<'_>> {
        let targets = self.recent.iter().filter(|(_, target)| *target != pid);
        targets
            .filter_map(|&(_, target)| self.players.get(target))
            .filter(|pdata| pdata.positions.back().is_some_and(|r| tick.saturating_sub(r.tick) <= TARGET_TICKS))
            .map(|pdata| Target { sid: pdata.sid, ally: pdata.positions.newest.team == team, positions: &pdata.positions })
            .collect()
    }

    fn tick(&mut self, cfg: &Settings, state: &CheatAnalyserState) -> Vec<Detection> {
        let tick = u32::from(state.tick);
        self.update += 1;
        // Demos start with the tick of the server and go on with 0, but there are no positions yet
        let backwards = tick < self.last_tick && self.players.iter().any(|(_, pdata)| !pdata.positions.is_empty());
        self.last_tick = tick;
        if backwards {
            self.follow_everybody(cfg);
            self.normal_from = tick.saturating_add(BACKWARDS_TICKS);
        } else if self.every_sample && tick >= self.normal_from {
            self.every_sample = self.players.iter().any(|(_, pdata)| pdata.positions.back().is_some_and(|r| r.tick > tick));
        }
        let scan = tick / cfg.scan_ticks;
        if cfg.check_lock && !self.every_sample && self.scan != scan {
            self.scan = scan;
            self.scan_locks(cfg, tick);
        }
        // 1. Record positions and new eye angle samples
        self.record_players(cfg, state, tick);
        if backwards {
            self.reset_recent();
        }

        // 2. Run geometric checks for the players with a new sample
        let mut out = Vec::new();
        for index in 0..self.updated.len() {
            let (sid, pid, player) = self.updated[index];
            let mut found: Vec<(Kind, serde_json::Value)> = Vec::new();
            if let Some(pdata) = self.players.get(pid) {
                let team = pdata.samples.back().map_or(0, |s| s.team);
                let targets = || self.target_list(pid, team, tick);
                if let Some(v) = Self::check_snap(cfg, &pdata.samples, targets) {
                    found.push((Kind::Snap, v));
                }
                if cfg.check_corner {
                    if let Some(v) = Self::check_corner(cfg, &pdata.samples, targets) {
                        found.push((Kind::Corner, v));
                    }
                }
            }
            if cfg.check_lock {
                let pdata = self.players.entry(pid);
                if self.every_sample || !pdata.locks.is_empty() || !pdata.pending_locks.is_empty() {
                    found.extend(self.update_locks(cfg, pid, tick).into_iter().map(|v| (Kind::Lock, v)));
                }
            }
            for (kind, mut data) in found {
                let det_tick = data["tick"].as_u64().unwrap_or(u64::from(tick)) as u32;
                if !self.players.entry(pid).can_flag_any(kind, det_tick, cfg.spacing) {
                    continue;
                }
                let (player, fast) = (&state.players[usize::from(player)], &state.fast.players[usize::from(player)]);
                data["class"] = json!(player.class_name());
                data["weapon"] = json!(state.weapon_name(fast));
                out.push(Detection { tick: det_tick, algorithm: "fidoo/plain_aimbot".to_string(), player: sid, data });
            }
        }

        // 3. Hit-confirmed acquisition snaps whose follow-up window has elapsed
        if cfg.check_shot_snap && !self.pending_hits.is_empty() {
            out.extend(self.process_pending_hits(cfg, tick, false));
        }

        // 4. ML per-hit detections (after geometric checks so snaps/shot_snaps win the engagement)
        if cfg.check_hit && !self.hit_source.hits.is_empty() {
            let hits = std::mem::take(&mut self.hit_source.hits);
            out.extend(self.flag_hits(cfg, hits, Some(state)));
        }
        out
    }

    /// Queues a hitscan hit for `check_shot_snap`.
    fn queue_hit(&mut self, cfg: &Settings, h: &PlayerHurtEvent, state: &CheatAnalyserState, tick: u32) {
        if h.custom == TF_DMG_CUSTOM_BURNING || h.custom == TF_DMG_CUSTOM_BLEEDING {
            return;
        }
        let (Some(attacker), Some(victim)) = (state.fast.pid_of_userid(h.attacker), state.fast.pid_of_userid(h.user_id)) else {
            return;
        };
        let sid = state.fast.sid(attacker);
        if attacker == victim || sid == 0 || Some(sid) == self.recorder {
            return;
        }
        let ap = state.fast_players().find(|(p, fast)| fast.pid == attacker && p.state == PlayerState::Alive);
        let vp = state.fast_players().find(|(_, fast)| fast.pid == victim);
        let (Some((ap, ap_fast)), Some((vp, _))) = (ap, vp) else { return };
        if ap.team == vp.team || !ap.in_pvs || ap.is_taunting() {
            return;
        }
        if !self.hitscan.get(state, ap_fast.weapon, ml_aimbot::is_hitscan) {
            return;
        }
        let guard = &state.fast.guard;
        if guard.spawned(attacker, tick).min(guard.teleported(attacker, tick)) < cfg.spawn_grace {
            return;
        }
        let pending = &mut self.players.entry(attacker).last_pending_hit;
        match pending.iter_mut().find(|(pid, _)| *pid == victim) {
            Some((_, last)) if tick < *last + MIN_PENDING_HIT_SPACING => return,
            Some((_, last)) => *last = tick,
            None => pending.push((victim, tick)),
        }
        self.pending_hits.push(PendingShotHit {
            tick,
            attacker,
            victim,
            victim_sid: state.fast.sid(victim),
            headshot: h.custom == TF_DMG_CUSTOM_HEADSHOT || h.custom == TF_DMG_CUSTOM_HEADSHOT_DECAP,
            weapon: state.weapon_name(ap_fast).to_string(),
            class: ap.class_name(),
        });
    }

    /// The settings, read from `params` once
    fn take_settings(&mut self) -> Box<Settings> {
        self.settings.take().unwrap_or_else(|| Box::new(Settings::from(&self.params)))
    }
}

impl PlayerData {
    /// False when no check can find anything at the newest sample: `check_snap` looks at the step `FOLLOW_SAMPLES` before
    /// it, `check_corner` at the last two, `update_locks` at the targets that are followed.
    #[inline(always)]
    fn needs_check(&self) -> bool {
        let snap = self.steps >> (8 * FOLLOW_SAMPLES) & u32::from(STEP_SNAP);
        let corner = self.steps & self.steps >> 8 & u32::from(STEP_CORNER);
        snap | corner != 0 || !self.locks.is_empty() || !self.pending_locks.is_empty()
    }

    /// Locks on the target are updated at every sample
    fn follows(&self, target: u16) -> bool {
        self.locks.iter().chain(&self.pending_locks).any(|run| run.target == target)
    }

    fn flagged_near(&self, tick: u32, spacing: u32) -> bool {
        self.last_detection.iter().flatten().any(|t| t.abs_diff(tick) < spacing)
    }

    /// Cross-type spacing check so a single engagement cannot emit two detections (e.g. `snap` +
    /// `shot_snap`, or `snap` + `hit`) and artificially pass the 2-detection sliding window.
    fn can_flag_any(&mut self, kind: Kind, tick: u32, spacing: u32) -> bool {
        if self.flagged_near(tick, spacing) {
            return false;
        }
        self.last_detection[kind as usize] = Some(tick);
        true
    }

    fn reset(&mut self) {
        self.samples.clear();
        self.locks.clear();
        self.pending_locks.clear();
        self.last_sim_tick = None;
        if self.positions.back().is_some_and(|r| r.life_id == self.life_id) {
            self.life_id = self.life_id.wrapping_add(1);
        }
    }
}

impl<'a> CheatAlgorithm<'a> for PlainAimbot {
    fn algorithm_name(&self) -> &str {
        "fidoo/plain_aimbot"
    }

    fn tooltip(&self) -> &'static str {
        "Detects visible aimbot behavior, including gap-aware single-update snaps, hit-confirmed acquisition snaps (on-shot and snap-then-hold), sharp corner/target switches, continuous and correlated tracking locks, and high-scoring ml_aimbot hits."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.settings = None;
        Some(&mut self.params)
    }

    // Hit features look back 198 ticks (acquisition window) plus 24 ticks of lag before the hit
    fn live_warmup_ticks(&self) -> u32 {
        250
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        // TempEntities: who fired (`state.fast.guard`)
        let mut types = vec![MessageType::GameEvent, MessageType::TempEntities];
        for t in self.hit_source.handled_messages()? {
            if !types.contains(&t) {
                types.push(t);
            }
        }
        Ok(types)
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(Vec::new())
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        parser_state: &ParserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        let cfg = self.take_settings();
        if cfg.enabled {
            if cfg.check_hit {
                self.hit_source.on_message(message, state, parser_state, tick)?;
            }
            if let (true, Message::GameEvent(GameEventMessage { event: GameEvent::PlayerHurt(h), .. })) = (cfg.check_shot_snap, message) {
                self.queue_hit(&cfg, h, state, u32::from(tick));
            }
        }
        self.settings = Some(cfg);
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, parser_state: &ParserState) -> Result<Vec<Detection>, Error> {
        if self.recorder.is_none() {
            self.recorder = recorder_sid(state);
        }
        let cfg = self.take_settings();
        let mut out = Vec::new();
        if cfg.enabled {
            if cfg.check_hit {
                self.hit_source.on_tick(state, parser_state)?;
            }
            out = self.tick(&cfg, state);
        }
        self.settings = Some(cfg);
        Ok(out)
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let cfg = self.take_settings();
        if !cfg.enabled {
            return Ok(vec![]);
        }
        let mut out = Vec::new();
        if cfg.check_shot_snap && !self.pending_hits.is_empty() {
            out.extend(self.process_pending_hits(&cfg, u32::MAX, true));
        }
        if cfg.check_hit {
            self.hit_source.flush_pending();
            let hits = std::mem::take(&mut self.hit_source.hits);
            out.extend(self.flag_hits(&cfg, hits, None));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_sample(tick: u32, sim_tick: i64, yaw: f32, pitch: f32) -> Sample {
        Sample {
            tick,
            update: tick,
            sim_tick,
            yaw,
            pitch,
            dir: view_dir(yaw, pitch),
            eye: Vector { x: 0.0, y: 0.0, z: 75.0 },
            team: 2,
            fired: false,
            model: AimModel::Hitscan,
            fired_first: false,
            melee: false,
            steps: STEP_SHOT_SNAP | STEP_SNAP | STEP_CORNER,
        }
    }

    fn mk_pos(tick: u32, x: f32, y: f32, z: f32) -> PositionRecord {
        PositionRecord {
            tick,
            update: tick,
            position: Vector { x, y, z },
            team: 3,
            ducking: false,
            class: 2,
            life_id: 0,
        }
    }

    #[test]
    fn snap_handles_choppy_demo_gap_and_joint_lag() {
        let algo = PlainAimbot::new();
        let cfg = Settings::from(&algo.params);
        // Target moves slowly along y; at lag=18, y=0 at tick 100
        let mut positions = Positions::default();
        for t in 60..=120u32 {
            let y = (t as f32 - 82.0) * 4.0;
            positions.push(mk_pos(t, 2000.0, y, 0.0));
        }
        let targets = || vec![Target { sid: 42, ally: false, positions: &positions }];
        // Attacker with 4-tick demo gap (sim gap 4): still at yaw=18°, snaps to yaw=0° (lag=18) and tracks
        let mut samples = Samples::default();
        samples.push(mk_sample(88, 88, 18.0, 0.0));
        samples.push(mk_sample(92, 92, 18.0, 0.0));
        samples.push(mk_sample(96, 96, 18.0, 0.0));
        samples.push(mk_sample(100, 100, 0.0, 0.0)); // 18 deg snap over 4-tick gap
        samples.push(mk_sample(104, 104, (16.0f32).atan2(2000.0).to_degrees(), 0.0));
        samples.push(mk_sample(108, 108, (32.0f32).atan2(2000.0).to_degrees(), 0.0));
        samples.push(mk_sample(112, 112, (48.0f32).atan2(2000.0).to_degrees(), 0.0));
        let det = PlainAimbot::check_snap(&cfg, &samples, targets);
        assert!(det.is_some(), "expected choppy 18° snap to be detected");
    }

    #[test]
    fn shot_snap_detects_dead_still_low_fov_headshot() {
        let algo = PlainAimbot::new();
        let cfg = Settings::from(&algo.params);
        let mut positions = Positions::default();
        for t in 70..=110u32 {
            positions.push(mk_pos(t, 1200.0, 0.0, 0.0));
        }
        let mut samples = Samples::default();
        samples.push(mk_sample(94, 94, 5.0, 0.0));
        samples.push(mk_sample(97, 97, 5.0, 0.0));
        samples.push(mk_sample(100, 100, 0.0, 0.0)); // 5° dead-still snap on shot tick
        samples.push(mk_sample(103, 103, 0.0, 0.0));
        let hit = PendingShotHit {
            tick: 100,
            attacker: 1,
            victim: 2,
            victim_sid: 2,
            headshot: true,
            weapon: "Sniper Rifle".to_string(),
            class: "sniper",
        };
        let m = PlainAimbot::check_shot_snap(&cfg, &hit, &samples, &positions);
        assert!(m.is_some());
        assert_eq!(m.unwrap().tier, "on_shot_still");
    }

    #[test]
    fn shot_snap_detects_snap_and_hold_before_hit() {
        let algo = PlainAimbot::new();
        let cfg = Settings::from(&algo.params);
        let mut positions = Positions::default();
        for t in 50..=130u32 {
            positions.push(mk_pos(t, 2000.0, 0.0, 0.0));
        }
        let mut samples = Samples::default();
        samples.push(mk_sample(76, 76, 6.0, 0.0));
        samples.push(mk_sample(78, 78, 6.0, 0.0));
        for t in (80..=104u32).step_by(2) {
            samples.push(mk_sample(t, t as i64, 0.0, 0.0)); // 6° snap at tick 80, held to hit at 100
        }
        let hit = PendingShotHit {
            tick: 100,
            attacker: 1,
            victim: 2,
            victim_sid: 2,
            headshot: true,
            weapon: "Bazaar Bargain".to_string(),
            class: "sniper",
        };
        let m = PlainAimbot::check_shot_snap(&cfg, &hit, &samples, &positions);
        assert!(m.is_some());
        assert_eq!(m.unwrap().tier, "snap_hold");
    }

    /// Small deterministic random number generator for the comparisons below
    struct Random(u64);

    impl Random {
        fn int(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) % u64::from(n)) as u32
        }

        fn float(&mut self, from: f32, to: f32) -> f32 {
            from + (to - from) * self.int(1 << 20) as f32 / (1 << 20) as f32
        }
    }

    /// A walk with irregular updates, pauses, respawns and jumps; returns the tick after it
    fn random_walk(random: &mut Random, cfg: &Settings, positions: &mut Positions) -> u32 {
        let mut tick = 1000 + random.int(16);
        let mut record = mk_pos(tick, 0.0, 0.0, 0.0);
        let far = [300.0, 1500.0, 4000.0][random.int(3) as usize];
        record.position =
            Vector { x: random.float(-far, far), y: random.float(-far, far), z: random.float(-600.0, 600.0) };
        let mut speed = (0.0, 0.0, 0.0);
        for _ in 0..20 + random.int(200) {
            record.tick = tick;
            record.update = tick;
            positions.push(record);
            if random.int(10) == 0 {
                speed = (random.float(-8.0, 8.0), random.float(-8.0, 8.0), random.float(-6.0, 6.0));
            }
            let step = match random.int(40) {
                0 => 9 + random.int(20),
                1..=10 => 2 + random.int(7),
                _ => 1,
            };
            if random.int(60) == 0 {
                record.life_id += 1;
                record.position.x += random.float(-500.0, 500.0);
            }
            tick += step;
            record.position.x += speed.0 * step as f32;
            record.position.y += speed.1 * step as f32;
            record.position.z += speed.2 * step as f32;
        }
        record.tick + random.int(12)
    }

    #[test]
    fn window_has_the_interpolated_positions() {
        let cfg = Settings::from(&PlainAimbot::new().params);
        let mut random = Random(1);
        let mut window = Window::default();
        let mut found = 0;
        for _ in 0..400 {
            let mut positions = Positions::default();
            let tick = random_walk(&mut random, &cfg, &mut positions);
            for (stride, count) in [(1, WINDOW), (2, 16), (3, 11), (6, 5)] {
                window.fill(&positions, tick, u32::MAX, stride, count);
                for index in 0..count {
                    let lag = (index * stride) as i64;
                    let at = (window.x[index], window.y[index], window.z[index]);
                    match position_at(&positions, i64::from(tick) - lag, u32::MAX) {
                        Some(r) => {
                            assert_eq!(at, (r.position.x, r.position.y, r.position.z), "lag {lag}");
                            found += 1;
                        }
                        None => assert!(at.0.is_nan() && at.1.is_nan() && at.2.is_nan(), "lag {lag}"),
                    }
                }
            }
        }
        assert!(found > 10_000);
    }

    #[test]
    fn first_record_at_or_after_a_tick() {
        let cfg = Settings::from(&PlainAimbot::new().params);
        let mut random = Random(2);
        for _ in 0..200 {
            let mut positions = Positions::default();
            let last = random_walk(&mut random, &cfg, &mut positions);
            for tick in 900..i64::from(last) + 5 {
                let expected = positions.records.iter().position(|r| i64::from(r.tick) >= tick);
                assert_eq!(positions.first_at_or_after(tick), expected);
            }
        }
    }

    /// The shortcuts for locks may only reject what the exact code doesn't accept.
    #[test]
    fn aim_filter_keeps_every_lock() {
        let mut cfg = Settings::from(&PlainAimbot::new().params);
        let mut random = Random(3);
        let models = [
            AimModel::Hitscan,
            AimModel::Projectile { speed: 1100.0, gravity: 0.0, splash: true, heals_team: false },
            AimModel::Projectile { speed: 2000.0, gravity: 0.0, splash: false, heals_team: false },
            AimModel::Projectile { speed: 1800.0, gravity: 0.5, splash: false, heals_team: false },
            AimModel::Projectile { speed: 2400.0, gravity: 0.2, splash: false, heals_team: true },
        ];
        let (mut window, mut targets, mut marks) = (Window::default(), Targets::default(), Vec::new());
        let (mut accepted, mut rejected_targets, mut rejected_lags) = ([0; 5], 0, 0);
        for round in 0..6000 {
            cfg.lag_stride = [1, 2][round % 2];
            let stride = cfg.lag_stride as usize;
            let (count, before) = (cfg.max_lag as usize / stride + 1, VELOCITY_TICKS as usize / stride);
            let mut positions = Positions::default();
            let tick = random_walk(&mut random, &cfg, &mut positions);
            targets.clear();
            window.fill(&positions, tick, u32::MAX, stride, count + before);
            targets.add(7, &positions, tick - cfg.max_lag - VELOCITY_TICKS as u32);
            for attempt in 0..40 {
                let model = attempt % models.len();
                // Aimed near where the target is at some lag, sometimes from right above or below
                let lag = i64::from(random.int(cfg.max_lag + 1));
                let Some(aimed) = position_at(&positions, i64::from(tick) - lag, u32::MAX) else { continue };
                let near = [30.0, 300.0, 2000.0][random.int(3) as usize];
                let mut sample = mk_sample(tick, i64::from(tick), 0.0, 0.0);
                sample.model = models[model];
                sample.eye.x = aimed.position.x + random.float(-near, near);
                sample.eye.y = aimed.position.y + random.float(-near, near);
                sample.eye.z = aimed.position.z + random.float(-700.0, 700.0);
                let flight = match models[model] {
                    AimModel::Projectile { speed, .. } => (aimed.position.x - sample.eye.x).hypot(aimed.position.y - sample.eye.y) / speed * TICKS_PER_SECOND,
                    _ => 0.0,
                };
                let older = position_at(&positions, i64::from(tick) - lag - VELOCITY_TICKS, u32::MAX).unwrap_or(aimed);
                let ahead = |now: f32, old: f32| now + (now - old) / VELOCITY_TICKS as f32 * flight.min(MAX_FLIGHT_TICKS);
                let x = ahead(aimed.position.x, older.position.x) - sample.eye.x;
                let y = ahead(aimed.position.y, older.position.y) - sample.eye.y;
                let z = aimed.position.z + random.float(-30.0, 90.0) - sample.eye.z;
                let miss = if random.int(4) == 0 { 60.0 } else { 1.2 };
                sample.yaw = y.atan2(x).to_degrees() + random.float(-miss, miss);
                sample.pitch = (-z.atan2(x.hypot(y)).to_degrees() + random.float(-1.2, 1.2)).clamp(-89.0, 89.0);
                sample.dir = view_dir(sample.yaw, sample.pitch);

                let filter = AimFilter::new(&sample, cfg.lock_limit, cfg.lock_limit_tan).unwrap();
                filter.mark_targets(&targets, &mut marks);
                let allowed = filter.lags(&window, count, before);
                rejected_targets += usize::from(marks[0] == 0);
                let dir_h = sample.dir.0.hypot(sample.dir.1);
                for index in 0..count {
                    let error = model_error_full(&sample, dir_h, &positions, (index * stride) as i32, u32::MAX).map(|e| e.0);
                    if error.is_some_and(|error| error <= cfg.lock_max_error) {
                        accepted[model] += 1;
                        assert!(marks[0] != 0 && allowed >> index & 1 != 0, "{sample:?} {error:?} {index} {allowed:b}");
                    } else {
                        rejected_lags += usize::from(allowed >> index & 1 == 0);
                    }
                }
            }
        }
        assert!(accepted.iter().all(|&n| n > 1000), "{accepted:?}");
        assert!(rejected_targets > 1000 && rejected_lags > 100_000, "{rejected_targets} {rejected_lags}");
    }

    /// `Settings::large_steps` may only rule out steps that are too small for the checks.
    #[test]
    fn large_steps_keeps_every_step() {
        let cfg = Settings::from(&PlainAimbot::new().params);
        let mut random = Random(4);
        let shot_snap_min = cfg
            .shot_snap_still_min_step
            .min(cfg.shot_snap_headshot_min_step)
            .min(cfg.shot_snap_hold_min_step)
            .min(4.0);
        let (mut large, mut small) = (0, 0);
        for _ in 0..200_000 {
            let a = mk_sample(1, 1, random.float(0.0, 360.0), random.float(-90.0, 90.0));
            let range = [shot_snap_min, cfg.snap_min_step, cfg.corner_min_step, 60.0][random.int(4) as usize] * 1.5;
            let pitch = (a.pitch + random.float(-range, range)).clamp(-90.0, 90.0);
            let b = mk_sample(2, 2, a.yaw + random.float(-range, range), pitch);
            let steps = cfg.large_steps(&a, &b);
            let step = view_step(&a, &b);
            assert!(steps & STEP_SHOT_SNAP != 0 || step < shot_snap_min, "{step} {a:?} {b:?}");
            assert!(steps & STEP_SNAP != 0 || step < cfg.snap_min_step, "{step} {a:?} {b:?}");
            let dyaw = wrap_360(b.yaw - a.yaw + 180.0) - 180.0;
            let flat = (dyaw * ((a.pitch + b.pitch) * 0.5).to_radians().cos()).hypot(b.pitch - a.pitch);
            assert!(steps & STEP_CORNER != 0 || flat < cfg.corner_min_step, "{flat} {a:?} {b:?}");
            large += usize::from(steps != 0);
            small += usize::from(steps != STEP_SHOT_SNAP | STEP_SNAP | STEP_CORNER);
        }
        assert!(large > 10_000 && small > 10_000);
    }

    /// The locks found in a random fight: by `scan_locks`, or by evaluating every sample.
    fn locks_of_fight(seed: u64, every_sample: bool) -> Vec<(u32, String)> {
        let mut random = Random(seed);
        let mut algo = PlainAimbot { every_sample, ..PlainAimbot::new() };
        let cfg = Settings::from(&algo.params);
        let targets = [1u16, 2, 3];
        let mut paths = targets.map(|pid| (f32::from(pid) * 150.0 - 300.0, 8.0));
        for pid in 0..4 {
            algo.players.entry(pid).sid = u64::from(pid) + 100;
        }
        let (mut tick, mut aimed, mut lag, mut miss) = (500, 1, 0, 0.0);
        let mut found = Vec::new();
        for _ in 0..1500 {
            algo.update += 1;
            algo.reset_recent();
            // Some updates are on the same demo tick
            tick += [0, 1, 1, 1, 2][random.int(5) as usize];
            if !every_sample && algo.scan != tick / cfg.scan_ticks {
                algo.scan = tick / cfg.scan_ticks;
                algo.scan_locks(&cfg, tick);
            }
            for (path, &pid) in paths.iter_mut().zip(&targets) {
                path.1 = if path.0.abs() > 400.0 { -8.0 * path.0.signum() } else { path.1 };
                let positions = &mut algo.players.entry(pid).positions;
                if random.int(6) > 0 && positions.back().is_none_or(|r| r.tick < tick) {
                    path.0 += path.1 * positions.back().map_or(1, |r| tick - r.tick).min(5) as f32;
                    positions.push(PositionRecord { update: algo.update, ..mk_pos(tick, 350.0, path.0, 0.0) });
                }
            }
            algo.reset_recent();
            if random.int(45) == 0 {
                (aimed, lag, miss) = (targets[random.int(3) as usize], 2 * random.int(8), [0.0, 0.0, 0.0, 6.0][random.int(4) as usize]);
            }
            let at = position_at(&algo.players.entry(aimed).positions, i64::from(tick - lag), u32::MAX);
            let Some(at) = at.filter(|_| random.int(6) > 0) else { continue };
            let mut sample = mk_sample(tick, i64::from(tick), 0.0, 0.0);
            sample.yaw = at.position.y.atan2(at.position.x).to_degrees() + miss + random.float(-0.2, 0.2);
            sample.dir = view_dir(sample.yaw, 0.0);
            (sample.update, sample.fired, sample.fired_first) = (algo.update, true, random.int(4) == 0);
            let pdata = algo.players.entry(0);
            if pdata.samples.back().is_some_and(|s| s.tick == tick) {
                continue;
            }
            pdata.samples.push(sample);
            pdata.positions.push(PositionRecord { team: 2, update: algo.update, ..mk_pos(tick, 0.0, 0.0, 0.0) });
            if every_sample || !pdata.locks.is_empty() || !pdata.pending_locks.is_empty() {
                found.extend(algo.update_locks(&cfg, 0, tick).into_iter().map(|lock| (tick, lock.to_string())));
            }
        }
        found
    }

    #[test]
    fn scans_find_the_same_locks_as_every_sample() {
        let mut count = 0;
        for seed in 0..300 {
            let expected = locks_of_fight(seed, true);
            assert_eq!(locks_of_fight(seed, false), expected, "seed {seed}");
            count += expected.len();
        }
        assert!(count > 300, "{count}");
    }
}
