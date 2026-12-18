use std::collections::VecDeque;
use std::sync::OnceLock;

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::message::packetentities::EntityId;
use tf_demo_parser::demo::sendprop::SendPropIdentifier;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, PlayerState};
use crate::fast::{wrap_360, ClassMap, PerPlayer, Prop, PropInterest, PropPattern, TempFrame, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::{handle_to_entid, FxHashMap};

#[derive(Clone, Copy, Debug, PartialEq)]
struct WeaponSpreadInfo {
    name: &'static str,
    /// Bullets fired per shot (weapon script `BulletsPerShot`, attributes ignored).
    bullets: u32,
    /// Weapon script spread, only used when a bullet carries no `m_flSpread`.
    default_spread: f32,
    /// Rapid-fire weapons (refire well under 0.25 s), whose shot-tick jitter ShotReversal counts.
    /// Slow weapons' out-and-backs are mostly silent-aim flicks, and shotguns and scatterguns
    /// are not compensated at all outside double-tap (their first pellet is perfect).
    rapid: bool,
}

const MINIGUN: WeaponSpreadInfo = WeaponSpreadInfo { name: "Minigun", bullets: 4, default_spread: 0.08, rapid: true };
const SMG: WeaponSpreadInfo = WeaponSpreadInfo { name: "SMG", bullets: 1, default_spread: 0.025, rapid: true };
const PISTOL: WeaponSpreadInfo = WeaponSpreadInfo { name: "Pistol", bullets: 1, default_spread: 0.04, rapid: true };
const REVOLVER: WeaponSpreadInfo = WeaponSpreadInfo { name: "Revolver", bullets: 1, default_spread: 0.025, rapid: false };
const SCATTERGUN: WeaponSpreadInfo =
    WeaponSpreadInfo { name: "Scattergun", bullets: 10, default_spread: 0.0675, rapid: false };
const SHORTSTOP: WeaponSpreadInfo = WeaponSpreadInfo { name: "Shortstop", bullets: 4, default_spread: 0.04, rapid: false };
const SHOTGUN: WeaponSpreadInfo = WeaponSpreadInfo { name: "Shotgun", bullets: 10, default_spread: 0.0675, rapid: false };

/// Maps a bullet to its spread family. `weapon_id` is the TF_WEAPON_* id carried by
/// CTEFireBullets.m_iWeaponID; when it is present it alone decides, so weapons without
/// spread (sniper rifles, sentries, ...) return None. The name is only a fallback for a
/// missing id.
fn get_weapon_spread_info(weapon_id: Option<u32>, weapon_name: &str) -> Option<WeaponSpreadInfo> {
    if let Some(id) = weapon_id {
        return match id {
            // TF_WEAPON_MINIGUN
            18 => Some(MINIGUN),
            // TF_WEAPON_SMG, TF_WEAPON_CHARGED_SMG
            19 | 103 => Some(SMG),
            // TF_WEAPON_PISTOL, TF_WEAPON_PISTOL_SCOUT, TF_WEAPON_HANDGUN_SCOUT_SECONDARY
            41 | 42 | 75 => Some(PISTOL),
            // TF_WEAPON_REVOLVER
            43 => Some(REVOLVER),
            // TF_WEAPON_HANDGUN_SCOUT_PRIMARY
            71 => Some(SHORTSTOP),
            // TF_WEAPON_SCATTERGUN, TF_WEAPON_SODA_POPPER, TF_WEAPON_PEP_BRAWLER_BLASTER
            16 | 76 | 85 => Some(SCATTERGUN),
            // TF_WEAPON_SHOTGUN_PRIMARY/SOLDIER/HWG/PYRO, TF_WEAPON_SENTRY_REVENGE
            12..=15 | 69 => Some(SHOTGUN),
            _ => None,
        };
    }

    if ["Minigun", "Tomislav", "Brass Beast", "Huo-Long", "Deflector"].iter().any(|n| weapon_name.contains(n)) {
        return Some(MINIGUN);
    }
    if ["SMG", "Cleaner's Carbine"].iter().any(|n| weapon_name.contains(n)) {
        return Some(SMG);
    }
    if ["Pistol", "Winger", "Lugermorph"].iter().any(|n| weapon_name.contains(n)) {
        return Some(PISTOL);
    }
    if ["Revolver", "Ambassador", "Big Kill", "L'Etranger", "Enforcer", "Diamondback"]
        .iter()
        .any(|n| weapon_name.contains(n))
    {
        return Some(REVOLVER);
    }
    if weapon_name.contains("Shortstop") {
        return Some(SHORTSTOP);
    }
    if ["Scattergun", "Force-A-Nature", "Soda Popper", "Baby Face", "Back Scatter"]
        .iter()
        .any(|n| weapon_name.contains(n))
    {
        return Some(SCATTERGUN);
    }
    if weapon_name.contains("Shotgun") || weapon_name.contains("Frontier Justice") {
        return Some(SHOTGUN);
    }

    None
}

// Standard CUniformRandomStream PRNG
pub struct UniformRandomStream {
    m_idum: i32,
    m_iy: i32,
    m_iv: [i32; 32],
}

impl UniformRandomStream {
    pub fn new() -> Self {
        Self {
            m_idum: 0,
            m_iy: 0,
            m_iv: [0; 32],
        }
    }

    pub fn set_seed(&mut self, i_seed: i32) {
        self.m_idum = if i_seed < 0 { i_seed } else { -i_seed };
        self.m_iy = 0;
    }

    pub fn generate_random_number(&mut self) -> i32 {
        const IA: i32 = 16807;
        const IM: i32 = 2147483647;
        const IQ: i32 = 127773;
        const IR: i32 = 2836;
        const NTAB: usize = 32;
        const NDIV: i32 = 1 + (IM - 1) / NTAB as i32;

        if self.m_idum <= 0 || self.m_iy == 0 {
            if -self.m_idum < 1 {
                self.m_idum = 1;
            } else {
                self.m_idum = -self.m_idum;
            }

            for j in (0..NTAB + 8).rev() {
                let k = self.m_idum / IQ;
                self.m_idum = IA.wrapping_mul(self.m_idum - k * IQ) - IR * k;
                if self.m_idum < 0 {
                    self.m_idum += IM;
                }
                if j < NTAB {
                    self.m_iv[j] = self.m_idum;
                }
            }
            self.m_iy = self.m_iv[0];
        }

        let k = self.m_idum / IQ;
        self.m_idum = IA.wrapping_mul(self.m_idum - k * IQ) - IR * k;
        if self.m_idum < 0 {
            self.m_idum += IM;
        }
        let j = (self.m_iy / NDIV) as usize;
        self.m_iy = self.m_iv[j];
        self.m_iv[j] = self.m_idum;

        self.m_iy
    }

    pub fn random_float(&mut self, fl_low: f32, fl_high: f32) -> f32 {
        const AM: f32 = 1.0 / 2147483647.0;
        let mut fl = AM * self.generate_random_number() as f32;
        if fl > 0.99999 {
            fl = 0.99999;
        }
        (fl * (fl_high - fl_low)) + fl_low
    }
}

/// Seeds that give different spread: FX_FireBullets only uses the low byte.
const SEEDS: usize = 256;
/// (x, y) spread multipliers per seed
type SpreadTable = [(f32, f32); SEEDS];

/// The spread FX_FireBullets draws for one bullet of every seed.
fn bullet_spreads() -> &'static SpreadTable {
    static TABLE: OnceLock<SpreadTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|seed| {
            let mut rng = UniformRandomStream::new();
            rng.set_seed(seed as i32);
            let x = rng.random_float(-0.5, 0.5) + rng.random_float(-0.5, 0.5);
            let y = rng.random_float(-0.5, 0.5) + rng.random_float(-0.5, 0.5);
            (x, y)
        })
    })
}

/// The (x, y) spread multipliers FX_FireBullets draws for one bullet from `seed`.
fn bullet_spread(seed: i32) -> (f32, f32) {
    bullet_spreads()[(seed & 255) as usize]
}

/// The bullet Amalgam's NoSpreadHitscan corrects: of all `bullets` pellets (seeds seed+i),
/// the one closest to their average. Single-bullet weapons give the first bullet.
fn amalgam_corrected_spread(seed: i32, bullets: u32) -> (f32, f32) {
    static MINIGUN_TABLE: OnceLock<SpreadTable> = OnceLock::new();
    static SHOTGUN_TABLE: OnceLock<SpreadTable> = OnceLock::new();
    let table = match bullets {
        0 | 1 => bullet_spreads(),
        4 => MINIGUN_TABLE.get_or_init(|| std::array::from_fn(|seed| closest_to_average(seed as i32, 4))),
        10 => SHOTGUN_TABLE.get_or_init(|| std::array::from_fn(|seed| closest_to_average(seed as i32, 10))),
        _ => return closest_to_average(seed, bullets),
    };
    table[(seed & 255) as usize]
}

fn closest_to_average(seed: i32, bullets: u32) -> (f32, f32) {
    let pellets: Vec<(f32, f32)> = (0..bullets.max(1) as i32).map(|i| bullet_spread(seed.wrapping_add(i))).collect();
    let n = pellets.len() as f32;
    let ax = pellets.iter().map(|p| p.0).sum::<f32>() / n;
    let ay = pellets.iter().map(|p| p.1).sum::<f32>() / n;
    pellets
        .into_iter()
        .min_by(|a, b| {
            let da = (a.0 - ax).powi(2) + (a.1 - ay).powi(2);
            let db = (b.0 - ax).powi(2) + (b.1 - ay).powi(2);
            da.total_cmp(&db)
        })
        .unwrap_or((0.0, 0.0))
}

/// P(X >= k) for X ~ Binomial(n, p).
fn binomial_sf(k: usize, n: usize, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    // ln C(n, i) built up incrementally.
    let (lp, lq) = (p.ln(), (1.0 - p).ln());
    let mut ln_c = 0.0f64;
    let mut sum = 0.0f64;
    for i in 0..=n {
        if i > 0 {
            ln_c += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        if i >= k {
            sum += (ln_c + i as f64 * lp + (n - i) as f64 * lq).exp();
        }
    }
    sum.min(1.0)
}

/// Running sums for a Pearson correlation that samples can be added to and removed from.
#[derive(Default, Clone, Copy, Debug)]
struct CorrSums {
    n: f64,
    a: f64,
    b: f64,
    aa: f64,
    bb: f64,
    ab: f64,
}

impl CorrSums {
    fn add(&mut self, a: f32, b: f32, sign: f64) {
        let (a, b) = (a as f64, b as f64);
        self.n += sign;
        self.a += sign * a;
        self.b += sign * b;
        self.aa += sign * a * a;
        self.bb += sign * b * b;
        self.ab += sign * a * b;
    }

    /// Pearson correlation and its Fisher z (one-sided, positive = nospread direction).
    fn correlation_z(&self) -> (f64, f64) {
        let n = self.n.round();
        if n < 4.0 {
            return (0.0, 0.0);
        }
        let cov = self.ab - self.a * self.b / n;
        let va = self.aa - self.a * self.a / n;
        let vb = self.bb - self.b * self.b / n;
        if va <= 1e-9 || vb <= 1e-9 {
            return (0.0, 0.0);
        }
        let r = (cov / (va * vb).sqrt()).clamp(-0.999, 0.999);
        (r, r.atanh() * (n - 3.0).sqrt())
    }
}

/// Small seed offsets tested to tolerate 1–2 tick `playerperf` / `NoSpreadOffset` miscalibration (`0` first so exact wins ties).
const SEED_OFFSETS: [i32; 5] = [0, -1, 1, -2, 2];

/// The four correlations (yaw/pitch excursion vs both pellet models) across `SEED_OFFSETS`.
#[derive(Default, Clone, Copy, Debug)]
struct SeedSums {
    amalgam: [[CorrSums; 2]; SEED_OFFSETS.len()],
    first: [[CorrSums; 2]; SEED_OFFSETS.len()],
}

impl SeedSums {
    fn add(&mut self, exc_yaw: f32, exc_pitch: f32, seed: i32, bullets: u32, spread_deg: f32) {
        for (idx, &offset) in SEED_OFFSETS.iter().enumerate() {
            let s = seed.wrapping_add(offset);
            let amalgam = amalgam_corrected_spread(s, bullets);
            let first = bullet_spread(s);
            self.amalgam[idx][0].add(exc_yaw, amalgam.0 * spread_deg, 1.0);
            self.amalgam[idx][1].add(exc_pitch, amalgam.1 * spread_deg, 1.0);
            self.first[idx][0].add(exc_yaw, first.0 * spread_deg, 1.0);
            self.first[idx][1].add(exc_pitch, first.1 * spread_deg, 1.0);
        }
    }
}

fn wrap_degrees(d: f32) -> f32 {
    let d = wrap_360(d);
    if d > 180.0 {
        d - 360.0
    } else {
        d
    }
}

fn resolve_player(player_raw: u32, state: &CheatAnalyserState) -> Option<u16> {
    let ent_ids = [
        EntityId::from(player_raw.wrapping_add(1)),
        EntityId::from(player_raw),
        handle_to_entid(player_raw),
        handle_to_entid(player_raw.wrapping_add(1)),
    ];
    ent_ids.into_iter().find_map(|ent_id| {
        state.fast.pid_of_entity(ent_id).or_else(|| {
            let index = state.fast.player_index(ent_id)?;
            state.fast.players.get(index).map(|fast| fast.pid).filter(|&pid| pid != NO_PID)
        })
    })
}

/// Entity updates further apart than this (in sim ticks) are not consecutive.
const MAX_UPDATE_GAP: i64 = 4;
/// Ticks of entity updates kept per player.
const HISTORY_TICKS: u32 = 48;
/// A pulse is searched in the updates within this many ticks of its anchor (shot or idle time).
const PULSE_WINDOW: u32 = 8;
/// The jump away from the mouse path starts this many ticks before to `PULSE_OUT_AFTER` after the bullet.
const PULSE_OUT_BEFORE: u32 = 3;
const PULSE_OUT_AFTER: u32 = 1;
/// The jump back must follow within this many ticks.
const PULSE_MAX_TICKS: u32 = 6;
/// Smallest jump (degrees, after removing the mouse motion) that starts or ends a pulse.
const PULSE_STEP: f32 = 0.6;
/// The view is back on the mouse path when the offset shrinks below this share of the pulse.
const PULSE_RETURN: f32 = 0.35;
/// Faster mouse motion (degrees per sim tick) is not evaluated.
const MAX_MOUSE_SPEED: f32 = 1.0;
/// The pulse must be this many times larger than the other jerks in its window.
const PULSE_BACKGROUND_MULT: f32 = 3.0;
/// Shots further apart than this start a new series.
const SERIES_GAP_TICKS: u32 = 20;
/// Idle anchors: no bullet within this many ticks, spaced like minigun shots.
const IDLE_CLEARANCE_TICKS: u32 = 15;
const IDLE_SPACING_TICKS: u32 = 7;
/// Idle anchors are evaluated this many ticks later
const IDLE_WINDOW_TICKS: u32 = if IDLE_CLEARANCE_TICKS > PULSE_WINDOW { IDLE_CLEARANCE_TICKS } else { PULSE_WINDOW };
/// Bullets are paired with updates once this many ticks have passed.
const SEED_EVAL_DELAY: u32 = 8;
/// Shots after a longer pause fire a perfectly accurate first bullet, which no cheat corrects
/// (FX_FireBullets: 0.25 s for multi-pellet weapons, 1.25 s for single bullets).
const PERFECT_GAP_MULTI: u32 = 17;
const PERFECT_GAP_SINGLE: u32 = 83;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FireBulletsState {
    player: u32,
    seed: i32,
    spread: f32,
    weapon_id: Option<u32>,
}

const BULLETS_PLAYER: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_iPlayer");
const BULLETS_SEED: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_iSeed");
const BULLETS_SPREAD: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_flSpread");
const BULLETS_WEAPON: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_iWeaponID");

/// Decodes a `CTEFireBullets` temp entity against the previous `CTEFireBullets` state in the same message (or zero baseline).
fn decode_fire_bullets_props(prev: Option<FireBulletsState>, props: &[Prop]) -> FireBulletsState {
    let mut state = prev.unwrap_or_default();
    for prop in props {
        if prop.identifier == BULLETS_PLAYER {
            if let Some(id) = prop.value.int() {
                state.player = id as u32;
            }
        } else if prop.identifier == BULLETS_SEED {
            if let Some(seed) = prop.value.int() {
                state.seed = seed as i32;
            }
        } else if prop.identifier == BULLETS_SPREAD {
            if let Some(spread) = prop.value.float() {
                state.spread = spread;
            }
        } else if prop.identifier == BULLETS_WEAPON {
            if let Some(wep) = prop.value.int() {
                state.weapon_id = Some(wep as u32);
            }
        }
    }
    state
}

#[derive(Clone, Copy, Debug)]
struct Shot {
    tick: u32,
    seed: Option<i32>,
    spread: Option<f32>,
    weapon: WeaponSpreadInfo,
    weapon_id: Option<u32>,
}

impl Shot {
    fn spread_degrees(&self) -> f32 {
        self.spread.filter(|s| *s > 0.0).unwrap_or(self.weapon.default_spread).to_degrees()
    }
}

/// The change of the player's eye angles with one entity update.
#[derive(Clone, Copy, Debug, Default)]
struct AngleUpdate {
    tick: u32,
    /// Sim ticks since the previous update
    sim_delta: i32,
    /// (yaw, pitch) since the previous update, and the same per sim tick
    delta: (f32, f32),
    speed: (f32, f32),
}

impl AngleUpdate {
    /// Sim ticks the speed was computed with, 1 to `MAX_UPDATE_GAP`
    #[inline(always)]
    fn gap(&self) -> f32 {
        self.sim_delta.clamp(1, MAX_UPDATE_GAP as i32) as f32
    }
}

/// The updates of the last ticks in order. Their ticks never decrease. The change of the first one refers
/// to an update that is gone.
#[derive(Default)]
struct Updates {
    // The last update
    sim: i64,
    tick: u32,
    pitch: f32,
    yaw: f32,
    /// Number of the last updates that came exactly one tick after another
    run: u32,
    /// Bit n: the view moved in the n-th update from the end
    moving: u64,
    /// Some update since the last `clear` had an angle that isn't a finite number
    odd: bool,
    items: Vec<AngleUpdate>,
    /// Items in front of this one are gone
    start: usize,
}

/// A view that is slower than this (degrees per sim tick) counts as still. While the view is still, no jump can
/// reach `PULSE_STEP` (an offset grows by at most twice the speed for `MAX_UPDATE_GAP` ticks, in two axes).
const STILL_SPEED: f32 = PULSE_STEP / (2.0 * MAX_UPDATE_GAP as f32 * 1.5);

impl Updates {
    #[inline(always)]
    fn as_slice(&self) -> &[AngleUpdate] {
        self.items.get(self.start..).unwrap_or(&[])
    }

    #[inline]
    fn clear(&mut self) {
        self.items.clear();
        self.start = 0;
        self.run = 0;
        self.odd = false;
    }

    /// Notes an entity update; nothing happens when it changed neither the sim tick nor the angles (demo
    /// ticks can repeat and several updates can arrive in one demo tick).
    #[inline]
    fn push(&mut self, tick: u32, sim: i64, pitch: f32, yaw: f32) {
        let mut update = AngleUpdate { tick, sim_delta: 0, delta: (0.0, 0.0), speed: (0.0, 0.0) };
        if !self.items.is_empty() {
            if self.sim == sim && self.pitch == pitch && self.yaw == yaw {
                return;
            }
            if self.tick > tick || self.sim > sim {
                // Signon frames carry the server tick; demo ticks restart after them.
                self.clear();
            } else {
                update.sim_delta = (sim - self.sim).min(i64::from(i32::MAX)) as i32;
                update.delta = (wrap_degrees(yaw - self.yaw), pitch - self.pitch);
                let gap = update.gap();
                update.speed = if gap == 1.0 { update.delta } else { (update.delta.0 / gap, update.delta.1 / gap) };
            }
        }
        let still = update.speed.0.abs() < STILL_SPEED && update.speed.1.abs() < STILL_SPEED;
        self.moving = self.moving << 1 | u64::from(!still);
        self.odd |= !(update.speed.0 + update.speed.1).is_finite();
        self.run = if self.run > 0 && tick == self.tick.wrapping_add(1) { self.run.saturating_add(1) } else { 1 };
        (self.sim, self.tick, self.pitch, self.yaw) = (sim, tick, pitch, yaw);
        if self.start >= 64 && self.start * 2 >= self.items.len() {
            self.items.drain(..self.start);
            self.start = 0;
        }
        self.items.push(update);
        while self.items[self.start].tick.wrapping_add(HISTORY_TICKS) < tick {
            self.start += 1;
        }
    }

    /// The updates (range of `items`) within `PULSE_WINDOW` ticks of the anchor
    #[inline]
    fn window(&self, anchor: u32) -> (usize, usize) {
        let first = anchor.saturating_sub(PULSE_WINDOW);
        let last = anchor.saturating_add(PULSE_WINDOW);
        let mut end = self.items.len();
        if end == 0 || self.tick < first {
            return (end, end);
        }
        let mut start;
        if self.tick - first + 1 < self.run.min(end as u32) {
            // One update per tick. (The one that starts the run can follow others of the same tick.)
            start = end - 1 - (self.tick - first) as usize;
            end -= self.tick.saturating_sub(last) as usize;
        } else {
            while end > self.start && self.items[end - 1].tick > last {
                end -= 1;
            }
            start = end;
            while start > self.start && self.items[start - 1].tick >= first {
                start -= 1;
            }
        }
        start = start.max(self.start);
        (start, end.max(start))
    }

    /// Whether the view stayed still in the updates `first..end`
    #[inline]
    fn still(&self, first: usize, end: usize) -> bool {
        let from_end = self.items.len() - first;
        if from_end > 64 || first >= end {
            return false;
        }
        let bits = u64::MAX >> (64 - (end - first)) << (self.items.len() - end);
        self.moving & bits == 0
    }
}

/// A temporary offset of the view from the mouse path: jump away, hold, jump back.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pulse {
    tick: u32,
    /// Largest offset (yaw, pitch) in degrees.
    offset: (f32, f32),
    height: f32,
    /// Updates between the jump away and the jump back (1 = a one-update spike).
    updates: usize,
}

/// Middle element (`len / 2`) of the sorted values.
fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f32::total_cmp).1
}

/// `median` of the yaw and of the pitch speeds
fn median_speeds(deltas: &[AngleUpdate], finite: bool) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if finite && deltas.len() <= NETWORK {
        // SAFETY: SSE2 is part of every x86-64 CPU
        return unsafe { median_network(deltas) };
    }
    let _ = finite;
    let mut yaw: Vec<f32> = deltas.iter().map(|d| d.speed.0).collect();
    let mut pitch: Vec<f32> = deltas.iter().map(|d| d.speed.1).collect();
    (median(&mut yaw), median(&mut pitch))
}

/// Updates in a search window (after the first) when there is one per tick
#[cfg(target_arch = "x86_64")]
const NETWORK: usize = 2 * PULSE_WINDOW as usize;

/// Both medians of up to `NETWORK` finite speeds at once, without branches to mispredict: Batcher's odd-even
/// merge sort of 16 values, without the comparisons the middle one doesn't depend on. (0.0 and -0.0 count as
/// equal here; the sign of a zero speed has no influence on a pulse.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn median_network(deltas: &[AngleUpdate]) -> (f32, f32) {
    use std::arch::x86_64::{_mm_cvtss_f32, _mm_max_ps, _mm_min_ps, _mm_set1_ps, _mm_setr_ps, _mm_shuffle_ps};
    const MIDDLE: usize = NETWORK / 2;
    // The median has `n / 2` values below it. Padded with the right number of lower and higher ones it is
    // always the one in the middle.
    let below = MIDDLE.saturating_sub(deltas.len() / 2);
    let mut v = [_mm_set1_ps(f32::INFINITY); NETWORK];
    for slot in &mut v[..below] {
        *slot = _mm_set1_ps(f32::NEG_INFINITY);
    }
    for (slot, d) in v[below..].iter_mut().zip(deltas) {
        *slot = _mm_setr_ps(d.speed.0, d.speed.1, 0.0, 0.0);
    }
    macro_rules! sort {
        ($($a:literal $b:literal)*) => {
            $({
                let (a, b) = (v[$a], v[$b]);
                v[$a] = _mm_min_ps(a, b);
                v[$b] = _mm_max_ps(a, b);
            })*
        };
    }
    sort!(0 1  2 3  4 5  6 7  8 9  10 11  12 13  14 15);
    sort!(0 2  1 3  4 6  5 7  8 10  9 11  12 14  13 15);
    sort!(1 2  5 6  9 10  13 14  0 4  1 5  2 6  3 7);
    sort!(8 12  9 13  10 14  11 15  2 4  3 5  10 12  11 13);
    sort!(1 2  3 4  5 6  9 10  11 12  13 14);
    sort!(0 8  1 9  2 10  3 11  4 12  5 13  6 14  7 15);
    sort!(4 8  5 9  6 10  7 11  6 8  7 9  7 8);
    let middle = v[MIDDLE];
    (_mm_cvtss_f32(middle), _mm_cvtss_f32(_mm_shuffle_ps::<1>(middle, middle)))
}

/// Searches a pulse that starts near `anchor`. None when the window cannot be evaluated (too
/// few updates or fast mouse motion), Some(None) when it can but holds no pulse.
fn find_pulse(updates: &Updates, anchor: u32, min_height: f32) -> Option<Option<Pulse>> {
    let (start, end) = updates.window(anchor);
    if end - start < 4 {
        return None;
    }
    if updates.still(start + 1, end) {
        return Some(None);
    }
    let deltas = &updates.items[start + 1..end];

    // The mouse velocity per sim tick, robust to the pulse itself.
    let (vy, vp) = median_speeds(deltas, !updates.odd);
    // Away from the limit the squares decide, hypot is slow (a NaN goes to the exact test)
    let speed = vy * vy + vp * vp;
    if !(speed < MAX_MOUSE_SPEED * MAX_MOUSE_SPEED * 0.999) && vy.hypot(vp) > MAX_MOUSE_SPEED {
        return None;
    }
    let jerk = |d: &AngleUpdate| {
        let gap = d.gap();
        (d.delta.0 - vy * gap, d.delta.1 - vp * gap)
    };

    let mut best: Option<Pulse> = None;
    for (i, d) in deltas.iter().enumerate() {
        let ti = d.tick;
        if ti.wrapping_add(PULSE_OUT_BEFORE) < anchor {
            continue;
        }
        if ti > anchor.wrapping_add(PULSE_OUT_AFTER) {
            break;
        }
        let (jy, jp) = jerk(d);
        if jy * jy + jp * jp < PULSE_STEP * PULSE_STEP * 0.999 || jy.hypot(jp) < PULSE_STEP {
            continue;
        }
        let (mut sy, mut sp) = (jy, jp);
        let (mut peak, mut peak_h) = ((jy, jp), jy.hypot(jp));
        for (k, d) in deltas.iter().enumerate().skip(i + 1) {
            if d.tick > ti.wrapping_add(PULSE_MAX_TICKS) {
                break;
            }
            let (ky, kp) = jerk(d);
            sy += ky;
            sp += kp;
            let h = sy.hypot(sp);
            if h <= PULSE_RETURN * peak_h && ky.hypot(kp) >= PULSE_STEP {
                if peak_h >= min_height && best.is_none_or(|b| peak_h > b.height) {
                    let mut rest: Vec<f32> = deltas
                        .iter()
                        .enumerate()
                        .filter(|(m, _)| *m < i || *m > k)
                        .map(|(_, d)| {
                            let (y, p) = jerk(d);
                            y.hypot(p)
                        })
                        .collect();
                    let background = median(&mut rest);
                    if peak_h >= PULSE_BACKGROUND_MULT * background {
                        best = Some(Pulse { tick: ti, offset: peak, height: peak_h, updates: k - i });
                    }
                }
                break;
            }
            if h > peak_h {
                peak_h = h;
                peak = (sy, sp);
            }
        }
    }
    Some(best)
}

/// One evaluated shot of a series.
#[derive(Clone, Copy, Debug)]
struct ShotEval {
    tick: u32,
    pulse: Option<Pulse>,
    spread_deg: f32,
    weapon: WeaponSpreadInfo,
    weapon_id: Option<u32>,
}

/// Shots of a player that idle anchors keep clear of.
const RECENT_SHOTS: usize = 32;

#[derive(Default)]
struct PlayerTracker {
    /// SteamID64, 0 until the player was seen alive or firing: the tracker isn't in use before
    sid: u64,
    /// Entity updates of the last ticks while the player was alive, visible and not just spawned.
    updates: Updates,
    /// Ticks of the last bullets of any spread weapon, as a ring (idle anchors keep clear of them).
    recent_shot_ticks: [u32; RECENT_SHOTS],
    recent_shots: usize,
    /// Rapid-fire bullets waiting for the updates after them.
    pending_pulse: VecDeque<Shot>,
    /// Bullets waiting to be paired with their update for the seed correlation.
    pending_seed: VecDeque<Shot>,
    /// The evaluated shots of the current series.
    series: Vec<ShotEval>,
    next_idle_anchor: u32,
    idle_anchors: usize,
    idle_pulses: usize,
    last_seed_shot_tick: Option<u32>,
    seed_shots: usize,
    seed_sums: SeedSums,
}

impl PlayerTracker {
    fn seed_z(&self) -> (f64, &'static str, i32) {
        let mut best = (f64::NEG_INFINITY, "closest_to_average", 0);
        for (model, by_offset) in [("closest_to_average", &self.seed_sums.amalgam), ("first_bullet", &self.seed_sums.first)] {
            for (&offset, sums) in SEED_OFFSETS.iter().zip(by_offset.iter()) {
                let z = (sums[0].correlation_z().1 + sums[1].correlation_z().1) / std::f64::consts::SQRT_2;
                if z > best.0 {
                    best = (z, model, offset);
                }
            }
        }
        best
    }

    fn fired_near(&self, anchor: u32) -> bool {
        let shots = self.recent_shots.min(RECENT_SHOTS);
        self.recent_shot_ticks[..shots].iter().any(|&t| t.abs_diff(anchor) <= IDLE_CLEARANCE_TICKS)
    }

    /// No update is or will be in the windows of the idle anchors that are left: each of them counts for nothing.
    #[inline(always)]
    fn idle_outdated(&self) -> bool {
        self.updates.items.is_empty() || self.updates.tick.saturating_add(PULSE_WINDOW) < self.next_idle_anchor
    }

    /// Passes the idle anchors that are due. Only right when `idle_outdated`.
    fn skip_idle_anchors(&mut self, ticknum: u32) {
        let due = self.next_idle_anchor.wrapping_add(IDLE_WINDOW_TICKS);
        if ticknum >= due {
            let anchors = (ticknum - due) / IDLE_SPACING_TICKS + 1;
            self.next_idle_anchor = self.next_idle_anchor.wrapping_add(anchors.wrapping_mul(IDLE_SPACING_TICKS));
        }
    }

    /// The first tick at which `evaluate` or `evaluate_seeds` has something to do.
    fn next_evaluation(&self) -> u32 {
        if self.next_idle_anchor == 0 {
            // Set by the next evaluation
            return 0;
        }
        // Idle anchors without updates are passed later, all at once
        let mut next = match self.idle_outdated() {
            true => NEVER - 1,
            false => self.next_idle_anchor.wrapping_add(IDLE_WINDOW_TICKS),
        };
        if let Some(shot) = self.pending_pulse.front() {
            next = next.min(shot.tick.wrapping_add(PULSE_WINDOW));
        } else if let Some(last) = self.series.last() {
            next = next.min(last.tick.wrapping_add(SERIES_GAP_TICKS + PULSE_WINDOW).saturating_add(1));
        }
        if let Some(shot) = self.pending_seed.front() {
            next = next.min(shot.tick.wrapping_add(SEED_EVAL_DELAY));
        }
        next
    }

    /// Evaluates the shots and idle anchors whose windows are complete. Returns whether the
    /// current series is finished; after closing it, call it again for the shots of the next series.
    fn evaluate(&mut self, ticknum: u32, min_height: f32) -> bool {
        let mut finished_series = false;
        while let Some(shot) = self.pending_pulse.front().copied() {
            if ticknum < shot.tick.wrapping_add(PULSE_WINDOW) {
                break;
            }
            if self.series.last().is_some_and(|l| shot.tick > l.tick.wrapping_add(SERIES_GAP_TICKS)) {
                // This shot starts the next series; it stays queued until the series is closed.
                finished_series = true;
                break;
            }
            self.pending_pulse.pop_front();
            if let Some(pulse) = find_pulse(&self.updates, shot.tick, min_height) {
                self.series.push(ShotEval {
                    tick: shot.tick,
                    pulse,
                    spread_deg: shot.spread_degrees(),
                    weapon: shot.weapon,
                    weapon_id: shot.weapon_id,
                });
            }
        }
        if !finished_series && self.pending_pulse.is_empty() {
            finished_series = self
                .series
                .last()
                .is_some_and(|l| ticknum > l.tick.wrapping_add(SERIES_GAP_TICKS + PULSE_WINDOW));
        }

        // Idle anchors: the same pulse search where no bullet was fired.
        if self.next_idle_anchor == 0 {
            self.next_idle_anchor = ticknum;
        }
        while ticknum >= self.next_idle_anchor.wrapping_add(IDLE_WINDOW_TICKS) {
            if self.idle_outdated() {
                self.skip_idle_anchors(ticknum);
                break;
            }
            let anchor = self.next_idle_anchor;
            self.next_idle_anchor = anchor.wrapping_add(IDLE_SPACING_TICKS);
            if self.fired_near(anchor) {
                continue;
            }
            if let Some(pulse) = find_pulse(&self.updates, anchor, min_height) {
                self.idle_anchors += 1;
                self.idle_pulses += pulse.is_some() as usize;
            }
        }
        finished_series
    }

    /// Pairs bullets old enough with the update of their tick for the seed correlation.
    fn evaluate_seeds(&mut self, ticknum: u32) {
        while let Some(shot) = self.pending_seed.front().copied() {
            if ticknum < shot.tick.wrapping_add(SEED_EVAL_DELAY) {
                break;
            }
            self.pending_seed.pop_front();
            let gap = self.last_seed_shot_tick.map_or(u32::MAX, |t| shot.tick.saturating_sub(t));
            self.last_seed_shot_tick = Some(shot.tick);
            let perfect_gap = if shot.weapon.bullets > 1 { PERFECT_GAP_MULTI } else { PERFECT_GAP_SINGLE };
            let (Some(seed), Some(_)) = (shot.seed, shot.spread.filter(|s| *s > 0.0)) else { continue };
            if gap > perfect_gap {
                continue;
            }
            // The update of the bullet's tick with the largest excursion (several can share a tick).
            let u = self.updates.as_slice();
            let best = (1..u.len().saturating_sub(1))
                .rev()
                .skip_while(|&i| u[i].tick > shot.tick)
                .take_while(|&i| u[i].tick == shot.tick)
                .filter_map(|i| excursion_at(u, i))
                // Searched backwards: the last of equal ones wins
                .reduce(|best, e| if e.0.hypot(e.1).total_cmp(&best.0.hypot(best.1)).is_gt() { e } else { best });
            let Some((exc_yaw, exc_pitch)) = best else { continue };
            let spread_deg = shot.spread_degrees();
            self.seed_sums.add(exc_yaw, exc_pitch, seed, shot.weapon.bullets, spread_deg);
            self.seed_shots += 1;
        }
    }
}

/// The changes into and out of update `i`, as excursion (yaw, pitch).
fn excursion(u: &[AngleUpdate], i: usize) -> Option<(f32, f32)> {
    let (into, out) = (&u[i], &u[i + 1]);
    if i64::from(into.sim_delta.max(out.sim_delta)) > MAX_UPDATE_GAP {
        return None;
    }
    let (d1, d2) = (into.delta, out.delta);
    Some(((d1.0 - d2.0) / 2.0, (d1.1 - d2.1) / 2.0))
}

/// Excursion across a plateau held for the 2 updates `i` and `i + 1` (jump out, hold, return).
fn plateau_excursion(u: &[AngleUpdate], i: usize) -> Option<(f32, f32)> {
    let (out, hold, back) = (&u[i], &u[i + 1], &u[i + 2]);
    if i64::from(out.sim_delta.max(hold.sim_delta).max(back.sim_delta)) > MAX_UPDATE_GAP {
        return None;
    }
    let (d1, d2, d3) = (out.delta, hold.delta, back.delta);
    let h1 = d1.0.hypot(d1.1);
    let h2 = d2.0.hypot(d2.1);
    let h3 = d3.0.hypot(d3.1);
    if h1 >= 0.5 && h3 >= 0.5 && h2 <= 0.35 * h1.min(h3) && (d1.0 * d3.0 + d1.1 * d3.1) < 0.0 {
        Some(((d1.0 - d3.0) / 2.0, (d1.1 - d3.1) / 2.0))
    } else {
        None
    }
}

/// Excursion at update `i`, upgrading to a 2-update held plateau if one spans `i`.
fn excursion_at(u: &[AngleUpdate], i: usize) -> Option<(f32, f32)> {
    let mut best = excursion(u, i)?;
    let mut best_h = best.0.hypot(best.1);
    if i + 2 < u.len() {
        if let Some(p) = plateau_excursion(u, i) {
            let h = p.0.hypot(p.1);
            if h > best_h {
                best = p;
                best_h = h;
            }
        }
    }
    if i >= 2 {
        if let Some(p) = plateau_excursion(u, i - 1) {
            if p.0.hypot(p.1) > best_h {
                best = p;
            }
        }
    }
    Some(best)
}

/// A series that passed every series test, waiting for the player-level confirmation.
struct Candidate {
    player: u64,
    log10_p: f64,
    seeded: bool,
    detection: Detection,
}

/// The parameters as the algorithm uses them
struct Config {
    min_pulses: usize,
    min_pulse_rate: f32,
    min_pulse_height: f32,
    max_beyond_cone_fraction: f32,
    max_pulse_to_spread: f32,
    max_direction_consistency: f32,
    max_series_p_value: f32,
    min_idle_rate: f32,
    min_seed_shots: usize,
    min_seed_z: f32,
}

impl Config {
    fn new(params: &Parameters) -> Self {
        Config {
            min_pulses: get_parameter_value::<i32>(params, "min_pulses").max(1) as usize,
            min_pulse_rate: get_parameter_value(params, "min_pulse_rate"),
            min_pulse_height: get_parameter_value(params, "min_pulse_height"),
            max_beyond_cone_fraction: get_parameter_value(params, "max_beyond_cone_fraction"),
            max_pulse_to_spread: get_parameter_value(params, "max_pulse_to_spread"),
            max_direction_consistency: get_parameter_value(params, "max_direction_consistency"),
            max_series_p_value: get_parameter_value(params, "max_series_p_value"),
            min_idle_rate: get_parameter_value(params, "min_idle_rate"),
            min_seed_shots: get_parameter_value::<i32>(params, "min_seed_shots").max(4) as usize,
            min_seed_z: get_parameter_value(params, "min_seed_z"),
        }
    }
}

/// `NoSpread::wake` of players without a tracker (those with one have at most `NEVER - 1`)
const NEVER: u32 = u32::MAX;

#[derive(Default)]
pub struct NoSpread {
    params: Parameters,
    /// Read from `params` at first use
    config: Option<Config>,
    trackers: PerPlayer<PlayerTracker>,
    /// `PlayerTracker::next_evaluation` by pid: most ticks no tracker has anything to evaluate
    wake: Vec<u32>,
    fire_bullets: ClassMap<bool>,
    last_tick: u32,
    candidates: Vec<Candidate>,
}

impl NoSpread {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_pulses".to_string(), Parameter::Int(3)),
                ("min_pulse_rate".to_string(), Parameter::Float(0.1)),
                ("min_pulse_height".to_string(), Parameter::Float(0.7)),
                // Silent-aim shape: flicks beyond the spread cone, large offsets, one direction.
                ("max_beyond_cone_fraction".to_string(), Parameter::Float(0.2)),
                ("max_pulse_to_spread".to_string(), Parameter::Float(0.9)),
                ("max_direction_consistency".to_string(), Parameter::Float(0.7)),
                ("max_series_p_value".to_string(), Parameter::Float(1e-5)),
                // The product of a player's series p-values (single weak series are legit noise).
                ("max_player_p_value".to_string(), Parameter::Float(1e-7)),
                ("min_idle_rate".to_string(), Parameter::Float(0.005)),
                ("min_seed_shots".to_string(), Parameter::Int(20)),
                ("min_seed_z".to_string(), Parameter::Float(6.0)),
            ]),
            ..Default::default()
        }
    }

    fn wake_at(&mut self, pid: u16, tick: u32) {
        let index = usize::from(pid);
        if self.wake.len() <= index {
            self.wake.resize(index + 1, NEVER);
        }
        self.wake[index] = self.wake[index].min(tick).min(NEVER - 1);
    }
}

/// Evaluates the finished series of a player: one detection per nospread series.
fn close_series(tracker: &mut PlayerTracker, config: &Config) -> Option<Candidate> {
    let series = std::mem::take(&mut tracker.series);
    let (n, k) = (series.len(), series.iter().filter(|s| s.pulse.is_some()).count());
    if k < config.min_pulses || (k as f32) < config.min_pulse_rate * n as f32 {
        return None;
    }
    let pulses: Vec<(&ShotEval, Pulse)> = series.iter().filter_map(|s| s.pulse.map(|p| (s, p))).collect();
    // Nospread offsets stay inside the spread cone; larger flicks are silent aim.
    let beyond = pulses
        .iter()
        .filter(|(s, p)| p.offset.0.abs().max(p.offset.1.abs()) > s.spread_deg + 0.5)
        .count();
    if beyond as f32 > config.max_beyond_cone_fraction * k as f32 {
        return None;
    }
    // Shape: silent-aim flicks are one-update spikes in one direction (towards the target),
    // nospread offsets scatter around the crosshair.
    let spikes = pulses.iter().filter(|(_, p)| p.updates == 1).count();
    let (ux, uy) = pulses.iter().fold((0.0f32, 0.0f32), |acc, (_, p)| {
        (acc.0 + p.offset.0 / p.height, acc.1 + p.offset.1 / p.height)
    });
    let resultant = ux.hypot(uy) / k as f32;
    let mut ratios: Vec<f32> = pulses.iter().map(|(s, p)| p.height / s.spread_deg.max(0.1)).collect();
    ratios.sort_by(f32::total_cmp);
    if ratios[k / 2] > config.max_pulse_to_spread || resultant > config.max_direction_consistency {
        return None;
    }
    let idle_rate = if tracker.idle_anchors > 0 {
        tracker.idle_pulses as f64 / tracker.idle_anchors as f64
    } else {
        0.0
    };
    let p = binomial_sf(k, n, idle_rate.max(config.min_idle_rate as f64));
    let (seed_z, model, seed_offset) = tracker.seed_z();
    let seeded = tracker.seed_shots >= config.min_seed_shots && seed_z >= config.min_seed_z as f64;
    if p > config.max_series_p_value as f64 && !seeded {
        return None;
    }
    let mut heights: Vec<f32> = pulses.iter().map(|(_, p)| p.height).collect();
    heights.sort_by(f32::total_cmp);
    let mut weapons: Vec<(&'static str, Option<u32>)> = series.iter().map(|s| (s.weapon.name, s.weapon_id)).collect();
    weapons.sort();
    let weapon = weapons
        .chunk_by(|a, b| a == b)
        .max_by_key(|c| c.len())
        .map(|c| c[0])
        .unwrap_or(("", None));
    let log10_p = p.max(1e-300).log10();
    let detection = Detection {
        tick: pulses[0].1.tick,
        algorithm: "fidoo/nospread".to_string(),
        player: tracker.sid,
        data: json!({
            "type": "NospreadSeries",
            "weapon_id": weapon.1,
            "weapon_name": weapon.0,
            "series_start": series[0].tick,
            "series_end": series[n - 1].tick,
            "shots": n,
            "pulses": k,
            "beyond_cone": beyond,
            "one_update_pulses": spikes,
            "direction_consistency": (resultant as f64 * 100.0).round() / 100.0,
            "median_pulse_to_spread": (ratios[k / 2] as f64 * 100.0).round() / 100.0,
            "median_pulse_degrees": (heights[k / 2] as f64 * 100.0).round() / 100.0,
            "idle_pulses": tracker.idle_pulses,
            "idle_anchors": tracker.idle_anchors,
            "log10_p_value": (log10_p * 10.0).round() / 10.0,
            "seed_z_score": if tracker.seed_shots >= 4 { Some((seed_z * 10.0).round() / 10.0) } else { None },
            "seed_model": model,
            "seed_offset": if tracker.seed_shots >= 4 { Some(seed_offset) } else { None },
        }),
    };
    Some(Candidate { player: tracker.sid, log10_p, seeded, detection })
}

fn is_fire_bullets(class: &str) -> bool {
    class == "CTEFireBullets"
}

impl<'a> CheatAlgorithm<'a> for NoSpread {
    fn algorithm_name(&self) -> &str {
        "fidoo/nospread"
    }

    fn tooltip(&self) -> &'static str {
        "Detects No-Spread cheats on rapid-fire hitscan weapons (one detection per series of jitters)."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.config = None;
        Some(&mut self.params)
    }

    fn excluded_from_sliding_window(&self) -> bool {
        // One detection per series of nospread jitters, already aggregated over the series.
        true
    }

    fn needs_whole_demo(&self) -> bool {
        // The idle pulse baseline and the seed correlation aggregate the player's whole demo.
        true
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::TempEntities])
    }

    fn on_message(&mut self, message: &tf_demo_parser::demo::message::Message, _: &CheatAnalyserState, _: &ParserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        Ok(Vec::new())
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        // All props: an event without any has to be told from one without the props read here
        Some(vec![PropInterest { class: is_fire_bullets, props: &[PropPattern::Any] }])
    }

    fn on_temp_entities(&mut self, frame: &TempFrame, state: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        self.fire_bullets.sync(frame.tables, is_fire_bullets);
        // Source delta-encodes consecutive TempEntities of the same class against the previous
        // event (and the first event of a class against an all-zero baseline).
        let mut prev_fb: Option<FireBulletsState> = None;
        for event in frame.events {
            if !self.fire_bullets.get(event.class) {
                prev_fb = None;
                continue;
            }
            let props = frame.props(event);
            if prev_fb.is_none() && props.is_empty() {
                continue;
            }
            let fb = decode_fire_bullets_props(prev_fb, props);
            prev_fb = Some(fb);

            let Some(pid) = resolve_player(fb.player, state) else { continue };
            let sid = state.fast.sid(pid);
            let weapon_name = if fb.weapon_id.is_none() {
                state
                    .fast
                    .player_index(EntityId::from(fb.player.wrapping_add(1)))
                    .and_then(|index| state.fast.players.get(index))
                    .map_or("", |fast| state.weapon_name(fast))
            } else {
                ""
            };
            // Shots from weapons without spread (e.g. sniper rifles) are not evaluated.
            let Some(weapon) = get_weapon_spread_info(fb.weapon_id, weapon_name) else { continue };
            // A connection without a SteamID never has angle updates
            if sid == 0 {
                continue;
            }
            let shot = Shot {
                tick: tick.into(),
                seed: Some(fb.seed),
                spread: (fb.spread > 0.0).then_some(fb.spread),
                weapon,
                weapon_id: fb.weapon_id,
            };
            let tracker = self.trackers.entry(pid);
            let wake = if tracker.sid == 0 { 0 } else { shot.tick.wrapping_add(PULSE_WINDOW.min(SEED_EVAL_DELAY)) };
            tracker.sid = sid;
            tracker.recent_shot_ticks[tracker.recent_shots % RECENT_SHOTS] = shot.tick;
            tracker.recent_shots += 1;
            if weapon.rapid {
                tracker.pending_pulse.push_back(shot);
            }
            tracker.pending_seed.push_back(shot);
            self.wake_at(pid, wake);
        }
        Ok(Vec::new())
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        let ticknum = u32::from(state.tick);

        if ticknum < self.last_tick {
            // The ticks restart after the signon frames. Passing idle anchors all at once only works while
            // the ticks increase.
            for (_, tracker) in self.trackers.iter_mut() {
                if tracker.next_idle_anchor != 0 && tracker.idle_outdated() {
                    tracker.skip_idle_anchors(self.last_tick);
                }
            }
        }
        self.last_tick = ticknum;

        for (player, fast) in state.fast_players() {
            let pid = fast.pid;
            if !player.in_pvs || player.state != PlayerState::Alive || pid == NO_PID {
                continue;
            }
            let guard = &state.fast.guard;
            let ticks_since_event = guard.teleported(pid, ticknum).min(guard.spawned(pid, ticknum));

            let tracker = self.trackers.entry(pid);
            if self.wake.get(usize::from(pid)).is_none_or(|&wake| wake == NEVER) {
                tracker.sid = fast.sid;
                self.wake_at(pid, 0);
            }
            if ticks_since_event < 60 {
                if ticks_since_event == 0 {
                    self.candidates.retain(|c| {
                        c.player != fast.sid || ticknum.saturating_sub(c.detection.tick) > 60
                    });
                }
                // Angles around a spawn or teleport are never evaluated.
                self.trackers.entry(pid).updates.clear();
            } else {
                let sim = state.fast_sim_tick(player, fast);
                let tracker = self.trackers.entry(pid);
                // Not before the first evaluation, which sets the first idle anchor
                let outdated = tracker.next_idle_anchor != 0 && tracker.idle_outdated();
                if outdated {
                    tracker.skip_idle_anchors(ticknum);
                }
                tracker.updates.push(ticknum, sim, player.pitch_angle, player.view_angle);
                if outdated {
                    let due = tracker.next_idle_anchor.wrapping_add(IDLE_WINDOW_TICKS);
                    self.wake_at(pid, due);
                }
            }
        }

        for index in 0..self.wake.len() {
            if self.wake[index] > ticknum {
                continue;
            }
            let config = self.config.get_or_insert_with(|| Config::new(&self.params));
            let tracker = self.trackers.entry(index as u16);
            while tracker.evaluate(ticknum, config.min_pulse_height) {
                self.candidates.extend(close_series(tracker, config));
            }
            tracker.evaluate_seeds(ticknum);
            self.wake[index] = tracker.next_evaluation().min(NEVER - 1);
        }
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let config = self.config.get_or_insert_with(|| Config::new(&self.params));
        for (_, tracker) in self.trackers.iter_mut() {
            self.candidates.extend(close_series(tracker, config));
        }
        // Detections are held until the end because a respawn/teleport retracts the ones just
        // before it, and a player's series are only reported when they confirm each other.
        let max_player_p: f32 = get_parameter_value(&self.params, "max_player_p_value");
        let mut pooled: FxHashMap<u64, (f64, bool)> = FxHashMap::default();
        for c in &self.candidates {
            let e = pooled.entry(c.player).or_insert((0.0, false));
            e.0 += c.log10_p;
            e.1 |= c.seeded;
        }
        let threshold = (max_player_p as f64).max(1e-300).log10();
        let mut detections: Vec<Detection> = std::mem::take(&mut self.candidates)
            .into_iter()
            .filter_map(|mut c| {
                let (log10_p, seeded) = pooled[&c.player];
                if log10_p > threshold && !seeded {
                    return None;
                }
                c.detection.data["player_log10_p_value"] = json!((log10_p * 10.0).round() / 10.0);
                Some(c.detection)
            })
            .collect();
        detections.sort_by_key(|d| (d.tick, d.player));
        Ok(detections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_finish_pools_a_players_series() {
        let candidate = |player, log10_p, tick| Candidate {
            player,
            log10_p,
            seeded: false,
            detection: Detection {
                tick,
                algorithm: "fidoo/nospread".to_string(),
                player,
                data: json!({"type": "NospreadSeries"}),
            },
        };
        let mut algo = NoSpread::new();
        // Player 1: two weak series confirm each other (1e-5 * 1e-4 <= 1e-7).
        algo.candidates.push(candidate(1, -5.0, 100));
        algo.candidates.push(candidate(1, -4.0, 900));
        // Player 2: one weak series alone is not reported.
        algo.candidates.push(candidate(2, -5.5, 200));
        // Player 3: one strong series.
        algo.candidates.push(candidate(3, -12.0, 300));

        let finished = algo.finish().unwrap();
        let players: Vec<u64> = finished.iter().map(|d| d.player).collect();
        assert_eq!(players, vec![1, 3, 1]);
        assert_eq!(finished[0].data["player_log10_p_value"], json!(-9.0));
    }

    #[test]
    fn test_weapon_id_decides_spread_family() {
        // TF_WEAPON_SCATTERGUN (16) is not an SMG; TF_WEAPON_SMG is 19.
        assert_eq!(get_weapon_spread_info(Some(16), "SMG").map(|w| w.name), Some("Scattergun"));
        assert_eq!(get_weapon_spread_info(Some(19), "").map(|w| w.name), Some("SMG"));
        // Frontier Justice (TF_WEAPON_SENTRY_REVENGE) is a shotgun.
        assert_eq!(get_weapon_spread_info(Some(69), "").map(|w| w.name), Some("Shotgun"));
        assert_eq!(get_weapon_spread_info(Some(18), "").map(|w| w.bullets), Some(4));
        // Sniper rifles have no spread, whatever the held weapon name says.
        assert!(get_weapon_spread_info(Some(17), "SMG").is_none());
        assert!(get_weapon_spread_info(Some(22), "").is_none());
        assert_eq!(get_weapon_spread_info(None, "The Brass Beast").map(|w| w.name), Some("Minigun"));
    }

    #[test]
    fn test_spread_uses_low_seed_byte() {
        assert_eq!(bullet_spread(42), bullet_spread(42 + 256));
        let (x, y) = bullet_spread(42);
        assert!(x.abs() <= 1.0 && y.abs() <= 1.0);
    }

    #[test]
    fn test_amalgam_pellet_is_closest_to_average() {
        // One bullet: the first pellet. Several: one of the pellets, nearest their mean.
        assert_eq!(amalgam_corrected_spread(7, 1), bullet_spread(7));
        let chosen = amalgam_corrected_spread(7, 4);
        assert!((0..4).any(|i| bullet_spread(7 + i) == chosen));
    }

    #[test]
    fn test_binomial_sf() {
        assert_eq!(binomial_sf(0, 10, 0.1), 1.0);
        assert!((binomial_sf(1, 1, 0.3) - 0.3).abs() < 1e-12);
        // P(X >= 2), n = 3, p = 0.5: (3 + 1) / 8
        assert!((binomial_sf(2, 3, 0.5) - 0.5).abs() < 1e-12);
        assert!(binomial_sf(20, 40, 0.01) < 1e-20);
    }

    #[test]
    fn test_only_rapid_fire_weapons_count_reversals() {
        for id in [18, 19, 103, 41, 42, 75] {
            assert!(get_weapon_spread_info(Some(id), "").unwrap().rapid, "{id}");
        }
        for id in [16, 12, 43, 71, 69] {
            assert!(!get_weapon_spread_info(Some(id), "").unwrap().rapid, "{id}");
        }
    }

    fn updates(path: &[(u32, f32, f32)]) -> Updates {
        let mut updates = Updates::default();
        for &(tick, pitch, yaw) in path {
            updates.push(tick, tick as i64, pitch, yaw);
        }
        updates
    }

    #[test]
    fn test_pulse_is_a_held_offset_off_the_mouse_path() {
        // Mouse turning 0.35 deg/tick in yaw; at the shot (tick 10) pitch jumps +1.41 for two
        // updates and comes back: a nospread pulse.
        let mut path: Vec<(u32, f32, f32)> = (0..20).map(|t| (t, 5.0, t as f32 * 0.35)).collect();
        path[9].1 += 1.41;
        path[10].1 += 1.41;
        let pulse = find_pulse(&updates(&path), 10, 0.7).unwrap().unwrap();
        assert_eq!(pulse.tick, 9);
        assert!((pulse.height - 1.41).abs() < 0.05);
        assert_eq!(pulse.updates, 2);
        // No offset: evaluable, no pulse.
        let calm: Vec<(u32, f32, f32)> = (0..20).map(|t| (t, 5.0, t as f32 * 0.35)).collect();
        assert_eq!(find_pulse(&updates(&calm), 10, 0.7), Some(None));
        // A single pitch quantum that never returns is not a pulse.
        let mut step = calm.clone();
        for p in step.iter_mut().skip(9) {
            p.1 += 0.71;
        }
        assert_eq!(find_pulse(&updates(&step), 10, 0.7), Some(None));
    }

    /// The window is the same as with a plain search, whether updates share ticks or ticks are missing.
    #[test]
    fn test_window_matches_plain_search() {
        let mut seed = 7u32;
        let mut updates = Updates::default();
        let mut tick = 1000;
        for sim in 0..20_000i64 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // Mostly one update per tick
            let repeated = (seed >> 20) % 40;
            tick += if repeated == 0 { 0 } else if repeated == 1 { 3 } else { 1 };
            updates.push(tick, sim, 0.0, ((seed >> 16) % 2) as f32);
            for anchor in tick - 30..tick + 12 {
                let (start, end) = updates.window(anchor);
                let inside = |i: usize| {
                    let t = updates.items[i].tick;
                    i >= updates.start && t + PULSE_WINDOW >= anchor && t <= anchor + PULSE_WINDOW
                };
                assert_eq!(end - start, (0..updates.items.len()).filter(|&i| inside(i)).count());
                assert!((start..end).all(inside));
                if end > start + 1 {
                    let still = updates.items[start + 1..end].iter().all(|u| u.speed == (0.0, 0.0));
                    assert_eq!(updates.still(start + 1, end), still);
                }
            }
        }
    }

    #[test]
    fn test_fast_turns_are_not_evaluated() {
        let fast: Vec<(u32, f32, f32)> = (0..20).map(|t| (t, 5.0, t as f32 * 4.0)).collect();
        assert_eq!(find_pulse(&updates(&fast), 10, 0.7), None);
    }

    #[test]
    fn test_seed_correlation_is_positive_for_compensation() {
        // Excursion = predicted compensation (+x yaw, +y pitch) plus noise: positive z.
        let mut sums = CorrSums::default();
        for (i, p) in (0..60).map(|s| bullet_spread(s * 3)).enumerate() {
            sums.add(p.0 + 0.1 * ((i % 5) as f32 - 2.0), p.0, 1.0);
        }
        let (r, z) = sums.correlation_z();
        assert!(r > 0.8 && z > 6.0);
        // Removing the samples again leaves an empty correlation.
        let mut removed = sums;
        for (i, p) in (0..60).map(|s| bullet_spread(s * 3)).enumerate() {
            removed.add(p.0 + 0.1 * ((i % 5) as f32 - 2.0), p.0, -1.0);
        }
        assert_eq!(removed.correlation_z(), (0.0, 0.0));
    }

    #[test]
    fn test_seed_offsets_detect_shifted_sync_and_prefer_zero_on_tie() {
        let mut tracker_exact = PlayerTracker::default();
        let mut tracker_plus1 = PlayerTracker::default();
        let mut tracker_minus2 = PlayerTracker::default();
        let spread_deg = 4.5f32;
        for i in 0..40 {
            let s = (i * 5) as i32;
            let exact = amalgam_corrected_spread(s, 4);
            tracker_exact.seed_sums.add(exact.0 * spread_deg, exact.1 * spread_deg, s, 4, spread_deg);
            let p1 = amalgam_corrected_spread(s + 1, 4);
            tracker_plus1.seed_sums.add(p1.0 * spread_deg, p1.1 * spread_deg, s, 4, spread_deg);
            let m2 = amalgam_corrected_spread(s - 2, 4);
            tracker_minus2.seed_sums.add(m2.0 * spread_deg, m2.1 * spread_deg, s, 4, spread_deg);
        }
        let (z0, model0, off0) = tracker_exact.seed_z();
        assert!(z0 > 6.0 && model0 == "closest_to_average" && off0 == 0);
        let (z1, _, off1) = tracker_plus1.seed_z();
        assert!(z1 > 6.0 && off1 == 1);
        let (z2, _, off2) = tracker_minus2.seed_z();
        assert!(z2 > 6.0 && off2 == -2);
    }

    #[test]
    fn test_excursion_at_handles_two_update_plateau_and_ignores_step() {
        // Held 2-update plateau at ticks 2 and 3 (+2.0 deg yaw, -1.4 deg pitch).
        let u = updates(&[
            (0, 0.0, 0.0),
            (1, 0.0, 0.0),
            (2, -1.4, 2.0),
            (3, -1.4, 2.0),
            (4, 0.0, 0.0),
            (5, 0.0, 0.0),
        ]);
        let fwd = excursion_at(u.as_slice(), 2).unwrap();
        let bwd = excursion_at(u.as_slice(), 3).unwrap();
        assert!((fwd.0 - 2.0).abs() < 1e-4 && (fwd.1 + 1.4).abs() < 1e-4);
        assert!((bwd.0 - 2.0).abs() < 1e-4 && (bwd.1 + 1.4).abs() < 1e-4);

        // Non-returning step must not be upgraded to a plateau.
        let step = updates(&[
            (0, 0.0, 0.0),
            (1, 0.0, 0.0),
            (2, 0.0, 2.0),
            (3, 0.0, 2.0),
            (4, 0.0, 2.0),
        ]);
        let e = excursion_at(step.as_slice(), 2).unwrap();
        assert!((e.0 - 1.0).abs() < 1e-4 && e.1.abs() < 1e-4);
    }

    #[test]
    fn test_decode_fire_bullets_props_carries_delta_fields() {
        use crate::fast::PropValue;
        let p = |name: &'static str, value: PropValue| Prop {
            identifier: SendPropIdentifier::new("DT_TEFireBullets", name),
            value,
            key: 0,
            index: 0,
        };
        // First event omits m_iSeed (0) and m_iPlayer (0) against the zero baseline.
        let first = decode_fire_bullets_props(
            None,
            &[
                p("m_flSpread", PropValue::Float(0.078)),
                p("m_iWeaponID", PropValue::Int(18)),
            ],
        );
        assert_eq!(first.player, 0);
        assert_eq!(first.seed, 0);
        assert!((first.spread - 0.078).abs() < 1e-6);
        assert_eq!(first.weapon_id, Some(18));

        // Second event in same message only updates player, omitting identical seed/spread/weapon.
        let second = decode_fire_bullets_props(
            Some(first),
            &[p("m_iPlayer", PropValue::Int(3))],
        );
        assert_eq!(second.player, 3);
        assert_eq!(second.seed, 0);
        assert!((second.spread - 0.078).abs() < 1e-6);
        assert_eq!(second.weapon_id, Some(18));
    }

    /// The medians are the same as with sorting, for every window size.
    #[test]
    fn test_median_speeds_match_sorting() {
        let mut seed = 1u32;
        for round in 0..20_000 {
            let n = 1 + round % 20;
            let mut random = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 16) % 15) as f32 * 0.35 - 2.1
            };
            let deltas: Vec<AngleUpdate> = (0..n)
                .map(|_| AngleUpdate { speed: (random(), random()), ..AngleUpdate::default() })
                .collect();
            let sorted = |value: fn(&AngleUpdate) -> f32| {
                let mut values: Vec<f32> = deltas.iter().map(value).collect();
                values.sort_by(f32::total_cmp);
                values[n / 2]
            };
            assert_eq!(median_speeds(&deltas, true), (sorted(|d| d.speed.0), sorted(|d| d.speed.1)));
        }
    }
}
