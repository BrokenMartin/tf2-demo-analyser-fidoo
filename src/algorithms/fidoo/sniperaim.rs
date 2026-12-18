//! Low FOV sniper aimbot detection. See docs/sniperaim.md.
//!
//! A low FOV aimbot moves the crosshair a few degrees onto the head in the very usercmd that fires,
//! after the player's own (slow, imprecise) aim brought the target into its FOV. Spectated players'
//! eye angles are too coarse for this (0.35° yaw / 0.7° pitch), but a scoped sniper's `CSniperDot`
//! sits at the end of the server-side aim trace with 1/32 unit precision, so `dot - eye` gives the
//! exact aim of every server update.
//!
//! Usercmds often reach the server in pairs, so the aim is compared per *update* (a change of the
//! dot), not per tick. A rifle hit is flagged when the update on the shot tick moves the aim by
//! several head radii and by several times the largest of the player's preceding updates, and then
//! either
//! - stays there and the shot is a headshot (`snap`: plain / smooth aimbot), or
//! - returns to where the player was aiming right after the shot (`silent_snap`: silent aimbot,
//!   which no mouse movement can produce).
//! The coarse eye angles must agree with the dot, which rules out dot artifacts.

use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::Error;
use serde_json::json;
use steamid_ng::SteamID;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::packetentities::{EntityId, UpdateType};
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::parser::analyser::Class;
use tf_demo_parser::demo::sendprop::SendPropIdentifier;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::entities::MAX_ENTITIES;
use crate::fast::{ClassMap, Frame, PropCodes, PropInterest, PropPattern, TempFrame};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};

/// Ticks of aim history kept before a shot.
const PRE_TICKS: i32 = 24;
/// Ticks of aim history used after a shot.
const POST_TICKS: i32 = 6;
/// Hurt events this many ticks after the bullet still belong to it. Game events travel in the
/// reliable stream and often reach the demo 1–6 ticks after the bullet's temp entity.
const HURT_DELAY_TICKS: u32 = 10;
/// Shots are evaluated this many ticks after being fired, so the post-shot aim and hurt event exist.
const EVAL_DELAY: u32 = if HURT_DELAY_TICKS > POST_TICKS as u32 { HURT_DELAY_TICKS } else { POST_TICKS as u32 };
const HISTORY_TICKS: usize = PRE_TICKS as usize + EVAL_DELAY as usize + 4;
/// Preceding updates must lie within this many ticks before the snap.
const PRIOR_WINDOW: i32 = 16;
/// Number of preceding updates the snap is compared with.
const PRIOR_UPDATES: usize = 6;
/// Without preceding updates, the pre-snap aim must have rested this many ticks.
const MIN_REST_TICKS: i32 = 3;
/// A dot that has not moved while its owner's eye angles turned by more than this (degrees, two
/// quantization steps) or its owner walked `FROZEN_DOT_MOVE` units is frozen.
const FROZEN_DOT_YAW: f32 = 0.75;
const FROZEN_DOT_PITCH: f32 = 1.0;
const FROZEN_DOT_MOVE: f32 = 16.0;
/// Aim changes smaller than this (degrees) are the same update.
const SAME_AIM_EPSILON: f32 = 0.002;
/// Dot samples closer than this to the eye are unusable (eye height errors dominate).
const MIN_SAMPLE_DISTANCE: f32 = 64.0;
const MAX_HEAD_DISTANCE: f32 = 8192.0;
const HEAD_RADIUS: f32 = 6.0;
/// The eye angles may differ from the dot snap by this much plus `EYE_TOLERANCE_RATIO` of it (they
/// are quantized to 0.35° yaw / 0.7° pitch).
const EYE_TOLERANCE: f32 = 0.6;
const EYE_TOLERANCE_RATIO: f32 = 0.35;
/// Eye angle quantization steps (degrees) and the tolerance for "the same value".
const EYE_YAW_STEP: f32 = 0.36;
const EYE_PITCH_STEP: f32 = 0.72;
const EYE_SAME: f32 = 0.05;
/// Eye-only silent snaps: rest window before the shot, and the largest gap to the samples around it.
const EYE_REST_TICKS: i32 = 6;
const EYE_MAX_GAP: u32 = 3;
/// A snap that has neither returned nor moved on by this tick is treated as held.
const HOLD_TICKS: i32 = 2;
/// Updates smaller than this fraction of a snap have no meaningful direction.
const DIRECTION_MIN_MOVE: f32 = 0.1;
/// TF_DMG_CUSTOM_HEADSHOT, TF_DMG_CUSTOM_HEADSHOT_DECAPITATION
const HEADSHOT_CUSTOMS: [u16; 2] = [1, 51];
/// The Sydney Sleeper has no headshot damage type, but its scoped headshots always mini-crit
/// ("Nature's Call"). Conditions that mini-crit any hit: victim TF_COND_URINE,
/// TF_COND_MARKEDFORDEATH(_SILENT); attacker TF_COND_OFFENSEBUFF, TF_COND_ENERGY_BUFF,
/// TF_COND_MINICRITBOOSTED_ON_KILL.
const SYDNEY_SLEEPER: &str = "Sydney Sleeper";
const VICTIM_MINI_CRIT_CONDS: [u32; 3] = [24, 30, 48];
const ATTACKER_MINI_CRIT_CONDS: [u32; 3] = [16, 19, 78];

fn has_cond(p: &Player, cond: u32) -> bool {
    let bits = match cond / 32 {
        0 => p.cond,
        1 => p.cond_ex,
        2 => p.cond_ex2,
        3 => p.cond_ex3,
        _ => return false,
    };
    bits & (1 << (cond % 32)) != 0
}

const DOT_PROPS: &[PropPattern] = &[PropPattern::id("DT_BaseEntity", "m_vecOrigin"), PropPattern::id("DT_BaseEntity", "m_hOwnerEntity")];
const BULLETS_PROPS: &[PropPattern] =
    &[PropPattern::Id(BULLETS_PLAYER), PropPattern::Id(BULLETS_WEAPON), PropPattern::Id(BULLETS_ORIGIN)];
const BLOOD_PROPS: &[PropPattern] =
    &[PropPattern::Id(BLOOD_X), PropPattern::Id(BLOOD_Y), PropPattern::Id(BLOOD_Z), PropPattern::Id(BLOOD_ENT)];
const BULLETS_PLAYER: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_iPlayer");
const BULLETS_WEAPON: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_iWeaponID");
const BULLETS_ORIGIN: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_vecOrigin");
const BLOOD_X: SendPropIdentifier = SendPropIdentifier::new("DT_TETFBlood", "m_vecOrigin[0]");
const BLOOD_Y: SendPropIdentifier = SendPropIdentifier::new("DT_TETFBlood", "m_vecOrigin[1]");
const BLOOD_Z: SendPropIdentifier = SendPropIdentifier::new("DT_TETFBlood", "m_vecOrigin[2]");
const BLOOD_ENT: SendPropIdentifier = SendPropIdentifier::new("DT_TETFBlood", "entindex");

/// Head centre relative to the origin, fitted on 7000 server-confirmed headshots (see docs/sniperaim.md):
/// forward, forward per pitch / 90, left, up, up per pitch / 90, forward per forward speed / 300 HU/s,
/// left per left speed / 300 HU/s. Index: class, then standing / ducked. The head sits up to 10 HU in
/// front of the origin, and further when the player looks down.
const HEAD_MODEL: [[[f32; 7]; 2]; 9] = [
    [[10.1, -2.2, 0.6, 65.9, -5.8, 2.4, 3.2], [6.5, 18.9, 1.4, 56.7, -10.5, 4.6, -0.2]], // Scout
    [[9.5, -0.7, -0.7, 70.4, -7.4, 2.8, 0.6], [8.9, 8.9, -2.7, 66.3, 11.4, -2.2, 3.8]],  // Soldier
    [[8.7, 12.2, -2.4, 67.0, -7.8, 1.6, -0.1], [14.4, 19.3, -5.9, 57.5, 3.0, -14.6, -3.6]], // Pyro
    [[8.9, 7.8, -2.5, 70.7, -8.5, -2.0, 2.1], [12.7, -5.5, -4.9, 63.7, 13.2, 5.1, 3.5]], // Demoman
    [[3.6, 3.4, 1.6, 74.4, -2.6, 0.4, 4.4], [-0.9, -2.4, -1.2, 67.1, 16.7, 0.6, 0.3]],   // Heavy
    [[9.2, 12.1, -3.1, 65.6, -7.4, 0.0, 1.7], [11.7, 2.4, -2.5, 54.1, -7.3, -8.8, 12.1]], // Engineer
    [[4.9, -3.7, -1.0, 74.2, -4.1, 1.5, 2.2], [7.0, 0.0, -2.0, 60.0, 0.0, 0.0, 0.0]],    // Medic
    [[2.1, -4.2, -1.6, 74.3, -4.3, 6.0, 2.2], [3.0, -11.0, -3.9, 72.0, -3.4, 5.7, 9.8]], // Sniper
    [[7.4, 5.2, 0.1, 72.8, -3.3, 0.2, 2.7], [10.1, 2.8, -1.2, 68.1, 6.5, -6.0, 5.6]],    // Spy
];
/// Simulation records kept per player, enough for the largest rewind plus the evaluation delay.
const HEAD_RECORDS: usize = 90;
/// Records further apart than this (ticks) are not interpolated over: the player left the PVS or respawned.
const MAX_RECORD_GAP: f32 = 8.0;
/// A sniper dot within this many head radii (plus a small constant, degrees) of the fired aim shows the
/// fired aim. Otherwise it is stale: dots can stop updating in the demo.
const DOT_SHOWS_FIRED_RADII: f32 = 0.15;
const DOT_SHOWS_FIRED_DEGREES: f32 = 0.02;
/// Largest ticks from the shot to the update before / after it in a flick.
const FLICK_MAX_GAP: i32 = 3;
/// Rewinds tried for a head match on misses, whole ticks.
const MISS_MAX_REWIND: i32 = 30;
#[derive(Clone, Copy, Debug)]
struct Snap {
    tick: u32,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    ducking: bool,
}

/// A `CSniperDot`. A player can own several: a dot whose updates stopped reaching the demo stays
/// frozen where it was, so the owner's aim comes from the most recently moved / created one, and a
/// dot that stays put while its owner turns or walks is ignored.
#[derive(Clone, Copy, Debug, Default)]
struct Dot {
    owner: u32,
    pos: [f32; 3],
    entered: u32,
    moved: u32,
    /// Owner's eye angles and origin when the dot last moved.
    owner_view: Option<(f32, f32, [f32; 3])>,
    frozen: bool,
}

#[derive(Clone, Copy, Debug)]
struct Shot {
    tick: u32,
    ent: u32,
    weapon_id: i64,
    /// The shoot position sent with the bullet, whole units. The player's own origin can be stale.
    origin: Option<[f32; 3]>,
}

/// One simulation step of a player, like the server's lag compensation records.
#[derive(Clone, Copy, Debug)]
struct HeadRecord {
    sim: i64,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    ducking: bool,
    class: Class,
}

/// The aim around a shot relative to the fired aim (from the hit point when there is one), head radii.
#[derive(Clone, Copy, Debug)]
struct Flick {
    /// Distance of the fired aim from the segment between the updates before and after it.
    impulse: f32,
    /// Size of the jump into the fired aim and of the way back.
    jump: f32,
    back: f32,
    /// Cosine between the jump and the way back, -1 = straight back.
    turn: f32,
    /// Largest of the last 3 updates before the jump.
    prior: f32,
    prior_updates: usize,
    /// Ticks the aim stayed where it was before the jump.
    rest_ticks: i32,
    /// Jump in degrees and the distance of the fired aim.
    jump_degrees: f32,
    distance: f32,
    /// Cosine between the jump and the last update before it (1 = the jump carries on the preceding
    /// motion), and between the jump and the way on after the shot (1 = follow-through).
    pre_cos: f32,
    post_cos: f32,
}

#[derive(Clone, Copy, Debug)]
struct Hurt {
    tick: u32,
    attacker_uid: u16,
    victim_uid: u16,
    custom: u16,
    /// A mini-crit with no condition on the victim or attacker that explains it.
    plain_mini_crit: bool,
}

/// Exact aim of one tick, from the sniper dot.
#[derive(Clone, Copy, Debug)]
struct AimSample {
    j: i32,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

/// Consecutive ticks with the same aim. `pos` is relative to the aim at the shot, in degrees.
#[derive(Clone, Copy, Debug)]
struct Update {
    start: i32,
    end: i32,
    pos: (f32, f32),
}

/// What is known about a rifle bullet when it is judged.
struct ShotInfo<'s> {
    shooter: &'s Player,
    sid: u64,
    hurt: Option<Hurt>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SnapKind {
    Held,
    Silent,
    /// Silent snap judged by its distance from the aim path, whatever the preceding motion.
    Outlier,
}

#[derive(Clone, Debug)]
struct SnapEvent {
    kind: SnapKind,
    /// Snap size in degrees and in head radii at the hit distance.
    angle: f32,
    head_radii: f32,
    /// Largest preceding update, degrees.
    prior_max: f32,
    /// Distance of the next update from the pre-snap aim, as a fraction of the snap.
    return_ratio: f32,
    /// Distance of the shot aim from the straight path between the updates around it, degrees.
    path_deviation: f32,
    eye_angle: f32,
    gap_ticks: i32,
    distance: f32,
    /// Movement of the next moved update from the shot aim (fraction of the snap), and the cosine between
    /// it and the snap (1 = the aim carries on in the snap direction).
    post_move: f32,
    post_cos: f32,
    /// Cosine between the snap and the last preceding update (1 = the snap carries on the preceding motion).
    pre_cos: f32,
}

/// Out-and-back jump of the update right after the shot.
#[derive(Clone, Debug)]
struct PostSpike {
    /// Yaw (scaled by cos pitch) and pitch of the jump, degrees.
    yaw: f32,
    pitch: f32,
    /// Distance of the update after the spike from the shot aim, as a fraction of the spike.
    return_ratio: f32,
    /// Ticks from the shot to the spike.
    delay: i32,
    distance: f32,
}

fn is_dot(class_name: &str) -> bool {
    class_name == "CSniperDot"
}

fn is_bullets(class_name: &str) -> bool {
    class_name == "CTEFireBullets"
}

fn is_blood(class_name: &str) -> bool {
    class_name == "CTETFBlood"
}

fn wrap180(a: f32) -> f32 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// (yaw, pitch) of the direction from `from` to `to`, Source conventions (pitch positive = down).
fn dir_angles(from: [f32; 3], to: [f32; 3]) -> (f32, f32) {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    (dy.atan2(dx).to_degrees(), -(dz.atan2((dx * dx + dy * dy).sqrt())).to_degrees())
}

fn sniper_eye(snap: &Snap) -> [f32; 3] {
    [snap.pos[0], snap.pos[1], snap.pos[2] + if snap.ducking { 45.0 } else { 75.0 }]
}

fn snap_at(hist: &VecDeque<Snap>, tick: u32) -> Option<&Snap> {
    let idx = hist.partition_point(|s| s.tick < tick);
    hist.get(idx).filter(|s| s.tick == tick)
}

fn len2(v: (f32, f32)) -> f32 {
    v.0.hypot(v.1)
}

fn sub2(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0 - b.0, a.1 - b.1)
}

fn cosine(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 * b.0 + a.1 * b.1) / (len2(a) * len2(b)).max(1e-12)
}

/// TF_WEAPON_SNIPERRIFLE, TF_WEAPON_SNIPERRIFLE_DECAP, TF_WEAPON_SNIPERRIFLE_CLASSIC.
fn is_rifle(weapon_id: i64) -> bool {
    matches!(weapon_id, 17 | 77 | 99)
}

fn player_sid(player: &Player, state: &CheatAnalyserState) -> Option<u64> {
    let info = player.info.as_ref()?;
    if info.steam_id == "BOT" {
        return None;
    }
    if let Some(sid) = state.get_id64_from_userid(info.user_id) {
        if sid != 0 {
            return Some(sid);
        }
    }
    SteamID::from_steam3(&info.steam_id).ok().map(u64::from)
}

fn head_model(class: Class, ducking: bool) -> Option<&'static [f32; 7]> {
    let i = match class {
        Class::Scout => 0,
        Class::Soldier => 1,
        Class::Pyro => 2,
        Class::Demoman => 3,
        Class::Heavy => 4,
        Class::Engineer => 5,
        Class::Medic => 6,
        Class::Sniper => 7,
        Class::Spy => 8,
        _ => return None,
    };
    Some(&HEAD_MODEL[i][usize::from(ducking)])
}

/// Head centre of record `i`, its velocity taken from the records two steps away.
fn head_of(records: &VecDeque<HeadRecord>, i: usize) -> Option<[f32; 3]> {
    let r = records.get(i)?;
    let m = head_model(r.class, r.ducking)?;
    let (a, b) = (&records[i.saturating_sub(2)], &records[(i + 2).min(records.len() - 1)]);
    let dt = (b.sim - a.sim).max(1) as f32;
    let v = [(b.pos[0] - a.pos[0]) / dt, (b.pos[1] - a.pos[1]) / dt];
    let (sin, cos) = r.yaw.to_radians().sin_cos();
    let f = [cos, sin];
    let l = [-sin, cos];
    let p = r.pitch / 90.0;
    let vf = (v[0] * f[0] + v[1] * f[1]) / 4.5;
    let vl = (v[0] * l[0] + v[1] * l[1]) / 4.5;
    let forward = m[0] + m[1] * p + m[5] * vf;
    let left = m[2] + m[6] * vl;
    Some([
        r.pos[0] + f[0] * forward + l[0] * left,
        r.pos[1] + f[1] * forward + l[1] * left,
        r.pos[2] + m[3] + m[4] * p,
    ])
}

/// Head centre at a fractional simulation tick, interpolated between records like lag compensation.
fn head_at(records: &VecDeque<HeadRecord>, sim: f32) -> Option<[f32; 3]> {
    let i = records.partition_point(|r| (r.sim as f32) < sim);
    let b = records.get(i)?;
    if b.sim as f32 == sim {
        return head_of(records, i);
    }
    let a = records.get(i.checked_sub(1)?)?;
    let gap = (b.sim - a.sim) as f32;
    if gap > MAX_RECORD_GAP {
        return None;
    }
    let t = (sim - a.sim as f32) / gap;
    let (ha, hb) = (head_of(records, i - 1)?, head_of(records, i)?);
    Some([ha[0] + (hb[0] - ha[0]) * t, ha[1] + (hb[1] - ha[1]) * t, ha[2] + (hb[2] - ha[2]) * t])
}

/// Distance of `point` from the ray, `f32::INFINITY` when it is behind the shooter.
fn ray_error(origin: [f32; 3], dir: [f32; 3], point: [f32; 3]) -> f32 {
    let q = [point[0] - origin[0], point[1] - origin[1], point[2] - origin[2]];
    let t = q[0] * dir[0] + q[1] * dir[1] + q[2] * dir[2];
    if t <= 0.0 {
        return f32::INFINITY;
    }
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - t * t).max(0.0).sqrt()
}

fn unit_towards(from: [f32; 3], to: [f32; 3]) -> Option<[f32; 3]> {
    let d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    (n > 0.0).then(|| [d[0] / n, d[1] / n, d[2] / n])
}

fn segment_distance(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let ab = sub2(b, a);
    let l = ab.0 * ab.0 + ab.1 * ab.1;
    if l < 1e-12 {
        return len2(sub2(p, a));
    }
    let ap = sub2(p, a);
    let t = ((ap.0 * ab.0 + ap.1 * ab.1) / l).clamp(0.0, 1.0);
    len2(sub2(p, (a.0 + ab.0 * t, a.1 + ab.1 * t)))
}

/// Distance of `cur` from the straight, time-interpolated path from `prev` to `next`, and the length of
/// that path.
fn path_deviation(prev: &Update, cur: &Update, next: &Update) -> (f32, f32) {
    let t = (cur.start - prev.end) as f32 / (next.start - prev.end) as f32;
    let path = sub2(next.pos, prev.pos);
    let expected = (prev.pos.0 + path.0 * t, prev.pos.1 + path.1 * t);
    (len2(sub2(cur.pos, expected)), len2(path))
}

/// Groups aim samples (sorted by tick) into updates, relative to the aim at `reference`.
fn group_updates(samples: &[AimSample], reference: &AimSample) -> Vec<Update> {
    let cos_pitch = reference.pitch.to_radians().cos();
    let mut updates: Vec<Update> = Vec::new();
    for s in samples {
        let pos = (wrap180(s.yaw - reference.yaw) * cos_pitch, s.pitch - reference.pitch);
        if let Some(last) = updates.last_mut() {
            if s.j - last.end <= 1 && len2(sub2(pos, last.pos)) < SAME_AIM_EPSILON {
                last.end = s.j;
                continue;
            }
        }
        updates.push(Update { start: s.j, end: s.j, pos });
    }
    updates
}

struct Config {
    enabled: bool,
    min_snap_head_radii: f32,
    min_snap_degrees: f32,
    max_snap_degrees: f32,
    held_min_ratio: f32,
    held_min_stay: f32,
    held_max_direction_cos: f32,
    check_silent: bool,
    silent_min_ratio: f32,
    silent_max_return: f32,
    max_snap_gap_ticks: i32,
    min_dot_distance: f32,
    check_eye_silent: bool,
    eye_silent_min_degrees: f32,
    check_silent_outlier: bool,
    outlier_max_path_ratio: f32,
    check_post_spike: bool,
    post_spike_degrees: f32,
    post_spike_tolerance: f32,
    post_spike_max_return: f32,
    check_flick: bool,
    silent_flick_min_impulse: f32,
    silent_flick_max_turn: f32,
    flick_along_motion_cos: f32,
    flick_along_motion_ratio: f32,
    miss_flick_min_impulse: f32,
    miss_flick_max_head_error: f32,
    plain_flick_min_jump: f32,
    plain_flick_min_ratio: f32,
    plain_flick_large_jump: f32,
    plain_flick_large_ratio: f32,
    plain_flick_max_direction_cos: f32,
    body_flick_min_jump: f32,
    body_flick_min_ratio: f32,
    body_flick_min_rest_ticks: i32,
    gated_min_detections: i32,
    flag_min_detections: i32,
    flag_window_ticks: i32,
    silent_flick_weak_impulse: f32,
}

impl Config {
    fn new(params: &Parameters) -> Self {
        Config {
            enabled: get_parameter_value(params, "enabled"),
            min_snap_head_radii: get_parameter_value(params, "min_snap_head_radii"),
            min_snap_degrees: get_parameter_value(params, "min_snap_degrees"),
            max_snap_degrees: get_parameter_value(params, "max_snap_degrees"),
            held_min_ratio: get_parameter_value(params, "held_min_ratio"),
            held_min_stay: get_parameter_value(params, "held_min_stay"),
            held_max_direction_cos: get_parameter_value(params, "held_max_direction_cos"),
            check_silent: get_parameter_value(params, "check_silent"),
            silent_min_ratio: get_parameter_value(params, "silent_min_ratio"),
            silent_max_return: get_parameter_value(params, "silent_max_return"),
            max_snap_gap_ticks: get_parameter_value(params, "max_snap_gap_ticks"),
            min_dot_distance: get_parameter_value(params, "min_dot_distance"),
            check_eye_silent: get_parameter_value(params, "check_eye_silent"),
            eye_silent_min_degrees: get_parameter_value(params, "eye_silent_min_degrees"),
            check_silent_outlier: get_parameter_value(params, "check_silent_outlier"),
            outlier_max_path_ratio: get_parameter_value(params, "outlier_max_path_ratio"),
            check_post_spike: get_parameter_value(params, "check_post_spike"),
            post_spike_degrees: get_parameter_value(params, "post_spike_degrees"),
            post_spike_tolerance: get_parameter_value(params, "post_spike_tolerance"),
            post_spike_max_return: get_parameter_value(params, "post_spike_max_return"),
            check_flick: get_parameter_value(params, "check_flick"),
            silent_flick_min_impulse: get_parameter_value(params, "silent_flick_min_impulse"),
            silent_flick_max_turn: get_parameter_value(params, "silent_flick_max_turn"),
            flick_along_motion_cos: get_parameter_value(params, "flick_along_motion_cos"),
            flick_along_motion_ratio: get_parameter_value(params, "flick_along_motion_ratio"),
            miss_flick_min_impulse: get_parameter_value(params, "miss_flick_min_impulse"),
            miss_flick_max_head_error: get_parameter_value(params, "miss_flick_max_head_error"),
            plain_flick_min_jump: get_parameter_value(params, "plain_flick_min_jump"),
            plain_flick_min_ratio: get_parameter_value(params, "plain_flick_min_ratio"),
            plain_flick_large_jump: get_parameter_value(params, "plain_flick_large_jump"),
            plain_flick_large_ratio: get_parameter_value(params, "plain_flick_large_ratio"),
            plain_flick_max_direction_cos: get_parameter_value(params, "plain_flick_max_direction_cos"),
            body_flick_min_jump: get_parameter_value(params, "body_flick_min_jump"),
            body_flick_min_ratio: get_parameter_value(params, "body_flick_min_ratio"),
            body_flick_min_rest_ticks: get_parameter_value(params, "body_flick_min_rest_ticks"),
            gated_min_detections: get_parameter_value(params, "gated_min_detections"),
            flag_min_detections: get_parameter_value(params, "flag_min_detections"),
            flag_window_ticks: get_parameter_value(params, "flag_window_ticks"),
            silent_flick_weak_impulse: get_parameter_value(params, "silent_flick_weak_impulse"),
        }
    }

    /// Classifies the aim change on the shot tick, `None` when it is not an aimbot snap.
    fn classify(&self, shot_tick: u32, shooter: &VecDeque<Snap>, dots: &VecDeque<(u32, [f32; 3])>, headshot: bool) -> Option<SnapEvent> {
        let min_head_radii = self.min_snap_head_radii;
        let min_angle = self.min_snap_degrees;
        let max_angle = self.max_snap_degrees;
        let held_min_ratio = self.held_min_ratio;
        let held_min_stay = self.held_min_stay;
        let check_silent = self.check_silent;
        let silent_min_ratio = self.silent_min_ratio;
        let silent_max_return = self.silent_max_return;
        let max_gap = self.max_snap_gap_ticks;
        let min_dot_distance = self.min_dot_distance;
        let check_outlier = self.check_silent_outlier;
        let outlier_max_path_ratio = self.outlier_max_path_ratio;
        let held_max_direction_cos = self.held_max_direction_cos;

        let (samples, shot, updates) = SniperAim::aim_updates(shot_tick, shooter, dots)?;
        let i0 = updates.iter().position(|u| u.start <= 0 && 0 <= u.end)?;
        // The aimbot moves the aim in the usercmd that fires.
        if i0 == 0 || updates[i0].start != 0 {
            return None;
        }
        let cur = updates[i0];
        let prev = updates[i0 - 1];
        let gap = cur.start - prev.end;
        if gap > max_gap {
            return None;
        }

        let snap_vec = sub2(cur.pos, prev.pos);
        let angle = len2(snap_vec);
        let head_angle = (HEAD_RADIUS / shot.distance.min(MAX_HEAD_DISTANCE)).atan().to_degrees();
        let head_radii = angle / head_angle;
        let prev_sample = samples.iter().find(|s| s.j == prev.end)?;
        if shot.distance.min(prev_sample.distance) < min_dot_distance {
            return None;
        }

        let mut prior = Vec::new();
        for k in (1..i0).rev() {
            if updates[k].start < cur.start - PRIOR_WINDOW || prior.len() >= PRIOR_UPDATES {
                break;
            }
            prior.push(len2(sub2(updates[k].pos, updates[k - 1].pos)));
        }
        // With little preceding movement (e.g. right after scoping in) only a silent snap is judged, a
        // held snap from rest is a normal flick. With none at all the aim must have rested.
        let rested = prior.len() < 2;
        let snap_ok = head_radii >= min_head_radii
            && angle >= min_angle
            && angle <= max_angle
            && !(prior.is_empty() && prev.end - prev.start + 1 < MIN_REST_TICKS);
        let prior_max = prior.iter().copied().fold(0.0f32, f32::max);

        // A tick without a packet splits an unchanged aim into two updates; the next one that moved counts.
        let next = updates[i0 + 1..].iter().find(|u| len2(sub2(u.pos, cur.pos)) >= SAME_AIM_EPSILON);
        let return_ratio = match next {
            Some(next) => len2(sub2(next.pos, prev.pos)) / angle.max(f32::EPSILON),
            None if cur.end >= HOLD_TICKS => 1.0,
            None => return None,
        };

        // The coarse eye angles must show the same change.
        let cos_pitch = shot.pitch.to_radians().cos();
        let eye_angle = SniperAim::eye_confirms(shooter, shot_tick, prev.end, cur.start, cos_pitch, angle)?;

        // Outlier: the shot aim lies off the straight path from the previous to the next update by several
        // head radii and the aim comes back, so the aim left the path for exactly one update. Unlike
        // `silent_snap` it does not compare the jump with the preceding motion, which hides silent snaps
        // fired while turning. The eye angles must confirm the way back as well.
        let path = next.filter(|n| n.start - cur.end <= max_gap).map(|n| (n, path_deviation(&prev, &cur, n)));
        let outlier = check_outlier
            && !(prior.is_empty() && prev.end - prev.start + 1 < MIN_REST_TICKS)
            && path.is_some_and(|(n, (deviation, span))| {
                deviation / head_angle >= min_head_radii
                    && deviation >= min_angle
                    && deviation <= max_angle
                    && span <= outlier_max_path_ratio * deviation
                    && samples.iter().find(|s| s.j == n.start).is_some_and(|s| s.distance >= min_dot_distance)
                    && SniperAim::eye_confirms(shooter, shot_tick, cur.end, n.start, cos_pitch, len2(sub2(n.pos, cur.pos))).is_some()
            });

        // A human flick keeps moving after the shot, and either carries on the motion before it or follows
        // through. An aimbot snap points at the head, whatever the player's own mouse was doing, and the aim
        // stops dead on it when the snap happens to carry on the player's turn. Directions of updates much
        // smaller than the snap are noise.
        let pre_cos = if i0 >= 2 { cosine(sub2(prev.pos, updates[i0 - 2].pos), snap_vec) } else { 0.0 };
        let post_move = next.map_or(0.0, |n| len2(sub2(n.pos, cur.pos)) / angle.max(f32::EPSILON));
        let post_cos = next.map_or(0.0, |n| cosine(sub2(n.pos, cur.pos), snap_vec));
        let human_flick = post_move >= DIRECTION_MIN_MOVE
            && ((pre_cos >= held_max_direction_cos && prior_max >= DIRECTION_MIN_MOVE * angle) || post_cos >= held_max_direction_cos);

        let kind = if snap_ok && check_silent && return_ratio <= silent_max_return && angle >= silent_min_ratio * prior_max {
            SnapKind::Silent
        } else if snap_ok && !rested && headshot && !human_flick && return_ratio >= held_min_stay && angle >= held_min_ratio * prior_max {
            SnapKind::Held
        } else if outlier {
            SnapKind::Outlier
        } else {
            return None;
        };
        Some(SnapEvent {
            kind,
            angle,
            head_radii,
            prior_max,
            return_ratio,
            path_deviation: path.map_or(0.0, |(_, (deviation, _))| deviation),
            eye_angle,
            gap_ticks: gap,
            distance: shot.distance,
            post_move,
            post_cos,
            pre_cos,
        })
    }

    /// Out-and-back jump of about `post_spike_degrees` in both yaw and pitch on the update right after the
    /// shot (seen after the reference cheater 76561198022035121's shots). The aim then returns to the
    /// shot aim. No mouse moves out diagonally by a fixed angle and back within one update.
    fn post_spike(&self, shot_tick: u32, shooter: &VecDeque<Snap>, dots: &VecDeque<(u32, [f32; 3])>) -> Option<PostSpike> {
        let degrees = self.post_spike_degrees;
        let tolerance = self.post_spike_tolerance;
        let max_return = self.post_spike_max_return;
        let max_gap = self.max_snap_gap_ticks;
        let min_dot_distance = self.min_dot_distance;

        let (samples, shot, updates) = SniperAim::aim_updates(shot_tick, shooter, dots)?;
        let i0 = updates.iter().position(|u| u.start <= 0 && 0 <= u.end)?;
        let cur = updates[i0];
        let mut moved = updates[i0 + 1..].iter().filter(|u| len2(sub2(u.pos, cur.pos)) >= SAME_AIM_EPSILON);
        let spike = *moved.next()?;
        let back = *updates.iter().skip_while(|u| u.start <= spike.start).find(|u| len2(sub2(u.pos, spike.pos)) >= SAME_AIM_EPSILON)?;
        if spike.start > HOLD_TICKS || spike.start - cur.end > max_gap || back.start - spike.end > max_gap {
            return None;
        }
        let far = |j: i32| samples.iter().find(|s| s.j == j).is_some_and(|s| s.distance >= min_dot_distance);
        if shot.distance < min_dot_distance || !far(spike.start) || !far(back.start) {
            return None;
        }
        let (yaw, pitch) = sub2(spike.pos, cur.pos);
        let near = |v: f32| (v.abs() - degrees).abs() <= tolerance;
        if !near(yaw) || !near(pitch) {
            return None;
        }
        let size = len2((yaw, pitch));
        let return_ratio = len2(sub2(back.pos, cur.pos)) / size;
        if return_ratio > max_return {
            return None;
        }
        let cos_pitch = shot.pitch.to_radians().cos();
        SniperAim::eye_confirms(shooter, shot_tick, cur.end, spike.start, cos_pitch, size)?;
        SniperAim::eye_confirms(shooter, shot_tick, spike.end, back.start, cos_pitch, len2(sub2(back.pos, spike.pos)))?;
        Some(PostSpike { yaw, pitch, return_ratio, delay: spike.start, distance: shot.distance })
    }

    /// Silent snap seen in the coarse eye angles alone (for hits without a usable dot): the eye angles
    /// rest, jump on the shot tick and are back on the exact same quantized value by the next sample.
    /// Returns the jump in degrees.
    fn eye_spike(&self, shot_tick: u32, shooter: &VecDeque<Snap>) -> Option<f32> {
        let min_angle = self.eye_silent_min_degrees;
        let max_angle = self.max_snap_degrees;
        let at = snap_at(shooter, shot_tick)?;
        let before: Vec<&Snap> =
            shooter.iter().filter(|s| s.tick < shot_tick && s.tick + EYE_REST_TICKS as u32 >= shot_tick).collect();
        let last = *before.last()?;
        let after = shooter.iter().find(|s| s.tick > shot_tick)?;
        if last.tick + EYE_MAX_GAP < shot_tick || after.tick > shot_tick + EYE_MAX_GAP {
            return None;
        }
        let same = |a: &Snap, b: &Snap, yaw_tol: f32, pitch_tol: f32| {
            wrap180(a.yaw - b.yaw).abs() <= yaw_tol && (a.pitch - b.pitch).abs() <= pitch_tol
        };
        // Exact return, and at most one quantization step of movement before the shot.
        if !same(after, last, EYE_SAME, EYE_SAME) || before.len() < 2 || !before.iter().all(|s| same(s, last, EYE_YAW_STEP, EYE_PITCH_STEP)) {
            return None;
        }
        let angle = (wrap180(at.yaw - last.yaw) * last.pitch.to_radians().cos()).hypot(at.pitch - last.pitch);
        (angle >= min_angle && angle <= max_angle).then_some(angle)
    }

    /// An out-and-back along the direction the aim was already moving, no larger than a few of its
    /// updates: the fired aim ran ahead of the dot track (update timing), not an aimbot. An aimbot's
    /// out-and-back points at the head, whatever the mouse was doing.
    fn along_motion(&self, flick: &Flick) -> bool {
        flick.pre_cos >= self.flick_along_motion_cos
            && flick.impulse < self.flick_along_motion_ratio * flick.prior
    }

    /// Kind of aimbot flick of a hit, `None` when the aim could be a human's.
    fn flick_kind(&self, flick: &Flick, headshot: bool) -> Option<&'static str> {
        let max_angle = self.max_snap_degrees;
        let min_dot_distance = self.min_dot_distance;
        if flick.jump_degrees > max_angle || flick.distance < min_dot_distance {
            return None;
        }
        let min_impulse = self.silent_flick_min_impulse;
        let max_turn = self.silent_flick_max_turn;
        if flick.impulse >= min_impulse && flick.turn <= max_turn {
            return (!self.along_motion(flick)).then_some("silent_flick");
        }
        // A held jump that carries on the preceding motion and follows through after the shot is a flick.
        let max_cos = self.plain_flick_max_direction_cos;
        if flick.pre_cos >= max_cos && flick.post_cos >= max_cos {
            return None;
        }
        if flick.prior_updates == 0 {
            return None;
        }
        let jump_over = |min_jump: f32, min_ratio: f32| flick.jump >= min_jump && flick.jump >= min_ratio * flick.prior;
        if headshot && (jump_over(self.plain_flick_min_jump, self.plain_flick_min_ratio) || jump_over(self.plain_flick_large_jump, self.plain_flick_large_ratio)) {
            return Some("plain_flick");
        }
        let min_rest = self.body_flick_min_rest_ticks;
        if !headshot && flick.rest_ticks >= min_rest && jump_over(self.body_flick_min_jump, self.body_flick_min_ratio) {
            return Some("plain_flick");
        }
        None
    }
}

/// The last `HEAD_RECORDS` simulation records of a player.
#[derive(Default)]
struct HeadHistory {
    /// `HEAD_RING` places, the record with number n at n % `HEAD_RING`
    ring: Vec<HeadRecord>,
    /// Records since the last time the history was cleared
    count: usize,
    last_sim: i64,
    last_tick: u32,
}

const HEAD_RING: usize = 128;

impl HeadHistory {
    /// Adds a record of simulation tick `sim` unless it isn't a new one.
    #[inline(always)]
    fn add(&mut self, sim: i64, tick: u32, record: impl FnOnce() -> HeadRecord) {
        if self.count > 0 {
            if self.last_sim > sim || self.last_tick > tick {
                self.count = 0;
            } else if self.last_sim == sim {
                return;
            }
        }
        (self.last_sim, self.last_tick) = (sim, tick);
        let place = self.count % HEAD_RING;
        self.count += 1;
        match self.ring.get_mut(place) {
            Some(old) => *old = record(),
            None => {
                self.ring.reserve_exact(HEAD_RING - self.ring.len());
                self.ring.push(record());
            }
        }
    }

    fn records(&self) -> VecDeque<HeadRecord> {
        let numbers = self.count.saturating_sub(HEAD_RECORDS)..self.count;
        numbers.filter_map(|n| self.ring.get(n % HEAD_RING).copied()).collect()
    }
}

/// A history per entity index.
struct ByEntity<T>(Vec<VecDeque<T>>);

impl<T> Default for ByEntity<T> {
    fn default() -> Self {
        ByEntity(Vec::new())
    }
}

impl<T> ByEntity<T> {
    /// None without any record.
    fn get(&self, entity: u32) -> Option<&VecDeque<T>> {
        self.0.get(entity as usize).filter(|records| !records.is_empty())
    }

    #[inline(always)]
    fn entry(&mut self, entity: u32) -> &mut VecDeque<T> {
        let index = entity as usize;
        if index >= self.0.len() {
            self.0.resize_with(index + 1, VecDeque::new);
        }
        &mut self.0[index]
    }
}

pub struct SniperAim {
    params: Parameters,
    config: Option<Config>,
    /// Snipers, by entity
    history: ByEntity<Snap>,
    /// `CSniperDot` entities and their state
    dots: Vec<(u32, Dot)>,
    /// Whether an entity is in `dots`
    tracked: Box<[bool]>,
    /// By the entity of the owner
    dot_history: ByEntity<(u32, [f32; 3])>,
    pending: Vec<Shot>,
    hurts: VecDeque<Hurt>,
    /// Simulation records of every player, by entity
    heads: Vec<HeadHistory>,
    /// Hit points of bullets: tick, victim entity, position
    bloods: VecDeque<(u32, u32, [f32; 3])>,
    /// Newest simulation tick of any player per demo tick
    server_ticks: VecDeque<(u32, i64)>,
    /// Shots that already have a detection
    reported: HashSet<(u64, u32)>,
    /// Silent flicks too small to flag anyone, reported when the player is flagged
    weak_flicks: Vec<Detection>,
    /// Plain flicks. Humans make these often enough that one kind pairing with another is no evidence,
    /// so they are reported from `gated_min_detections` per player or when the player is flagged.
    plain_flicks: Vec<Detection>,
    dot_class: ClassMap<bool>,
    dot_codes: PropCodes,
    bullets_class: ClassMap<bool>,
    blood_class: ClassMap<bool>,
}

impl Default for SniperAim {
    fn default() -> Self {
        Self::new()
    }
}

impl SniperAim {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_snap_head_radii".to_string(), Parameter::Float(3.0)),
                ("min_snap_degrees".to_string(), Parameter::Float(0.3)),
                ("max_snap_degrees".to_string(), Parameter::Float(10.0)),
                ("held_min_ratio".to_string(), Parameter::Float(3.5)),
                ("held_min_stay".to_string(), Parameter::Float(0.6)),
                ("held_max_direction_cos".to_string(), Parameter::Float(0.5)),
                ("check_silent".to_string(), Parameter::Bool(true)),
                ("silent_min_ratio".to_string(), Parameter::Float(3.0)),
                ("silent_max_return".to_string(), Parameter::Float(0.4)),
                ("max_snap_gap_ticks".to_string(), Parameter::Int(3)),
                ("min_dot_distance".to_string(), Parameter::Float(256.0)),
                ("check_eye_silent".to_string(), Parameter::Bool(true)),
                ("eye_silent_min_degrees".to_string(), Parameter::Float(1.0)),
                ("check_silent_outlier".to_string(), Parameter::Bool(true)),
                ("outlier_max_path_ratio".to_string(), Parameter::Float(0.4)),
                ("check_post_spike".to_string(), Parameter::Bool(true)),
                ("post_spike_degrees".to_string(), Parameter::Float(1.0)),
                ("post_spike_tolerance".to_string(), Parameter::Float(0.3)),
                ("post_spike_max_return".to_string(), Parameter::Float(0.3)),
                ("check_flick".to_string(), Parameter::Bool(true)),
                ("silent_flick_min_impulse".to_string(), Parameter::Float(1.5)),
                ("silent_flick_max_turn".to_string(), Parameter::Float(-0.85)),
                ("flick_along_motion_cos".to_string(), Parameter::Float(0.8)),
                ("flick_along_motion_ratio".to_string(), Parameter::Float(2.0)),
                ("miss_flick_min_impulse".to_string(), Parameter::Float(3.0)),
                ("miss_flick_max_head_error".to_string(), Parameter::Float(8.0)),
                ("plain_flick_min_jump".to_string(), Parameter::Float(3.0)),
                ("plain_flick_min_ratio".to_string(), Parameter::Float(3.5)),
                ("plain_flick_large_jump".to_string(), Parameter::Float(6.0)),
                ("plain_flick_large_ratio".to_string(), Parameter::Float(1.5)),
                ("plain_flick_max_direction_cos".to_string(), Parameter::Float(0.8)),
                ("body_flick_min_jump".to_string(), Parameter::Float(5.0)),
                ("body_flick_min_ratio".to_string(), Parameter::Float(1.5)),
                ("body_flick_min_rest_ticks".to_string(), Parameter::Int(3)),
                ("gated_min_detections".to_string(), Parameter::Int(3)),
                ("flag_min_detections".to_string(), Parameter::Int(2)),
                ("flag_window_ticks".to_string(), Parameter::Int(20000)),
                ("silent_flick_weak_impulse".to_string(), Parameter::Float(1.0)),
            ]),
            config: None,
            history: ByEntity::default(),
            dots: Vec::new(),
            tracked: vec![false; MAX_ENTITIES].into_boxed_slice(),
            dot_history: ByEntity::default(),
            pending: Vec::new(),
            hurts: VecDeque::new(),
            heads: Vec::new(),
            bloods: VecDeque::new(),
            server_ticks: VecDeque::new(),
            reported: HashSet::new(),
            weak_flicks: Vec::new(),
            plain_flicks: Vec::new(),
            dot_class: ClassMap::default(),
            dot_codes: PropCodes::default(),
            bullets_class: ClassMap::default(),
            blood_class: ClassMap::default(),
        }
    }

    /// Exact aim samples of the shot window (from the sniper dot), the sample at the shot, and their
    /// updates relative to the aim at the shot.
    fn aim_updates(shot_tick: u32, shooter: &VecDeque<Snap>, dots: &VecDeque<(u32, [f32; 3])>) -> Option<(Vec<AimSample>, AimSample, Vec<Update>)> {
        let mut samples = Vec::new();
        for &(tick, dot) in dots {
            let j = tick as i64 - shot_tick as i64;
            if j < -(PRE_TICKS as i64) || j > POST_TICKS as i64 {
                continue;
            }
            let Some(snap) = snap_at(shooter, tick) else { continue };
            let eye = sniper_eye(snap);
            let distance = dist(eye, dot);
            if distance < MIN_SAMPLE_DISTANCE {
                continue;
            }
            let (yaw, pitch) = dir_angles(eye, dot);
            samples.push(AimSample { j: j as i32, yaw, pitch, distance });
        }
        let shot = *samples.iter().find(|s| s.j == 0)?;
        let updates = group_updates(&samples, &shot);
        Some((samples, shot, updates))
    }

    /// Whether the coarse eye angles change from tick `j0` to `j1` (relative to the shot) by `angle`
    /// degrees, within their quantization.
    fn eye_confirms(shooter: &VecDeque<Snap>, shot_tick: u32, j0: i32, j1: i32, cos_pitch: f32, angle: f32) -> Option<f32> {
        let e0 = snap_at(shooter, (shot_tick as i64 + j0 as i64) as u32)?;
        let e1 = snap_at(shooter, (shot_tick as i64 + j1 as i64) as u32)?;
        let eye_angle = (wrap180(e1.yaw - e0.yaw) * cos_pitch).hypot(e1.pitch - e0.pitch);
        ((eye_angle - angle).abs() <= EYE_TOLERANCE + EYE_TOLERANCE_RATIO * angle).then_some(eye_angle)
    }

    /// The aim around a shot relative to the fired aim: the hit point when known, the dot on a miss. All
    /// aim samples use the bullet's shoot position, the player's own origin can be stale. `None` when
    /// the dot does not show the fired aim (it can stop updating) or there is no update before the shot.
    fn flick(shot: &Shot, shooter: &VecDeque<Snap>, dots: &VecDeque<(u32, [f32; 3])>, blood: Option<[f32; 3]>) -> Option<Flick> {
        let eye0 = sniper_eye(snap_at(shooter, shot.tick)?);
        let origin = shot.origin.unwrap_or(eye0);
        let corr = [origin[0] - eye0[0], origin[1] - eye0[1], origin[2] - eye0[2]];
        let dot_at_shot = dots.iter().find(|(t, _)| *t == shot.tick).map(|(_, d)| *d);
        let fired = blood.or(dot_at_shot)?;
        let distance = dist(origin, fired);
        if distance < MIN_SAMPLE_DISTANCE {
            return None;
        }
        let (fired_yaw, fired_pitch) = dir_angles(origin, fired);
        let cos_pitch = fired_pitch.to_radians().cos();
        let head = (HEAD_RADIUS / distance.min(MAX_HEAD_DISTANCE)).atan().to_degrees();

        let mut pre: Vec<(i32, (f32, f32))> = Vec::new();
        let mut post: Vec<(i32, (f32, f32))> = Vec::new();
        for &(tick, dot) in dots {
            let j = tick as i64 - shot.tick as i64;
            if j < -(PRE_TICKS as i64) || j > POST_TICKS as i64 {
                continue;
            }
            let Some(snap) = snap_at(shooter, tick) else { continue };
            let e = sniper_eye(snap);
            let eye = [e[0] + corr[0], e[1] + corr[1], e[2] + corr[2]];
            if dist(eye, dot) < MIN_SAMPLE_DISTANCE {
                continue;
            }
            let (yaw, pitch) = dir_angles(eye, dot);
            let pos = (wrap180(yaw - fired_yaw) * cos_pitch, pitch - fired_pitch);
            if j < 0 {
                pre.push((j as i32, pos));
            } else {
                post.push((j as i32, pos));
            }
        }
        let &(p1_j, p1) = pre.last()?;
        if -p1_j > FLICK_MAX_GAP {
            return None;
        }
        let &(q_j, q) = post.first()?;
        let p3 = if q_j == 0 {
            if len2(q) >= DOT_SHOWS_FIRED_RADII * head + DOT_SHOWS_FIRED_DEGREES {
                return None;
            }
            post.iter().find(|(_, pos)| len2(sub2(*pos, q)) >= SAME_AIM_EPSILON).copied()
        } else {
            Some((q_j, q))
        };

        let jump = len2(p1);
        let back = p3.map_or(0.0, |(_, pos)| len2(pos));
        let impulse = p3.filter(|(j, _)| *j <= FLICK_MAX_GAP).map_or(0.0, |(_, pos)| segment_distance((0.0, 0.0), p1, pos));
        let turn = p3.map_or(1.0, |(_, pos)| -(p1.0 * pos.0 + p1.1 * pos.1) / (jump * back).max(1e-9));

        let mut updates: Vec<(f32, f32)> = Vec::new();
        for &(_, pos) in &pre {
            if updates.last().is_none_or(|last| len2(sub2(pos, *last)) >= SAME_AIM_EPSILON) {
                updates.push(pos);
            }
        }
        let steps = updates.windows(2).rev().take(3).map(|w| len2(sub2(w[1], w[0])));
        let prior = steps.clone().fold(0.0f32, f32::max);
        Some(Flick {
            impulse: impulse / head,
            jump: jump / head,
            back: back / head,
            turn,
            prior: prior / head,
            prior_updates: steps.count(),
            rest_ticks: pre.iter().filter(|(_, pos)| len2(sub2(*pos, p1)) < SAME_AIM_EPSILON).count() as i32,
            jump_degrees: jump,
            distance,
            pre_cos: if updates.len() >= 2 {
                cosine(sub2(updates[updates.len() - 1], updates[updates.len() - 2]), (-p1.0, -p1.1))
            } else {
                0.0
            },
            post_cos: p3.map_or(0.0, |(_, pos)| cosine(pos, (-p1.0, -p1.1))),
        })
    }

    /// Closest enemy head to the fired ray over the past rewinds: (HU, rewind ticks, entity).
    fn nearest_head(&self, shot: &Shot, shooter: &Player, state: &CheatAnalyserState, fired: [f32; 3]) -> Option<(f32, i32, u32)> {
        let origin = shot.origin?;
        let dir = unit_towards(origin, fired)?;
        let now = self.server_tick_at(shot.tick)? as f32;
        let mut best = None;
        for enemy in state.players.iter().filter(|p| p.team != shooter.team && p.entity != shooter.entity) {
            let ent = u32::from(enemy.entity);
            let Some(records) = self.heads.get(ent as usize).map(HeadHistory::records) else { continue };
            for k in 0..=MISS_MAX_REWIND {
                let Some(head) = head_at(&records, now - k as f32) else { continue };
                let e = ray_error(origin, dir, head);
                if best.is_none_or(|(b, _, _)| e < b) {
                    best = Some((e, k, ent));
                }
            }
        }
        best
    }

    fn server_tick_at(&self, tick: u32) -> Option<i64> {
        self.server_ticks.iter().find(|(t, _)| *t == tick).map(|(_, sim)| *sim)
    }

    /// A rifle bullet that hurt nobody. Only a silent flick onto an enemy's past head is judged.
    fn evaluate_miss(&self, cfg: &Config, shot: Shot, shooter: &Player, sid: u64, state: &CheatAnalyserState) -> Option<Detection> {
        if !cfg.check_flick {
            return None;
        }
        let shooter_hist = self.history.get(shot.ent)?;
        let dots = self.dot_history.get(shot.ent)?;
        let flick = Self::flick(&shot, shooter_hist, dots, None)?;
        let min_impulse = cfg.miss_flick_min_impulse;
        let max_turn = cfg.silent_flick_max_turn;
        let max_angle = cfg.max_snap_degrees;
        let min_dot_distance = cfg.min_dot_distance;
        if flick.impulse < min_impulse || flick.turn > max_turn || flick.jump_degrees > max_angle || flick.distance < min_dot_distance || cfg.along_motion(&flick) {
            return None;
        }
        let fired = dots.iter().find(|(t, _)| *t == shot.tick).map(|(_, d)| *d)?;
        let (error, rewind, ent) = self.nearest_head(&shot, shooter, state, fired)?;
        if error > cfg.miss_flick_max_head_error {
            return None;
        }
        let target = state.players.iter().find(|p| u32::from(p.entity) == ent).and_then(|p| player_sid(p, state));
        let round2 = |v: f32| (v * 100.0).round() / 100.0;
        Some(Detection {
            tick: shot.tick,
            algorithm: "fidoo/sniperaim".to_string(),
            player: sid,
            data: json!({
                "type": "silent_flick_miss",
                "weapon": state.get_player_weapon(shooter),
                "headshot": false,
                "target": target,
                "impulse_head_radii": round2(flick.impulse),
                "jump_head_radii": round2(flick.jump),
                "back_head_radii": round2(flick.back),
                "head_error": round2(error),
                "rewind_ticks": rewind,
                "distance": flick.distance.round(),
                "prior_max_update_head_radii": round2(flick.prior),
                "pre_cos": round2(flick.pre_cos),
                "post_cos": round2(flick.post_cos),
            }),
        })
    }

    fn evaluate_shot(&mut self, cfg: &Config, shot: Shot, state: &CheatAnalyserState) -> Option<Detection> {
        if !is_rifle(shot.weapon_id) {
            return None;
        }
        let (detection, weak) = self.judge_shot(cfg, shot, state);
        self.weak_flicks.extend(weak);
        if detection.as_ref().is_some_and(|d| d.data["type"] == "plain_flick") {
            self.plain_flicks.extend(detection);
            return None;
        }
        if let Some(d) = &detection {
            self.reported.insert((d.player, d.tick));
        }
        detection
    }

    /// The exact point a bullet hit, on the victim as the server rewound it.
    fn hit_point(&self, shot: &Shot, victim_ent: u32) -> Option<[f32; 3]> {
        self.bloods.iter().find(|(t, e, _)| *e == victim_ent && *t >= shot.tick && *t <= shot.tick + 1).map(|(_, _, p)| *p)
    }

    fn judge_shot(&self, cfg: &Config, shot: Shot, state: &CheatAnalyserState) -> (Option<Detection>, Option<Detection>) {
        let Some(info) = self.shot_info(&shot, state) else { return (None, None) };
        let ShotInfo { shooter, sid, hurt } = info;
        let Some(hurt) = hurt else {
            return (self.evaluate_miss(cfg, shot, shooter, sid, state), None);
        };
        let victim = state.players.iter().find(|p| p.info.as_ref().is_some_and(|i| u16::from(i.user_id) == hurt.victim_uid));
        let victim_ent = victim.map(|p| u32::from(p.entity));
        let hit_point = victim_ent.and_then(|ent| self.hit_point(&shot, ent));
        let detection = self.evaluate_hit(cfg, shot, shooter, sid, &hurt, victim, hit_point, state);
        let weak = if detection.is_none() { self.weak_flick(cfg, &shot, shooter, sid, victim, hit_point, state) } else { None };
        (detection, weak)
    }

    /// An out-and-back too small to flag anyone on its own.
    fn weak_flick(&self, cfg: &Config, shot: &Shot, shooter: &Player, sid: u64, victim: Option<&Player>, hit_point: Option<[f32; 3]>, state: &CheatAnalyserState) -> Option<Detection> {
        if !cfg.check_flick {
            return None;
        }
        let f = Self::flick(shot, self.history.get(shot.ent)?, self.dot_history.get(shot.ent)?, hit_point)?;
        let max_angle = cfg.max_snap_degrees;
        let min_dot_distance = cfg.min_dot_distance;
        let min_impulse = cfg.silent_flick_weak_impulse;
        let max_turn = cfg.silent_flick_max_turn;
        if f.jump_degrees > max_angle || f.distance < min_dot_distance || f.impulse < min_impulse || f.turn > max_turn || cfg.along_motion(&f) {
            return None;
        }
        let round2 = |v: f32| (v * 100.0).round() / 100.0;
        Some(Detection {
            tick: shot.tick,
            algorithm: "fidoo/sniperaim".to_string(),
            player: sid,
            data: json!({
                "type": "silent_flick",
                "weak": true,
                "weapon": state.get_player_weapon(shooter),
                "target": victim.and_then(|p| player_sid(p, state)),
                "impulse_head_radii": round2(f.impulse),
                "jump_head_radii": round2(f.jump),
                "back_head_radii": round2(f.back),
                "turn": round2(f.turn),
                "aim_from_hit_point": hit_point.is_some(),
                "distance": f.distance.round(),
            }),
        })
    }

    fn shot_info<'s>(&self, shot: &Shot, state: &'s CheatAnalyserState) -> Option<ShotInfo<'s>> {
        snap_at(self.history.get(shot.ent)?, shot.tick)?;
        let shooter = state.players.iter().find(|p| u32::from(p.entity) == shot.ent)?;
        let sid = player_sid(shooter, state)?;
        let shooter_uid = u16::from(shooter.info.as_ref()?.user_id);
        let hurt = self
            .hurts
            .iter()
            .find(|h| h.attacker_uid == shooter_uid && h.victim_uid != shooter_uid && h.tick >= shot.tick && h.tick <= shot.tick + HURT_DELAY_TICKS)
            .copied();
        Some(ShotInfo { shooter, sid, hurt })
    }

    fn evaluate_hit(&self, cfg: &Config, shot: Shot, shooter: &Player, sid: u64, hurt: &Hurt, victim: Option<&Player>, hit_point: Option<[f32; 3]>, state: &CheatAnalyserState) -> Option<Detection> {
        let shooter_hist = self.history.get(shot.ent)?;
        // Unscoped shots have no dot; only the eye angles can be checked.
        let no_dots = VecDeque::new();
        let dots = self.dot_history.get(shot.ent).unwrap_or(&no_dots);
        let weapon = state.get_player_weapon(shooter);
        let headshot = HEADSHOT_CUSTOMS.contains(&hurt.custom) || (weapon == SYDNEY_SLEEPER && hurt.plain_mini_crit);

        let event = cfg.classify(shot.tick, shooter_hist, dots, headshot);
        let target = victim.and_then(|p| player_sid(p, state));
        let round2 = |v: f32| (v * 100.0).round() / 100.0;
        let post = if event.is_none() && cfg.check_post_spike {
            cfg.post_spike(shot.tick, shooter_hist, dots)
        } else {
            None
        };
        if let Some(post) = post {
            return Some(Detection {
                tick: shot.tick,
                algorithm: "fidoo/sniperaim".to_string(),
                player: sid,
                data: json!({
                    "type": "post_shot_spike",
                    "weapon": weapon,
                    "headshot": headshot,
                    "target": target,
                    "spike_yaw": round2(post.yaw),
                    "spike_pitch": round2(post.pitch),
                    "return_ratio": round2(post.return_ratio),
                    "delay_ticks": post.delay,
                    "distance": post.distance.round(),
                }),
            });
        }
        let Some(event) = event else {
            if cfg.check_flick {
                let flick = Self::flick(&shot, shooter_hist, dots, hit_point);
                if let Some((kind, f)) = flick.as_ref().and_then(|f| cfg.flick_kind(f, headshot).map(|kind| (kind, f))) {
                    return Some(Detection {
                        tick: shot.tick,
                        algorithm: "fidoo/sniperaim".to_string(),
                        player: sid,
                        data: json!({
                            "type": kind,
                            "weapon": weapon,
                            "headshot": headshot,
                            "target": target,
                            "impulse_head_radii": round2(f.impulse),
                            "jump_head_radii": round2(f.jump),
                            "back_head_radii": round2(f.back),
                            "turn": round2(f.turn),
                            "prior_max_update_head_radii": round2(f.prior),
                            "rest_ticks": f.rest_ticks,
                            "aim_from_hit_point": hit_point.is_some(),
                            "distance": f.distance.round(),
                            "pre_cos": round2(f.pre_cos),
                            "post_cos": round2(f.post_cos),
                        }),
                    });
                }
            }
            if !cfg.check_eye_silent {
                return None;
            }
            let angle = cfg.eye_spike(shot.tick, shooter_hist)?;
            return Some(Detection {
                tick: shot.tick,
                algorithm: "fidoo/sniperaim".to_string(),
                player: sid,
                data: json!({
                    "type": "eye_silent_snap",
                    "weapon": weapon,
                    "headshot": headshot,
                    "target": target,
                    "eye_angle_snap": round2(angle),
                }),
            });
        };
        Some(Detection {
            tick: shot.tick,
            algorithm: "fidoo/sniperaim".to_string(),
            player: sid,
            data: json!({
                "type": match event.kind {
                    SnapKind::Held => "snap",
                    SnapKind::Silent => "silent_snap",
                    SnapKind::Outlier => "silent_outlier",
                },
                "weapon": state.get_player_weapon(shooter),
                "headshot": headshot,
                "target": target,
                "snap_angle": round2(event.angle),
                "snap_head_radii": round2(event.head_radii),
                "prior_max_update": round2(event.prior_max),
                "return_ratio": round2(event.return_ratio),
                "path_deviation": round2(event.path_deviation),
                "eye_angle_snap": round2(event.eye_angle),
                "gap_ticks": event.gap_ticks,
                "distance": event.distance.round(),
                "post_move": round2(event.post_move),
                "pre_cos": round2(event.pre_cos),
                "post_cos": round2(event.post_cos),
            }),
        })
    }
}

impl<'a> CheatAlgorithm<'a> for SniperAim {
    fn algorithm_name(&self) -> &str {
        "fidoo/sniperaim"
    }

    /// Plain flicks and weak flicks are judged per player over all their shots.
    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn tooltip(&self) -> &'static str {
        "Detects low-FOV Sniper aimbots: silent and plain flicks measured against the exact fired aim."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.config = None;
        Some(&mut self.params)
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::TempEntities, MessageType::GameEvent, MessageType::PacketEntities])
    }

    fn init(&mut self) -> Result<(), Error> {
        self.history.0.clear();
        self.dots.clear();
        self.tracked.fill(false);
        self.dot_history.0.clear();
        self.pending.clear();
        self.hurts.clear();
        self.heads.clear();
        self.bloods.clear();
        self.server_ticks.clear();
        self.reported.clear();
        self.weak_flicks.clear();
        self.plain_flicks.clear();
        Ok(())
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![
            PropInterest { class: is_dot, props: DOT_PROPS },
            PropInterest { class: is_bullets, props: BULLETS_PROPS },
            PropInterest { class: is_blood, props: BLOOD_PROPS },
        ])
    }

    fn on_entities(&mut self, frame: &Frame, _: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        let ticknum = u32::from(tick);
        self.dot_class.sync(frame.tables, is_dot);
        self.dot_codes.sync(frame.tables, DOT_PROPS);
        for e in frame.entities {
            let dot_class = self.dot_class.get(e.class);
            if !dot_class && self.dots.is_empty() {
                continue;
            }
            let id = e.index as usize;
            let Some(tracked) = self.tracked.get_mut(id) else { continue };
            let entering = e.update == UpdateType::Enter;
            if matches!(e.update, UpdateType::Delete | UpdateType::Leave) || (entering && !dot_class) {
                // Gone, or the index was reused by another entity
                if std::mem::take(tracked) {
                    self.dots.retain(|(dot, _)| *dot != id as u32);
                }
                continue;
            }
            if !*tracked {
                if !entering {
                    continue;
                }
                *tracked = true;
                self.dots.push((id as u32, Dot::default()));
            }
            let Some((_, dot)) = self.dots.iter_mut().find(|(dot, _)| *dot == id as u32) else { continue };
            let mut apply = |prop: &crate::fast::Prop| match self.dot_codes.get(prop) {
                1 => {
                    if let Some(v) = prop.value.vector() {
                        dot.pos = [v.x, v.y, v.z];
                        dot.moved = ticknum;
                    }
                }
                2 => {
                    if let Some(v) = prop.value.int() {
                        dot.owner = (v as u32) & 0x7FF;
                    }
                }
                _ => {}
            };
            if entering {
                frame.props(e).iter().for_each(&mut apply);
                dot.entered = ticknum;
            } else {
                frame.own_props(e).iter().for_each(&mut apply);
            }
        }
        Ok(vec![])
    }

    fn on_temp_entities(&mut self, frame: &TempFrame, _: &CheatAnalyserState, tick: DemoTick) -> Result<Vec<Detection>, Error> {
        let ticknum = u32::from(tick);
        self.bullets_class.sync(frame.tables, is_bullets);
        self.blood_class.sync(frame.tables, is_blood);
        for event in frame.events {
            let int = |id: SendPropIdentifier| frame.find(event, id).and_then(|value| value.int());
            if self.blood_class.get(event.class) {
                let coord = |id: SendPropIdentifier| frame.find(event, id).and_then(|value| value.float());
                if let (Some(x), Some(y), Some(z), Some(ent)) = (coord(BLOOD_X), coord(BLOOD_Y), coord(BLOOD_Z), int(BLOOD_ENT)) {
                    self.bloods.push_back((ticknum, ent as u32, [x, y, z]));
                }
            } else if self.bullets_class.get(event.class) {
                if let (Some(player), Some(weapon_id)) = (int(BULLETS_PLAYER), int(BULLETS_WEAPON)) {
                    if is_rifle(weapon_id) {
                        let origin = frame.find(event, BULLETS_ORIGIN).and_then(|value| value.vector()).map(|v| [v.x, v.y, v.z]);
                        // m_iPlayer is the entity index - 1
                        self.pending.push(Shot { tick: ticknum, ent: (player as u32).wrapping_add(1), weapon_id, origin });
                    }
                }
            }
        }
        Ok(vec![])
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        _: &ParserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        if let Message::GameEvent(ev) = message {
            if let GameEvent::PlayerHurt(h) = &ev.event {
                let by_uid = |uid: u16| state.players.iter().find(|p| p.info.as_ref().is_some_and(|i| u16::from(i.user_id) == uid));
                let other_mini_crit = || {
                    by_uid(h.user_id).is_some_and(|p| VICTIM_MINI_CRIT_CONDS.iter().any(|&c| has_cond(p, c)))
                        || by_uid(h.attacker).is_some_and(|p| ATTACKER_MINI_CRIT_CONDS.iter().any(|&c| has_cond(p, c)))
                };
                self.hurts.push_back(Hurt {
                    tick: u32::from(tick),
                    attacker_uid: h.attacker,
                    victim_uid: h.user_id,
                    custom: h.custom,
                    plain_mini_crit: h.mini_crit && !other_mini_crit(),
                });
            }
        }
        Ok(vec![])
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        if !self.config.get_or_insert_with(|| Config::new(&self.params)).enabled {
            return Ok(vec![]);
        }
        let ticknum = u32::from(state.tick);
        self.record_tick(state, ticknum);
        if !self.pending.iter().any(|s| s.tick + EVAL_DELAY <= ticknum) {
            return Ok(vec![]);
        }
        let (ready, rest): (Vec<Shot>, Vec<Shot>) =
            std::mem::take(&mut self.pending).into_iter().partition(|s| s.tick + EVAL_DELAY <= ticknum);
        self.pending = rest;
        let cfg = self.config.take().unwrap_or_else(|| Config::new(&self.params));
        let detections = ready.into_iter().filter_map(|shot| self.evaluate_shot(&cfg, shot, state)).collect();
        self.config = Some(cfg);
        Ok(detections)
    }

    /// Everything that needs all of a player's shots: the kinds that only count for an already flagged player.
    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let cfg = Config::new(&self.params);
        if !cfg.enabled {
            return Ok(vec![]);
        }
        let gated_min = cfg.gated_min_detections.max(1) as usize;
        let flag_min = cfg.flag_min_detections.max(1) as usize;
        let flag_window = cfg.flag_window_ticks.max(0) as u32;
        // Plain flicks count from `gated_min` per player, and never pair with another
        // kind. Weak flicks only tell a reviewer more about a player flagged by something else.
        let mut flagged: HashSet<u64> = HashSet::new();
        let mut ticks: HashMap<u64, Vec<u32>> = HashMap::new();
        for &(player, tick) in &self.reported {
            ticks.entry(player).or_default().push(tick);
        }
        for (&player, player_ticks) in ticks.iter_mut() {
            player_ticks.sort_unstable();
            if player_ticks.windows(flag_min).any(|w| w[flag_min - 1] - w[0] <= flag_window) {
                flagged.insert(player);
            }
        }
        let plain = std::mem::take(&mut self.plain_flicks);
        let mut counts: HashMap<u64, usize> = HashMap::new();
        for d in &plain {
            *counts.entry(d.player).or_default() += 1;
        }
        flagged.extend(counts.into_iter().filter(|&(_, n)| n >= gated_min).map(|(player, _)| player));
        let weak = std::mem::take(&mut self.weak_flicks);
        let mut detections = Vec::new();
        let mut seen = self.reported.clone();
        for d in plain.into_iter().chain(weak) {
            if flagged.contains(&d.player) && seen.insert((d.player, d.tick)) {
                detections.push(d);
            }
        }
        Ok(detections)
    }
}

impl SniperAim {
    fn record_tick(&mut self, state: &CheatAnalyserState, ticknum: u32) {
        let mut newest_sim = None;
        for (p, fast) in state.fast_players() {
            if p.state != PlayerState::Alive {
                continue;
            }
            let entity = u32::from(p.entity);
            let pos = [p.position.x, p.position.y, p.position.z];
            if p.in_pvs {
                let sim = state.fast_sim_tick(p, fast);
                newest_sim = newest_sim.max(Some(sim));
                if self.heads.len() <= entity as usize {
                    self.heads.resize_with(entity as usize + 1, HeadHistory::default);
                }
                self.heads[entity as usize].add(sim, ticknum, || HeadRecord {
                    sim,
                    pos,
                    yaw: p.view_angle,
                    pitch: p.pitch_angle,
                    ducking: p.is_ducking(),
                    class: p.class,
                });
            }
            if p.class == Class::Sniper {
                let hist = self.history.entry(entity);
                if hist.back().is_some_and(|s| s.tick > ticknum) {
                    hist.clear(); // signon packets carry unrelated ticks
                }
                if hist.back().is_some_and(|s| s.tick == ticknum) {
                    continue;
                }
                if hist.len() >= HISTORY_TICKS {
                    hist.pop_front();
                }
                hist.push_back(Snap { tick: ticknum, pos, yaw: p.view_angle, pitch: p.pitch_angle, ducking: p.is_ducking() });
            }
        }
        if let Some(sim) = newest_sim {
            if self.server_ticks.back().is_some_and(|(t, _)| *t > ticknum) {
                self.server_ticks.clear();
            }
            if self.server_ticks.back().is_none_or(|(t, _)| *t < ticknum) {
                self.server_ticks.push_back((ticknum, sim));
            }
            while self.server_ticks.len() > HISTORY_TICKS {
                self.server_ticks.pop_front();
            }
        }
        while self.bloods.front().is_some_and(|b| b.0 + 2 * EVAL_DELAY < ticknum) {
            self.bloods.pop_front();
        }
        if !self.dots.is_empty() {
            self.update_dots(state, ticknum);
        }
        while self.hurts.front().is_some_and(|h| h.tick + 2 * EVAL_DELAY < ticknum) {
            self.hurts.pop_front();
        }
    }

    fn update_dots(&mut self, state: &CheatAnalyserState, ticknum: u32) {
        for (_, dot) in &mut self.dots {
            let Some(owner) = state.fast.player_index(EntityId::from(dot.owner)).and_then(|index| state.players.get(index)) else {
                continue;
            };
            let view = (owner.view_angle, owner.pitch_angle, [owner.position.x, owner.position.y, owner.position.z]);
            match dot.owner_view {
                Some((yaw, pitch, pos)) if dot.moved != ticknum => {
                    if wrap180(view.0 - yaw).abs() > FROZEN_DOT_YAW
                        || (view.1 - pitch).abs() > FROZEN_DOT_PITCH
                        || dist(view.2, pos) > FROZEN_DOT_MOVE
                    {
                        dot.frozen = true;
                    }
                }
                _ => {
                    dot.owner_view = Some(view);
                    dot.frozen = false;
                }
            }
        }
        // Each owner's most recently moved / created dot; the others are skipped.
        let rank = |id: u32, dot: &Dot| (std::cmp::Reverse(dot.moved.max(dot.entered)), id);
        for (id, dot) in self.dots.iter().filter(|(_, dot)| !dot.frozen) {
            let better = |(other_id, other): &(u32, Dot)| {
                other.owner == dot.owner && !other.frozen && rank(*other_id, other) < rank(*id, dot)
            };
            if self.dots.iter().any(better) {
                continue;
            }
            let hist = self.dot_history.entry(dot.owner);
            if hist.back().is_some_and(|(t, _)| *t > ticknum) {
                hist.clear();
            }
            if hist.back().is_some_and(|(t, _)| *t == ticknum) {
                continue;
            }
            if hist.len() >= HISTORY_TICKS {
                hist.pop_front();
            }
            hist.push_back((ticknum, dot.pos));
        }
    }
}

pub fn create() -> Box<dyn crate::lib::algorithm::CheatAlgorithm<'static> + Send> {
    Box::new(SniperAim::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(j: i32, yaw: f32) -> AimSample {
        AimSample { j, yaw, pitch: 0.0, distance: 2000.0 }
    }

    #[test]
    fn updates_merge_repeated_aim_on_adjacent_ticks_only() {
        let samples = [sample(-4, 1.0), sample(-3, 1.0), sample(-1, 1.0), sample(0, 0.0)];
        let updates = group_updates(&samples, &samples[3]);
        assert_eq!(updates.len(), 3);
        assert_eq!((updates[0].start, updates[0].end), (-4, -3));
        assert_eq!((updates[1].start, updates[1].end), (-1, -1));
        assert!((updates[1].pos.0 - 1.0).abs() < 1e-6);
        assert_eq!((updates[2].start, updates[2].end), (0, 0));
    }

    #[test]
    fn updates_unwrap_yaw_around_180() {
        let samples = [sample(-1, 179.5), sample(0, -179.5)];
        let updates = group_updates(&samples, &samples[1]);
        assert!((updates[0].pos.0 + 1.0).abs() < 1e-4);
    }

    fn dot_track(aim: &[(i32, f32)], shot_tick: u32) -> (VecDeque<Snap>, VecDeque<(u32, [f32; 3])>) {
        let mut shooter = VecDeque::new();
        let mut dots = VecDeque::new();
        for &(j, yaw) in aim {
            let tick = (shot_tick as i32 + j) as u32;
            shooter.push_back(Snap { tick, pos: [0.0, 0.0, 0.0], yaw, pitch: 0.0, ducking: false });
            let r = yaw.to_radians();
            dots.push_back((tick, [2000.0 * r.cos(), 2000.0 * r.sin(), 75.0]));
        }
        (shooter, dots)
    }

    fn enabled() -> Config {
        Config::new(&SniperAim::new().params)
    }

    #[test]
    fn held_snap_on_shot_tick_is_flagged() {
        // Slow drift of 0.02°/tick, then a 1.5° jump on the shot tick that is kept.
        let aim: Vec<(i32, f32)> = (-12..=4).map(|j| (j, if j < 0 { 1.5 + j as f32 * 0.02 } else { 0.0 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        let algo = enabled();
        let event = algo.classify(1000, &shooter, &dots, true).expect("snap");
        assert_eq!(event.kind, SnapKind::Held);
        assert!((event.angle - 1.48).abs() < 0.01);
        // Not a headshot: a held snap needs a headshot.
        assert!(algo.classify(1000, &shooter, &dots, false).is_none());
    }

    #[test]
    fn held_snap_carrying_on_a_turn_is_a_flick_unless_it_stops_dead() {
        // Turning towards the head at 0.1°/tick, a 1.6° update on the shot tick, then the turn goes on.
        let aim: Vec<(i32, f32)> = (-12..=4)
            .map(|j| (j, if j < 0 { 1.5 - 0.1 * j as f32 } else if j == 0 { 0.0 } else { -0.3 - 0.1 * j as f32 }))
            .collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        assert!(enabled().classify(1000, &shooter, &dots, true).is_none());
        // The same snap stopping dead on the head: an aimbot that happened to snap along the turn.
        let aim: Vec<(i32, f32)> = (-12..=4).map(|j| (j, if j < 0 { 1.5 - 0.1 * j as f32 } else { 0.0 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        assert_eq!(enabled().classify(1000, &shooter, &dots, true).map(|e| e.kind), Some(SnapKind::Held));
    }

    #[test]
    fn silent_snap_returning_after_shot_is_flagged_without_headshot() {
        let aim: Vec<(i32, f32)> = (-12..=4).map(|j| (j, if j == 0 { 0.0 } else { 1.5 + j as f32 * 0.02 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        let event = enabled().classify(1000, &shooter, &dots, false).expect("silent snap");
        assert_eq!(event.kind, SnapKind::Silent);
    }

    #[test]
    fn silent_snap_after_resting_aim_is_flagged() {
        // Scoped in at -7 and held still: no preceding movement to compare with.
        let aim: Vec<(i32, f32)> = (-7..=4).filter(|&j| j != 2).map(|j| (j, if j == 0 || j == 1 { 0.0 } else { 0.9 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        let event = enabled().classify(1000, &shooter, &dots, false).expect("silent snap");
        assert_eq!(event.kind, SnapKind::Silent);
    }

    #[test]
    fn held_snap_from_resting_aim_is_not_flagged() {
        // A flick out of a still aim that stays: human.
        let aim: Vec<(i32, f32)> = (-7..=4).map(|j| (j, if j < 0 { 0.9 } else { 0.0 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        assert!(enabled().classify(1000, &shooter, &dots, true).is_none());
        // Resting too briefly.
        let aim: Vec<(i32, f32)> = (-2..=4).map(|j| (j, if j == 0 || j == 1 { 0.0 } else { 0.9 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        assert!(enabled().classify(1000, &shooter, &dots, false).is_none());
    }

    #[test]
    fn silent_return_after_a_tick_without_packet_is_seen() {
        // j=2 has no packet, so the snapped aim is split into two updates before the return at j=4.
        let aim: Vec<(i32, f32)> =
            [(-5, 2.0), (-3, 2.0), (-2, 1.7), (0, 0.0), (1, 0.0), (3, 0.0), (4, 1.8)].into_iter().collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        let event = enabled().classify(1000, &shooter, &dots, false).expect("silent snap");
        assert_eq!(event.kind, SnapKind::Silent);
    }

    fn eye_track(yaw: &[(i32, f32)]) -> VecDeque<Snap> {
        yaw.iter()
            .map(|&(j, yaw)| Snap { tick: (1000 + j) as u32, pos: [0.0; 3], yaw, pitch: 0.35, ducking: false })
            .collect()
    }

    #[test]
    fn eye_spike_out_and_back_is_flagged() {
        let shooter = eye_track(&[(-8, 39.41), (-6, 39.41), (-3, 39.41), (0, 38.01), (1, 39.41), (3, 39.41)]);
        let angle = enabled().eye_spike(1000, &shooter).expect("spike");
        assert!((angle - 1.4).abs() < 0.01);
    }

    #[test]
    fn eye_spike_needs_rest_and_exact_return() {
        // Moves on afterwards.
        let shooter = eye_track(&[(-6, 39.41), (-3, 39.41), (0, 38.01), (1, 38.71)]);
        assert!(enabled().eye_spike(1000, &shooter).is_none());
        // Was turning before the shot.
        let shooter = eye_track(&[(-6, 40.81), (-3, 39.41), (0, 38.01), (1, 39.41)]);
        assert!(enabled().eye_spike(1000, &shooter).is_none());
        // One quantization step: jitter.
        let shooter = eye_track(&[(-6, 39.41), (-3, 39.41), (0, 39.06), (1, 39.41)]);
        assert!(enabled().eye_spike(1000, &shooter).is_none());
    }

    #[test]
    fn fast_continuous_flick_is_not_flagged() {
        // Constant 0.5°/tick sweep: the shot update is no larger than the preceding ones.
        let aim: Vec<(i32, f32)> = (-12..=4).map(|j| (j, -0.5 * j as f32)).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        assert!(enabled().classify(1000, &shooter, &dots, true).is_none());
    }

    #[test]
    fn snap_before_shot_tick_is_not_flagged() {
        // The jump happened two ticks before the shot, the aim then rested.
        let aim: Vec<(i32, f32)> = (-12..=4).map(|j| (j, if j < -2 { 1.5 } else { 0.0 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        assert!(enabled().classify(1000, &shooter, &dots, true).is_none());
    }

    #[test]
    fn silent_outlier_while_turning_is_flagged() {
        // Turning at 0.05°/tick (0.35°/tick before), the shot update jumps 0.6° off the path and the aim
        // continues on it. The jump is less than 3x the preceding updates, so it is no `silent_snap`.
        let aim: Vec<(i32, f32)> =
            (-12..=4).map(|j| (j, if j < -3 { 0.35 * j as f32 + 1.0 } else { 0.05 * j as f32 } + if j == 0 { -0.6 } else { 0.0 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        let event = enabled().classify(1000, &shooter, &dots, false).expect("outlier");
        assert_eq!(event.kind, SnapKind::Outlier);
        assert!((event.path_deviation - 0.6).abs() < 0.01);
        let mut algo = enabled();
        algo.check_silent_outlier = false;
        assert!(algo.classify(1000, &shooter, &dots, false).is_none());
    }

    #[test]
    fn curved_turn_is_not_an_outlier() {
        // Accelerating turn: the shot update is off the straight path, but the aim does not come back.
        let aim: Vec<(i32, f32)> = (-12..=4).map(|j| (j, if j <= 0 { 0.02 * j as f32 } else { 0.5 * j as f32 })).collect();
        let (shooter, dots) = dot_track(&aim, 1000);
        assert!(enabled().classify(1000, &shooter, &dots, true).is_none());
    }

    fn diagonal_track(aim: &[(i32, f32, f32)], shot_tick: u32) -> (VecDeque<Snap>, VecDeque<(u32, [f32; 3])>) {
        let mut shooter = VecDeque::new();
        let mut dots = VecDeque::new();
        for &(j, yaw, pitch) in aim {
            let tick = (shot_tick as i32 + j) as u32;
            shooter.push_back(Snap { tick, pos: [0.0, 0.0, 0.0], yaw, pitch, ducking: false });
            let (y, p) = (yaw.to_radians(), pitch.to_radians());
            dots.push_back((tick, [2000.0 * p.cos() * y.cos(), 2000.0 * p.cos() * y.sin(), 75.0 - 2000.0 * p.sin()]));
        }
        (shooter, dots)
    }

    #[test]
    fn post_shot_diagonal_spike_is_flagged() {
        let aim: Vec<(i32, f32, f32)> = (-6..=4).map(|j| if j == 1 { (j, 21.0, 6.0) } else { (j, 20.0, 5.0) }).collect();
        let (shooter, dots) = diagonal_track(&aim, 1000);
        let spike = enabled().post_spike(1000, &shooter, &dots).expect("spike");
        assert_eq!(spike.delay, 1);
        assert!(spike.return_ratio < 0.01);
        // A one-axis jump of the same size is not the artifact.
        let aim: Vec<(i32, f32, f32)> = (-6..=4).map(|j| if j == 1 { (j, 21.4, 5.0) } else { (j, 20.0, 5.0) }).collect();
        let (shooter, dots) = diagonal_track(&aim, 1000);
        assert!(enabled().post_spike(1000, &shooter, &dots).is_none());
        // Moving on instead of coming back.
        let aim: Vec<(i32, f32, f32)> = (-6..=4).map(|j| if j >= 1 { (j, 21.0, 6.0) } else { (j, 20.0, 5.0) }).collect();
        let (shooter, dots) = diagonal_track(&aim, 1000);
        assert!(enabled().post_spike(1000, &shooter, &dots).is_none());
    }

    fn record(sim: i64, pos: [f32; 3], yaw: f32) -> HeadRecord {
        HeadRecord { sim, pos, yaw, pitch: 0.0, ducking: false, class: Class::Soldier }
    }

    #[test]
    fn head_sits_in_front_of_the_origin_and_interpolates_between_records() {
        // Facing +x and standing still: forward 9.5, left -0.7, up 70.4.
        let records: VecDeque<HeadRecord> = (0..5).map(|i| record(100 + i, [0.0, 0.0, 0.0], 0.0)).collect();
        let head = head_at(&records, 102.0).unwrap();
        assert!((head[0] - 9.5).abs() < 0.01 && (head[1] + 0.7).abs() < 0.01 && (head[2] - 70.4).abs() < 0.01);
        // A missing simulation tick is interpolated; a long gap is not.
        let records: VecDeque<HeadRecord> = [record(100, [0.0, 0.0, 0.0], 0.0), record(104, [40.0, 0.0, 0.0], 0.0)].into_iter().collect();
        assert!(head_at(&records, 102.0).is_some());
        let records: VecDeque<HeadRecord> = [record(100, [0.0, 0.0, 0.0], 0.0), record(120, [40.0, 0.0, 0.0], 0.0)].into_iter().collect();
        assert!(head_at(&records, 110.0).is_none());
    }

    fn flick_of(aim: &[(i32, f32)], blood_yaw: Option<f32>) -> Option<Flick> {
        let (shooter, dots) = dot_track(aim, 1000);
        let shot = Shot { tick: 1000, ent: 1, weapon_id: 17, origin: Some([0.0, 0.0, 75.0]) };
        let blood = blood_yaw.map(|y: f32| [2000.0 * y.to_radians().cos(), 2000.0 * y.to_radians().sin(), 75.0]);
        SniperAim::flick(&shot, &shooter, &dots, blood)
    }

    #[test]
    fn small_out_and_back_is_a_silent_flick() {
        // 2.5 head radii (0.43°) out and straight back.
        let aim: Vec<(i32, f32)> = (-6..=4).map(|j| (j, if j == 0 { 0.0 } else { 0.43 })).collect();
        let f = flick_of(&aim, Some(0.0)).expect("flick");
        assert!((f.impulse - 2.5).abs() < 0.1 && f.turn < -0.99);
        assert_eq!(enabled().flick_kind(&f, false), Some("silent_flick"));
    }

    #[test]
    fn out_and_back_along_a_fast_turn_is_no_silent_flick() {
        // Turning at 0.3°/tick (1.7 head radii); the fired aim is 0.8° further along the turn than the dot
        // path, then the dot is back on it: update timing, not an aimbot.
        let aim: Vec<(i32, f32)> = (-6..=4).map(|j| (j, if j == 0 { 0.0 } else { 0.3 * j as f32 - 0.8 })).collect();
        let f = flick_of(&aim, Some(0.0)).expect("flick");
        assert!(f.pre_cos > 0.99 && f.impulse > 2.5 && f.turn < -0.99);
        assert_eq!(enabled().flick_kind(&f, true), None);
        // The same out-and-back against the turn.
        let aim: Vec<(i32, f32)> = (-6..=4).map(|j| (j, if j == 0 { 0.0 } else { 0.3 * j as f32 + 0.8 })).collect();
        let f = flick_of(&aim, Some(0.0)).expect("flick");
        assert!(f.pre_cos < -0.99 && f.impulse > 2.5);
        assert_eq!(enabled().flick_kind(&f, true), Some("silent_flick"));
    }

    #[test]
    fn sweep_through_the_head_is_no_flick() {
        let aim: Vec<(i32, f32)> = (-6..=4).map(|j| (j, 0.2 * j as f32)).collect();
        let f = flick_of(&aim, Some(0.0)).expect("flick");
        assert!(f.impulse < 0.1 && f.turn > 0.99);
        assert_eq!(enabled().flick_kind(&f, true), None);
    }

    #[test]
    fn jump_from_a_slow_aim_that_stays_is_a_plain_flick_on_a_headshot() {
        let aim: Vec<(i32, f32)> = (-8..=4).map(|j| (j, if j < 0 { 1.0 + j as f32 * 0.01 } else { 0.0 })).collect();
        let f = flick_of(&aim, Some(0.0)).expect("flick");
        assert_eq!(enabled().flick_kind(&f, true), Some("plain_flick"));
        // A body hit also has to come from a resting aim.
        assert_eq!(enabled().flick_kind(&f, false), None);
    }

    #[test]
    fn dot_away_from_the_hit_point_is_stale() {
        let aim: Vec<(i32, f32)> = (-6..=4).map(|j| (j, 1.0)).collect();
        assert!(flick_of(&aim, Some(0.0)).is_none());
    }

    fn gated(kind: &str, player: u64, tick: u32) -> Detection {
        Detection { tick, algorithm: "fidoo/sniperaim".to_string(), player, data: json!({ "type": kind }) }
    }

    #[test]
    fn plain_flicks_count_from_three_and_do_not_pair_with_other_kinds() {
        let mut algo = SniperAim::new();
        algo.plain_flicks = vec![gated("plain_flick", 1, 100), gated("plain_flick", 1, 200), gated("plain_flick", 2, 100), gated("plain_flick", 2, 200), gated("plain_flick", 2, 300), gated("plain_flick", 3, 100)];
        // Player 3 has one strong detection and one plain flick: not enough. Player 4 is flagged and so
        // also gets a weak flick.
        algo.reported.extend([(3, 500), (4, 500), (4, 600)]);
        algo.weak_flicks = vec![gated("silent_flick", 1, 900), gated("silent_flick", 3, 900), gated("silent_flick", 4, 900)];
        let out = algo.finish().unwrap();
        let of = |p: u64| out.iter().filter(|d| d.player == p).count();
        assert_eq!((of(1), of(2), of(3), of(4)), (0, 3, 0, 1));
    }

    #[test]
    fn eye_angles_must_confirm_the_dot() {
        let aim: Vec<(i32, f32)> = (-12..=4).map(|j| (j, if j < 0 { 1.5 + j as f32 * 0.02 } else { 0.0 })).collect();
        let (mut shooter, dots) = dot_track(&aim, 1000);
        assert!(enabled().classify(1000, &shooter, &dots, true).is_some());
        for s in shooter.iter_mut() {
            s.yaw = 1.5; // eye angles never moved
        }
        assert!(enabled().classify(1000, &shooter, &dots, true).is_none());
    }
}
