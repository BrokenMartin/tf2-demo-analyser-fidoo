//! Aimbot on buildings: sentries, dispensers and teleporters of either team (auto sapper, hitscan
//! building aimbot, auto repair with the wrench). See docs/building_aimbot.md.
//!
//! Cheats aim at the centre of the building's collision box (Amalgam hitscan / melee / RijiN auto
//! sapper) or keep the pitch and only set the yaw towards it (Amalgam auto sapper). Two signatures:
//! - **lock**: the view yaw stays within `lock_yaw_tolerance` of the bearing to the building centre
//!   for several samples while that bearing sweeps because the player walks past or around the
//!   building. Standing still and staring at a building sweeps nothing, so engineers working on
//!   their buildings are not flagged however long they look at them.
//! - **silent**: a single eye angle sample lands on the building centre (yaw and pitch) while the
//!   samples before and after point elsewhere and agree with each other (silent aim out-and-back).
//!   `silent_yaw` is the same with only the yaw (sapper), `silent_box` lands inside the building's
//!   angular box from range (coarse eye angles).
//! - **snap_yaw**: with a sapper out, one step of several degrees onto the centre bearing where the
//!   view then stays (snapping between buildings without holding a lock or returning).
//!
//! All but the silent kinds need the view yaw to be near the bearing to the building at the newest sample. That is
//! tested first, without trigonometry (`Settings::faces`); few samples get any further.

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::parser::analyser::{Class, Team};
use tf_demo_parser::{MessageType, ParserState};

use crate::algorithms::fidoo::ml_aimbot::is_hitscan;
use crate::base::cheat_analyser_base::{Building, CheatAnalyserState, PlayerState};
use crate::fast::{wrap_360, PerPlayer, PropInterest, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::FxHashMap;

const ALGORITHM_NAME: &str = "fidoo/building_aimbot";
const FL_DUCKING: u32 = 1 << 1;
/// Largest tick gap between two locked samples of one run
const LOCK_GAP: u32 = 4;
/// Largest tick gap between the three samples of an out-and-back
const SILENT_GAP: u32 = 3;
/// Buildings closer than this horizontally (standing on / in them) have no meaningful bearing
const MIN_HORIZONTAL_DIST: f32 = 32.0;
const MAX_DIST: f32 = 2500.0;
/// Steeper than this the yaw to a building is ill defined
const MAX_TARGET_PITCH: f32 = 60.0;
/// A bearing step larger than this between two samples is a teleport / respawn, not movement
const MAX_BEARING_STEP: f32 = 25.0;
const MAX_EYE_STEP: f32 = 120.0;
/// Silent events closer together than this are one flick
const SILENT_DEDUPE: u32 = 16;
/// Beyond this a silent event needs a hitscan weapon
const MELEE_SILENT_DIST: f32 = 200.0;
/// Snaps closer together than this are one snap (alternating silent samples)
const SNAP_DEDUPE: u32 = 4;
/// snap_yaw: the sample after the landing stays this close to the centre bearing
const SNAP_STAY: f32 = 1.0;
/// silent_box: margins for the networked eye angle resolution (~0.35° yaw, ~0.7° pitch)
const BOX_YAW_MARGIN: f32 = 0.5;
const BOX_PITCH_MARGIN: f32 = 1.0;
/// Closer than this a building's box is too large for landing in it to mean anything
const MIN_BOX_DIST: f32 = 300.0;

fn is_sapper(weapon: &str) -> bool {
    let w = weapon.to_lowercase();
    ["sapper", "red-tape", "ap-sap", "snack attack"].iter().any(|s| w.contains(s))
}

#[derive(Clone, Copy)]
struct Sample {
    tick: u32,
    eye: [f32; 3],
    yaw: f32,
    pitch: f32,
    /// View direction
    dir: [f32; 3],
}

/// What the checks need of a building, once per tick
struct Target {
    ent: u32,
    /// Blueprint, carried or destroyed
    gone: bool,
    /// Centre of the collision box, and its half width / half height
    centre: [f32; 3],
    half_w: f32,
    half_h: f32,
    ty: &'static str,
    team: Team,
    builder: u32,
}

/// The parameters
struct Settings {
    enabled: bool,
    yaw_tol: f32,
    silent_tol: f32,
    min_flick: f32,
    min_snap_step: f32,
    lock: LockSettings,
    min_silent: usize,
    min_silent_yaw: usize,
    min_snap_yaw: usize,
    min_silent_box: usize,
    max_detections: usize,
    /// Squared sine of the largest yaw error that matters at the newest sample, `None`: too large for `faces`
    facing_sin_sq: Option<f32>,
    /// Squared distance between the view vectors of the smallest flick
    flick_chord_sq: f32,
}

#[derive(Clone, Copy)]
struct LockSettings {
    min_samples: u32,
    min_sweep: f32,
    min_yaw_sweep: f32,
    pitch_tol: f32,
}

impl From<&Parameters> for Settings {
    fn from(params: &Parameters) -> Self {
        let f = |name: &str| get_parameter_value::<f32>(params, name);
        let count = |name: &str| get_parameter_value::<i32>(params, name).max(1);
        let yaw_tol = f("lock_yaw_tolerance");
        let min_flick = f("min_silent_flick");
        // The margins are far above the rounding errors of f32
        let facing = yaw_tol.max(SNAP_STAY) + 0.05;
        let flick_half_sin = (min_flick.clamp(0.0, 180.0) * 0.5).to_radians().sin();
        Self {
            enabled: get_parameter_value::<bool>(params, "enabled"),
            yaw_tol,
            silent_tol: f("silent_tolerance"),
            min_flick,
            min_snap_step: f("min_snap_step"),
            lock: LockSettings {
                min_samples: count("min_lock_samples") as u32,
                min_sweep: f("min_lock_sweep"),
                min_yaw_sweep: f("min_yaw_lock_sweep"),
                pitch_tol: f("lock_pitch_tolerance"),
            },
            min_silent: count("min_silent") as usize,
            min_silent_yaw: count("min_silent_yaw") as usize,
            min_snap_yaw: count("min_snap_yaw") as usize,
            min_silent_box: count("min_silent_box") as usize,
            max_detections: count("max_detections") as usize,
            facing_sin_sq: (facing < 80.0).then(|| facing.to_radians().sin().powi(2)),
            flick_chord_sq: 4.0 * flick_half_sin * flick_half_sin * 0.98,
        }
    }
}

impl Settings {
    /// False when the yaw of the sample is further from the bearing to the target than any check at the newest sample
    /// allows (`lock_yaw_tolerance`, `SNAP_STAY`).
    #[inline(always)]
    fn faces(&self, sample: &Sample, target: &Target) -> bool {
        // Looking straight up or down, `dir` has no usable horizontal part
        let (Some(sin_sq), true) = (self.facing_sin_sq, sample.pitch.abs() < 89.4) else { return true };
        let (dx, dy) = (target.centre[0] - sample.eye[0], target.centre[1] - sample.eye[1]);
        let [x, y, _] = sample.dir;
        let (cross, dot) = (x * dy - y * dx, x * dx + y * dy);
        dot >= 0.0 && cross * cross <= sin_sq * ((x * x + y * y) * (dx * dx + dy * dy))
    }

    /// False when the view did not go out and back over the three samples by at least the smallest flick.
    ///
    /// The angle from `a` to `c` has to be below half of the smaller one of the others. For vectors that are up to 180
    /// degrees apart this means at most 0.5 times the squared distance.
    #[inline(always)]
    fn out_and_back(&self, a: &Sample, b: &Sample, c: &Sample) -> bool {
        let chord_sq = |a: &Sample, b: &Sample| {
            let d = [b.dir[0] - a.dir[0], b.dir[1] - a.dir[1], b.dir[2] - a.dir[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        let flick = chord_sq(a, b).min(chord_sq(b, c));
        !(flick < self.flick_chord_sq || chord_sq(a, c) > 0.52 * flick)
    }
}

/// An open lock on one building
struct Run {
    start: u32,
    last: u32,
    samples: u32,
    sweep: f32,
    bearing: f32,
    eye: [f32; 3],
    max_yaw_err: f32,
    pitch_err_sum: f32,
    pitch_abs_sum: f32,
    min_dist: f32,
    max_dist: f32,
    weapon: String,
    building: &'static str,
    own: bool,
    enemy: bool,
}

#[derive(Clone)]
struct Event {
    tick: u32,
    kind: &'static str,
    /// Bearing sweep for locks, flick size for silent events
    size: f32,
    data: serde_json::Value,
}

#[derive(Default)]
struct PlayerData {
    sid: u64,
    last_sim: Option<i64>,
    prev: [Option<Sample>; 2],
    /// By entity of the building
    runs: FxHashMap<u32, Run>,
    events: Vec<Event>,
}

pub struct BuildingAimbot {
    params: Parameters,
    /// Read from `params` when needed first; `params()` can change them
    settings: Option<Settings>,
    players: PerPlayer<PlayerData>,
    targets: Vec<Target>,
}

impl Default for BuildingAimbot {
    fn default() -> Self {
        Self::new()
    }
}

fn wrap(a: f32) -> f32 {
    wrap_360(a + 180.0) - 180.0
}

fn view_height(class: Class, ducking: bool) -> f32 {
    if ducking {
        return 45.0;
    }
    match class {
        Class::Scout => 65.0,
        Class::Sniper | Class::Medic | Class::Heavy | Class::Spy => 75.0,
        _ => 68.0,
    }
}

/// Centre of the collision box above the origin, and the box half width / half height
fn building_box(b: &Building) -> (&'static str, f32, f32, f32) {
    match b {
        Building::Sentry(s) if s.is_mini => ("sentry", 24.75, 15.0, 24.75),
        Building::Sentry(_) => ("sentry", 33.0, 20.0, 33.0),
        Building::Dispenser(_) => ("dispenser", 27.5, 20.0, 27.5),
        Building::Teleporter(_) => ("teleporter", 6.0, 24.0, 6.0),
    }
}

fn angle(a: [f32; 3], b: [f32; 3]) -> f32 {
    let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().atan2(d).to_degrees()
}

impl BuildingAimbot {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".to_string(), Parameter::Bool(false)),
                ("lock_yaw_tolerance".to_string(), Parameter::Float(0.3)),
                ("min_lock_samples".to_string(), Parameter::Int(3)),
                ("min_lock_sweep".to_string(), Parameter::Float(20.0)),
                ("min_yaw_lock_sweep".to_string(), Parameter::Float(30.0)),
                ("lock_pitch_tolerance".to_string(), Parameter::Float(1.0)),
                ("silent_tolerance".to_string(), Parameter::Float(0.35)),
                ("min_silent_flick".to_string(), Parameter::Float(1.5)),
                ("min_silent".to_string(), Parameter::Int(2)),
                ("min_silent_yaw".to_string(), Parameter::Int(2)),
                ("min_snap_step".to_string(), Parameter::Float(5.0)),
                ("min_snap_yaw".to_string(), Parameter::Int(3)),
                ("min_silent_box".to_string(), Parameter::Int(4)),
                ("max_detections".to_string(), Parameter::Int(5)),
            ]),
            settings: None,
            players: PerPlayer::default(),
            targets: Vec::new(),
        }
    }

    fn close_run(run: Run, ent: u32, cfg: LockSettings, events: &mut Vec<Event>) {
        let LockSettings { min_samples, min_sweep, min_yaw_sweep, pitch_tol } = cfg;
        if run.samples < min_samples || run.sweep < min_sweep {
            return;
        }
        // Yaw only locks are what circle strafing around a building looks like; only the auto
        // sapper aims the yaw alone, everything else aims at the centre with the pitch too.
        // A legit spy running around a sentry and jumping can line up the yaw by luck (25° seen),
        // so yaw only locks need a larger sweep.
        let yaw_only = run.pitch_abs_sum / run.samples as f32 > pitch_tol;
        if yaw_only && (!is_sapper(&run.weapon) || run.sweep < min_yaw_sweep) {
            return;
        }
        events.push(Event {
            tick: run.start,
            kind: "lock",
            size: run.sweep,
            data: json!({
                "kind": "lock",
                "building": run.building,
                "entity": ent,
                "own_building": run.own,
                "enemy_building": run.enemy,
                "weapon": run.weapon,
                "sweep_deg": (run.sweep * 10.0).round() / 10.0,
                "samples": run.samples,
                "ticks": run.last - run.start,
                "max_yaw_error_deg": (run.max_yaw_err * 100.0).round() / 100.0,
                "mean_pitch_error_deg": (run.pitch_err_sum / run.samples as f32 * 100.0).round() / 100.0,
                "distance": [run.min_dist.round(), run.max_dist.round()],
            }),
        });
    }
}

impl<'a> CheatAlgorithm<'a> for BuildingAimbot {
    fn algorithm_name(&self) -> &str {
        ALGORITHM_NAME
    }

    fn tooltip(&self) -> &'static str {
        "Aimbot on sentries, dispensers and teleporters (auto sapper, building aimbot, auto repair): the view yaw stays locked on the building centre while the player moves past it, or single eye angle samples snap onto the centre and back (silent aim)."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.settings = None;
        Some(&mut self.params)
    }

    // Never hidden by the global sliding window: detections are chosen per player over the whole demo
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    // Silent events are counted per player over the whole demo before they are reported
    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(Vec::new())
    }

    fn init(&mut self) -> Result<(), Error> {
        let params = std::mem::take(&mut self.params);
        *self = Self::new();
        self.params = params;
        Ok(())
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _parser_state: &ParserState) -> Result<Vec<Detection>, Error> {
        let cfg = self.settings.get_or_insert_with(|| Settings::from(&self.params));
        if !cfg.enabled || state.buildings.is_empty() {
            return Ok(vec![]);
        }
        let (yaw_tol, silent_tol, min_flick, min_snap_step) = (cfg.yaw_tol, cfg.silent_tol, cfg.min_flick, cfg.min_snap_step);
        let tick = u32::from(state.tick);
        self.targets.clear();
        self.targets.extend(state.buildings.values().map(|b| {
            let (ty, cz, half_w, half_h) = building_box(b);
            let bp = b.position();
            Target {
                ent: u32::from(b.entity_id()),
                // blueprints and carried buildings move with their engineer's view
                gone: b.placing_or_carried() || (b.max_health() > 0 && b.health() == 0),
                centre: [bp.x, bp.y, bp.z + cz],
                half_w,
                half_h,
                ty,
                team: b.team(),
                builder: b.builder_entity_index(),
            }
        }));

        for (p, fast) in state.fast_players() {
            if !p.in_pvs || p.state != PlayerState::Alive || fast.pid == NO_PID {
                continue;
            }
            let pd = self.players.entry(fast.pid);
            let sim = state.fast_sim_tick(p, fast);
            if pd.last_sim.replace(sim) == Some(sim) {
                continue;
            }
            pd.sid = fast.sid;
            let ducking = p.flags & FL_DUCKING != 0;
            let eye = [p.position.x, p.position.y, p.position.z + view_height(p.class, ducking)];
            let cur_dir = [fast.eye.2, fast.eye.0, -fast.eye.1];
            let cur = Sample { tick, eye, yaw: p.view_angle, pitch: p.pitch_angle, dir: cur_dir };
            let weapon = || state.weapon_name(fast);

            // silent: the previous sample on a building centre, its neighbours elsewhere and together
            let silent_ctx = match pd.prev {
                [Some(b), Some(a)]
                    if cur.tick.wrapping_sub(b.tick) <= SILENT_GAP
                        && b.tick.wrapping_sub(a.tick) <= SILENT_GAP
                        && cfg.out_and_back(&a, &b, &cur) =>
                {
                    let (da, db) = (a.dir, b.dir);
                    let (ab, bc, ac) = (angle(da, db), angle(db, cur_dir), angle(da, cur_dir));
                    (ab >= min_flick && bc >= min_flick && ac < 0.5 * ab.min(bc)).then_some((b, db, ab.min(bc), ac))
                }
                _ => None,
            };

            for b in &self.targets {
                let ent = b.ent;
                // Nothing to do for a building that is neither faced nor locked on
                if silent_ctx.is_none()
                    && !cfg.faces(&cur, b)
                    && (pd.runs.is_empty() || !pd.runs.contains_key(&ent))
                {
                    continue;
                }
                if b.gone {
                    pd.runs.remove(&ent);
                    continue;
                }
                let own = b.builder == u32::from(p.entity);
                let (ty, half_w, half_h, c) = (b.ty, b.half_w, b.half_h, b.centre);
                let (dx, dy, dz) = (c[0] - eye[0], c[1] - eye[1], c[2] - eye[2]);
                let hd = dx.hypot(dy);
                if hd < MIN_HORIZONTAL_DIST || hd > MAX_DIST {
                    pd.runs.remove(&ent);
                    continue;
                }
                let target_pitch = -dz.atan2(hd).to_degrees();
                if target_pitch.abs() > MAX_TARGET_PITCH {
                    continue;
                }
                let bearing = dy.atan2(dx).to_degrees();
                let yaw_err = wrap(cur.yaw - bearing);

                if let Some((bs, db, flick, ret)) = silent_ctx {
                    let to_c = [c[0] - bs.eye[0], c[1] - bs.eye[1], c[2] - bs.eye[2]];
                    let err = angle(db, to_c);
                    let a = pd.prev[1].unwrap();
                    let a_err = angle(a.dir, to_c);
                    // yaw only: Amalgam's auto sapper does not aim the pitch
                    let b_yaw_err = wrap(bs.yaw - to_c[1].atan2(to_c[0]).to_degrees()).abs();
                    let a_yaw_err = wrap(a.yaw - to_c[1].atan2(to_c[0]).to_degrees()).abs();
                    let enemy = b.team != p.team;
                    let dist_b = norm3(to_c);
                    // inside the box's angular extent (plus the networked angle resolution)
                    let in_box = |s: &Sample| {
                        let to = [c[0] - s.eye[0], c[1] - s.eye[1], c[2] - s.eye[2]];
                        let h = to[0].hypot(to[1]);
                        let ye = wrap(s.yaw - to[1].atan2(to[0]).to_degrees()).abs();
                        let pe = (s.pitch + to[2].atan2(h).to_degrees()).abs();
                        ye <= half_w.atan2(h).to_degrees() + BOX_YAW_MARGIN && pe <= half_h.atan2(h).to_degrees() + BOX_PITCH_MARGIN
                    };
                    let kind = if err <= silent_tol && a_err > flick * 0.5 && enemy {
                        Some("silent")
                    } else if b_yaw_err <= yaw_tol && a_yaw_err > flick * 0.5 {
                        Some("silent_yaw")
                    } else if enemy && dist_b >= MIN_BOX_DIST && in_box(&bs) && !in_box(&a) && !in_box(&cur) {
                        Some("silent_box")
                    } else {
                        None
                    };
                    let w = kind.map(|_| weapon());
                    // silent: guns at any range, anything else (melee) only up close; projectile aimbots
                    // aim at the feet / with gravity, not the centre. silent_yaw: the auto sapper.
                    let kind = match (kind, w) {
                        (Some("silent"), Some(w)) if dist_b <= MELEE_SILENT_DIST || is_hitscan(w) => Some("silent"),
                        (Some("silent_yaw"), Some(w)) if is_sapper(w) => Some("silent_yaw"),
                        (Some("silent_box"), Some(w)) if is_hitscan(w) => Some("silent_box"),
                        _ => None,
                    };
                    // one flick across several samples counts once; box shots follow the fire rate
                    let repeat = kind.is_some_and(|k| {
                        let dedupe = if k == "silent_box" { SNAP_DEDUPE } else { SILENT_DEDUPE };
                        pd.events.iter().rev().take(8).any(|e| e.kind == k && bs.tick.wrapping_sub(e.tick) <= dedupe)
                    });
                    if let (Some(kind), Some(w), false) = (kind, w, repeat) {
                        pd.events.push(Event {
                            tick: bs.tick,
                            kind,
                            size: flick,
                            data: json!({
                                "kind": kind,
                                "building": ty,
                                "entity": ent,
                                "own_building": own,
                                "enemy_building": enemy,
                                "weapon": w,
                                "error_deg": (err * 100.0).round() / 100.0,
                                "yaw_error_deg": (b_yaw_err * 100.0).round() / 100.0,
                                "flick_deg": (flick * 100.0).round() / 100.0,
                                "return_deg": (ret * 100.0).round() / 100.0,
                                "distance": dist_b.round(),
                            }),
                        });
                    }
                }

                // snap_yaw: the previous sample stepped from well off the centre bearing straight onto
                // it, and the view stays there (a fast turn passing through the bearing does not)
                let snap = match pd.prev {
                    [Some(bs), Some(a)]
                        if cur.tick.wrapping_sub(bs.tick) <= SILENT_GAP
                            && bs.tick.wrapping_sub(a.tick) <= SILENT_GAP
                            && yaw_err.abs() <= SNAP_STAY
                            && b.team != p.team =>
                    {
                        let yaw_to = |s: &Sample| wrap(s.yaw - (c[1] - s.eye[1]).atan2(c[0] - s.eye[0]).to_degrees()).abs();
                        let (step, landed) = (yaw_to(&a), yaw_to(&bs));
                        (landed <= yaw_tol && step >= min_snap_step).then_some((bs, step, landed))
                    }
                    _ => None,
                };
                if let Some((bs, step, landed)) = snap {
                    let w = weapon();
                    let repeat = pd.events.iter().rev().take(8).any(|e| e.kind == "snap_yaw" && bs.tick.wrapping_sub(e.tick) <= SNAP_DEDUPE);
                    if is_sapper(w) && !repeat {
                        pd.events.push(Event {
                            tick: bs.tick,
                            kind: "snap_yaw",
                            size: step,
                            data: json!({
                                "kind": "snap_yaw",
                                "building": ty,
                                "entity": ent,
                                "own_building": own,
                                "enemy_building": true,
                                "weapon": w,
                                "yaw_error_deg": (landed.abs() * 100.0).round() / 100.0,
                                "snap_deg": (step * 100.0).round() / 100.0,
                                "distance": (hd * hd + dz * dz).sqrt().round(),
                            }),
                        });
                    }
                }

                if yaw_err.abs() >= yaw_tol {
                    continue;
                }
                let pitch_err = cur.pitch - target_pitch;
                let dist = (hd * hd + dz * dz).sqrt();
                let extend = pd.runs.get(&ent).is_some_and(|r| {
                    let step = wrap(bearing - r.bearing).abs();
                    let moved = ((eye[0] - r.eye[0]).powi(2) + (eye[1] - r.eye[1]).powi(2) + (eye[2] - r.eye[2]).powi(2)).sqrt();
                    tick.wrapping_sub(r.last) <= LOCK_GAP && step <= MAX_BEARING_STEP && moved <= MAX_EYE_STEP
                });
                if extend {
                    let r = pd.runs.get_mut(&ent).unwrap();
                    r.sweep += wrap(bearing - r.bearing).abs();
                    r.bearing = bearing;
                    r.eye = eye;
                    r.last = tick;
                    r.samples += 1;
                    r.max_yaw_err = r.max_yaw_err.max(yaw_err.abs());
                    r.pitch_err_sum += pitch_err;
                    r.pitch_abs_sum += pitch_err.abs();
                    r.min_dist = r.min_dist.min(dist);
                    r.max_dist = r.max_dist.max(dist);
                    continue;
                }
                let run = Run {
                    start: tick,
                    last: tick,
                    samples: 1,
                    sweep: 0.0,
                    bearing,
                    eye,
                    max_yaw_err: yaw_err.abs(),
                    pitch_err_sum: pitch_err,
                    pitch_abs_sum: pitch_err.abs(),
                    min_dist: dist,
                    max_dist: dist,
                    weapon: weapon().to_string(),
                    building: ty,
                    own,
                    enemy: b.team != p.team,
                };
                if let Some(old) = pd.runs.insert(ent, run) {
                    Self::close_run(old, ent, cfg.lock, &mut pd.events);
                }
            }

            // close runs that can no longer be extended
            if !pd.runs.is_empty() {
                let stale: Vec<u32> =
                    pd.runs.iter().filter(|(_, r)| tick.wrapping_sub(r.last) > LOCK_GAP).map(|(&e, _)| e).collect();
                for ent in stale {
                    if let Some(run) = pd.runs.remove(&ent) {
                        Self::close_run(run, ent, cfg.lock, &mut pd.events);
                    }
                }
            }
            pd.prev = [Some(cur), pd.prev[0]];
        }
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        let cfg = self.settings.get_or_insert_with(|| Settings::from(&self.params));
        let mut detections = Vec::new();
        let mut players: Vec<&mut PlayerData> =
            self.players.iter_mut().map(|(_, pd)| pd).filter(|pd| !pd.events.is_empty() || !pd.runs.is_empty()).collect();
        players.sort_unstable_by_key(|pd| pd.sid);
        for pd in players {
            let sid = pd.sid;
            for (ent, run) in std::mem::take(&mut pd.runs) {
                Self::close_run(run, ent, cfg.lock, &mut pd.events);
            }
            let locks: Vec<&Event> = pd.events.iter().filter(|e| e.kind == "lock").collect();
            let silents: Vec<&Event> = pd.events.iter().filter(|e| e.kind == "silent").collect();
            let silents_yaw: Vec<&Event> = pd.events.iter().filter(|e| e.kind == "silent_yaw").collect();
            let snaps_yaw: Vec<&Event> = pd.events.iter().filter(|e| e.kind == "snap_yaw").collect();
            let silents_box: Vec<&Event> = pd.events.iter().filter(|e| e.kind == "silent_box").collect();
            let total_sweep: f32 = locks.iter().map(|e| e.size).sum();
            let mut report: Vec<&Event> = Vec::new();
            // snap_yaw counts together with silent_yaw: both are the auto sapper's yaw on the centre
            let sapper_yaw = snaps_yaw.len() + silents_yaw.len() >= cfg.min_snap_yaw;
            for (events, report_kind) in [
                (locks.clone(), !locks.is_empty()),
                (silents.clone(), silents.len() >= cfg.min_silent),
                (silents_yaw.clone(), silents_yaw.len() >= cfg.min_silent_yaw || sapper_yaw),
                (snaps_yaw.clone(), sapper_yaw),
                (silents_box.clone(), silents_box.len() >= cfg.min_silent_box),
            ] {
                if report_kind && !events.is_empty() {
                    let mut e = events;
                    e.sort_by(|a, b| b.size.total_cmp(&a.size));
                    report.extend(e.into_iter().take(cfg.max_detections));
                }
            }
            for e in report {
                let mut data = e.data.clone();
                data["player_lock_sweep_deg"] = json!((total_sweep * 10.0).round() / 10.0);
                data["player_locks"] = json!(locks.len());
                data["player_silent"] = json!(silents.len());
                data["player_silent_yaw"] = json!(silents_yaw.len());
                data["player_snap_yaw"] = json!(snaps_yaw.len());
                data["player_silent_box"] = json!(silents_box.len());
                detections.push(Detection { tick: e.tick, algorithm: ALGORITHM_NAME.to_string(), player: sid, data });
            }
        }
        detections.sort_by_key(|d| d.tick);
        Ok(detections)
    }
}

fn norm3(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(tick: u32, yaw: f32, pitch: f32) -> Sample {
        let (y, p) = (yaw.to_radians(), pitch.to_radians());
        Sample { tick, eye: [10.0, -20.0, 75.0], yaw, pitch, dir: [p.cos() * y.cos(), p.cos() * y.sin(), -p.sin()] }
    }

    /// The tests in front of the checks may only rule out what the checks don't accept.
    #[test]
    fn shortcuts_keep_every_candidate() {
        let cfg = Settings::from(&BuildingAimbot::new().params);
        let (mut faced, mut flicks, mut no_flicks) = (0, 0, 0);
        for i in 0..200_000u32 {
            let random = |salt: u32, n: u32| (i.wrapping_mul(2_654_435_761).wrapping_add(salt) ^ (i >> 3)).wrapping_mul(0x9E37_79B1) % n;
            let pitch = random(1, 17_900) as f32 / 100.0 - 89.5;
            let a = sample(1, random(2, 36_000) as f32 / 100.0, pitch);
            let distance = MIN_HORIZONTAL_DIST + random(3, 2400) as f32;
            let bearing = (a.yaw + random(4, 400) as f32 / 100.0 - 2.0).to_radians();
            let target = Target {
                ent: 1,
                gone: false,
                centre: [a.eye[0] + distance * bearing.cos(), a.eye[1] + distance * bearing.sin(), 30.0],
                half_w: 20.0,
                half_h: 33.0,
                ty: "sentry",
                team: Team::Blue,
                builder: 1,
            };
            let (dx, dy) = (target.centre[0] - a.eye[0], target.centre[1] - a.eye[1]);
            let yaw_err = wrap(a.yaw - dy.atan2(dx).to_degrees()).abs();
            assert!(cfg.faces(&a, &target) || (yaw_err >= cfg.yaw_tol && yaw_err > SNAP_STAY), "{yaw_err} {}", a.pitch);
            faced += u32::from(cfg.faces(&a, &target));

            let size = [4.0, 40.0, 180.0][random(7, 3) as usize];
            let near = |from: &Sample, salt: u32, size: f32| {
                let step = |salt: u32| (random(salt, 2000) as f32 / 1000.0 - 1.0) * size;
                sample(2, from.yaw + step(salt), from.pitch + step(salt + 1))
            };
            let (b, c) = (near(&a, 10, size), near(&a, 20, size * 0.4));
            let (ab, bc, ac) = (angle(a.dir, b.dir), angle(b.dir, c.dir), angle(a.dir, c.dir));
            let back = ab >= cfg.min_flick && bc >= cfg.min_flick && ac < 0.5 * ab.min(bc);
            assert!(cfg.out_and_back(&a, &b, &c) || !back, "{ab} {bc} {ac}");
            flicks += u32::from(back);
            no_flicks += u32::from(!cfg.out_and_back(&a, &b, &c));
        }
        assert!((50_000..150_000).contains(&faced), "{faced}");
        assert!(flicks > 20_000 && no_flicks > 20_000, "{flicks} {no_flicks}");
    }
}
