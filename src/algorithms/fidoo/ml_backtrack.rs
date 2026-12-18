//! Registered hitscan impact positions versus simulation history. See docs/ml_backtrack.md.
//!
//! A tick only appends the new simulation updates to a ring per player. Everything else happens for hits with a
//! matching bullet and blood impact (`observe`, `curve`) and in `finish`.
use crate::base::cheat_analyser_base::{CheatAnalyserState, PlayerState};
use crate::fast::{ClassMap, PropCodes, PropInterest, PropPattern, TempFrame};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use anyhow::Error;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use tf_demo_parser::demo::{
    data::DemoTick, gamevent::GameEvent, message::Message, parser::analyser::Class,
};
use tf_demo_parser::{MessageType, ParserState};

const LAGS: usize = 68;
const UNKNOWN: u8 = 255;
const HURT_DELAY: u32 = 8;
/// Simulation updates kept per player, and the ring they are in (a power of two)
const HISTORY: usize = 96;
const RING: usize = 128;

const PROPS: &[PropPattern] = &[
    PropPattern::id("DT_TEFireBullets", "m_iPlayer"),
    PropPattern::id("DT_TEFireBullets", "m_iWeaponID"),
    PropPattern::id("DT_TEFireBullets", "m_vecOrigin"),
    PropPattern::id("DT_TETFBlood", "entindex"),
    PropPattern::id("DT_TETFBlood", "m_vecOrigin[0]"),
    PropPattern::id("DT_TETFBlood", "m_vecOrigin[1]"),
    PropPattern::id("DT_TETFBlood", "m_vecOrigin[2]"),
];
const BULLETS: u8 = 1;
const BLOOD: u8 = 2;

/// Head centre relative to the origin (copy of `fidoo/sniperaim`'s fit on 7000 server-confirmed
/// headshots): forward, forward per pitch / 90, left, up, up per pitch / 90, forward per forward speed /
/// 300 HU/s, left per left speed / 300 HU/s. Index: class, then standing / ducked.
const HEAD_MODEL: [[[f32; 7]; 2]; 9] = [
    [
        [10.1, -2.2, 0.6, 65.9, -5.8, 2.4, 3.2],
        [6.5, 18.9, 1.4, 56.7, -10.5, 4.6, -0.2],
    ], // Scout
    [
        [9.5, -0.7, -0.7, 70.4, -7.4, 2.8, 0.6],
        [8.9, 8.9, -2.7, 66.3, 11.4, -2.2, 3.8],
    ], // Soldier
    [
        [8.7, 12.2, -2.4, 67.0, -7.8, 1.6, -0.1],
        [14.4, 19.3, -5.9, 57.5, 3.0, -14.6, -3.6],
    ], // Pyro
    [
        [8.9, 7.8, -2.5, 70.7, -8.5, -2.0, 2.1],
        [12.7, -5.5, -4.9, 63.7, 13.2, 5.1, 3.5],
    ], // Demoman
    [
        [3.6, 3.4, 1.6, 74.4, -2.6, 0.4, 4.4],
        [-0.9, -2.4, -1.2, 67.1, 16.7, 0.6, 0.3],
    ], // Heavy
    [
        [9.2, 12.1, -3.1, 65.6, -7.4, 0.0, 1.7],
        [11.7, 2.4, -2.5, 54.1, -7.3, -8.8, 12.1],
    ], // Engineer
    [
        [4.9, -3.7, -1.0, 74.2, -4.1, 1.5, 2.2],
        [7.0, 0.0, -2.0, 60.0, 0.0, 0.0, 0.0],
    ], // Medic
    [
        [2.1, -4.2, -1.6, 74.3, -4.3, 6.0, 2.2],
        [3.0, -11.0, -3.9, 72.0, -3.4, 5.7, 9.8],
    ], // Sniper
    [
        [7.4, 5.2, 0.1, 72.8, -3.3, 0.2, 2.7],
        [10.1, 2.8, -1.2, 68.1, 6.5, -6.0, 5.6],
    ], // Spy
];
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

/// Head centre of record `i`, its velocity taken from the records two steps away
fn head_of(records: &Track, i: usize) -> Option<[f32; 3]> {
    let r = records.get(i)?;
    let m = head_model(records.class, r.ducking)?;
    let (a, b) = (
        records.at(i.saturating_sub(2)),
        records.at((i + 2).min(records.len() - 1)),
    );
    let dt = (b.sim - a.sim).max(1) as f32;
    let v = [(b.pos[0] - a.pos[0]) / dt, (b.pos[1] - a.pos[1]) / dt];
    let (sin, cos) = r.yaw.to_radians().sin_cos();
    let (f, l) = ([cos, sin], [-sin, cos]);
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

fn weapon_family(id: u16) -> Option<&'static str> {
    Some(match id {
        12..=15 | 69 => "Shotgun",
        16 | 76 | 85 => "Scattergun",
        71 => "Shortstop",
        17 | 77 | 99 => "Sniper rifle",
        18 => "Minigun",
        19 | 103 => "SMG",
        41 | 42 | 75 => "Pistol",
        43 => "Revolver",
        _ => return None,
    })
}

/// One simulation update of a player
#[derive(Clone, Copy, Default)]
struct Record {
    tick: u32,
    sim: i32,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    ducking: bool,
}

/// The latest updates of a player since they connected, changed class, teleported or were last lost.
/// Index 0 is the oldest.
#[derive(Clone)]
struct Track {
    uid: u16,
    class: Class,
    /// Updates `first..end` are valid, update `n` is at `n % RING`
    first: usize,
    end: usize,
    ring: Box<[Record]>,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            uid: 0,
            class: Class::Other,
            first: 0,
            end: 0,
            ring: vec![Record::default(); RING].into_boxed_slice(),
        }
    }
}

impl Track {
    fn len(&self) -> usize {
        self.end - self.first
    }
    #[inline(always)]
    fn at(&self, i: usize) -> &Record {
        &self.ring[(self.first + i) % RING]
    }
    fn get(&self, i: usize) -> Option<&Record> {
        (i < self.len()).then(|| self.at(i))
    }
    fn front(&self) -> Option<&Record> {
        self.get(0)
    }
    #[inline(always)]
    fn back(&self) -> Option<&Record> {
        (self.end != self.first).then(|| &self.ring[(self.end - 1) % RING])
    }
    fn clear(&mut self) {
        self.first = self.end;
    }
    #[inline(always)]
    fn push(&mut self, record: Record) {
        self.ring[self.end % RING] = record;
        self.end += 1;
        if self.len() > HISTORY {
            self.first += 1;
        }
    }
    /// Index of the first update at or after a simulation tick
    fn lower_bound(&self, sim: i64) -> usize {
        (0..self.len()).rev().find(|&i| i64::from(self.at(i).sim) < sim).map_or(0, |i| i + 1)
    }
}

struct Fire {
    tick: u32,
    server: i64,
    ent: u32,
    weapon: u16,
    origin: [f32; 3],
}
struct Impact {
    tick: u32,
    ent: u32,
    pos: [f32; 3],
}
struct Hurt {
    tick: u32,
    attacker: u64,
    victim: u64,
    /// Entities, and their indices in `CheatAnalyserState::players`
    shooter: u32,
    target: u32,
    shooter_index: usize,
    target_index: usize,
    uid: u16,
    target_uid: u16,
    weapon: u16,
    ping: u16,
    head: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Hit {
    pub tick: u32,
    pub attacker: u64,
    pub victim: u64,
    pub weapon: u16,
    pub ping: u16,
    pub head: bool,
    pub gap: u32,
    /// Distance to the rewound head or body axis in whole Hammer units. 255 = unavailable.
    pub errors: Vec<u8>,
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn curve(records: &Track, now: i64, point: [f32; 3], head: bool) -> Vec<u8> {
    let centre = |i: usize| {
        if head {
            return head_of(records, i);
        }
        let r = records.at(i);
        let mut p = r.pos;
        let height = if r.ducking { 63.0 } else { 78.0 };
        p[2] = point[2].clamp(p[2] + 5., p[2] + height);
        Some(p)
    };
    let mut i = records.lower_bound(now);
    // Centres of the updates `i - 1` and `i`, which most lags share with the one before
    let mut known: [(usize, Option<[f32; 3]>); 2] = [(usize::MAX, None); 2];
    let mut centre = |i: usize| {
        if known[i % 2].0 != i {
            known[i % 2] = (i, centre(i));
        }
        known[i % 2].1
    };
    (0..LAGS)
        .map(|lag| {
            let sim = now - lag as i64;
            while i > 0 && i64::from(records.at(i - 1).sim) >= sim {
                i -= 1;
            }
            let Some(b) = records.get(i) else {
                return UNKNOWN;
            };
            let Some(mut pos) = centre(i) else {
                return UNKNOWN;
            };
            let b_sim = i64::from(b.sim);
            if b_sim != sim {
                if i == 0 {
                    return UNKNOWN;
                }
                let a_sim = i64::from(records.at(i - 1).sim);
                if b_sim - a_sim > 4 {
                    return UNKNOWN;
                }
                let Some(prev) = centre(i - 1) else {
                    return UNKNOWN;
                };
                let t = (sim - a_sim) as f32 / (b_sim - a_sim) as f32;
                pos = [0, 1, 2].map(|j| prev[j] + t * (pos[j] - prev[j]));
            }
            let d = distance(point, pos);
            if d.is_finite() {
                d.round().min(254.) as u8
            } else {
                UNKNOWN
            }
        })
        .collect()
}

pub struct MlBacktrack {
    params: Parameters,
    /// By index in `CheatAnalyserState::players`, where a player entity keeps its place
    history: Vec<Track>,
    fires: VecDeque<Fire>,
    impacts: VecDeque<Impact>,
    pending: VecDeque<Hurt>,
    pub hits: Vec<Hit>,
    codes: PropCodes,
    kinds: ClassMap<u8>,
}
impl MlBacktrack {
    pub fn new() -> Self {
        Self {
            params: Parameters::from([
                ("enabled".into(), Parameter::Bool(false)),
                ("min_score".into(), Parameter::Float(0.3)),
                ("min_hits".into(), Parameter::Int(8)),
                ("max_detections".into(), Parameter::Int(20)),
            ]),
            history: Vec::new(),
            fires: VecDeque::new(),
            impacts: VecDeque::new(),
            pending: VecDeque::new(),
            hits: Vec::new(),
            codes: PropCodes::default(),
            kinds: ClassMap::default(),
        }
    }

    fn observe(&self, h: &Hurt) -> Option<Hit> {
        // Match both entities. A damage event can arrive several ticks after the shot.
        let mut pairs = self
            .fires
            .iter()
            .rev()
            .filter(|s| {
                s.ent == h.shooter
                    && s.weapon == h.weapon
                    && s.tick <= h.tick.saturating_add(1)
                    && h.tick <= s.tick.saturating_add(HURT_DELAY)
            })
            .flat_map(|s| {
                self.impacts
                    .iter()
                    .filter(move |b| b.ent == h.target && b.tick == s.tick)
                    .map(move |b| (s, b))
            });
        let (s, b) = pairs.next()?;
        if pairs.next().is_some() {
            return None;
        }
        let a = self.history.get(h.shooter_index)?;
        let v = self.history.get(h.target_index)?;
        if a.front()?.tick.saturating_add(5) > s.tick
            || i64::from(v.front()?.sim) > s.server - 24
            || i64::from(v.back()?.sim) < s.server - 5
            || a.uid != h.uid
            || v.uid != h.target_uid
        {
            return None;
        }
        let gap = (1..a.len())
            .rev()
            .map(|i| (a.at(i - 1), a.at(i)))
            .skip_while(|(_, r)| r.tick > s.tick)
            .take_while(|(_, r)| r.tick.saturating_add(32) >= s.tick)
            .map(|(prev, r)| (r.sim - prev.sim) as u32)
            .max()
            .unwrap_or(0);
        let d = distance(b.pos, s.origin);
        if !d.is_finite() || d < 32. {
            return None;
        }
        // Move the surface contact slightly into the hitbox along the actual pellet path.
        let depth = if h.head { 3. } else { 7. };
        let point = [0, 1, 2].map(|i| b.pos[i] + (b.pos[i] - s.origin[i]) * depth / d);
        Some(Hit {
            tick: s.tick,
            attacker: h.attacker,
            victim: h.victim,
            weapon: s.weapon,
            ping: h.ping,
            head: h.head,
            gap,
            errors: curve(v, s.server, point, h.head),
        })
    }

    fn flush(&mut self, now: u32) {
        while self
            .pending
            .front()
            .is_some_and(|h| now.saturating_sub(h.tick) >= 3)
        {
            let h = self.pending.pop_front().unwrap();
            if let Some(hit) = self.observe(&h) {
                self.hits.push(hit);
            }
        }
        while self
            .impacts
            .front()
            .is_some_and(|s| now.saturating_sub(s.tick) > 16)
        {
            self.impacts.pop_front();
        }
        while self
            .fires
            .front()
            .is_some_and(|s| now.saturating_sub(s.tick) > 16)
        {
            self.fires.pop_front();
        }
    }
}

impl<'a> CheatAlgorithm<'a> for MlBacktrack {
    fn algorithm_name(&self) -> &str {
        "fidoo/ml_backtrack"
    }
    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }
    fn tooltip(&self) -> &'static str {
        "Compares registered hitscan impacts to past victim positions and the shooter's ping over the whole demo."
    }
    // Evidence is aggregated per player over the whole demo.
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }
    fn needs_whole_demo(&self) -> bool {
        true
    }
    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::GameEvent, MessageType::TempEntities])
    }
    fn init(&mut self) -> Result<(), Error> {
        let params = std::mem::take(&mut self.params);
        *self = Self::new();
        self.params = params;
        Ok(())
    }
    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![PropInterest {
            class: |name| matches!(name, "CTEFireBullets" | "CTETFBlood"),
            props: PROPS,
        }])
    }
    fn on_temp_entities(
        &mut self,
        frame: &TempFrame,
        state: &CheatAnalyserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        let t = u32::from(tick);
        self.codes.sync(frame.tables, PROPS);
        self.kinds.sync(frame.tables, |name| match name {
            "CTEFireBullets" => BULLETS,
            "CTETFBlood" => BLOOD,
            _ => 0,
        });
        for event in frame.events {
            let kind = self.kinds.get(event.class);
            if kind == 0 {
                continue;
            }
            let (mut player, mut weapon, mut origin) = (None, None, None);
            let (mut ent, mut pos) = (None, [None; 3]);
            for prop in frame.props(event) {
                match self.codes.get(prop) {
                    1 => player = player.or(prop.value.int()),
                    2 => weapon = weapon.or(prop.value.int()),
                    3 => origin = origin.or(prop.value.vector()),
                    4 => ent = ent.or(prop.value.int()),
                    code @ 5..=7 => {
                        let axis = &mut pos[usize::from(code - 5)];
                        *axis = axis.or(prop.value.float());
                    }
                    _ => {}
                }
            }
            if kind == BULLETS {
                if let (Some(p), Some(w), Some(o)) = (player, weapon, origin) {
                    if weapon_family(w as u16).is_some() {
                        self.fires.push_back(Fire {
                            tick: t,
                            server: state.server_tick.into(),
                            ent: p as u32 + 1,
                            weapon: w as u16,
                            origin: [o.x, o.y, o.z],
                        });
                    }
                }
            } else if let (Some(e), [Some(x), Some(y), Some(z)]) = (ent, pos) {
                self.impacts.push_back(Impact {
                    tick: t,
                    ent: e as u32,
                    pos: [x, y, z],
                });
            }
        }
        Ok(vec![])
    }
    fn on_message(
        &mut self,
        msg: &Message,
        state: &CheatAnalyserState,
        _: &ParserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(msg);
        let Message::GameEvent(ev) = msg else {
            return Ok(vec![]);
        };
        match &ev.event {
            GameEvent::RoundStart(_) | GameEvent::TeamPlayRoundStart(_) => {
                self.history.iter_mut().for_each(Track::clear);
                self.fires.clear();
                self.impacts.clear();
                self.pending.clear();
            }
            GameEvent::PlayerHurt(h)
                if weapon_family(h.weapon_id).is_some()
                    && matches!(h.custom, 0 | 1 | 5 | 11 | 12 | 14 | 51)
                    && h.damage_amount > 0 =>
            {
                let by_uid = |uid| {
                    state
                        .players
                        .iter()
                        .position(|p| p.info.as_ref().is_some_and(|i| u16::from(i.user_id) == uid))
                };
                let sid = |uid| state.fast.pid_of_userid(uid).map(|pid| state.fast.sid(pid));
                let (Some(shooter_index), Some(target_index)) = (by_uid(h.attacker), by_uid(h.user_id))
                else {
                    return Ok(vec![]);
                };
                let (Some(attacker), Some(victim)) = (sid(h.attacker), sid(h.user_id)) else {
                    return Ok(vec![]);
                };
                let (a, v) = (&state.players[shooter_index], &state.players[target_index]);
                if attacker != victim
                    && attacker != 0
                    && victim != 0
                    && a.team != v.team
                    && a.in_pvs
                    && v.in_pvs
                    && a.ping > 0
                {
                    self.pending.push_back(Hurt {
                        tick: u32::from(tick),
                        attacker,
                        victim,
                        shooter: a.entity.into(),
                        target: v.entity.into(),
                        shooter_index,
                        target_index,
                        uid: h.attacker,
                        target_uid: h.user_id,
                        weapon: h.weapon_id,
                        ping: a.ping,
                        head: matches!(h.custom, 1 | 51),
                    });
                }
            }
            _ => {}
        }
        Ok(vec![])
    }

    fn on_tick(
        &mut self,
        state: &CheatAnalyserState,
        _: &ParserState,
    ) -> Result<Vec<Detection>, Error> {
        let tick = u32::from(state.tick);
        if self.history.len() < state.players.len() {
            self.history.resize_with(state.players.len(), Track::default);
        }
        for ((p, fast), track) in state.fast_players().zip(&mut self.history) {
            if !p.in_pvs || p.state != PlayerState::Alive {
                continue;
            }
            let Some(info) = &p.info else { continue };
            let uid = u16::from(info.user_id);
            let sim = state.fast_sim_tick(p, fast) as i32;
            let pos = [p.position.x, p.position.y, p.position.z];
            if !pos.iter().all(|v| v.is_finite()) {
                continue;
            }
            if let Some(last) = track.back() {
                if track.uid != uid
                    || tick < last.tick
                    || sim < last.sim
                    || tick - last.tick > 12
                    || track.class != p.class
                    || distance(pos, last.pos) > 128.
                {
                    track.clear();
                } else if sim == last.sim {
                    continue;
                }
            }
            track.uid = uid;
            track.class = p.class;
            track.push(Record {
                tick,
                sim,
                pos,
                yaw: p.view_angle,
                pitch: p.pitch_angle,
                ducking: p.is_ducking(),
            });
        }
        self.flush(tick);
        Ok(vec![])
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        self.flush(u32::MAX);
        let min_hits = get_parameter_value::<i32>(&self.params, "min_hits").max(1) as usize;
        let threshold = get_parameter_value::<f32>(&self.params, "min_score");
        let cap = get_parameter_value::<i32>(&self.params, "max_detections").max(1) as usize;
        let mut out = Vec::new();
        for mut p in profiles(&self.hits, min_hits, None) {
            if !p.eligible || p.score < f64::from(threshold) {
                continue;
            }
            let count = p.evidence.len();
            p.evidence.sort_by_key(|h| {
                std::cmp::Reverse((
                    h.fitted_rewind_ticks > h.typical_rewind_ticks,
                    h.typical_error_hu - h.fitted_error_hu,
                ))
            });
            for h in p.evidence.into_iter().take(cap) {
                let mut data = serde_json::to_value(&h)?;
                data["score"] = p.score.into();
                data["hits"] = p.hits.into();
                data["backtrack_hits"] = count.into();
                data["deep_hits"] = p.deep.into();
                data["deep_example_tick"] = p.deep_example_tick.into();
                data["weapon"] = weapon_family(h.weapon_id).into();
                data["hit_rewind_offset_ticks"] =
                    (h.fitted_rewind_ticks - h.typical_rewind_ticks).into();
                out.push(Detection {
                    tick: h.tick,
                    player: p.player,
                    algorithm: self.algorithm_name().to_owned(),
                    data,
                });
            }
        }
        Ok(out)
    }
}
// Features use registered rewind evidence only. No weapon, headshot fraction, identity,
// demo filename or player-list information is available to the classifier.
pub const FEATURES: [&str; 12] = [
    "shift_strength",
    "shift_share",
    "strong_share",
    "older_share",
    "deep_strength",
    "deep_share",
    "excess",
    "time_support",
    "victim_support",
    "ping_swing",
    "update_gaps",
    "uncertain_shifts",
];

#[derive(Deserialize)]
struct Model {
    peer_upper: [i32; 5],
    features: Vec<String>,
    intercept: f64,
    weights: [f64; FEATURES.len()],
}

impl Model {
    fn score(&self, x: &[f64; FEATURES.len()]) -> f64 {
        let z = self
            .weights
            .iter()
            .zip(x)
            .fold(self.intercept, |s, (a, b)| s + a * b);
        1. / (1. + (-z).exp())
    }
}

fn model() -> &'static Model {
    static MODEL: std::sync::OnceLock<Model> = std::sync::OnceLock::new();
    MODEL.get_or_init(|| {
        let m: Model =
            serde_json::from_str(include_str!("../../../assets/ml_backtrack_model.json"))
                .expect("invalid embedded backtrack model");
        assert_eq!(m.features, FEATURES);
        m
    })
}

pub fn peer_bin(ms: u16) -> usize {
    (usize::from(ms) / 30).min(4)
}

impl Hit {
    fn radius(&self) -> u8 {
        if self.head {
            10
        } else {
            20
        }
    }
    fn ping_ticks(&self) -> i32 {
        (i32::from(self.ping) + 7) / 15
    }
    fn informative(&self) -> bool {
        if self.errors.len() != LAGS || !(1..=300).contains(&self.ping) {
            return false;
        }
        let width = self.errors.iter().filter(|&&d| d <= self.radius()).count();
        (1..=18).contains(&width)
            && self.errors[..24].iter().filter(|&&d| d == UNKNOWN).count() <= 4
    }
    fn best(&self, lo: i32, hi: i32) -> Option<(i32, u8)> {
        (lo.max(0)..=hi.min(LAGS as i32 - 1))
            .map(|k| (k, self.errors[k as usize]))
            .filter(|&(_, d)| d != UNKNOWN)
            .min_by_key(|&(_, d)| d)
    }
}

/// A robust fixed-delay explanation. Ping varies shot by shot. The remaining
/// offset includes interpolation, tick rounding and the observer's timing.
fn fit_offset(hits: &[&Hit]) -> i32 {
    let mut costs = [0.; 67];
    for h in hits {
        let best = *h.errors.iter().min().unwrap();
        for (i, cost) in costs.iter_mut().enumerate() {
            let lag = h.ping_ticks() + i as i32 - 6;
            let d = h.errors.get(lag as usize).copied().unwrap_or(UNKNOWN);
            *cost += (f64::from(d - best) / (0.72 * f64::from(h.radius()))).min(1.3);
        }
    }
    // A weak prior resolves flat minima without making a single outlier the baseline.
    let loss = |i: usize| costs[i] / hits.len() as f64 + 0.002 * (i as f64 - 11.).abs();
    (0..costs.len())
        .min_by(|&a, &b| loss(a).total_cmp(&loss(b)))
        .unwrap() as i32
        - 6
}

#[derive(Serialize)]
pub struct Evidence {
    pub tick: u32,
    pub target: u64,
    pub weapon_id: u16,
    pub headshot: bool,
    pub ping: u16,
    pub typical_rewind_ticks: i32,
    pub fitted_rewind_ticks: i32,
    pub peer_limit_ticks: i32,
    pub typical_error_hu: u8,
    pub fitted_error_hu: u8,
    pub update_gap_ticks: u32,
}

#[derive(Serialize)]
pub struct Profile {
    pub player: u64,
    pub hits: usize,
    pub ping: u16,
    pub offset: i32,
    pub deep: usize,
    pub deep_example_tick: Option<u32>,
    pub features: [f64; FEATURES.len()],
    pub evidence: Vec<Evidence>,
    pub eligible: bool,
    pub score: f64,
}

fn profile(player: u64, hits: &[&Hit], upper: &[i32; 5]) -> Profile {
    let offset = fit_offset(hits);
    let mut pings: Vec<_> = hits.iter().map(|h| h.ping).collect();
    pings.sort_unstable();
    let n = hits.len();
    let ping = pings[n / 2];
    let swing = pings[n * 9 / 10] - pings[n / 10];
    let mut deep = 0;
    let mut deep_example_tick = None;
    let mut strong = 0;
    let mut older = 0;
    let mut unstable = 0;
    let mut gaps = 0;
    let mut evidence = Vec::new();
    let mut victims = std::collections::BTreeSet::new();
    let mut periods = 0;
    let mut last_period = None;
    for h in hits {
        let pt = h.ping_ticks();
        let k = (pt + offset).clamp(0, LAGS as i32 - 1);
        let limit = pt + upper[peer_bin(h.ping)];
        let r = u16::from(h.radius());
        let Some((_, near)) = h.best(k - 2, k + 2) else {
            continue;
        };
        // A missing snapshot must not turn a plausible ordinary rewind into a miss.
        if h.errors[k.saturating_sub(2).max(0) as usize..=(k as usize + 2).min(LAGS - 1)]
            .contains(&UNKNOWN)
        {
            continue;
        }
        let noisy = h.gap >= 6 || h.ping.abs_diff(ping) > 30;
        if noisy {
            gaps += 1;
        }
        if !noisy
            && h.best(0, limit)
                .is_some_and(|(_, d)| u16::from(d) * 10 >= 11 * r)
            && h.best(limit + 1, k + 17)
                .is_some_and(|(_, d)| d <= h.radius())
            && !h.errors[pt.max(2) as usize..=limit as usize].contains(&UNKNOWN)
        {
            deep += 1;
            deep_example_tick.get_or_insert(h.tick);
        }
        let Some((fit, error)) = h.best(k - 17, k + 17) else {
            continue;
        };
        let miss = u16::from(near);
        let gain = miss - u16::from(error);
        if miss * 10 < 11 * r
            || gain * 4 < 3 * r
            || u16::from(error) * 20 > 19 * r
            || (fit - k).abs() < 3
        {
            continue;
        }
        if noisy {
            unstable += 1;
            continue;
        }
        if miss * 10 >= 14 * r && gain >= r {
            strong += 1;
        }
        if fit > k {
            older += 1;
        }
        if last_period.is_none_or(|t| h.tick.saturating_sub(t) >= 132) {
            periods += 1;
            last_period = Some(h.tick);
        }
        victims.insert(h.victim);
        evidence.push(Evidence {
            tick: h.tick,
            target: h.victim,
            weapon_id: h.weapon,
            headshot: h.head,
            ping: h.ping,
            typical_rewind_ticks: k,
            fitted_rewind_ticks: fit,
            peer_limit_ticks: limit,
            typical_error_hu: near,
            fitted_error_hu: error,
            update_gap_ticks: h.gap,
        });
    }
    let count = evidence.len();
    // Saturation limits the influence of a single very long minigun duel.
    let share = |x: usize| x as f64 / n as f64;
    let strength = |x: usize| (10. * x as f64 / (n as f64).sqrt()).ln_1p();
    let features = [
        strength(count),
        share(count) * 5.,
        share(strong) * 5.,
        share(older) * 5.,
        strength(deep),
        share(deep) * 5.,
        f64::from((offset - upper[peer_bin(ping)]).clamp(0, 8)) / 4.,
        (periods as f64).ln_1p(),
        (victims.len() as f64).ln_1p(),
        f64::from(swing.min(100)) / 20.,
        share(gaps) * 5.,
        unstable as f64 / (count + unstable).max(1) as f64,
    ];
    // When older records dominate they become the fitted baseline. In that case
    // the peer comparison must independently support multiple older impacts.
    let eligible = count >= 3 && periods >= 2 && victims.len() >= 2 && (older >= 2 || deep >= 2);
    Profile {
        player,
        hits: n,
        ping,
        offset,
        deep,
        deep_example_tick,
        features,
        evidence,
        eligible,
        score: model().score(&features),
    }
}

/// Shared by the training probe and normal analysis. An optional set of peer
/// limits lets the trainer fit a fresh model without editing the embedded one.
pub fn profiles(hits: &[Hit], min_hits: usize, upper: Option<&[i32; 5]>) -> Vec<Profile> {
    let mut groups = std::collections::BTreeMap::<u64, Vec<&Hit>>::new();
    for h in hits.iter().filter(|h| h.informative()) {
        groups.entry(h.attacker).or_default().push(h);
    }
    groups
        .into_iter()
        .filter_map(|(id, mut shots)| {
            shots.sort_by_key(|h| h.tick);
            shots.dedup_by_key(|h| h.tick);
            (shots.len() >= min_hits.max(1))
                .then(|| profile(id, &shots, upper.unwrap_or(&model().peer_upper)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(sim: i64) -> Record {
        Record {
            sim: sim as i32,
            tick: sim as u32,
            pos: [sim as f32 * 5., 0., 0.],
            yaw: 0.,
            pitch: 0.,
            ducking: false,
        }
    }

    fn track(records: impl IntoIterator<Item = Record>) -> Track {
        let mut track = Track { uid: 2, class: Class::Scout, ..Track::default() };
        records.into_iter().for_each(|r| track.push(r));
        track
    }

    fn hit(i: u32, lag: i32) -> Hit {
        Hit {
            tick: 1000 + 200 * i,
            attacker: 1,
            victim: 2 + u64::from(i % 3),
            weapon: 16,
            ping: 45,
            head: false,
            gap: 2,
            errors: (0..LAGS as i32)
                .map(|k| ((k - lag).abs() * 5).min(254) as u8)
                .collect(),
        }
    }

    fn variable() -> Vec<Hit> {
        (0..40)
            .map(|i| {
                hit(
                    i,
                    if i % 2 == 0 && i < 32 {
                        17 + (i as i32 % 5)
                    } else {
                        6
                    },
                )
            })
            .collect()
    }

    #[test]
    fn supported_bullets_exclude_melee_projectiles_and_sentries() {
        for id in [
            12, 13, 14, 15, 16, 17, 18, 19, 41, 42, 43, 69, 71, 75, 76, 77, 85, 99, 103,
        ] {
            assert!(weapon_family(id).is_some());
        }
        for id in [0, 7, 8, 20, 22, 25, 54, 61, 73, 90] {
            assert!(weapon_family(id).is_none());
        }
    }

    #[test]
    fn interpolates_short_gaps_only() {
        let records = track([record(80), record(90), record(92)]);
        let d = curve(&records, 92, [455., 0., 42.], false);
        assert_eq!(d[1], 0);
        assert_eq!(d[4], UNKNOWN);
        assert_eq!(d[13], UNKNOWN);
    }

    #[test]
    fn shot_anchor_and_ambiguous_impacts() {
        let mut a = MlBacktrack::new();
        a.history = vec![track((1..=90).map(record)); 2];
        a.fires.push_back(Fire {
            tick: 90,
            server: 90,
            ent: 1,
            weapon: 16,
            origin: [0., 0., 45.],
        });
        let blood = || Impact {
            tick: 90,
            ent: 2,
            pos: [393., 0., 45.],
        };
        a.impacts.push_back(blood());
        let mut hurt = Hurt {
            tick: 94,
            attacker: 1,
            victim: 2,
            shooter: 1,
            target: 2,
            shooter_index: 0,
            target_index: 1,
            uid: 2,
            target_uid: 2,
            weapon: 16,
            ping: 60,
            head: false,
        };
        let h = a.observe(&hurt).unwrap();
        assert_eq!(h.tick, 90);
        assert_eq!(h.best(0, 67), Some((10, 0)));
        hurt.weapon = 18;
        assert!(a.observe(&hurt).is_none());
        hurt.weapon = 16;
        a.impacts.push_back(blood());
        assert!(a.observe(&hurt).is_none());
    }

    #[test]
    fn fixed_delay_and_ping_changes_are_explained() {
        for extra in [3, 9, 24] {
            let shots: Vec<_> = (0..60)
                .map(|i| {
                    let pt = if i % 2 == 0 { 3 } else { 11 };
                    let mut h = hit(i, pt + extra);
                    h.ping = pt as u16 * 15;
                    h
                })
                .collect();
            let p = &profiles(&shots, 8, None)[0];
            assert_eq!(p.offset, extra);
            assert!(!p.eligible);
            assert!(p.evidence.is_empty());
        }
    }

    #[test]
    fn rejects_missing_history_and_uninformative_hits() {
        let mut shots = variable();
        for h in &mut shots {
            h.errors[6] = UNKNOWN;
        }
        assert!(!profiles(&shots, 8, None)[0].eligible);
        for h in &mut shots {
            h.errors.fill(0);
        }
        assert!(profiles(&shots, 8, None).is_empty());
        assert!(profiles(&variable()[..7], 8, None).is_empty());
    }

    #[test]
    fn rejects_single_burst_one_target_and_choke() {
        for mode in 0..3 {
            let mut shots = variable();
            for (i, h) in shots.iter_mut().enumerate() {
                match mode {
                    0 => h.tick = i as u32,
                    1 => h.victim = 2,
                    _ => h.gap = 7,
                }
            }
            assert!(!profiles(&shots, 8, None)[0].eligible);
        }
    }

    #[test]
    fn newer_only_with_no_deep_impacts_is_insufficient() {
        let shots: Vec<_> = (0..40)
            .map(|i| hit(i, if i % 3 == 0 { 1 } else { 11 }))
            .collect();
        let p = &profiles(&shots, 8, Some(&[11; 5]))[0];
        assert!(!p.eligible);
        assert_eq!(p.deep, 0);
        assert!(p.evidence.len() >= 3);
    }

    #[test]
    fn scores_variable_shifts_for_every_weapon_and_caps_real_ticks() {
        let mut a = MlBacktrack::new();
        a.params.insert("max_detections".into(), Parameter::Int(3));
        for id in [
            12, 13, 14, 15, 16, 17, 18, 19, 41, 42, 43, 69, 71, 75, 76, 77, 85, 99, 103,
        ] {
            a.hits = variable();
            for h in &mut a.hits {
                h.weapon = id;
            }
            let out = a.finish().unwrap();
            assert_eq!(out.len(), 3);
            for d in out {
                assert_eq!(d.player, 1);
                assert_eq!(d.algorithm, a.algorithm_name());
                assert_eq!(d.data["weapon_id"], id);
                assert!(d.data["score"].as_f64().unwrap() >= 0.3);
                assert!(d.data["hit_rewind_offset_ticks"].as_i64().unwrap() > 0);
                assert!(a.hits.iter().any(|h| h.tick == d.tick));
            }
            a.init().unwrap();
            assert!(a.hits.is_empty());
        }
    }
}
