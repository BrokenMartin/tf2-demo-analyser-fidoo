use std::collections::HashMap;

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::ParserState;

use crate::base::cheat_analyser_base::{CheatAnalyserState, PlayerState};
use crate::fast::{PerPlayer, PropInterest, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};

const ALGORITHM_NAME: &str = "fidoo/bunnyhop";
const TICK_INTERVAL: f32 = 0.015; // 66.67 Hz standard Source engine tick interval

/// Where and when a distance starts.
#[derive(Default, Clone, Copy)]
struct Mark {
    x: f32,
    y: f32,
    /// The player's networked sim tick, if there was one
    sim: Option<i64>,
    server_tick: u32,
}

impl Mark {
    /// Computes elapsed simulation ticks (preferring networked simtime, falling back to server ticks).
    /// Returns `None` if neither clock advanced (e.g. duplicate NetTick).
    #[inline(always)]
    fn elapsed_ticks(&self, now: &Mark) -> Option<u32> {
        if let (Some(s), Some(prev_s)) = (now.sim, self.sim) {
            if s > prev_s {
                return Some((s - prev_s) as u32);
            }
        }
        let delta = now.server_tick.saturating_sub(self.server_tick);
        (delta > 0).then_some(delta)
    }
}

/// Horizontal movement between two position samples. The speed is only computed when a hop needs it.
#[derive(Clone, Copy)]
struct Step {
    dx: f32,
    dy: f32,
    ticks: u32,
}

impl Step {
    const NONE: Step = Step { dx: 0.0, dy: 0.0, ticks: 1 };

    fn distance(&self) -> f32 {
        (self.dx * self.dx + self.dy * self.dy).sqrt()
    }

    /// HU/s
    fn speed(&self) -> f32 {
        self.distance() / (self.ticks as f32 * TICK_INTERVAL)
    }
}

#[derive(Clone)]
struct PlayerBhopState {
    /// False: nothing is known about the player, the other fields are old
    tracked: bool,
    prev_on_ground: bool,
    prev_pos: Vector,
    last_sample: Mark,
    last_step: Step,
    ground_ticks: u32,
    air_ticks: u32,
    air_ticks_at_landing: u32,
    last_movement_dz: f32,
    /// Heights of the jump. Only set in the air: the next takeoff overwrites what happens on the ground.
    launch_z: f32,
    apex_z: f32,
    hop_start: Option<Mark>,
    /// All fields below are zero or empty while this is zero
    current_streak: u32,
    hop_ground_ticks: Vec<u32>,
    hop_speeds: Vec<f32>,
    last_reported_streak: u32,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

impl Default for PlayerBhopState {
    fn default() -> Self {
        PlayerBhopState {
            tracked: false,
            prev_on_ground: false,
            prev_pos: Vector::default(),
            last_sample: Mark::default(),
            last_step: Step::NONE,
            ground_ticks: 0,
            air_ticks: 0,
            air_ticks_at_landing: 0,
            last_movement_dz: 0.0,
            launch_z: 0.0,
            apex_z: 0.0,
            hop_start: None,
            current_streak: 0,
            hop_ground_ticks: Vec::new(),
            hop_speeds: Vec::new(),
            last_reported_streak: 0,
            min_x: 0.0,
            max_x: 0.0,
            min_y: 0.0,
            max_y: 0.0,
        }
    }
}

impl PlayerBhopState {
    /// First tick of a player (again).
    #[cold]
    fn start(&mut self, position: Vector, now: Mark) {
        self.reset_streak();
        *self = PlayerBhopState {
            tracked: true,
            prev_pos: position,
            last_sample: now,
            hop_ground_ticks: std::mem::take(&mut self.hop_ground_ticks),
            hop_speeds: std::mem::take(&mut self.hop_speeds),
            ..Default::default()
        };
    }

    #[inline(always)]
    fn reset_streak(&mut self) {
        if self.current_streak == 0 {
            return;
        }
        self.current_streak = 0;
        self.hop_ground_ticks.clear();
        self.hop_speeds.clear();
        self.last_reported_streak = 0;
        self.min_x = 0.0;
        self.max_x = 0.0;
        self.min_y = 0.0;
        self.max_y = 0.0;
    }

    fn record_hop(&mut self, pos: Vector, ground_ticks: u32, speed: f32) {
        self.current_streak += 1;
        self.hop_ground_ticks.push(ground_ticks);
        self.hop_speeds.push(speed);
        if self.current_streak <= 1 {
            self.min_x = pos.x;
            self.max_x = pos.x;
            self.min_y = pos.y;
            self.max_y = pos.y;
        } else {
            self.min_x = self.min_x.min(pos.x);
            self.max_x = self.max_x.max(pos.x);
            self.min_y = self.min_y.min(pos.y);
            self.max_y = self.max_y.max(pos.y);
        }
    }

    /// Horizontal displacement across the hop, with the actual elapsed sim/server ticks (not snapshot
    /// counts, which undercount at low updaterates).
    fn hop(&self, now: &Mark) -> Step {
        match &self.hop_start {
            Some(start) => Step {
                dx: now.x - start.x,
                dy: now.y - start.y,
                ticks: start.elapsed_ticks(now).unwrap_or(1),
            },
            None => Step::NONE,
        }
    }

    fn bbox_diagonal(&self) -> f32 {
        let dx = self.max_x - self.min_x;
        let dy = self.max_y - self.min_y;
        (dx * dx + dy * dy).sqrt()
    }
}

/// Parameters, read once.
#[derive(Clone, Copy)]
struct Config {
    min_streak: i32,
    min_air_ticks: i32,
    max_ground_ticks: i32,
    min_speed: f32,
    min_streak_bbox_diagonal: f32,
    min_hop_distance: f32,
}

impl Config {
    fn new(params: &Parameters) -> Self {
        Config {
            min_streak: get_parameter_value(params, "min_streak"),
            min_air_ticks: get_parameter_value(params, "min_air_ticks"),
            max_ground_ticks: get_parameter_value(params, "max_ground_ticks_bhop"),
            min_speed: get_parameter_value(params, "min_speed"),
            min_streak_bbox_diagonal: get_parameter_value(params, "min_streak_bbox_diagonal"),
            min_hop_distance: get_parameter_value(params, "min_hop_distance"),
        }
    }
}

pub struct BunnyHop {
    player_states: PerPlayer<PlayerBhopState>,
    config: Option<Config>,
    params: Parameters,
}

impl Default for BunnyHop {
    fn default() -> Self {
        Self::new()
    }
}

impl BunnyHop {
    pub fn new() -> Self {
        Self {
            player_states: PerPlayer::default(),
            config: None,
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_streak".to_string(), Parameter::Int(5)),
                ("min_air_ticks".to_string(), Parameter::Int(6)),
                ("max_ground_ticks_bhop".to_string(), Parameter::Int(1)),
                ("min_speed".to_string(), Parameter::Float(150.0)),
                ("min_streak_bbox_diagonal".to_string(), Parameter::Float(100.0)),
                ("min_hop_distance".to_string(), Parameter::Float(20.0)),
            ]),
        }
    }
}

impl<'a> CheatAlgorithm<'a> for BunnyHop {
    fn algorithm_name(&self) -> &str {
        ALGORITHM_NAME
    }

    fn live_warmup_ticks(&self) -> u32 {
        // Measured on the reference demos: 300 ticks of history are not enough, 350 are
        400
    }

    fn tooltip(&self) -> &'static str {
        "Detects auto-bhop by tracking consecutive perfect 1-tick ground jumps"
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.config = None;
        Some(&mut self.params)
    }

    fn handled_messages(&self) -> Result<Vec<tf_demo_parser::MessageType>, bool> {
        Ok(vec![])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![])
    }

    fn on_tick(
        &mut self,
        state: &CheatAnalyserState,
        _: &ParserState,
    ) -> Result<Vec<Detection>, Error> {
        let ticknum = u32::from(state.tick);
        let server_tick = if state.server_tick != 0 {
            state.server_tick
        } else {
            ticknum
        };
        let config = *self.config.get_or_insert_with(|| Config::new(&self.params));
        let guard = &state.fast.guard;
        let mut tick_detections = Vec::new();

        for (player, fast) in state.fast_players() {
            if fast.pid == NO_PID {
                continue;
            }
            let pstate = self.player_states.entry(fast.pid);

            if !player.in_pvs
                || player.state != PlayerState::Alive
                // Swimming in water alters ground/air flag behavior
                || player.is_in_water()
                // Stunned, taunting, or special movement conditions (Halloween spells: tiny, ghost, kart, bomb head, etc.)
                || player.is_taunting()
                || player.is_stunned()
                || player.has_special_movement_cond()
                // Ignore detections within 60 ticks of spawn or teleport
                || guard.teleported(fast.pid, ticknum) < 60
                || guard.spawned(fast.pid, ticknum) < 60
            {
                pstate.tracked = false;
                continue;
            }

            let position = player.position;
            let now = Mark {
                x: position.x,
                y: position.y,
                sim: state.fast.sim_tick_of(player.entity),
                server_tick,
            };
            if !pstate.tracked {
                pstate.start(position, now);
            }

            let prev_z = pstate.prev_pos.z;
            let dz = position.z - prev_z;
            let (dx, dy) = (position.x - pstate.prev_pos.x, position.y - pstate.prev_pos.y);

            // Time is measured in the player's networked sim ticks (server ticks as fallback),
            // never demo ticks: recorder stalls or packet jitter can pack multiple server ticks
            // into one demo tick (inflating speed 2x-3x) or stretch one sim tick across multiple
            // demo ticks (halving speed).
            let pos_updated = dz.abs() > 0.001 || dx * dx + dy * dy > 0.001;
            if pos_updated {
                if let Some(ticks) = pstate.last_sample.elapsed_ticks(&now) {
                    pstate.last_step = Step {
                        dx: position.x - pstate.last_sample.x,
                        dy: position.y - pstate.last_sample.y,
                        ticks,
                    };
                }
                pstate.last_sample = now;
            } else {
                let sim_advanced =
                    matches!((now.sim, pstate.last_sample.sim), (Some(s), Some(prev_s)) if s > prev_s);
                if sim_advanced {
                    pstate.last_step = Step::NONE;
                    pstate.last_sample = now;
                } else if server_tick.saturating_sub(pstate.last_sample.server_tick) > 4 {
                    pstate.last_step = Step::NONE;
                }
            }

            let mut hop_accepted = false;
            let on_ground = player.is_on_ground();
            if on_ground {
                if !pstate.prev_on_ground {
                    pstate.air_ticks_at_landing = pstate.air_ticks;
                    pstate.ground_ticks = 1;
                    pstate.air_ticks = 0;
                } else {
                    pstate.ground_ticks += 1;
                    if pstate.ground_ticks > (config.max_ground_ticks.max(1) + 3) as u32 {
                        // Walking on ground breaks the bunnyhop streak
                        pstate.reset_streak();
                    }
                }
                if pstate.hop_start.is_none() {
                    pstate.hop_start = Some(now);
                }
            } else if pstate.prev_on_ground {
                let hopped_ground_ticks = pstate.ground_ticks;
                let air_at_landing = pstate.air_ticks_at_landing;
                pstate.ground_ticks = 0;
                pstate.air_ticks = 1;
                pstate.launch_z = position.z;
                pstate.apex_z = position.z;

                if air_at_landing >= config.min_air_ticks as u32 {
                    let hop = pstate.hop(&now);
                    let current_speed = pstate.last_step.speed();
                    if current_speed >= config.min_speed
                        && hop.distance() >= (config.min_hop_distance * 0.75)
                        && hop.speed() >= 80.0
                        // Strictly enforce that this hop does not exceed max_ground_ticks
                        && (hopped_ground_ticks as i32) <= config.max_ground_ticks
                    {
                        pstate.record_hop(position, hopped_ground_ticks, current_speed);
                        hop_accepted = true;
                    } else {
                        pstate.reset_streak();
                    }
                }
                pstate.hop_start = Some(now);
            } else {
                pstate.apex_z = pstate.apex_z.max(position.z);

                // Check for zero-tick ground bounce (instant jump impulse without FL_ONGROUND toggle)
                // Filter out Scout mid-air double/triple jumps, blast jumping trajectories, and stationary collision oscillations:
                let mut is_ground_bounce = dz > 5.0
                    && pstate.last_movement_dz < -1.0
                    && !player.is_blastjumping()
                    && pstate.air_ticks >= config.min_air_ticks as u32
                    // Fallen from the apex
                    && pstate.apex_z - prev_z >= 20.0
                    // Near ground level
                    && prev_z <= pstate.launch_z + 25.0;
                if is_ground_bounce {
                    let hop = pstate.hop(&now);
                    is_ground_bounce = hop.distance() >= config.min_hop_distance && hop.speed() >= 80.0;
                }

                if is_ground_bounce {
                    pstate.air_ticks_at_landing = pstate.air_ticks;
                    pstate.air_ticks = 1;
                    pstate.ground_ticks = 0;
                    pstate.launch_z = position.z;
                    pstate.apex_z = position.z;

                    // Check if 0 ground ticks satisfies the configured max_ground_ticks limit
                    let current_speed = pstate.last_step.speed();
                    if 0 <= config.max_ground_ticks && current_speed >= config.min_speed {
                        pstate.record_hop(position, 0, current_speed);
                        hop_accepted = true;
                    } else {
                        pstate.reset_streak();
                    }
                    pstate.hop_start = Some(now);
                } else {
                    pstate.air_ticks += 1;
                }
            }

            if hop_accepted
                && pstate.current_streak >= config.min_streak as u32
                && pstate.current_streak > pstate.last_reported_streak
                && pstate.hop_ground_ticks.iter().all(|&g| g <= config.max_ground_ticks as u32)
                && pstate.bbox_diagonal() >= config.min_streak_bbox_diagonal
            {
                pstate.last_reported_streak = pstate.current_streak;
                let avg_speed = pstate.hop_speeds.iter().sum::<f32>()
                    / pstate.hop_speeds.len() as f32;
                let max_speed = pstate
                    .hop_speeds
                    .iter()
                    .cloned()
                    .fold(0.0_f32, f32::max);
                tick_detections.push(Detection {
                    tick: ticknum,
                    algorithm: ALGORITHM_NAME.to_string(),
                    player: fast.sid,
                    data: json!({
                        "class": player.class_name(),
                        "weapon": state.weapon_name(fast),
                        "streak": pstate.current_streak,
                        "ground_ticks": pstate.hop_ground_ticks.clone(),
                        "avg_speed": avg_speed,
                        "max_speed": max_speed,
                        "speed": pstate.last_step.speed(),
                    }),
                });
            }

            if pos_updated {
                pstate.last_movement_dz = dz;
            }
            pstate.prev_pos = position;
            pstate.prev_on_ground = on_ground;
        }

        Ok(tick_detections)
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        Ok(vec![])
    }
}
