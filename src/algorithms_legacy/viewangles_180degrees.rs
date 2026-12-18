//! Legacy version of `src/algorithms/viewangles_180degrees.rs` for builds with the `legacy` feature, frozen on 2026-12-18.
//! See docs/fast_parser.md. standard-hash: 677fa8f3861794d3
use std::collections::HashMap;
use anyhow::Error;
use serde_json::json;
use steamid_ng::SteamID;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::{GameEventMessage, Message};
use tf_demo_parser::demo::parser::analyser::Class;
use tf_demo_parser::demo::vector::Vector;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, PlayerState};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{Parameter, Parameters};
use crate::util::helpers::{viewangle_delta, FxHashMap};

/// Remote players' `m_angEyeAngles[1]` (yaw) is quantized to 10 bits (0..1023, step = 360/1023 ≈ 0.3519°).
/// Because 1023 is odd, an exact 180° flip quantizes to 511 steps (+179.82405°) or 512 steps (-179.82405°).
/// 179.8° sits strictly between 510 steps (179.4721°) and 511 steps (179.82405°), matching exact 180° flips
/// for both quantized remote players and unquantized local players.
const YAW_180_THRESHOLD: f32 = 179.8;

/// Pitch (`m_angEyeAngles[0]`) uses 8-bit quantization over [-90, 90] (255 steps, step = 180/255),
/// so a full -90° <-> +90° flip is an exact 180.0°.
const PITCH_180_THRESHOLD: f32 = 180.0;

/// Ticks to ignore a player after a spawn, resupply, class change, teleport, or round restart.
/// When the server calls `FixAngle` on spawn/teleport, in-flight client usercmds still carry the
/// old angle for one RTT (~2–20 ticks), producing two ~180° snaps when it flips out and back.
const RESET_COOLDOWN_TICKS: u32 = 66;

/// Maximum per-tick displacement (HU/tick) before treating a jump as a teleport / spawn-room move.
const TELEPORT_DIST_PER_TICK: f32 = 50.0;

/// Maximum simulation-tick advance allowed for a single-snapshot comparison.
/// Filters out large client lag spikes / packet-loss stalls while still catching fakelag (typically <= 14 ticks).
const MAX_SIM_DELTA: i64 = 15;

const ALGO_NAME: &str = "viewangles_180degrees";

pub struct ViewAngles180Degrees {
    prev_tick: Option<u32>,
    players: FxHashMap<u64, PlayerTrack>,
    event_resets: FxHashMap<u64, u32>,
    last_round_reset_tick: u32,
    params: Parameters,
}

struct PlayerTrack {
    last_seen_tick: u32,
    yaw: f32,
    pitch: f32,
    sim_tick: i64,
    pos: Vector,
    class: Class,
    alive: bool,
    in_pvs: bool,
    last_reset_tick: u32,
}

impl ViewAngles180Degrees {
    pub fn new() -> Self {
        Self {
            prev_tick: None,
            players: FxHashMap::default(),
            event_resets: FxHashMap::default(),
            last_round_reset_tick: 0,
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
            ]),
        }
    }
}

impl<'a> CheatAlgorithm<'a> for ViewAngles180Degrees {
    fn algorithm_name(&self) -> &str {
        ALGO_NAME
    }

    fn tooltip(&self) -> &'static str {
        "Detects 1-tick viewangle turns of 180 degrees (typically caused by anti-aim)."
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::GameEvent])
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        _: &ParserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        if let Message::GameEvent(GameEventMessage { event, .. }) = message {
            let t = u32::from(tick);
            match event {
                GameEvent::PlayerSpawn(e) => {
                    if let Some(id) = state.get_id64_from_userid(e.user_id.into()) {
                        self.event_resets.insert(id, t);
                    }
                }
                GameEvent::PostInventoryApplication(e) => {
                    if let Some(id) = state.get_id64_from_userid(e.user_id.into()) {
                        self.event_resets.insert(id, t);
                    }
                }
                GameEvent::PlayerTeleported(e) => {
                    if let Some(id) = state.get_id64_from_userid(e.user_id.into()) {
                        self.event_resets.insert(id, t);
                    }
                }
                GameEvent::TeamPlayRoundStart(_) | GameEvent::TeamPlayRestartRound(_) => {
                    self.last_round_reset_tick = t;
                }
                _ => {}
            }
        }
        Ok(Vec::new())
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        let ticknum = u32::from(state.tick);
        let prev_tick = self.prev_tick;
        let tick_delta = match prev_tick {
            Some(pt) if ticknum > 0 => ticknum.saturating_sub(pt),
            _ => 0,
        };

        let mut detections = Vec::new();

        for player in &state.players {
            let Some(info) = &player.info else { continue };
            if info.steam_id == "BOT" {
                continue;
            }
            let Ok(steam_id) = SteamID::from_steam3(&info.steam_id) else { continue };
            let steam_id64 = u64::from(steam_id);

            let is_alive = player.state == PlayerState::Alive;
            let sim_tick = state.sim_tick(player);
            let ev_reset = self
                .event_resets
                .get(&steam_id64)
                .copied()
                .unwrap_or(0)
                .max(self.last_round_reset_tick);

            if let Some(prev) = self.players.get_mut(&steam_id64) {
                let contiguous = prev_tick.is_some_and(|pt| prev.last_seen_tick == pt);
                let dt_scale = tick_delta.max(1) as f32;
                let dx = player.position.x - prev.pos.x;
                let dy = player.position.y - prev.pos.y;
                let dz = (player.position.z - prev.pos.z).abs();
                let max_move = TELEPORT_DIST_PER_TICK * dt_scale;
                let teleported =
                    contiguous && prev.in_pvs && player.in_pvs && (dx * dx + dy * dy > max_move * max_move || dz > max_move);
                let spawned = !prev.alive && is_alive;
                let class_changed = prev.class != player.class;

                if spawned || teleported || class_changed {
                    prev.last_reset_tick = ticknum;
                }
                if ev_reset > prev.last_reset_tick {
                    prev.last_reset_tick = ev_reset;
                }

                if contiguous
                    && is_alive
                    && player.in_pvs
                    && prev.alive
                    && prev.in_pvs
                    && ticknum.saturating_sub(prev.last_reset_tick) >= RESET_COOLDOWN_TICKS
                {
                    let sim_delta = sim_tick - prev.sim_tick;
                    // Only evaluate single-step updates: either a 1-server-tick simulation step
                    // (even across a 2-demo-tick snapshot gap) or consecutive demo ticks without
                    // a large client lag spike.
                    let effective_dt = if sim_delta == 1 {
                        Some(1)
                    } else if tick_delta <= 1 && sim_delta <= MAX_SIM_DELTA {
                        Some(1)
                    } else {
                        None
                    };

                    if let Some(dt) = effective_dt {
                        let (va_delta, pa_delta) = viewangle_delta(
                            player.view_angle,
                            player.pitch_angle,
                            prev.yaw,
                            prev.pitch,
                            dt,
                        );

                        if va_delta.abs() >= YAW_180_THRESHOLD || pa_delta.abs() >= PITCH_180_THRESHOLD {
                            let class_name = player.class_name();
                            let weapon_name = state.get_player_weapon(player);
                            detections.push(Detection {
                                tick: ticknum,
                                algorithm: ALGO_NAME.to_string(),
                                player: steam_id64,
                                data: json!({
                                    "class": class_name,
                                    "weapon": weapon_name,
                                    "va_delta": va_delta,
                                    "pa_delta": pa_delta
                                }),
                            });
                        }
                    }
                }

                prev.last_seen_tick = ticknum;
                prev.yaw = player.view_angle;
                prev.pitch = player.pitch_angle;
                prev.sim_tick = sim_tick;
                prev.pos = player.position;
                prev.class = player.class;
                prev.alive = is_alive;
                prev.in_pvs = player.in_pvs;
            } else {
                self.players.insert(
                    steam_id64,
                    PlayerTrack {
                        last_seen_tick: ticknum,
                        yaw: player.view_angle,
                        pitch: player.pitch_angle,
                        sim_tick,
                        pos: player.position,
                        class: player.class,
                        alive: is_alive,
                        in_pvs: player.in_pvs,
                        last_reset_tick: ev_reset,
                    },
                );
            }
        }

        self.prev_tick = Some(ticknum);
        Ok(detections)
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        Some(&mut self.params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_10bit_180_flip_meets_threshold() {
        // 10-bit quantization: 360.0 / 1023.0 per step
        let step = 360.0_f32 / 1023.0;
        let yaw_a = 442.0 * step; // ~155.5425°
        let yaw_b_511 = (442.0 + 511.0) * step; // +179.82405°
        let yaw_b_512 = (442.0 + 512.0) * step; // -179.82405°
        let yaw_b_510 = (442.0 + 510.0) * step; // +179.47214°

        let (d511, _) = viewangle_delta(yaw_b_511, 0.0, yaw_a, 0.0, 1);
        let (d512, _) = viewangle_delta(yaw_b_512, 0.0, yaw_a, 0.0, 1);
        let (d510, _) = viewangle_delta(yaw_b_510, 0.0, yaw_a, 0.0, 1);

        assert!(d511.abs() >= YAW_180_THRESHOLD, "511 steps ({d511}) should trigger");
        assert!(d512.abs() >= YAW_180_THRESHOLD, "512 steps ({d512}) should trigger");
        assert!(d510.abs() < YAW_180_THRESHOLD, "510 steps ({d510}) should not trigger");
    }
}
