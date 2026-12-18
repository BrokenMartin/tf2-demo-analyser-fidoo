// Written by Nocrex
// ignore grappling hook, halloween kart conds, and delay after respawn by SkiesRed

use std::collections::HashMap;

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::{PerPlayer, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::{MessageType, ParserState};

pub struct OOBPitch {
    server_name: String,
    /// Number of the current server tick message, from 2, so that 0 is never the previous one
    update: u32,
    players: PerPlayer<Track>,
    config: Option<Config>,
    params: Parameters,
}

#[derive(Default)]
struct Track {
    /// Last update that saw the player alive, and whether the one before it did
    alive: u32,
    was_alive: bool,
    /// Last update with an out-of-bounds pitch, and whether the one before it had one
    detected: u32,
    was_detected: bool,
    exclude_until: Option<u32>,
}

#[derive(Clone, Copy)]
struct Config {
    min_pitch: f32,
    max_pitch: f32,
    exclude_respawn_ticks: u32,
}

impl OOBPitch {
    pub fn new() -> Self {
        OOBPitch {
            server_name: "".to_string(),
            update: 1,
            players: PerPlayer::default(),
            config: None,
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_pitch".to_string(), Parameter::Float(-89.999)),
                ("max_pitch".to_string(), Parameter::Float(89.999)),
                ("exclude_respawn_ticks".to_string(), Parameter::Int(67)),
            ]),
        }
    }

    fn badconds(player: &Player) -> bool {
        let kart = player.cond_ex2 & (1 << 18) != 0;
        let zipl = player.cond_ex3 & (1 << 2) != 0;
        kart || zipl
    }

    fn check_players(&mut self, state: &CheatAnalyserState) -> Vec<Detection> {
        let config = *self.config.get_or_insert_with(|| Config {
            min_pitch: get_parameter_value(&self.params, "min_pitch"),
            max_pitch: get_parameter_value(&self.params, "max_pitch"),
            exclude_respawn_ticks: get_parameter_value::<u64>(&self.params, "exclude_respawn_ticks").min(u32::MAX as u64)
                as u32,
        });
        let ticknum = u32::from(state.tick);
        let mut detections = Vec::new();
        self.update += 1;
        let update = self.update;

        for (player, fast) in state.fast_players() {
            if !player.in_pvs || player.state != PlayerState::Alive || fast.pid == NO_PID {
                continue;
            }
            let track = self.players.entry(fast.pid);

            if track.alive != update {
                track.was_alive = track.alive == update - 1;
                track.alive = update;
            }
            if !track.was_alive {
                track.exclude_until = Some(ticknum.saturating_add(config.exclude_respawn_ticks));
            }
            if let Some(until) = track.exclude_until {
                if ticknum <= until {
                    continue;
                }
                track.exclude_until = None;
            } //respawn checks

            if (config.min_pitch..=config.max_pitch).contains(&player.pitch_angle) || Self::badconds(player) {
                continue;
            }
            if track.detected != update {
                track.was_detected = track.detected == update - 1;
                track.detected = update;
            }
            if !track.was_detected {
                detections.push(Detection {
                    tick: ticknum,
                    algorithm: "skiesred/oob_pitch".to_string(),
                    player: fast.sid,
                    data: json!({
                        "class": player.class_name(),
                        "weapon": state.weapon_name(fast),
                        "pitch": player.pitch_angle,
                        "valve_server": self.server_name.starts_with("Valve Matchmaking Server")
                    }),
                });
            }
        }
        detections
    }
}

impl<'a> CheatAlgorithm<'a> for OOBPitch {
    fn algorithm_name(&self) -> &str {
        "skiesred/oob_pitch"
    }

    // Never hidden by the global sliding window: 100% accuracy, a single detection is proof
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn tooltip(&self) -> &'static str {
        "Detects out-of-bounds pitch angles outside [-89°, +89°] (anti-aim / anti-backstab) that distort player hitboxes."
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::ServerInfo, MessageType::NetTick])
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        _: &ParserState,
        _: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        match message {
            Message::ServerInfo(event) => {
                if self.server_name.is_empty() {
                    self.server_name = event.server_name.trim().to_string();
                }
                Ok(Vec::new())
            }
            Message::NetTick(_) => Ok(self.check_players(state)),
            _ => Ok(Vec::new()),
        }
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.config = None;
        Some(&mut self.params)
    }
}
