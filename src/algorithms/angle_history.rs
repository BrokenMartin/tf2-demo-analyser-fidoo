// Written by Tellta
use std::collections::HashMap;

use crate::base::cheat_analyser_base::{CheatAnalyserState, PlayerState};
use crate::fast::{dot, AngleGate, PerPlayer, PropInterest, NO_PID};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::helpers::unit_vec_angle_delta;

use anyhow::Error;
use serde_json::json;
use tf_demo_parser::{MessageType, ParserState};

/// Ticks kept at most, whatever `tick_window` says
const MAX_WINDOW: usize = 1 << 12;

#[derive(Default)]
pub struct AngleHistory {
    /// Number of the current `on_tick` call, from 1
    call: u64,
    /// The last `tick_window` calls of every player, by `call % tick_window`
    samples: PerPlayer<Vec<Sample>>,
    config: Option<Config>,
    params: Parameters,
    detections: Vec<Detection>,
}

#[derive(Clone, Copy, Default)]
struct Sample {
    /// 0 = empty
    call: u64,
    yaw: f32,
    pitch: f32,
    eye: (f32, f32, f32),
}

#[derive(Clone, Copy)]
struct Config {
    tick_window: usize,
    max_delta_first_third: AngleGate,
    min_delta_second_third: AngleGate,
}

impl AngleHistory {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(false)),
                ("tick_window".to_string(), Parameter::Int(4)),
                ("max_delta_first_third".to_string(), Parameter::Float(0.5)),
                ("min_delta_second_third".to_string(), Parameter::Float(10.0)),
            ]),
            ..Default::default()
        }
    }

    fn config(&mut self) -> Config {
        *self.config.get_or_insert_with(|| Config {
            tick_window: (get_parameter_value::<i32>(&self.params, "tick_window") as usize).clamp(1, MAX_WINDOW),
            max_delta_first_third: AngleGate::new(get_parameter_value(&self.params, "max_delta_first_third")),
            min_delta_second_third: AngleGate::new(get_parameter_value(&self.params, "min_delta_second_third")),
        })
    }
}

impl<'a> CheatAlgorithm<'a> for AngleHistory {
    fn algorithm_name(&self) -> &str {
        "angle_history"
    }

    fn tooltip(&self) -> &'static str {
        "Detects 1-tick flick-and-return snapbacks."
    }

    fn on_tick(&mut self, state: &CheatAnalyserState, _: &ParserState) -> Result<Vec<Detection>, Error> {
        let config = self.config();
        let window = config.tick_window;
        let ticknum = u32::from(state.tick);
        self.call += 1;
        let call = self.call;

        for (player, fast) in state.fast_players() {
            if !player.in_pvs || player.state != PlayerState::Alive || fast.pid == NO_PID {
                continue;
            }

            let guard = &state.fast.guard;
            let ticks_since_event = guard.teleported(fast.pid, ticknum).min(guard.spawned(fast.pid, ticknum));
            if ticks_since_event < 60 {
                if ticks_since_event == 0 {
                    self.detections
                        .retain(|det| det.player != fast.sid || ticknum.wrapping_sub(det.tick) > 60);
                }
                continue;
            }

            let samples = self.samples.entry(fast.pid);
            if samples.is_empty() {
                samples.resize(window, Sample::default());
            }
            samples[(call % window as u64) as usize] =
                Sample { call, yaw: player.view_angle, pitch: player.pitch_angle, eye: fast.eye };
            // The player's sample `age` calls ago
            let past = |age: usize| {
                let wanted = call.checked_sub(age as u64).filter(|&wanted| wanted > 0 && age < window)?;
                let sample = &samples[(wanted % window as u64) as usize];
                (sample.call == wanted).then_some(sample)
            };

            let first_match = (1..window.min(call as usize)).find(|&age| {
                past(age).is_some_and(|sample| {
                    let dot = dot(fast.eye, sample.eye);
                    !dot.is_nan() && !config.max_delta_first_third.at_least(dot)
                })
            });
            let Some(i) = first_match else { continue };

            let mid = (1 + i) / 2;
            let mids = if (i - 1) % 2 != 0 { &[mid, mid + 1][..] } else { &[mid][..] };
            for &m in mids {
                let Some(middle) = past(m) else { continue };
                if !config.min_delta_second_third.above(dot(fast.eye, middle.eye))
                    || guard.fired(fast.pid, ticknum) > i as u32 + 5
                {
                    continue;
                }
                let delta = |sample: &Sample| unit_vec_angle_delta(fast.eye, sample.eye);
                let current_angle = (player.view_angle, player.pitch_angle);
                self.detections.push(Detection {
                    tick: ticknum,
                    algorithm: "angle_history".to_string(),
                    player: fast.sid,
                    data: json!({
                        "class": player.class_name(),
                        "weapon": state.weapon_name(fast),
                        "angle_current": current_angle,
                        "angle_middle": (middle.yaw, middle.pitch),
                        "angle_trigger": current_angle,
                        "delta_1_3": past(i).map_or(0.0, delta),
                        "delta_2_3": delta(middle),
                        "match_index": i,
                        "middle_indices": mids,
                        "middle_trigger": m,
                    }),
                });
            }
        }
        Ok(vec![])
    }

    // Both only for the shared spawn/teleport/shot times in `state.fast.guard`
    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![MessageType::GameEvent, MessageType::TempEntities])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<Detection>, Error> {
        Ok(self.detections.clone())
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.config = None;
        Some(&mut self.params)
    }
}
