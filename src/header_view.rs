use std::path::Path;
use anyhow::{Context, Result};
use bitbuffer::BitRead;
#[cfg(feature = "gui")]
use eframe::egui;

use tf_demo_parser::demo::header::Header;
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::packet::Packet;
use tf_demo_parser::demo::parser::{DemoHandler, RawPacketStream};
use tf_demo_parser::Demo;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HeaderData {
    pub file_name: String,
    pub demo_type: String,
    pub version: u32,
    pub protocol: u32,
    pub server: String,
    pub server_name: String,
    pub nick: String,
    #[serde(default)]
    pub recorder_steam_id: Option<u64>,
    pub map: String,
    pub game: String,
    pub duration: f32,
    pub ticks: u32,
    pub frames: u32,
    pub signon: u32,
    pub avg_tickrate: f32,
    pub avg_framerate: f32,
    pub cl_updaterate: Option<u32>,
    /// Lowercase hex SHA-256 of the demo file bytes. Only filled by the GUI header window
    /// (`HeaderWindow::open_for_file`), so bulk/CLI header reads don't pay for hashing.
    #[serde(default)]
    pub sha256: Option<String>,
}

/// Lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest.iter() {
        let _ = write!(out, "{:02x}", b);
    }
    out
}

impl HeaderData {
    pub fn from_header(header: &Header, file_name: String, server_name: String) -> Self {
        let avg_tickrate = if header.duration > 0.0 {
            header.ticks as f32 / header.duration
        } else {
            0.0
        };
        let avg_framerate = if header.duration > 0.0 {
            header.frames as f32 / header.duration
        } else {
            0.0
        };

        Self {
            file_name,
            demo_type: header.demo_type.clone(),
            version: header.version,
            protocol: header.protocol,
            server: header.server.clone(),
            server_name,
            nick: header.nick.clone(),
            recorder_steam_id: None,
            map: header.map.clone(),
            game: header.game.clone(),
            duration: header.duration,
            ticks: header.ticks,
            frames: header.frames,
            signon: header.signon,
            avg_tickrate,
            avg_framerate,
            cl_updaterate: None,
            sha256: None,
        }
    }

    /// Estimates `cl_updaterate` (server snapshots per second) from sampled `Packet::Message` ticks.
    fn estimate_updaterate_from_ticks(ticks: &[u32], tickrate: f32) -> Option<u32> {
        if ticks.len() < 2 || !tickrate.is_finite() || tickrate <= 0.0 {
            return None;
        }
        // Exclude >1s pauses/freezes while keeping short lag+burst pairs so they cancel out.
        let max_normal_dt = (tickrate.round() as u32).max(1);

        let mut sum: u64 = 0;
        let mut count: u64 = 0;
        for w in ticks.windows(2) {
            if let Some(dt) = w[1].checked_sub(w[0]) {
                if dt <= max_normal_dt {
                    sum += dt as u64;
                    count += 1;
                }
            }
        }
        if count == 0 || sum == 0 {
            return None;
        }
        let avg_dt = sum as f32 / count as f32;
        let rate = (tickrate / avg_dt).round().max(1.0) as u32;
        // On standard 66.67-tick TF2 servers, cl_updaterate 66 with minor jitter measures 64-68.
        if (65.0..=68.0).contains(&tickrate) && (64..=68).contains(&rate) {
            Some(66)
        } else {
            Some(rate)
        }
    }

    pub fn parse_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let file_name = path_ref
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "Unknown".to_string());

        let file_bytes = std::fs::read(path_ref)
            .with_context(|| format!("Failed to read demo file: {:?}", path_ref))?;

        Self::parse_bytes(&file_bytes, file_name)
    }

    /// Parses the header, server name (from the first ServerInfo / hostname cvar),
    /// and estimated `cl_updaterate` from a small sample of `Packet::Message` ticks.
    pub fn parse_bytes(file_bytes: &[u8], file_name: String) -> Result<Self> {
        let demo = Demo::new(file_bytes);
        let mut stream = demo.get_stream();
        let header = Header::read(&mut stream)
            .with_context(|| "Failed to parse demo header from stream")?;

        let skip_initial_packets: usize = (header.frames as usize / 4).min(500);
        const MAX_SAMPLE_PACKETS: usize = 500;

        let mut server_name = String::new();
        let mut interval_per_tick: Option<f32> = None;
        let mut msg_packet_count: usize = 0;
        let mut sampled_ticks: Vec<u32> = Vec::with_capacity(MAX_SAMPLE_PACKETS);

        let mut handler =
            DemoHandler::with_analyser(crate::recorder_view::RecorderFinder::default());
        handler.handle_header(&header);
        let mut packet_stream = RawPacketStream::new(stream);
        while let Ok(Some(packet)) = packet_stream.next(&handler.state_handler) {
            let is_stop = matches!(packet, Packet::Stop(_));
            if !is_stop {
                if let Packet::Signon(ref p) | Packet::Message(ref p) = packet {
                    if server_name.is_empty() || interval_per_tick.is_none() {
                        for msg in &p.messages {
                            match msg {
                                Message::ServerInfo(si) => {
                                    if server_name.is_empty() {
                                        server_name = si.server_name.to_string();
                                    }
                                    if si.interval_per_tick.is_finite()
                                        && si.interval_per_tick > 0.0
                                    {
                                        interval_per_tick = Some(si.interval_per_tick);
                                    }
                                }
                                Message::SetConVar(cvar) => {
                                    for cv in &cvar.vars {
                                        if cv.key == "hostname" && server_name.is_empty() {
                                            server_name = cv.value.clone();
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if let Packet::Message(ref p) = packet {
                    msg_packet_count += 1;
                    if msg_packet_count > skip_initial_packets {
                        sampled_ticks.push(u32::from(p.tick));
                        if sampled_ticks.len() >= MAX_SAMPLE_PACKETS && !server_name.is_empty() {
                            break;
                        }
                    }
                }
            }

            if handler.handle_packet(packet).is_err() || is_stop {
                break;
            }
        }

        let recorder = handler.into_output();
        let mut data = Self::from_header(&header, file_name, server_name);
        data.recorder_steam_id = recorder.steam_id;
        let tickrate = interval_per_tick
            .map(|ipt| 1.0 / ipt)
            .filter(|&r| r.is_finite() && r > 0.0)
            .unwrap_or_else(|| {
                if data.avg_tickrate > 0.0 {
                    data.avg_tickrate
                } else {
                    1.0 / 0.015
                }
            });
        data.cl_updaterate = Self::estimate_updaterate_from_ticks(&sampled_ticks, tickrate);
        Ok(data)
    }

    /// Valve casual/competitive servers, same check as nocrex/oob_pitch.
    pub fn is_valve_server(&self) -> bool {
        self.server_name.trim().starts_with("Valve Matchmaking Server")
    }
}

#[cfg(feature = "gui")]
#[derive(Default)]
pub struct HeaderWindow {
    pub data: Option<HeaderData>,
    pub error: Option<String>,
    pub is_open: bool,
    pub playerlist_request: Option<u64>,
}

#[cfg(feature = "gui")]
impl HeaderWindow {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open_for_file<P: AsRef<Path>>(&mut self, path: P) {
        self.is_open = true;
        let path_ref = path.as_ref();
        let fname = path_ref
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "Unknown".to_string());
        if let Some(data) = &self.data {
            if data.file_name == fname && self.error.is_none() {
                return;
            }
        }
        let parsed = std::fs::read(path_ref)
            .with_context(|| format!("Failed to read demo file: {:?}", path_ref))
            .and_then(|bytes| {
                let mut data = HeaderData::parse_bytes(&bytes, fname)?;
                data.sha256 = Some(sha256_hex(&bytes));
                Ok(data)
            });
        match parsed {
            Ok(data) => {
                self.data = Some(data);
                self.error = None;
            }
            Err(e) => {
                self.data = None;
                self.error = Some(format!("{:#}", e));
            }
        }
    }

    pub fn open_with_header(&mut self, header: &Header, file_name: String, server_name: String) {
        self.is_open = true;
        self.data = Some(HeaderData::from_header(header, file_name, server_name));
        self.error = None;
    }

    pub fn ui(&mut self, ctx: &egui::Context) {
        if !self.is_open {
            return;
        }

        let mut is_open = self.is_open;
        let mut playerlist_request = None;
        egui::Window::new("Demo Header Info")
            .open(&mut is_open)
            .collapsible(false)
            .resizable(false)
            .default_size([540.0, 540.0])
            .min_size([540.0, 540.0])
            .max_size([540.0, 540.0])
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {


                ui.spacing_mut().item_spacing.y = 6.0;

                if let Some(err) = &self.error {
                    ui.colored_label(egui::Color32::from_rgb(235, 70, 70), format!("Error: {}", err));
                    return;
                }

                let Some(data) = &self.data else {
                    ui.label("No header data loaded.");
                    return;
                };

                ui.horizontal(|ui| {
                    ui.heading("Demo Information");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(&data.file_name)
                                .monospace()
                                .color(ui.visuals().weak_text_color()),
                        );
                    });
                });
                ui.separator();

                let hours = (data.duration / 3600.0).floor() as u32;
                let minutes = ((data.duration % 3600.0) / 60.0).floor() as u32;
                let seconds = (data.duration % 60.0).floor() as u32;
                let millis = ((data.duration % 1.0) * 1000.0).floor() as u32;
                let formatted_duration = format!(
                    "{:02}:{:02}:{:02}.{:03} ({:.2}s)",
                    hours, minutes, seconds, millis, data.duration
                );

                egui::Grid::new("header_info_grid")
                    .striped(true)
                    .num_columns(2)
                    .spacing([20.0, 6.0])
                    .show(ui, |ui| {
                        ui.strong("Map:");
                        ui.horizontal(|ui| {
                            ui.label(&data.map);
                            if ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(data.map.clone());
                            }
                        });
                        ui.end_row();

                        let s_name = if data.server_name.is_empty() {
                            "Unknown"
                        } else {
                            &data.server_name
                        };
                        ui.strong("Server Name:");
                        ui.horizontal(|ui| {
                            ui.add(egui::Label::new(s_name).wrap());
                            if !data.server_name.is_empty() && ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(data.server_name.clone());
                            }
                        });
                        ui.end_row();

                        ui.strong("Server Address:");
                        ui.horizontal(|ui| {
                            ui.label(&data.server);
                            if ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(data.server.clone());
                            }
                        });
                        ui.end_row();

                        ui.strong("Recorder (Nick):");
                        ui.horizontal(|ui| {
                            let display_nick = if data.nick.is_empty() {
                                "Unknown"
                            } else {
                                &data.nick
                            };
                            if let Some(steam_id) = data.recorder_steam_id {
                                if ui
                                    .link(display_nick)
                                    .on_hover_text("Open recorder in playerlist")
                                    .clicked()
                                {
                                    playerlist_request = Some(steam_id);
                                }
                            } else {
                                ui.label(display_nick);
                            }
                            if !data.nick.is_empty() && ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(data.nick.clone());
                            }
                        });
                        ui.end_row();

                        ui.strong("Recorder SteamID:");
                        ui.horizontal(|ui| {
                            if let Some(steam_id) = data.recorder_steam_id {
                                let sid_str = steam_id.to_string();
                                if ui
                                    .link(egui::RichText::new(&sid_str).monospace())
                                    .on_hover_text("Open recorder in playerlist")
                                    .clicked()
                                {
                                    playerlist_request = Some(steam_id);
                                }
                                if ui.small_button("Copy").clicked() {
                                    ui.ctx().copy_text(sid_str);
                                }
                            } else {
                                ui.label("Unknown");
                            }
                        });
                        ui.end_row();

                        ui.strong("Length / Duration:");
                        ui.label(formatted_duration);
                        ui.end_row();

                        ui.strong("Ticks:");
                        ui.label(format!("{} ticks", data.ticks));
                        ui.end_row();

                        ui.strong("Frames:");
                        ui.label(format!("{} frames", data.frames));
                        ui.end_row();

                        ui.strong("Average Tickrate:");
                        ui.label(format!("{:.2} ticks/sec", data.avg_tickrate));
                        ui.end_row();

                        ui.strong("Average Framerate:");
                        ui.label(format!("{:.2} fps", data.avg_framerate));
                        ui.end_row();

                        ui.strong("cl_updaterate:");
                        match data.cl_updaterate {
                            Some(rate) if rate < 66 => {
                                ui.vertical(|ui| {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(255, 190, 60),
                                        egui::RichText::new(format!("{}", rate)).strong(),
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(
                                                "Use cl_updaterate 66 for higher quality demos.",
                                            )
                                            .color(egui::Color32::from_rgb(255, 200, 70))
                                            .strong(),
                                        )
                                        .wrap(),
                                    );
                                });
                            }
                            Some(rate) => {
                                ui.label(format!("{}", rate));
                            }
                            None => {
                                ui.label("Unknown");
                            }
                        }
                        ui.end_row();

                        ui.strong("Game Directory:");
                        ui.label(&data.game);
                        ui.end_row();

                        ui.strong("Protocol Version:");
                        ui.label(format!("{}", data.protocol));
                        ui.end_row();

                        ui.strong("Demo Type / Version:");
                        ui.label(format!("{} (v{})", data.demo_type, data.version));
                        ui.end_row();

                        ui.strong("Signon Data:");
                        ui.label(format!("{} bytes", data.signon));
                        ui.end_row();

                        ui.strong("Demo Hash (SHA-256):");
                        ui.horizontal(|ui| {
                            if let Some(hash) = &data.sha256 {
                                // Full hash doesn't fit the fixed-width window: show both ends,
                                // full value on hover and via Copy.
                                let short = if hash.len() > 32 {
                                    format!("{}…{}", &hash[..16], &hash[hash.len() - 16..])
                                } else {
                                    hash.clone()
                                };
                                ui.label(egui::RichText::new(short).monospace())
                                    .on_hover_text(hash.as_str());
                                if ui.small_button("Copy").clicked() {
                                    ui.ctx().copy_text(hash.clone());
                                }
                            } else {
                                ui.label("Unknown");
                            }
                        });
                        ui.end_row();
                    });
            });

        self.is_open = is_open;
        if playerlist_request.is_some() {
            self.playerlist_request = playerlist_request;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HeaderData;

    #[test]
    fn estimate_updaterate_66_tick_full_rate() {
        // 100 packets advancing by 1 tick each at 66.6667 ticks/sec -> snapped to 66
        let ticks: Vec<u32> = (100..200).collect();
        let rate = HeaderData::estimate_updaterate_from_ticks(&ticks, 1.0 / 0.015);
        assert_eq!(rate, Some(66));
    }

    #[test]
    fn estimate_updaterate_66_with_lag_spike() {
        // 99 steps of dt=1, 1 step of dt=2 (66/66.67), plus one 100-tick (>1s) pause
        let mut ticks = Vec::new();
        let mut t = 100u32;
        for i in 0..100 {
            ticks.push(t);
            t += if i == 50 { 100 } else if i == 25 { 2 } else { 1 };
        }
        let rate = HeaderData::estimate_updaterate_from_ticks(&ticks, 1.0 / 0.015);
        assert_eq!(rate, Some(66));
    }

    #[test]
    fn estimate_updaterate_20_hz() {
        // Alternating 3, 3, 4 ticks -> avg 3.333 ticks -> 20 Hz
        let mut ticks = Vec::new();
        let mut t = 100u32;
        for i in 0..90 {
            ticks.push(t);
            t += if i % 3 == 2 { 4 } else { 3 };
        }
        let rate = HeaderData::estimate_updaterate_from_ticks(&ticks, 1.0 / 0.015);
        assert_eq!(rate, Some(20));
    }

    #[test]
    fn sha256_hex_known_vector() {
        assert_eq!(
            super::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn estimate_updaterate_empty_returns_none() {
        assert_eq!(HeaderData::estimate_updaterate_from_ticks(&[], 66.67), None);
        assert_eq!(HeaderData::estimate_updaterate_from_ticks(&[10], 66.67), None);
    }
}
