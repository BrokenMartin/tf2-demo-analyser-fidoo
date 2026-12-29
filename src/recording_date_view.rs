//! GUI part of the recording date estimate: a background worker that parses the opened demo
//! (and asks the Steam Web API about item drops when a key is set), and the date shown on the
//! right of the demo's file name row. See `lib::recording_date` for the methods.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};

use crate::lib::recording_date::{
    collect_item_facts, estimate_with_steam_api, format_date, format_date_time, DateMethod, RecordingDate,
    SteamApiLimiter,
};

/// The general settings key of the Steam Web API key.
pub const STEAM_API_KEY_SETTING: &str = "steam_api_key";

enum State {
    Pending,
    Done(Option<RecordingDate>),
    Failed(String),
}

struct Job {
    path: PathBuf,
    api_key: String,
    ctx: egui::Context,
}

pub struct RecordingDateView {
    jobs: Sender<Job>,
    results: Receiver<(PathBuf, String, Result<Option<RecordingDate>, String>)>,
    /// Finished estimates by (demo, API key used), so reopening a demo does not parse it again.
    cache: HashMap<(PathBuf, String), Result<Option<RecordingDate>, String>>,
    current: Option<(PathBuf, String)>,
    state: Option<State>,
}

impl Default for RecordingDateView {
    fn default() -> Self {
        Self::new()
    }
}

impl RecordingDateView {
    pub fn new() -> Self {
        let (jobs, job_recv) = channel::<Job>();
        let (result_send, results) = channel();
        std::thread::Builder::new()
            .name("recording-date".to_string())
            .spawn(move || {
                let mut limiter = SteamApiLimiter::default();
                while let Ok(mut job) = job_recv.recv() {
                    // Only the newest request matters when demos are opened quickly one after another
                    while let Ok(newer) = job_recv.try_recv() {
                        job = newer;
                    }
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let bytes = std::fs::read(&job.path).map_err(|e| e.to_string())?;
                        let facts = collect_item_facts(&bytes).map_err(|e| e.to_string())?;
                        Ok(estimate_with_steam_api(&facts, &job.api_key, &mut limiter))
                    }))
                    .unwrap_or_else(|_| Err("the date estimate crashed".to_string()));
                    if result_send.send((job.path, job.api_key, result)).is_err() {
                        return;
                    }
                    job.ctx.request_repaint();
                }
            })
            .expect("Failed to spawn recording date thread");
        Self { jobs, results, cache: HashMap::new(), current: None, state: None }
    }

    /// Starts estimating the recording date of `path` (no-op when it is already shown or cached).
    pub fn request(&mut self, path: &Path, api_key: &str, ctx: &egui::Context) {
        let key = (path.to_path_buf(), api_key.trim().to_string());
        if self.current.as_ref() == Some(&key) && !matches!(self.state, Some(State::Failed(_))) {
            return;
        }
        self.current = Some(key.clone());
        if let Some(cached) = self.cache.get(&key) {
            self.state = Some(Self::state_of(cached.clone()));
            return;
        }
        self.state = Some(State::Pending);
        let _ = self.jobs.send(Job { path: key.0, api_key: key.1, ctx: ctx.clone() });
    }

    fn state_of(result: Result<Option<RecordingDate>, String>) -> State {
        match result {
            Ok(date) => State::Done(date),
            Err(e) => State::Failed(e),
        }
    }

    fn poll(&mut self) {
        while let Ok((path, key, result)) = self.results.try_recv() {
            let id = (path, key);
            if self.current.as_ref() == Some(&id) {
                self.state = Some(Self::state_of(result.clone()));
            }
            // A failed API lookup is not cached as final: it reruns when the demo is opened again
            let api_failed = matches!(&result, Ok(Some(d)) if d.api_note.as_deref().is_some_and(|n| n.contains("rate limited") || n.contains("failed")));
            if !api_failed {
                self.cache.insert(id, result);
            }
        }
    }

    /// Draws the file name heading on the left (wrapping onto additional lines when needed) and
    /// the recording date + estimation method right-aligned on the right (always single-line).
    pub fn show_filename_row(&mut self, ui: &mut egui::Ui, filename: &str, width: f32) {
        ui.allocate_ui_with_layout(
            egui::vec2(width, 0.0),
            egui::Layout::right_to_left(egui::Align::TOP),
            |ui| {
                self.show(ui);
                let name_width = ui.available_width().max(50.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(name_width, 0.0),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.add(egui::Label::new(egui::RichText::new(filename).heading()).wrap());
                    },
                );
            },
        );
    }

    /// Draws the date on a single line (right-aligned, with the single-line method in small text
    /// below). Call inside a right-to-left layout before the file name so the date keeps its
    /// single-line width.
    pub fn show(&mut self, ui: &mut egui::Ui) {
        self.poll();
        let Some(state) = &self.state else { return };
        ui.with_layout(egui::Layout::top_down(egui::Align::Max), |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            match state {
                State::Pending => {
                    ui.add(egui::Label::new(egui::RichText::new("Estimating date...").weak()).extend());
                }
                State::Failed(e) => {
                    ui.add(egui::Label::new(egui::RichText::new("Date unknown").weak()).extend())
                        .on_hover_text(e.as_str());
                }
                State::Done(None) => {
                    ui.add(egui::Label::new(egui::RichText::new("Date unknown").weak()).extend())
                        .on_hover_text("The demo has no items with real item IDs (e.g. only bots or stock items).");
                }
                State::Done(Some(date)) => {
                    let main = ui.add(
                        egui::Label::new(egui::RichText::new(Self::date_text(date)).strong()).extend(),
                    );
                    let mut method = Self::method_text(date).to_string();
                    if date.api_note.is_some() {
                        method.push_str(" ⚠");
                    }
                    let sub = ui.add(
                        egui::Label::new(egui::RichText::new(method).small().weak()).extend(),
                    );
                    let hover = Self::hover_text(date);
                    main.on_hover_text(&hover);
                    sub.on_hover_text(&hover);
                }
            }
        });
    }

    fn date_text(date: &RecordingDate) -> String {
        match (date.method, date.precision_days()) {
            (DateMethod::NewestItemId | DateMethod::Extrapolated, _) | (_, None) => {
                format!("{} or later", format_date(date.earliest))
            }
            (_, Some(days)) => format!("{} ±{:.0} d", format_date(date.estimate), days.round().max(1.0)),
        }
    }

    fn method_text(date: &RecordingDate) -> &'static str {
        match date.method {
            DateMethod::ItemDrop => "item drop (Steam API)",
            DateMethod::TradeHold if date.latest.is_none() => "trade hold (1 buyer), lower bound",
            DateMethod::TradeHold => "trade hold",
            DateMethod::NewestItemId => "newest item ID, lower bound",
            DateMethod::Extrapolated => "item ID extrapolation, lower bound",
        }
    }

    fn hover_text(date: &RecordingDate) -> String {
        let mut text = format!("Estimated recording date: {}\n", format_date_time(date.estimate));
        match date.latest {
            Some(latest) => text.push_str(&format!(
                "Window: {} to {}\n",
                format_date_time(date.earliest),
                format_date_time(latest)
            )),
            None => text.push_str(&format!("Not recorded before {}\n", format_date_time(date.earliest))),
        }
        text.push_str(&date.detail);
        if let Some(note) = &date.api_note {
            text.push_str("\n⚠ ");
            text.push_str(note);
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_date(method: DateMethod, latest: Option<i64>, api_note: Option<&str>) -> RecordingDate {
        RecordingDate {
            method,
            estimate: 1_760_000_000,
            earliest: 1_759_900_000,
            latest,
            detail: "test detail".to_string(),
            api_note: api_note.map(str::to_string),
        }
    }

    fn collect_text_shapes(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, usize, egui::Rect)> {
        fn walk(shape: &egui::epaint::Shape, out: &mut Vec<(String, usize, egui::Rect)>) {
            match shape {
                egui::epaint::Shape::Text(text) => {
                    let rect = text.galley.rect.translate(text.pos.to_vec2());
                    out.push((text.galley.text().to_string(), text.galley.rows.len(), rect));
                }
                egui::epaint::Shape::Vec(vec) => {
                    for s in vec {
                        walk(s, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for clipped in shapes {
            walk(&clipped.shape, &mut out);
        }
        out
    }

    fn render_row(filename: &str, state: Option<State>, window_width: f32) -> Vec<(String, usize, egui::Rect)> {
        let ctx = egui::Context::default();
        let mut view = RecordingDateView::new();
        view.state = state;
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(window_width, 800.0))),
            ..Default::default()
        };
        let output = ctx.run(raw_input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let right_edge = ui.ctx().screen_rect().max.x - 8.0;
                let width = (right_edge - ui.cursor().min.x).max(50.0);
                view.show_filename_row(ui, filename, width);
                ui.label("Doubleclick steamid to open profile");
            });
        });
        collect_text_shapes(&output.shapes)
    }

    #[test]
    fn long_filename_wraps_without_squishing_recording_date() {
        let filename = "original_2_swap3_playerY_Hamnisu_external_76561197994760255_new.dem";
        let date = sample_date(DateMethod::Extrapolated, None, Some("rate limited"));
        let expected_date = RecordingDateView::date_text(&date);
        let expected_method = format!("{} ⚠", RecordingDateView::method_text(&date));
        let window_width = 624.0;

        let texts = render_row(filename, Some(State::Done(Some(date))), window_width);

        let (_, name_rows, name_rect) = texts.iter().find(|(t, _, _)| t == filename).expect("filename drawn");
        let (_, date_rows, date_rect) = texts.iter().find(|(t, _, _)| t == &expected_date).expect("date drawn");
        let (_, method_rows, method_rect) =
            texts.iter().find(|(t, _, _)| t == &expected_method).expect("method drawn");
        let (_, hint_rows, hint_rect) = texts
            .iter()
            .find(|(t, _, _)| t == "Doubleclick steamid to open profile")
            .expect("hint drawn");

        assert_eq!(*date_rows, 1, "recording date must stay on a single line");
        assert_eq!(*method_rows, 1, "estimation method must stay on a single line");
        assert_eq!(*hint_rows, 1);
        assert!(*name_rows >= 2, "long filename should wrap onto a 2nd line, got {name_rows} row(s)");

        let right_edge = window_width - 8.0;
        assert!(name_rect.left() <= 10.0, "filename should start near left edge: {name_rect:?}");
        assert!(date_rect.right() <= right_edge + 1.0, "date overflows right edge: {date_rect:?}");
        assert!(method_rect.right() <= right_edge + 1.0, "method overflows right edge: {method_rect:?}");

        let date_block_left = date_rect.left().min(method_rect.left());
        assert!(
            name_rect.right() < date_block_left,
            "filename ({name_rect:?}) must not overlap date block (left={date_block_left})"
        );

        let row_bottom = name_rect.bottom().max(method_rect.bottom());
        assert!(
            hint_rect.top() - row_bottom < 20.0,
            "unexpected vertical gap between filename row (bottom={row_bottom}) and hint (top={})",
            hint_rect.top()
        );
    }

    #[test]
    fn short_filename_stays_single_line_with_right_aligned_date() {
        let filename = "match.dem";
        let date = sample_date(DateMethod::ItemDrop, Some(1_760_100_000), None);
        let expected_date = RecordingDateView::date_text(&date);
        let expected_method = RecordingDateView::method_text(&date);
        let window_width = 624.0;

        let texts = render_row(filename, Some(State::Done(Some(date))), window_width);

        let (_, name_rows, name_rect) = texts.iter().find(|(t, _, _)| t == filename).expect("filename drawn");
        let (_, date_rows, date_rect) = texts.iter().find(|(t, _, _)| t == &expected_date).expect("date drawn");
        let (_, method_rows, method_rect) =
            texts.iter().find(|(t, _, _)| t == expected_method).expect("method drawn");

        assert_eq!(*name_rows, 1);
        assert_eq!(*date_rows, 1);
        assert_eq!(*method_rows, 1);
        assert!(name_rect.left() <= 10.0, "short filename should stay left-aligned: {name_rect:?}");
        assert!(
            (date_rect.right() - (window_width - 8.0)).abs() <= 2.0,
            "date should be flush right: {date_rect:?}"
        );
        assert!(
            (method_rect.right() - (window_width - 8.0)).abs() <= 2.0,
            "method should be flush right: {method_rect:?}"
        );
        assert!(name_rect.right() < date_rect.left().min(method_rect.left()));
    }

    #[test]
    fn unbroken_long_filename_wraps_cleanly() {
        let filename = "a".repeat(80) + ".dem";
        let date = sample_date(DateMethod::TradeHold, None, None);
        let expected_date = RecordingDateView::date_text(&date);
        let expected_method = RecordingDateView::method_text(&date);

        let texts = render_row(&filename, Some(State::Done(Some(date))), 624.0);

        let (_, name_rows, name_rect) = texts.iter().find(|(t, _, _)| t == &filename).expect("filename drawn");
        let (_, date_rows, date_rect) = texts.iter().find(|(t, _, _)| t == &expected_date).expect("date drawn");
        let (_, method_rows, method_rect) =
            texts.iter().find(|(t, _, _)| t == expected_method).expect("method drawn");

        assert_eq!(*date_rows, 1);
        assert_eq!(*method_rows, 1);
        assert!(*name_rows >= 2);
        assert!(name_rect.right() < date_rect.left().min(method_rect.left()));
    }

    #[test]
    fn pending_and_missing_states_keep_single_line_and_wrap_filename() {
        let filename = "original_2_swap3_playerY_Hamnisu_external_76561197994760255_new.dem";
        let window_width = 624.0;

        let texts = render_row(filename, Some(State::Pending), window_width);
        let (_, name_rows, name_rect) = texts.iter().find(|(t, _, _)| t == filename).expect("filename drawn");
        let (_, pending_rows, pending_rect) =
            texts.iter().find(|(t, _, _)| t == "Estimating date...").expect("pending drawn");
        assert_eq!(*pending_rows, 1);
        assert!(*name_rows >= 2);
        assert!(name_rect.right() < pending_rect.left());

        let texts = render_row(filename, None, window_width);
        let (_, name_rows, name_rect) = texts.iter().find(|(t, _, _)| t == filename).expect("filename drawn");
        assert!(*name_rows >= 2);
        assert!(name_rect.left() <= 10.0);
        assert!(name_rect.right() <= window_width - 8.0 + 1.0);
    }
}
