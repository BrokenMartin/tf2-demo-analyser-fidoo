use std::sync::atomic::AtomicU32;
pub mod base {
    pub mod cheat_analyser_base;
    pub mod demo_handler_base;
}

// Faster parser and base for rewritten algorithms (docs/fast_parser.md)
#[cfg(not(feature = "legacy"))]
pub mod fast;

pub mod header_view;
pub mod playerlist_view;
pub mod chat_view;
pub mod recorder_view;
#[cfg(feature = "rcon")]
pub mod rcon;
#[cfg(feature = "tf2bd")]
pub mod tf2bd;
#[cfg(all(feature = "tf2bd", feature = "gui"))]
pub mod tf2bd_view;
// Recording date estimate shown in the GUI (logic in `lib::recording_date`)
#[cfg(feature = "gui")]
pub mod recording_date_view;


pub mod algorithms {
    // Stable and experimental modules are auto-discovered by build.rs at compile time.
    // To add, remove, or move an algorithm between folders, simply place its .rs file
    // in src/algorithms/, src/algorithms/fidoo/, src/algorithms/nocrex/,
    // src/algorithms/experimental/, or src/algorithms/fidoo_experimental/
    // — no manual module declarations or code changes needed here.
    include!(concat!(env!("OUT_DIR"), "/stable_mods.rs"));
    include!(concat!(env!("OUT_DIR"), "/experimental_mods.rs"));
}

pub mod util {
    pub mod archive;
    pub mod bsp;
    pub mod bulk_compress;
    pub mod datatable_validator;
    pub mod debug_log;
    pub mod diagnostics;
    pub mod helpers;
    pub mod schema_equip_regions;
    #[cfg(feature = "experimental")]
    pub mod voice;
    pub mod nocrex {
        pub mod jankguard;
    }
}

pub mod lib {
    pub mod algorithm;
    pub mod algorithm_costs;
    pub mod general_settings;
    #[cfg(any(feature = "gui", test))]
    pub mod gui_config;
    #[cfg(any(feature = "gui", test))]
    pub mod file_associations;
    #[cfg(any(feature = "gui", test))]
    pub mod gui_instance;
    pub mod live_scan;
    pub mod parameters;
    pub mod recording_date;
}

pub static SILENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub const MAX_WORKERS: usize = 32;
pub static WORKER_TICKS: [AtomicU32; MAX_WORKERS] = [
    AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
    AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
    AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
    AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
    AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
    AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
    AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
    AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
];
pub static WORKER_COUNT: AtomicU32 = AtomicU32::new(1);
pub static PROGRESS_CURRENT: AtomicU32 = AtomicU32::new(0);
pub static PROGRESS_TOTAL: AtomicU32 = AtomicU32::new(0);

/// Set by the GUI to make a running analysis stop at the next packet; the analysis then returns an error.
pub static CANCEL_ANALYSIS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn reset_progress(num_workers: usize) {
    let workers = num_workers.clamp(1, MAX_WORKERS) as u32;
    WORKER_COUNT.store(workers, std::sync::atomic::Ordering::Relaxed);
    PROGRESS_CURRENT.store(0, std::sync::atomic::Ordering::Relaxed);
    PROGRESS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
    for i in 0..MAX_WORKERS {
        WORKER_TICKS[i].store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn get_average_progress() -> (u32, u32) {
    let count = WORKER_COUNT.load(std::sync::atomic::Ordering::Relaxed).max(1) as usize;
    let total = PROGRESS_TOTAL.load(std::sync::atomic::Ordering::Relaxed);
    let mut sum: u64 = 0;
    for i in 0..count.min(MAX_WORKERS) {
        sum += WORKER_TICKS[i].load(std::sync::atomic::Ordering::Relaxed) as u64;
    }
    let avg = (sum / count as u64) as u32;
    (avg, total)
}

#[macro_export]
macro_rules! dev_print {
    ($($arg:tt)*) => {
        if !crate::SILENT.load(std::sync::atomic::Ordering::Relaxed) {
            println!($($arg)*);
        }
    }
}
