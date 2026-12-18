//! The demo parser and analyser base of every build without the `legacy` feature (docs/fast_parser.md).
//!
//! It only decodes the networked props somebody reads, keeps players and entities in flat arrays,
//! and gives algorithms that ask for them (`CheatAlgorithm::fast_props`) decoded frames instead of
//! the original parser's messages. The others still work: the original parser
//! (vendor/tf-demo-parser) decodes the messages they need a second time.

mod base;
mod bits;
pub mod driver;
pub mod entities;
pub mod forest;
pub mod math;
mod names;
pub mod props;
pub mod state;
pub mod tables;

pub use entities::{Entity, Frame, TempEntity, TempFrame};
pub use forest::{BoosterJson, Compare, Forest, TreeJson};
pub use math::{dot, viewangle_delta, wrap_360, AngleGate, Memo, UnitVectors};
pub use props::{Prop, PropValue};
pub use state::{FastPlayer, FastState, FastWeapon, PerPlayer, WeaponMap, NO_PID};
pub use tables::{ClassMap, PropCodes, PropInterest, PropPattern, Tables};

/// An algorithm with `fast_props` gets entities as frames, never as messages. When one does get such
/// a message, another algorithm wraps it without passing the frames on. It would miss shots and
/// projectiles and dump wrong training data without anybody noticing, so it stops instead.
pub fn expect_frames(message: &tf_demo_parser::demo::message::Message) {
    use tf_demo_parser::demo::message::Message;
    assert!(
        !matches!(message, Message::PacketEntities(_) | Message::TempEntities(_)),
        "an algorithm got an entity message instead of a frame: the algorithm that wraps it needs \
         analysis_template::forward_callbacks!(inner) in its impl block, see docs/fast_parser.md"
    );
}
