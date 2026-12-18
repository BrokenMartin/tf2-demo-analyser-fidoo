//! Static information of a demo: server classes, which props are decoded and how.

use tf_demo_parser::demo::sendprop::SendPropIdentifier;
use tf_demo_parser::ParserState;

use crate::base::cheat_analyser_base::ClassKind;
use crate::util::helpers::FxHashMap;

use super::props::{Decoders, Prop, PropDecoder, NO_KEY};

/// Selects a networked prop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PropPattern {
    /// One prop of one table, like comparing `SendProp::identifier`
    Id(SendPropIdentifier),
    /// A prop name in any table, like comparing the name of `SendPropIdentifier::names()`
    Name(&'static str),
    /// Every prop (for tools; decoding everything is what the fast parser avoids)
    Any,
}

impl PropPattern {
    pub const fn id(table: &str, prop: &str) -> Self {
        PropPattern::Id(SendPropIdentifier::new(table, prop))
    }

    fn matches(&self, info: &KeyInfo) -> bool {
        match self {
            PropPattern::Id(identifier) => info.identifier == *identifier,
            PropPattern::Any => true,
            PropPattern::Name(name) => info.names.is_some_and(|(_, prop)| prop == *name),
        }
    }
}

/// Props that an algorithm reads from entities (`on_entities`) or temp entities
/// (`on_temp_entities`). Props that no algorithm asks for are not decoded at all.
#[derive(Debug, Clone, Copy)]
pub struct PropInterest {
    /// Server classes (by name) the props are read from
    pub class: fn(&str) -> bool,
    pub props: &'static [PropPattern],
}

impl PropInterest {
    pub const fn any_class(props: &'static [PropPattern]) -> Self {
        PropInterest { class: |_| true, props }
    }
}

/// A decoded prop identifier. `Prop::key` is its index in `Tables::keys`.
#[derive(Debug, Clone, Copy)]
pub struct KeyInfo {
    pub identifier: SendPropIdentifier,
    /// Table and prop name, for the props known at compile time
    pub names: Option<(&'static str, &'static str)>,
}

impl KeyInfo {
    pub fn new(identifier: SendPropIdentifier) -> Self {
        KeyInfo {
            identifier,
            names: super::names::prop_names(identifier),
        }
    }
}

pub struct ClassInfo {
    pub name: String,
    pub(crate) kind: ClassKind,
}

#[derive(Default)]
pub struct Tables {
    /// Changes whenever the tables are built, so cached lookups know when to refresh
    pub generation: u32,
    pub classes: Vec<ClassInfo>,
    pub keys: Vec<KeyInfo>,
    pub(super) decoders: Decoders,
    /// Bits of a class id in an entering entity
    pub(super) class_bits: u32,
}

impl Tables {
    /// Builds the decoders from the tables of the original parser (`ParserState::send_tables`).
    pub fn new(parser_state: &ParserState, interests: &[PropInterest], generation: u32) -> Self {
        let classes: Vec<ClassInfo> = parser_state
            .server_classes
            .iter()
            .map(|class| ClassInfo {
                name: class.name.as_str().to_string(),
                kind: ClassKind::new(class.name.as_str()),
            })
            .collect();
        let mut infos: FxHashMap<SendPropIdentifier, KeyInfo> = FxHashMap::default();
        let mut key_of: FxHashMap<SendPropIdentifier, u16> = FxHashMap::default();
        let mut keys: Vec<KeyInfo> = Vec::new();
        let mut decoders = Decoders::default();
        for (class_id, table) in parser_state.send_tables.iter().enumerate() {
            let class = classes.get(class_id);
            let class_name = class.map_or("", |class| class.name.as_str());
            let kind = class.map_or(ClassKind::default(), |class| class.kind);
            let wanted: Vec<&PropInterest> = interests.iter().filter(|interest| (interest.class)(class_name)).collect();
            let props: Vec<PropDecoder> = table
                .flattened_props
                .iter()
                .map(|definition| {
                    let identifier = definition.identifier;
                    let info = *infos.entry(identifier).or_insert_with(|| KeyInfo::new(identifier));
                    let decode = kind.base_reads(&info)
                        || wanted.iter().any(|interest| interest.props.iter().any(|pattern| pattern.matches(&info)));
                    let key = if decode {
                        *key_of.entry(identifier).or_insert_with(|| {
                            keys.push(info);
                            keys.len() as u16 - 1
                        })
                    } else {
                        NO_KEY
                    };
                    decoders.decoder(identifier, &definition.parse_definition, key)
                })
                .collect();
            decoders.classes.push(props.into_boxed_slice());
        }
        // log_base2() of the original parser
        let count = parser_state.server_classes.len();
        let class_bits = 63u32.saturating_sub(count.leading_zeros()) + 1;
        Tables {
            generation,
            classes,
            keys,
            decoders,
            class_bits,
        }
    }

    pub fn class_name(&self, class: u16) -> &str {
        self.classes.get(usize::from(class)).map_or("", |class| class.name.as_str())
    }

    /// One value per server class, for code that asks "is this entity a ..." for every entity.
    pub fn per_class<T>(&self, f: impl Fn(&str) -> T) -> Vec<T> {
        self.classes.iter().map(|class| f(&class.name)).collect()
    }
}

/// Turns the props an algorithm reads into small numbers, so it can `match` on them instead of
/// comparing 64 bit identifiers:
///
/// ```ignore
/// const PROPS: &[PropPattern] = &[PropPattern::id("DT_BaseEntity", "m_hOwnerEntity"), ...];
/// self.codes.sync(frame.tables, PROPS);
/// match self.codes.get(prop) { 1 => owner, 2 => ..., _ => {} } // 0 = none of them
/// ```
#[derive(Default, Clone)]
pub struct PropCodes {
    generation: u32,
    codes: Vec<u8>,
}

impl PropCodes {
    /// Call before `get` for every frame; only does something when the tables changed.
    #[inline]
    pub fn sync(&mut self, tables: &Tables, props: &[PropPattern]) {
        if self.generation != tables.generation {
            self.rebuild(tables, props);
        }
    }

    #[cold]
    fn rebuild(&mut self, tables: &Tables, props: &[PropPattern]) {
        self.generation = tables.generation;
        self.codes = tables
            .keys
            .iter()
            .map(|info| props.iter().position(|pattern| pattern.matches(info)).map_or(0, |index| index as u8 + 1))
            .collect();
    }

    /// Position of the prop in the list given to `sync`, starting with 1. 0 for other props.
    #[inline(always)]
    pub fn get(&self, prop: &Prop) -> u8 {
        self.codes.get(usize::from(prop.key)).copied().unwrap_or(0)
    }
}

/// A value per server class that is computed once per demo (`Tables::per_class`).
#[derive(Default, Clone)]
pub struct ClassMap<T> {
    generation: u32,
    values: Vec<T>,
}

impl<T: Copy + Default> ClassMap<T> {
    #[inline]
    pub fn sync(&mut self, tables: &Tables, f: impl Fn(&str) -> T) {
        if self.generation != tables.generation {
            self.generation = tables.generation;
            self.values = tables.per_class(f);
        }
    }

    #[inline(always)]
    pub fn get(&self, class: u16) -> T {
        self.values.get(usize::from(class)).copied().unwrap_or_default()
    }
}
