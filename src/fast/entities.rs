//! Decoding of `svc_PacketEntities` and `svc_TempEntities` into flat, reused buffers.

use std::sync::Arc;

use tf_demo_parser::demo::message::packetentities::{BaselineIndex, EntityId, PacketEntitiesMessage, UpdateType};
use tf_demo_parser::demo::message::tempentities::TempEntitiesMessage;
use tf_demo_parser::demo::packet::datatable::ClassId;
use tf_demo_parser::demo::sendprop::{SendProp, SendPropIdentifier, SendPropValue};
use tf_demo_parser::ParserState;

use super::bits::Bits;
use super::props::{Malformed, Prop, PropValue, NO_KEY};
use super::tables::Tables;

pub const MAX_ENTITIES: usize = 2048;
const NO_CLASS: u16 = u16::MAX;

/// One entity of a `svc_PacketEntities` message.
#[derive(Debug, Clone, Copy)]
pub struct Entity {
    pub index: u32,
    /// Server class id, see `Frame::class_name`
    pub class: u16,
    pub update: UpdateType,
    pub in_pvs: bool,
    pub serial: u16,
    own: (u32, u32),
    all: (u32, u32),
}

impl Entity {
    pub fn id(&self) -> EntityId {
        EntityId::from(self.index)
    }

    pub fn is_enter(&self) -> bool {
        self.update == UpdateType::Enter
    }
}

/// A `svc_PacketEntities` message. Only the props somebody asked for are in it (`PropInterest`).
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    pub tables: &'a Tables,
    pub entities: &'a [Entity],
    /// Entities removed from the delta
    pub removed: &'a [u32],
    /// The message is a delta of an earlier snapshot (not a full update)
    pub is_delta: bool,
    props: &'a [Prop],
    arena: &'a [SendPropValue],
}

impl<'a> Frame<'a> {
    /// Props of the entity: `PacketEntity::props(parser_state)` of the original parser. That is
    /// the changed props, plus the baseline when the entity enters.
    #[inline(always)]
    pub fn props(&self, entity: &Entity) -> &'a [Prop] {
        self.props.get(entity.all.0 as usize..entity.all.1 as usize).unwrap_or(&[])
    }

    /// Only the props the message itself contains: `PacketEntity::props` (the field).
    #[inline(always)]
    pub fn own_props(&self, entity: &Entity) -> &'a [Prop] {
        self.props.get(entity.own.0 as usize..entity.own.1 as usize).unwrap_or(&[])
    }

    #[inline]
    pub fn class_name(&self, entity: &Entity) -> &'a str {
        self.tables.class_name(entity.class)
    }

    /// The value of a string or array prop (or any other) in the original parser's type.
    pub fn value(&self, prop: &Prop) -> SendPropValue {
        prop.value.to_send_prop_value(self.arena)
    }

    /// Elements of an array prop; empty for other types.
    pub fn array(&self, prop: &Prop) -> &'a [SendPropValue] {
        match prop.value {
            PropValue::Other(index) => match self.arena.get(index as usize) {
                Some(SendPropValue::Array(values)) => values,
                _ => &[],
            },
            _ => &[],
        }
    }
}

/// One event of a `svc_TempEntities` message.
#[derive(Debug, Clone, Copy)]
pub struct TempEntity {
    pub class: u16,
    pub fire_delay: f32,
    pub reliable: bool,
    props: (u32, u32),
}

/// A `svc_TempEntities` message. Only the props somebody asked for are in it.
#[derive(Clone, Copy)]
pub struct TempFrame<'a> {
    pub tables: &'a Tables,
    pub events: &'a [TempEntity],
    props: &'a [Prop],
    arena: &'a [SendPropValue],
}

impl<'a> TempFrame<'a> {
    #[inline(always)]
    pub fn props(&self, event: &TempEntity) -> &'a [Prop] {
        self.props.get(event.props.0 as usize..event.props.1 as usize).unwrap_or(&[])
    }

    #[inline]
    pub fn class_name(&self, event: &TempEntity) -> &'a str {
        self.tables.class_name(event.class)
    }

    /// First prop with this identifier.
    #[inline]
    pub fn find(&self, event: &TempEntity, identifier: SendPropIdentifier) -> Option<PropValue> {
        self.props(event).iter().find(|prop| prop.identifier == identifier).map(|prop| prop.value)
    }

    pub fn value(&self, prop: &Prop) -> SendPropValue {
        prop.value.to_send_prop_value(self.arena)
    }
}

/// Buffers of one decoded `svc_PacketEntities` message.
#[derive(Default)]
pub struct EntityBuffer {
    entities: Vec<Entity>,
    props: Vec<Prop>,
    removed: Vec<u32>,
    is_delta: bool,
    second_baseline: bool,
    update_baseline: bool,
}

#[derive(Default)]
pub struct TempBuffer {
    events: Vec<TempEntity>,
    props: Vec<Prop>,
}

impl TempBuffer {
    pub fn frame<'a>(&'a self, tables: &'a Tables, arena: &'a [SendPropValue]) -> TempFrame<'a> {
        TempFrame {
            tables,
            events: &self.events,
            props: &self.props,
            arena,
        }
    }
}

struct Baseline {
    class: u16,
    props: Vec<Prop>,
}

/// Entity classes and baselines, the state needed to decode entity updates.
pub struct Entities {
    classes: Box<[u16]>,
    // Both instance baselines share their entries. A baseline update copies one to the other,
    // which only concerns the entities that differ (`differing`).
    baselines: [Box<[Option<Arc<Baseline>>]>; 2],
    differing: Vec<u16>,
    static_baselines: Vec<Option<Arc<Vec<Prop>>>>, // by class id, parsed when first needed
    seen: Vec<u32>,                                // by key: merge in which the key was seen last
    merge: u32,
    /// Strings and arrays, kept for the whole demo because baselines refer to them
    pub arena: Vec<SendPropValue>,
}

impl Default for Entities {
    fn default() -> Self {
        Entities {
            classes: vec![NO_CLASS; MAX_ENTITIES].into_boxed_slice(),
            baselines: [
                vec![None; MAX_ENTITIES].into_boxed_slice(),
                vec![None; MAX_ENTITIES].into_boxed_slice(),
            ],
            differing: Vec::new(),
            static_baselines: Vec::new(),
            seen: Vec::new(),
            merge: 0,
            arena: Vec::new(),
        }
    }
}

impl Entities {
    /// The tables changed (new keys): everything decoded with the old ones is gone.
    pub fn tables_changed(&mut self, tables: &Tables) {
        self.forget_static_baselines();
        self.seen = vec![0; tables.keys.len()];
        self.merge = 0;
    }

    /// The `instancebaseline` string table changed.
    pub fn forget_static_baselines(&mut self) {
        self.static_baselines.clear();
    }

    /// Entity classes for a packet that the original parser has to repeat.
    pub fn entity_classes(&self) -> impl Iterator<Item = (EntityId, ClassId)> + '_ {
        self.classes
            .iter()
            .enumerate()
            .filter(|(_, &class)| class != NO_CLASS)
            .map(|(index, &class)| (EntityId::from(index), ClassId::from(class)))
    }

    /// Decodes the message at `bits`. Nothing but the arena is changed, as the rest of the packet
    /// may still turn out to be malformed.
    pub fn decode(&mut self, tables: &Tables, bits: &mut Bits, end: usize, out: &mut EntityBuffer) -> Result<(), Malformed> {
        out.entities.clear();
        out.props.clear();
        out.removed.clear();

        bits.skip(11); // max_entries
        out.is_delta = bits.read_bool();
        if out.is_delta {
            bits.skip(32);
        }
        out.second_baseline = bits.read_bool();
        let updated_entries = bits.read(11);
        let length = bits.read(20) as usize;
        out.update_baseline = bits.read_bool();
        let data_end = bits.pos + length;
        if data_end > end {
            return Err(Malformed);
        }

        let mut last_index: i32 = -1;
        for _ in 0..updated_entries {
            let diff = bits.read_bit_var();
            let index = last_index.saturating_add(diff as i32).saturating_add(1);
            if !(0..MAX_ENTITIES as i32).contains(&index) || bits.pos > data_end {
                return Err(Malformed);
            }
            last_index = index;
            let index = index as u32;
            let known_class = self.classes[index as usize];
            let start = out.props.len() as u32;
            let (class, update, in_pvs, serial) = match bits.read(2) {
                0 => (known_class, UpdateType::Preserve, true, 0),
                2 => {
                    let class = bits.read(tables.class_bits) as u16;
                    let serial = bits.read(10) as u16;
                    (class, UpdateType::Enter, true, serial)
                }
                other => {
                    let class = if known_class == NO_CLASS { 0 } else { known_class };
                    let update = if other == 1 { UpdateType::Leave } else { UpdateType::Delete };
                    out.entities.push(Entity {
                        index,
                        class,
                        update,
                        in_pvs: false,
                        serial: 0,
                        own: (start, start),
                        all: (start, start),
                    });
                    continue;
                }
            };
            // Also fails for a NO_CLASS entity
            self.read_props(tables, class, bits, data_end, &mut out.props)?;
            let range = (start, out.props.len() as u32);
            out.entities.push(Entity {
                index,
                class,
                update,
                in_pvs,
                serial,
                own: range,
                all: range,
            });
        }

        if out.is_delta {
            while bits.read_bool() {
                out.removed.push(bits.read(11));
                if bits.pos > data_end {
                    return Err(Malformed);
                }
            }
        }
        if bits.pos > data_end {
            return Err(Malformed);
        }
        bits.pos = data_end;
        Ok(())
    }

    #[inline]
    fn read_props(&mut self, tables: &Tables, class: u16, bits: &mut Bits, end: usize, out: &mut Vec<Prop>) -> Result<(), Malformed> {
        let Some(decoders) = tables.decoders.classes.get(usize::from(class)) else {
            return Err(Malformed);
        };
        let mut index: i32 = -1;
        while bits.read_bool() {
            let diff = bits.read_bit_var();
            index = index.saturating_add(diff as i32).saturating_add(1);
            let Some(decoder) = decoders.get(index as usize) else {
                return Err(Malformed);
            };
            if decoder.key == NO_KEY {
                tables.decoders.skip(decoder, bits, end)?;
            } else {
                let value = tables.decoders.decode(decoder, bits, end, &mut self.arena)?;
                out.push(Prop {
                    identifier: decoder.identifier,
                    value,
                    key: decoder.key,
                    index: index as u16,
                });
            }
            if bits.pos > end {
                return Err(Malformed);
            }
        }
        if bits.pos > end {
            return Err(Malformed);
        }
        Ok(())
    }

    /// Adds the baseline props to the entering entities. Must be called right before the message
    /// is handled: the string tables of the packet come first.
    pub fn merge_baselines(&mut self, tables: &Tables, parser_state: &ParserState, buffer: &mut EntityBuffer) {
        for index in 0..buffer.entities.len() {
            let entity = buffer.entities[index];
            if entity.update != UpdateType::Enter {
                continue;
            }
            self.merge = self.merge.wrapping_add(1);
            if self.merge == 0 {
                self.seen.fill(0);
                self.merge = 1;
            }
            let merge = self.merge;
            let start = buffer.props.len() as u32;
            // The first occurrence of every identifier wins, also among the entity's own props
            for own in entity.own.0 as usize..entity.own.1 as usize {
                let prop = buffer.props[own];
                push_unseen(&mut self.seen, merge, &[prop], &mut buffer.props);
            }
            let instance = self.baselines[usize::from(buffer.second_baseline)][entity.index as usize]
                .as_ref()
                .filter(|baseline| baseline.class == entity.class && buffer.is_delta);
            if let Some(baseline) = instance {
                push_unseen(&mut self.seen, merge, &baseline.props, &mut buffer.props);
            } else {
                let baseline = match self.static_baselines.get(usize::from(entity.class)) {
                    Some(Some(baseline)) => baseline.clone(),
                    _ => self.parse_static_baseline(tables, parser_state, entity.class),
                };
                push_unseen(&mut self.seen, merge, &baseline, &mut buffer.props);
            }
            buffer.entities[index].all = (start, buffer.props.len() as u32);
        }
    }

    #[cold]
    fn parse_static_baseline(&mut self, tables: &Tables, parser_state: &ParserState, class: u16) -> Arc<Vec<Prop>> {
        let mut props = Vec::new();
        if let Some(baseline) = parser_state.static_baselines.get(&ClassId::from(class)) {
            let mut raw = baseline.raw.clone();
            let mut data = Vec::with_capacity(raw.bits_left() / 8 + 1);
            let len = raw.bits_left();
            while raw.bits_left() > 0 {
                let count = raw.bits_left().min(8);
                data.push(raw.read_int::<u8>(count).unwrap_or(0));
            }
            let mut bits = Bits::new(&data, 0);
            // A baseline that doesn't decode counts as empty
            if self.read_props(tables, class, &mut bits, len, &mut props).is_err() {
                props.clear();
            }
        }
        let props = Arc::new(props);
        let index = usize::from(class);
        if self.static_baselines.len() <= index {
            self.static_baselines.resize(index + 1, None);
        }
        self.static_baselines[index] = Some(props.clone());
        props
    }

    /// Updates the entity classes and baselines after the message was handled.
    pub fn apply(&mut self, buffer: &EntityBuffer) {
        for &removed in &buffer.removed {
            if let Some(class) = self.classes.get_mut(removed as usize) {
                *class = NO_CLASS;
            }
        }
        for entity in &buffer.entities {
            self.classes[entity.index as usize] = if entity.update == UpdateType::Delete {
                NO_CLASS
            } else {
                entity.class
            };
        }
        if !buffer.update_baseline {
            return;
        }
        let old = usize::from(buffer.second_baseline);
        let new = 1 - old;
        for &index in &self.differing {
            self.baselines[new][usize::from(index)] = self.baselines[old][usize::from(index)].clone();
        }
        self.differing.clear();
        for entity in &buffer.entities {
            if entity.update != UpdateType::Enter {
                continue;
            }
            let index = entity.index as usize;
            let own = &buffer.props[entity.own.0 as usize..entity.own.1 as usize];
            let updated = match &self.baselines[old][index] {
                Some(baseline) if baseline.class == entity.class && buffer.is_delta => {
                    let mut props = baseline.props.clone();
                    for prop in own {
                        match props.iter_mut().find(|existing| existing.key == prop.key) {
                            Some(existing) => existing.value = prop.value,
                            None => props.push(*prop),
                        }
                    }
                    Baseline { class: entity.class, props }
                }
                _ => Baseline { class: entity.class, props: own.to_vec() },
            };
            self.baselines[new][index] = Some(Arc::new(updated));
            self.differing.push(index as u16);
        }
    }

    pub fn decode_temp(&mut self, tables: &Tables, protocol: u32, bits: &mut Bits, end: usize, out: &mut TempBuffer) -> Result<(), Malformed> {
        out.events.clear();
        out.props.clear();
        let count = bits.read(8);
        let length = if protocol > 23 { bits.read_var_int() } else { bits.read(17) } as usize;
        let data_end = bits.pos + length;
        if data_end > end {
            return Err(Malformed);
        }
        let (count, reliable) = if count == 0 { (1, true) } else { (count, false) };
        for _ in 0..count {
            let fire_delay = if bits.read_bool() { bits.read(8) as f32 / 100.0 } else { 0.0 };
            let class = if bits.read_bool() {
                (bits.read(tables.class_bits) as u16).saturating_sub(1)
            } else {
                out.events.last().ok_or(Malformed)?.class
            };
            let start = out.props.len() as u32;
            self.read_props(tables, class, bits, data_end, &mut out.props)?;
            out.events.push(TempEntity {
                class,
                fire_delay,
                reliable,
                props: (start, out.props.len() as u32),
            });
        }
        bits.pos = data_end;
        Ok(())
    }

    pub fn frame<'a>(&'a self, tables: &'a Tables, buffer: &'a EntityBuffer) -> Frame<'a> {
        Frame {
            tables,
            entities: &buffer.entities,
            removed: &buffer.removed,
            is_delta: buffer.is_delta,
            props: &buffer.props,
            arena: &self.arena,
        }
    }

    /// Fills `out` from a message of the original parser, for packets it had to repeat.
    pub fn convert(&mut self, tables: &Tables, message: &PacketEntitiesMessage, out: &mut EntityBuffer) {
        out.entities.clear();
        out.props.clear();
        out.removed.clear();
        out.is_delta = message.delta.is_some();
        out.second_baseline = message.base_line == BaselineIndex::Second;
        out.update_baseline = message.updated_base_line;
        out.removed.extend(message.removed_entities.iter().map(|id| u32::from(*id)));
        for entity in &message.entities {
            let start = out.props.len() as u32;
            convert_props(tables, u16::from(entity.server_class), &entity.props, &mut self.arena, &mut out.props);
            let range = (start, out.props.len() as u32);
            let index = u32::from(entity.entity_index);
            if index as usize >= MAX_ENTITIES {
                continue;
            }
            out.entities.push(Entity {
                index,
                class: u16::from(entity.server_class),
                update: entity.update_type,
                in_pvs: entity.in_pvs,
                serial: entity.serial_number as u16,
                own: range,
                all: range,
            });
        }
    }

    pub fn convert_temp(&mut self, tables: &Tables, message: &TempEntitiesMessage, out: &mut TempBuffer) {
        out.events.clear();
        out.props.clear();
        for event in &message.events {
            let start = out.props.len() as u32;
            convert_props(tables, u16::from(event.class_id), &event.props, &mut self.arena, &mut out.props);
            out.events.push(TempEntity {
                class: u16::from(event.class_id),
                fire_delay: event.fire_delay,
                reliable: event.reliable,
                props: (start, out.props.len() as u32),
            });
        }
    }
}

/// Copies the props whose identifier wasn't seen in this merge yet.
#[inline]
fn push_unseen(seen: &mut [u32], merge: u32, props: &[Prop], out: &mut Vec<Prop>) {
    for prop in props {
        let seen = &mut seen[usize::from(prop.key)];
        if *seen != merge {
            *seen = merge;
            out.push(*prop);
        }
    }
}

fn convert_props(tables: &Tables, class: u16, props: &[SendProp], arena: &mut Vec<SendPropValue>, out: &mut Vec<Prop>) {
    let Some(decoders) = tables.decoders.classes.get(usize::from(class)) else {
        return;
    };
    for prop in props {
        let key = decoders.get(prop.index as usize).map_or(NO_KEY, |decoder| decoder.key);
        if key == NO_KEY {
            continue;
        }
        out.push(Prop {
            identifier: prop.identifier,
            value: PropValue::from_send_prop_value(&prop.value, arena),
            key,
            index: prop.index as u16,
        });
    }
}
