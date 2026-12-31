//! Reads a demo packet by packet and runs the analyser on it (the fast parser's counterpart of
//! `RawPacketStream` + `CheatDemoHandler`).
//!
//! Entities, temp entities and ticks are decoded here. Everything else is rare and goes through
//! the original parser's message types, as do packets that don't decode: the original parser
//! repeats them and decides how the demo ends, so errors are the same as in `legacy` builds.

use bitbuffer::{BitError, BitRead};
use tf_demo_parser::demo::data::{DemoTick, ServerTick};
use tf_demo_parser::demo::header::Header;
use tf_demo_parser::demo::message::{Message, NetTickMessage, PacketBudget};
use tf_demo_parser::demo::packet::message::MessagePacket;
use tf_demo_parser::demo::packet::Packet;
use tf_demo_parser::demo::parser::{MessageHandler, Parse};
use tf_demo_parser::{MessageType, ParseError, Stream};

use super::base::BaseKeys;
use super::bits::Bits;
use super::entities::{Entities, EntityBuffer, TempBuffer};
use super::props::Malformed;
use super::state::{is_fire_event, FIRE_PLAYER_PROPS};
use super::tables::{PropInterest, Tables};
use crate::base::cheat_analyser_base::CheatAnalyser;
use crate::base::demo_handler_base::{CheatDemoHandler, DemoHandlerAnalyser};
use crate::dev_print;
use crate::lib::algorithm::{CheatAlgorithm, Demo, PacketInfo};
use crate::lib::algorithm_costs;

/// Offsets in a signon or message packet, in bytes
const PITCH_OFFSET: usize = 1 + 4 + 4 + 12;
const YAW_OFFSET: usize = PITCH_OFFSET + 4;
const SEQUENCE_IN_OFFSET: usize = 1 + 4 + 4 + 2 * 36;
const SEQUENCE_OUT_OFFSET: usize = SEQUENCE_IN_OFFSET + 4;
const LENGTH_OFFSET: usize = SEQUENCE_OUT_OFFSET + 4;
const PAYLOAD_OFFSET: usize = LENGTH_OFFSET + 4;

/// Type ids of the messages decoded here
const NET_TICK: u32 = MessageType::NetTick as u32;
const PACKET_ENTITIES: u32 = MessageType::PacketEntities as u32;
const TEMP_ENTITIES: u32 = MessageType::TempEntities as u32;
const MESSAGE_TYPE_BITS: u32 = 6;

/// String table with the static baselines of the server classes
const BASELINE_TABLE: &str = "instancebaseline";

/// A parsed message of the current packet. All messages are parsed before the first is handled:
/// an error in the last one drops the whole packet.
enum Parsed<'a> {
    NetTick(NetTickMessage),
    /// Index in `Driver::entity_buffers`, and the message for algorithms that aren't rewritten
    Entities(usize, Option<Message<'a>>),
    /// The same for `Driver::temp_buffers`
    TempEntities(usize, Option<Message<'a>>),
    Other(Message<'a>),
}

pub struct Driver<'d, 'a> {
    pub handler: CheatDemoHandler<'d, CheatAnalyser<'a>>,
    bytes: &'d [u8],
    /// The whole demo. Never advanced: positions in a clone of a stream count from where it was.
    stream: Stream<'d>,
    /// Byte position of the next packet
    pos: usize,
    ended: bool,
    incomplete: bool,
    tables: Tables,
    interests: Vec<PropInterest>,
    keys: BaseKeys,
    entities: Entities,
    entity_buffers: Vec<EntityBuffer>,
    temp_buffers: Vec<TempBuffer>,
    messages: Vec<Parsed<'d>>,
    /// Number and value of the bits after the last message of the packet
    tail: (u8, u8),
    entity_messages: bool,
    temp_entity_messages: bool,
}

pub fn analyse<'a>(
    demo: &Demo,
    algorithms: Vec<Box<dyn CheatAlgorithm<'a> + Send>>,
    worker_id: usize,
    from_tick: u32,
) -> anyhow::Result<CheatAnalyser<'a>> {
    let stream = demo.get_stream();
    let mut raw = stream.clone();
    let bytes = raw.read_bytes(raw.bits_left() / 8).unwrap_or_default();
    let mut driver = Driver::new(stream, &bytes, algorithms, worker_id, from_tick)?;
    loop {
        if crate::CANCEL_ANALYSIS.load(std::sync::atomic::Ordering::Relaxed) {
            anyhow::bail!("Analysis cancelled");
        }
        if !driver.next_packet()? {
            break;
        }
    }
    driver.finish(from_tick)
}

impl<'d, 'a> Driver<'d, 'a> {
    /// `stream` and `bytes` are the same whole demo.
    pub fn new(
        stream: Stream<'d>,
        bytes: &'d [u8],
        algorithms: Vec<Box<dyn CheatAlgorithm<'a> + Send>>,
        worker_id: usize,
        from_tick: u32,
    ) -> anyhow::Result<Self> {
        let mut start = stream.clone();
        let header = Header::read(&mut start)?;
        let pos = start.pos() / 8;
        let mut analyser = CheatAnalyser::new(algorithms);
        analyser.worker_id = worker_id;
        analyser.set_analyse_from_tick(from_tick);

        let mut interests = vec![PropInterest { class: is_fire_event, props: FIRE_PLAYER_PROPS }];
        let mut original_maps = false;
        let mut entity_messages = false;
        let mut temp_entity_messages = false;
        analyser.fast_native = Vec::with_capacity(analyser.algorithms.len());
        for algorithm in &analyser.algorithms {
            let native = algorithm.fast_props();
            analyser.fast_native.push(native.is_some());
            match native {
                Some(props) => interests.extend(props),
                None => {
                    original_maps = true;
                    entity_messages |= algorithm.does_handle(MessageType::PacketEntities);
                    temp_entity_messages |= algorithm.does_handle(MessageType::TempEntities);
                }
            }
        }
        analyser.state.fast.original_maps = original_maps;

        let mut handler = CheatDemoHandler::with_analyser(analyser);
        handler.handle_header(&header);
        let _ = handler.analyser.init();
        handler.analyser.handle_demo_bytes(bytes);
        Ok(Driver {
            handler,
            bytes,
            stream,
            pos,
            ended: false,
            incomplete: false,
            tables: Tables::default(),
            interests,
            keys: BaseKeys::default(),
            entities: Entities::default(),
            entity_buffers: Vec::new(),
            temp_buffers: Vec::new(),
            messages: Vec::new(),
            tail: (0, 0),
            entity_messages,
            temp_entity_messages,
        })
    }

    /// Parses and handles the next packet. False at the end of the demo.
    pub fn next_packet(&mut self) -> anyhow::Result<bool> {
        if self.ended {
            return Ok(false);
        }
        match self.bytes.get(self.pos) {
            Some(&packet_type @ (1 | 2)) => match self.parse_packet() {
                Ok(next) => {
                    self.handle_packet(packet_type == 1);
                    self.pos = next;
                }
                Err(Malformed) => {
                    // Release decoded tables before the fallback reads this packet again.
                    self.messages.clear();
                    // Not kept up to date while this module decodes the entities
                    self.handler.state_handler.entity_classes = self.entities.entity_classes().collect();
                    self.original_packet()?;
                }
            },
            _ => self.original_packet()?,
        }
        self.handler.analyser.update_message_filter();
        Ok(true)
    }

    pub fn finish(mut self, from_tick: u32) -> anyhow::Result<CheatAnalyser<'a>> {
        let analyser = &mut self.handler.analyser;
        if self.incomplete {
            analyser
                .parse_error
                .get_or_insert_with(|| "demo ends unexpectedly (truncated or still recording)".to_string());
        }
        analyser.finish()?;
        // Costs are learned per analysed tick, a partial analysis would skew them.
        if algorithm_costs::COST_LEARNING && from_tick == 0 {
            algorithm_costs::record(&analyser.measured_algorithm_costs(), analyser.tick.into());
        }
        Ok(self.handler.analyser)
    }

    fn u32_at(&self, offset: usize) -> u32 {
        let start = self.pos + offset;
        self.bytes
            .get(start..start + 4)
            .map_or(0, |bytes| u32::from_le_bytes(bytes.try_into().unwrap_or_default()))
    }

    /// Parses all messages of the signon or message packet at `pos` into `messages`.
    fn parse_packet(&mut self) -> Result<usize, Malformed> {
        self.messages.clear();
        let payload = self.pos + PAYLOAD_OFFSET;
        let packet_end = payload + self.u32_at(LENGTH_OFFSET) as usize;
        if packet_end > self.bytes.len() {
            return Err(Malformed);
        }
        let end = packet_end * 8;
        let mut bits = Bits::new(self.bytes, payload * 8);
        let (mut entity_buffer, mut temp_buffer) = (0, 0);
        // Messages for the original parser are read from a stream that ends with the packet
        let mut stream: Option<Stream<'d>> = None;
        let mut budget = PacketBudget::default();
        while end.saturating_sub(bits.pos) > 6 {
            if self.messages.len() >= PacketBudget::MAX_MESSAGES {
                return Err(Malformed);
            }
            let start = bits.pos;
            let message_type = bits.read(MESSAGE_TYPE_BITS);
            match message_type {
                NET_TICK if bits.pos + 64 <= end => {
                    let tick = ServerTick::from(bits.read(32));
                    let frame_time = bits.read(16) as u16;
                    let std_dev = bits.read(16) as u16;
                    self.messages.push(Parsed::NetTick(NetTickMessage { tick, frame_time, std_dev }));
                }
                PACKET_ENTITIES => {
                    if self.entity_buffers.len() == entity_buffer {
                        self.entity_buffers.push(EntityBuffer::default());
                    }
                    self.entities
                        .decode(&self.tables, &mut bits, end, &mut self.entity_buffers[entity_buffer])?;
                    let message = match self.entity_messages {
                        true => Some(self.original_message(&mut stream, payload, packet_end, start, &mut budget)?.0),
                        false => None,
                    };
                    self.messages.push(Parsed::Entities(entity_buffer, message));
                    entity_buffer += 1;
                }
                TEMP_ENTITIES if CheatAnalyser::does_handle(MessageType::TempEntities) => {
                    if self.temp_buffers.len() == temp_buffer {
                        self.temp_buffers.push(TempBuffer::default());
                    }
                    let protocol = self.handler.state_handler.protocol_version;
                    self.entities
                        .decode_temp(&self.tables, protocol, &mut bits, end, &mut self.temp_buffers[temp_buffer])?;
                    let message = match self.temp_entity_messages {
                        true => Some(self.original_message(&mut stream, payload, packet_end, start, &mut budget)?.0),
                        false => None,
                    };
                    self.messages.push(Parsed::TempEntities(temp_buffer, message));
                    temp_buffer += 1;
                }
                _ => {
                    let (message, next) = self.original_message(&mut stream, payload, packet_end, start, &mut budget)?;
                    if !matches!(message, Message::Empty) {
                        self.messages.push(Parsed::Other(message));
                    }
                    bits.pos = next;
                }
            }
        }
        if bits.pos > end {
            return Err(Malformed);
        }
        let tail_bits = (end - bits.pos) as u32;
        self.tail = (tail_bits as u8, bits.read(tail_bits) as u8);
        Ok(packet_end)
    }

    /// Parses the message at `start` (bits) with the original parser, or skips it when nobody
    /// handles it (`Message::Empty`). Returns the position after the message.
    fn original_message(
        &self,
        stream: &mut Option<Stream<'d>>,
        payload: usize,
        packet_end: usize,
        start: usize,
        budget: &mut PacketBudget,
    ) -> Result<(Message<'d>, usize), Malformed> {
        let first = payload * 8;
        let stream = match stream {
            Some(stream) => stream,
            None => {
                let mut demo = self.stream.clone();
                demo.set_pos(first).map_err(|_| Malformed)?;
                stream.insert(demo.read_bits((packet_end - payload) * 8).map_err(|_| Malformed)?)
            }
        };
        stream.set_pos(start - first).map_err(|_| Malformed)?;
        let message_type = MessageType::read(stream).map_err(|_| Malformed)?;
        let state = &self.handler.state_handler;
        let message = if state.should_parse_message(message_type) && message_type != MessageType::Empty {
            Message::from_type_bounded(message_type, stream, state, budget).map_err(|_| Malformed)?
        } else {
            Message::skip_type(message_type, stream, state).map_err(|_| Malformed)?;
            Message::Empty
        };
        Ok((message, first + stream.pos()))
    }

    /// Handles the parsed messages in the order of `CheatDemoHandler::handle_packet`.
    fn handle_packet(&mut self, signon: bool) {
        let tick = DemoTick::from(self.u32_at(1));
        self.handler.analyser.state.tick = tick;
        self.handler.analyser.tick = tick;

        let mut messages = std::mem::take(&mut self.messages);
        // String tables first, then entities, the other messages and the tick
        for message in &mut messages {
            if matches!(message, Parsed::Other(Message::CreateStringTable(_) | Message::UpdateStringTable(_))) {
                if let Parsed::Other(message) = std::mem::replace(message, Parsed::Other(Message::Empty)) {
                    self.string_table_message(message, tick);
                }
            }
        }
        for message in &mut messages {
            if let Parsed::Entities(buffer, message) = message {
                self.handle_entities(*buffer, message.take(), tick);
            }
        }
        for message in &mut messages {
            match message {
                Parsed::Other(Message::Empty) | Parsed::Entities(..) | Parsed::NetTick(_) => {}
                Parsed::Other(message) => {
                    let message = std::mem::replace(message, Message::Empty);
                    if let Message::GameEvent(event) = &message {
                        self.handler.analyser.state.guard_game_event(&event.event, u32::from(tick));
                    }
                    self.handler.handle_message(message, tick);
                }
                Parsed::TempEntities(buffer, message) => {
                    let frame = self.temp_buffers[*buffer].frame(&self.tables, &self.entities.arena);
                    self.handler.analyser.run_temp_entities(
                        &frame,
                        message.as_ref(),
                        &self.handler.state_handler,
                        tick,
                    );
                }
            }
        }
        for message in &messages {
            if let Parsed::NetTick(message) = message {
                self.handler.server_tick = message.tick;
                self.handler.analyser.fast_net_tick(message, &self.handler.state_handler, tick);
            }
        }
        messages.clear();
        self.messages = messages;

        self.handler.analyser.handle_packet_info(&PacketInfo {
            tick,
            signon,
            tail_bits: self.tail.0,
            tail_value: self.tail.1,
            client_view_angles: [
                f32::from_bits(self.u32_at(PITCH_OFFSET)),
                f32::from_bits(self.u32_at(YAW_OFFSET)),
            ],
            sequence_in: self.u32_at(SEQUENCE_IN_OFFSET),
            sequence_out: self.u32_at(SEQUENCE_OUT_OFFSET),
        });
    }

    fn string_table_message(&mut self, message: Message<'d>, tick: DemoTick) {
        let baselines = match message {
            Message::CreateStringTable(_) => {
                if CheatAnalyser::does_handle(MessageType::CreateStringTable) {
                    self.handler
                        .analyser
                        .handle_message(&message, tick, &self.handler.state_handler);
                }
                let Message::CreateStringTable(message) = message else {
                    return;
                };
                let baselines = message.table.name == BASELINE_TABLE;
                self.handler.handle_string_table(message.table);
                baselines
            }
            Message::UpdateStringTable(message) => {
                let table = self.handler.string_table_names.get(usize::from(message.table_id));
                let baselines = table.is_some_and(|name| name == BASELINE_TABLE);
                self.handler.handle_table_update(message.table_id, message.entries);
                baselines
            }
            _ => false,
        };
        if baselines {
            self.entities.forget_static_baselines();
        }
    }

    fn handle_entities(&mut self, index: usize, message: Option<Message<'d>>, tick: DemoTick) {
        let mut buffer = std::mem::take(&mut self.entity_buffers[index]);
        self.entities
            .merge_baselines(&self.tables, &self.handler.state_handler, &mut buffer);
        let frame = self.entities.frame(&self.tables, &buffer);
        let analyser = &mut self.handler.analyser;
        analyser.fast_entities(&mut self.keys, &frame);
        analyser.run_entities(&frame, message.as_ref(), &self.handler.state_handler, tick);
        if let Some(message) = message {
            self.handler.state_handler.handle_message(message, tick);
        }
        self.entities.apply(&buffer);
        self.entity_buffers[index] = buffer;
    }

    /// Parses the next packet with the original parser: everything that isn't a signon or message
    /// packet, and those when they don't decode.
    fn original_packet(&mut self) -> anyhow::Result<()> {
        let mut stream = self.stream.clone();
        let packet = stream
            .set_pos(self.pos * 8)
            .map_err(ParseError::from)
            .and_then(|_| Packet::parse(&mut stream, &self.handler.state_handler));
        let next = stream.pos() / 8;
        match packet {
            Ok(Packet::Message(packet)) => self.repeat_packet(packet, false),
            Ok(Packet::Signon(packet)) => self.repeat_packet(packet, true),
            Ok(packet) => {
                self.ended = matches!(packet, Packet::Stop(_));
                let tables = matches!(packet, Packet::DataTables(_));
                let strings = matches!(packet, Packet::StringTables(_));
                self.handler.handle_packet(packet)?;
                if tables {
                    let generation = self.tables.generation + 1;
                    self.tables = Tables::new(&self.handler.state_handler, &self.interests, generation);
                    self.entities.tables_changed(&self.tables);
                }
                if strings {
                    self.entities.forget_static_baselines();
                }
            }
            // The packet stream ends at the first error; what was read so far is still analysed.
            Err(ParseError::ReadError(BitError::NotEnoughData { .. })) => {
                self.ended = true;
                self.incomplete = true;
            }
            Err(error) => {
                dev_print!("ParseError: {}", error);
                self.ended = true;
                self.handler
                    .analyser
                    .parse_error
                    .get_or_insert_with(|| error.to_string());
            }
        }
        self.pos = next;
        Ok(())
    }

    /// Handles a packet only the original parser could decode.
    #[cold]
    fn repeat_packet(&mut self, packet: MessagePacket<'d>, signon: bool) {
        self.messages.clear();
        let (mut entity_buffer, mut temp_buffer) = (0, 0);
        for message in packet.messages {
            let parsed = match message {
                Message::NetTick(message) => Parsed::NetTick(message),
                Message::PacketEntities(message) => {
                    if self.entity_buffers.len() == entity_buffer {
                        self.entity_buffers.push(EntityBuffer::default());
                    }
                    self.entities
                        .convert(&self.tables, &message, &mut self.entity_buffers[entity_buffer]);
                    entity_buffer += 1;
                    Parsed::Entities(
                        entity_buffer - 1,
                        self.entity_messages.then_some(Message::PacketEntities(message)),
                    )
                }
                Message::TempEntities(message) => {
                    if self.temp_buffers.len() == temp_buffer {
                        self.temp_buffers.push(TempBuffer::default());
                    }
                    self.entities
                        .convert_temp(&self.tables, &message, &mut self.temp_buffers[temp_buffer]);
                    temp_buffer += 1;
                    Parsed::TempEntities(
                        temp_buffer - 1,
                        self.temp_entity_messages.then_some(Message::TempEntities(message)),
                    )
                }
                message => Parsed::Other(message),
            };
            self.messages.push(parsed);
        }
        self.tail = (packet.tail_bits, packet.tail_value);
        self.handle_packet(signon);
    }
}
