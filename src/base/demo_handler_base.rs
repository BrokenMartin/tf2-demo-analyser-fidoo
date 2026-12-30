// This file is a modified version of DemoHandler that leverages the tf_demo_parser crate where possible.
// https://github.com/demostf/parser/blob/master/src/demo/parser/mod.rs
// This version makes CheatDemoHandler::analyser public (that's literally it)

use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::packet::datatable::{ParseSendTable, ServerClass};
use tf_demo_parser::demo::packet::stringtable::{StringTable, StringTableEntry};
use tf_demo_parser::demo::packet::Packet;
use tf_demo_parser::demo::parser::handler::BorrowMessageHandler;
use tf_demo_parser::demo::parser::{MessageHandler, NullHandler};
use tf_demo_parser::{MessageType, ParserState, Result};

use crate::lib::algorithm::PacketInfo;

use tf_demo_parser::demo::data::{DemoTick, ServerTick};
use tf_demo_parser::demo::header::Header;
use std::borrow::Cow;

pub trait DemoHandlerAnalyser: MessageHandler {
    fn handle_user_cmd(&mut self, _packet: tf_demo_parser::demo::packet::usercmd::UserCmdPacket) -> Result<()> {
        Ok(())
    }
    fn handle_console_cmd(&mut self, _packet: tf_demo_parser::demo::packet::consolecmd::ConsoleCmdPacket) -> Result<()> {
        Ok(())
    }
    fn handle_packet_info(&mut self, _packet: &PacketInfo) {}
}

impl DemoHandlerAnalyser for NullHandler {}

#[derive(Clone)]
#[allow(dead_code)]
pub struct CheatDemoHandler<'a, T: DemoHandlerAnalyser> {
    pub server_tick: ServerTick,
    pub demo_tick: DemoTick,
    pub string_table_names: Vec<Cow<'a, str>>,
    pub analyser: T,
    pub state_handler: ParserState,
}

impl<'a> CheatDemoHandler<'a, NullHandler> {
    pub fn new() -> Self {
        Self::parse_all_with_analyser(NullHandler)
    }
}

impl<'a> Default for CheatDemoHandler<'a, NullHandler> {
    fn default() -> Self {
        CheatDemoHandler::new()
    }
}

impl<'a, T: DemoHandlerAnalyser> CheatDemoHandler<'a, T> {
    pub fn with_analyser(analyser: T) -> Self {
        let state_handler = ParserState::new(24, T::does_handle, false);

        CheatDemoHandler {
            server_tick: ServerTick::default(),
            demo_tick: DemoTick::default(),
            string_table_names: Vec::new(),
            analyser,
            state_handler,
        }
    }
    pub fn parse_all_with_analyser(analyser: T) -> Self {
        let state_handler = ParserState::new(24, T::does_handle, true);

        CheatDemoHandler {
            server_tick: ServerTick::default(),
            demo_tick: DemoTick::default(),
            string_table_names: Vec::new(),
            analyser,
            state_handler,
        }
    }

    pub fn handle_header(&mut self, header: &Header) {
        self.state_handler.protocol_version = header.protocol;
        self.analyser.handle_header(header);
    }

    pub fn handle_packet(&mut self, packet: Packet<'a>) -> Result<()> {
        let signon = matches!(packet, Packet::Signon(_));
        match packet {
            Packet::DataTables(packet) => {
                self.handle_data_table(packet.tables, packet.server_classes)?;
            }
            Packet::StringTables(packet) => {
                for table in packet.tables.into_iter() {
                    self.handle_string_table(table)
                }
            }
            Packet::Message(packet) | Packet::Signon(packet) => {
                self.analyser
                    .handle_packet_meta(packet.tick, &packet.meta, &self.state_handler);
                let mut net_ticks = Vec::new();
                let mut packet_entities = Vec::new();
                let mut other_messages = Vec::new();

                for message in packet.messages {
                    match message {
                        Message::CreateStringTable(message) => {
                            // Let algorithms inspect the raw table message before its entries are consumed.
                            let message = Message::CreateStringTable(message);
                            if T::does_handle(MessageType::CreateStringTable) {
                                self.analyser
                                    .handle_message(&message, packet.tick, &self.state_handler);
                            }
                            if let Message::CreateStringTable(message) = message {
                                self.handle_string_table(message.table);
                            }
                        }
                        Message::UpdateStringTable(message) => {
                            self.handle_table_update(message.table_id, message.entries);
                        }
                        Message::PacketEntities(msg) => {
                            packet_entities.push(msg);
                        }
                        Message::NetTick(message) => {
                            net_ticks.push(message);
                        }
                        message => {
                            other_messages.push(message);
                        }
                    }
                }

                for msg in packet_entities {
                    self.handle_message(Message::PacketEntities(msg), packet.tick);
                }

                for message in other_messages {
                    self.handle_message(message, packet.tick);
                }

                for message in net_ticks {
                    self.server_tick = message.tick;
                    self.handle_message(Message::NetTick(message), packet.tick);
                }

                self.analyser.handle_packet_info(&PacketInfo {
                    tick: packet.tick,
                    signon,
                    tail_bits: packet.tail_bits,
                    tail_value: packet.tail_value,
                    client_view_angles: [
                        packet.meta.view_angles[0].angles.x,
                        packet.meta.view_angles[0].angles.y,
                    ],
                    sequence_in: packet.meta.sequence_in,
                    sequence_out: packet.meta.sequence_out,
                });
            }
            Packet::UserCmd(packet) => {
                self.analyser.handle_user_cmd(packet)?;
            }
            Packet::ConsoleCmd(packet) => {
                self.analyser.handle_console_cmd(packet)?;
            }
            _ => {}
        };
        Ok(())
    }

    pub(crate) fn handle_string_table(&mut self, table: StringTable<'a>) {
        self.state_handler
            .handle_string_table_meta(table.get_table_meta());
        for (entry_index, entry) in table.entries.into_iter() {
            let entry_index = entry_index as usize;
            self.state_handler
                .handle_string_entry(&table.name, entry_index, &entry);
            self.analyser.handle_string_entry(
                &table.name,
                entry_index,
                &entry,
                &self.state_handler,
            );
        }

        self.string_table_names.push(table.name);
    }

    pub(crate) fn handle_table_update(&mut self, table_id: u8, entries: Vec<(u16, StringTableEntry<'a>)>) {
        if let Some(table_name) = self.string_table_names.get(table_id as usize) {
            for (index, entry) in entries {
                let index = index as usize;
                self.state_handler
                    .handle_string_entry(table_name, index, &entry);
                self.analyser
                    .handle_string_entry(table_name, index, &entry, &self.state_handler);
            }
        }
    }

    fn handle_data_table(
        &mut self,
        send_tables: Vec<ParseSendTable>,
        server_classes: Vec<ServerClass>,
    ) -> Result<()> {
        crate::util::datatable_validator::validate_send_tables(&send_tables, &server_classes)?;
        self.analyser
            .handle_data_tables(&send_tables, &server_classes, &self.state_handler);
        self.state_handler
            .handle_data_table(&send_tables, server_classes)
    }

    pub fn handle_message(&mut self, message: Message<'a>, tick: DemoTick) {
        let message_type = message.get_message_type();
        if T::does_handle(message_type) {
            self.analyser
                .handle_message(&message, tick, &self.state_handler);
        }
        self.state_handler.handle_message(message, tick);
    }

    #[allow(dead_code)]
    pub fn into_output(self) -> T::Output {
        self.analyser.into_output(&self.state_handler)
    }
    #[allow(dead_code)]
    pub fn get_parser_state(&self) -> &ParserState {
        &self.state_handler
    }
}

impl<T: DemoHandlerAnalyser + BorrowMessageHandler> CheatDemoHandler<'_, T> {
    #[allow(dead_code)]
    pub fn borrow_output(&self) -> &T::Output {
        self.analyser.borrow_output(&self.state_handler)
    }
}

#[cfg(test)]
mod resource_limits {
    use super::*;
    use crate::base::cheat_analyser_base::CheatAnalyser;
    use tf_demo_parser::demo::packet::{consolecmd::ConsoleCmdPacket, usercmd::UserCmdPacket};
    use tf_demo_parser::{Demo, Parse};

    #[test]
    fn table_limits_accumulate_across_messages_and_reset_per_packet() {
        use bitbuffer::{BitWriteStream, LittleEndian};
        use tf_demo_parser::demo::message::{PacketBudget, StringTableMeta, UpdateStringTableMessage};
        use tf_demo_parser::demo::parser::Encode;

        let mut state = ParserState::new(24, |_| false, false);
        state.string_tables.push(StringTableMeta { max_entries: 64, fixed_userdata_size: None });
        for (count, text_len, allowed, reason) in [
            (32, 4, 1024, "entry limit"),
            (1, 8190, 2048, "byte limit"),
        ] {
            let update = UpdateStringTableMessage {
                table_id: 0,
                entries: (0..count).map(|i| (i, StringTableEntry {
                    text: Some("a".repeat(text_len).into()),
                    extra_data: None,
                })).collect(),
            };
            let mut bytes = vec![];
            update.encode(&mut BitWriteStream::new(&mut bytes, LittleEndian), &state).unwrap();
            let demo = Demo::new(&bytes);
            let read = |budget: &mut PacketBudget| Message::from_type_bounded(
                MessageType::UpdateStringTable, &mut demo.get_stream(), &state, budget,
            );
            let mut budget = PacketBudget::default();
            for _ in 0..allowed {
                read(&mut budget).unwrap();
            }
            assert!(read(&mut budget).unwrap_err().to_string().contains(reason));
            read(&mut PacketBudget::default()).unwrap();
        }
    }

    #[test]
    fn command_queues_stop_before_dispatching_excess_commands() {
        let mut handler = CheatDemoHandler::with_analyser(CheatAnalyser::new(vec![]));
        let user = UserCmdPacket::parse(
            &mut Demo::new(&[0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0]).get_stream(),
            &handler.state_handler,
        ).unwrap();
        let console = ConsoleCmdPacket { tick: 1.into(), command: String::new() };
        for _ in 0..1024 {
            handler.handle_packet(Packet::UserCmd(user.clone())).unwrap();
        }
        for _ in 0..16_384 {
            handler.handle_packet(Packet::ConsoleCmd(console.clone())).unwrap();
        }
        assert!(handler.handle_packet(Packet::UserCmd(user)).is_err());
        assert!(handler.handle_packet(Packet::ConsoleCmd(console)).is_err());
        assert_eq!(handler.analyser.state.user_cmds.len(), 1024);
        assert_eq!(handler.analyser.state.console_cmds.len(), 16_384);
    }

    #[test]
    fn short_console_bursts_are_preserved_and_text_counts_towards_budget() {
        let mut analyser = CheatAnalyser::new(vec![]);
        let mut cmd = ConsoleCmdPacket { tick: 0.into(), command: "x".repeat(200) };
        for _ in 0..479 {
            analyser.handle_console_cmd(cmd.clone()).unwrap();
        }
        assert_eq!(analyser.state.console_cmds.len(), 479);
        cmd.command = "x".repeat(16_000);
        assert!((0..256).any(|_| analyser.handle_console_cmd(cmd.clone()).is_err()));
        analyser.state.console_cmds.clear();
        analyser.handle_console_cmd(cmd).unwrap();
    }

    #[test]
    #[ignore = "requires local reference and PoC demos"]
    fn combined_demo_stops_at_command_limit() {
        for (path, manipulated) in [
            ("reference_demos/autostrafe.dem", false),
            ("reference_demos/ml_bot_behavior/76561198791197210_76561199832405074_76561198791336946_76561198788881626_76561199888596259_76561198692069364_76561198791112727.dem", false),
            ("poc/analyser_fork_bomb_combined.dem", true),
        ] {
            let bytes = std::fs::read(path).unwrap();
            let result = crate::lib::algorithm::analyse_sequential(&Demo::new(&bytes), vec![]);
            if manipulated {
                let error = result.err().expect("expected a command limit");
                assert!(error.to_string().contains("Too many user commands"), "{error}");
            } else {
                assert_eq!(result.unwrap().parse_error, None);
            }
        }
    }
}
