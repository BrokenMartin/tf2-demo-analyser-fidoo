//! A player's loadout is only looked at again after one of their wearables, their class or their spawn
//! generation changed. In between only the tick counters of a violation go on.
use std::collections::{HashMap, HashSet};
use anyhow::Error;
use serde_json::json;
use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::gameevent_gen::GameEvent;
use tf_demo_parser::demo::message::packetentities::{EntityId, UpdateType};
use tf_demo_parser::demo::message::Message;
use tf_demo_parser::demo::parser::analyser::Class;
use tf_demo_parser::{MessageType, ParserState};

use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState};
use crate::fast::entities::MAX_ENTITIES;
use crate::fast::{ClassMap, Frame, PropCodes, PropInterest, PropPattern};
use crate::lib::algorithm::{CheatAlgorithm, Detection};
use crate::lib::parameters::{get_parameter_value, Parameter, Parameters};
use crate::util::schema_equip_regions::{
    check_cosmetic_conflict, get_cosmetic_info, is_action_item, is_dummy_or_invalid,
    is_weapon_wearable, CosmeticInfo,
};

const WEARABLE_PROPS: &[PropPattern] = &[
    PropPattern::Name("m_hOwnerEntity"),
    PropPattern::Name("m_hOwner"),
    PropPattern::Name("m_iItemDefinitionIndex"),
    PropPattern::Name("m_iAccountID"),
    PropPattern::Name("m_bDisguiseWearable"),
    PropPattern::Name("m_fEffects"),
];

fn is_wearable(class_name: &str) -> bool {
    class_name.contains("Wearable")
}

/// A wearable entity. One that isn't known has the default values: no owner.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct WearableEntityState {
    /// Entity index, 0 without an owner
    owner: u16,
    item_def_index: u16,
    account_id: u32,
    is_disguise: bool,
    nodraw: bool,
    spawn_generation: u32,
}

/// Cosmetics that a player wears in the current spawn generation, sorted by item.
#[derive(Debug, Clone, Default)]
struct Loadout {
    items: Vec<(u16, CosmeticInfo)>,
    has_conflict: bool,
    conflicting_regions: Vec<&'static str>,
    exceeds_limit: bool,
    is_preset_swap_candidate: bool,
}

#[derive(Debug, Clone, Default)]
struct PlayerGenerationState {
    generation: u32,
    current_class: Class,
    conflict_ticks: u32,
    post_reset_conflict_ticks: u32,
    witnessed_in_pvs_reset: bool,
    reported_loadouts: HashSet<Vec<u16>>,
    /// For the SteamID in `loadout_sid`, None after something changed
    loadout: Option<Loadout>,
    loadout_sid: u64,
}

struct Config {
    enabled: bool,
    min_persistence_ticks: u32,
    check_cosmetic_limit: bool,
    ignore_quickswitch: bool,
    valve_servers_only: bool,
    ignore_preset_swap: bool,
}

impl Config {
    fn new(params: &Parameters) -> Self {
        let flag = |name: &str| get_parameter_value::<bool>(params, name);
        Config {
            enabled: flag("enabled"),
            min_persistence_ticks: get_parameter_value::<i32>(params, "min_persistence_ticks").max(1) as u32,
            check_cosmetic_limit: flag("check_cosmetic_limit"),
            ignore_quickswitch: flag("ignore_quickswitch"),
            valve_servers_only: flag("valve_servers_only"),
            ignore_preset_swap: flag("ignore_preset_swap"),
        }
    }
}

pub struct InvalidEquipRegion {
    pub params: Parameters,
    config: Option<Config>,
    /// By entity index
    wearables: Box<[WearableEntityState]>,
    /// Highest entity index that was a wearable
    last_wearable: usize,
    /// By entity index, as far as used
    players: Vec<PlayerGenerationState>,
    pub server_name: String,
    /// The server name that `is_valve_server` belongs to
    checked_name: String,
    is_valve_server: bool,
    wearable_class: ClassMap<bool>,
    codes: PropCodes,
}

impl Default for InvalidEquipRegion {
    fn default() -> Self {
        Self::new()
    }
}

fn player_state(players: &mut Vec<PlayerGenerationState>, entity: usize) -> &mut PlayerGenerationState {
    if players.len() <= entity {
        players.resize_with(entity + 1, PlayerGenerationState::default);
    }
    &mut players[entity]
}

fn player_by_userid(state: &CheatAnalyserState, user_id: u16) -> Option<&Player> {
    state.players.iter().find(|p| p.info.as_ref().is_some_and(|info| u32::from(info.user_id) == u32::from(user_id)))
}

impl InvalidEquipRegion {
    pub fn new() -> Self {
        Self {
            params: HashMap::from([
                ("enabled".to_string(), Parameter::Bool(true)),
                ("min_persistence_ticks".to_string(), Parameter::Int(600)),
                ("check_cosmetic_limit".to_string(), Parameter::Bool(true)),
                ("ignore_quickswitch".to_string(), Parameter::Bool(true)),
                ("valve_servers_only".to_string(), Parameter::Bool(true)),
                ("ignore_preset_swap".to_string(), Parameter::Bool(true)),
            ]),
            config: None,
            wearables: vec![WearableEntityState::default(); MAX_ENTITIES].into_boxed_slice(),
            last_wearable: 0,
            players: Vec::new(),
            server_name: String::new(),
            checked_name: String::new(),
            is_valve_server: false,
            wearable_class: ClassMap::default(),
            codes: PropCodes::default(),
        }
    }

    #[inline]
    fn config(&mut self) -> &Config {
        self.config.get_or_insert_with(|| Config::new(&self.params))
    }

    #[inline]
    fn on_valve_server(&mut self) -> bool {
        if self.checked_name != self.server_name {
            self.checked_name.clone_from(&self.server_name);
            self.is_valve_server = self.server_name.contains("Valve Matchmaking Server");
        }
        self.is_valve_server
    }

    /// The name of the server is known and it's one that isn't checked. The name never changes later.
    #[inline]
    fn skips_server(&mut self) -> bool {
        !self.server_name.is_empty() && self.config().valve_servers_only && !self.on_valve_server()
    }

    fn advance_generation(&mut self, player_ent: EntityId, in_pvs_reset: bool) {
        let p = player_state(&mut self.players, usize::from(player_ent));
        p.generation += 1;
        p.conflict_ticks = 0;
        p.post_reset_conflict_ticks = 0;
        p.witnessed_in_pvs_reset = in_pvs_reset;
        p.loadout = None;
    }

    fn set_wearable(&mut self, entity: usize, new: WearableEntityState) {
        let Some(wearable) = self.wearables.get_mut(entity) else { return };
        if *wearable == new {
            return;
        }
        for owner in [wearable.owner, new.owner] {
            if let Some(p) = self.players.get_mut(usize::from(owner)) {
                p.loadout = None;
            }
        }
        *wearable = new;
        self.last_wearable = self.last_wearable.max(entity);
    }

    /// Collects the active cosmetic wearables of a player for the given spawn generation.
    fn loadout(wearables: &[WearableEntityState], config: &Config, entity: usize, generation: u32, sid: u64) -> Loadout {
        let player_account_id = (sid & 0xFFFFFFFF) as u32;
        let mut items: Vec<(u16, CosmeticInfo)> = Vec::new();
        for w in wearables {
            if usize::from(w.owner) == entity
                && w.spawn_generation == generation
                && !w.nodraw
                && !w.is_disguise
                && (w.account_id == 0 || w.account_id == player_account_id)
                && !is_dummy_or_invalid(w.item_def_index)
                && !is_weapon_wearable(w.item_def_index)
                && !is_action_item(w.item_def_index)
                && !items.iter().any(|(id, _)| *id == w.item_def_index)
            {
                if let Some(info) = get_cosmetic_info(w.item_def_index) {
                    items.push((w.item_def_index, info));
                }
            }
        }
        items.sort_by_key(|(id, _)| *id);

        // Check pairwise region conflicts
        let mut has_conflict = false;
        let mut conflicting_regions: Vec<&'static str> = Vec::new();
        for (i, (_, info_a)) in items.iter().enumerate() {
            for (_, info_b) in &items[i + 1..] {
                if let Some(conflicts) = check_cosmetic_conflict(info_a, info_b, config.ignore_quickswitch) {
                    has_conflict = true;
                    conflicting_regions.extend(conflicts);
                }
            }
        }
        conflicting_regions.sort_unstable();
        conflicting_regions.dedup();

        let hat_cosmetics_count = items.iter().filter(|(_, info)| info.regions.iter().any(|r| *r == "hat")).count();
        let is_preset_swap_candidate =
            has_conflict && items.len() <= 3 && conflicting_regions == ["hat"] && hat_cosmetics_count == 2;
        Loadout {
            exceeds_limit: config.check_cosmetic_limit && items.len() > 3,
            items,
            has_conflict,
            conflicting_regions,
            is_preset_swap_candidate,
        }
    }

    fn check_players(&mut self, state: &CheatAnalyserState, tick: u32) -> Vec<Detection> {
        let is_valve_server = self.on_valve_server();
        let Self { config, params, wearables, last_wearable, players, server_name, .. } = self;
        let config = config.get_or_insert_with(|| Config::new(params));
        if config.valve_servers_only && !is_valve_server {
            return Vec::new();
        }
        let mut detections = Vec::new();
        for (player, fast) in state.fast_players() {
            if player.state != PlayerState::Alive || fast.is_bot || fast.sid == 0 {
                continue;
            }
            let entity = usize::from(player.entity);
            let p_state = player_state(players, entity);

            // If player changed class, advance generation to invalidate previous class wearables
            if p_state.current_class != player.class {
                if p_state.current_class != Class::Other {
                    p_state.generation += 1;
                    p_state.conflict_ticks = 0;
                    p_state.post_reset_conflict_ticks = 0;
                    p_state.witnessed_in_pvs_reset = player.in_pvs;
                    p_state.loadout = None;
                }
                p_state.current_class = player.class;
            }
            if p_state.loadout_sid != fast.sid {
                p_state.loadout_sid = fast.sid;
                p_state.loadout = None;
            }
            let generation = p_state.generation;
            let loadout = p_state
                .loadout
                .get_or_insert_with(|| Self::loadout(&wearables[..=*last_wearable], config, entity, generation, fast.sid));

            if !loadout.has_conflict && !loadout.exceeds_limit {
                p_state.conflict_ticks = 0;
                if player.in_pvs {
                    p_state.post_reset_conflict_ticks = 0;
                    p_state.witnessed_in_pvs_reset = false;
                }
                continue;
            }

            p_state.conflict_ticks += 1;
            if player.in_pvs && p_state.witnessed_in_pvs_reset {
                p_state.post_reset_conflict_ticks += 1;
            }
            let preset_swap = config.ignore_preset_swap && loadout.is_preset_swap_candidate;
            let can_flag = if preset_swap {
                p_state.witnessed_in_pvs_reset && p_state.post_reset_conflict_ticks >= config.min_persistence_ticks
            } else {
                p_state.conflict_ticks >= config.min_persistence_ticks
            };
            if !can_flag {
                continue;
            }
            let loadout_key: Vec<u16> = loadout.items.iter().map(|(id, _)| *id).collect();
            if !p_state.reported_loadouts.insert(loadout_key) {
                continue;
            }

            let duration_ticks = if preset_swap { p_state.post_reset_conflict_ticks } else { p_state.conflict_ticks };
            let violation_type = if loadout.has_conflict && loadout.exceeds_limit {
                "equip_region_conflict_and_excess_cosmetics"
            } else if loadout.has_conflict {
                "equip_region_conflict"
            } else {
                "excess_cosmetic_count"
            };
            let items_data: Vec<_> = loadout
                .items
                .iter()
                .map(|(id, info)| {
                    json!({
                        "id": id,
                        "name": info.name,
                        "regions": info.regions,
                        "region_mask": format!("0x{:X}", info.region_mask),
                    })
                })
                .collect();
            detections.push(Detection {
                tick,
                algorithm: "fidoo/invalid_equip_region".to_string(),
                player: fast.sid,
                data: json!({
                    "class": player.class_name(),
                    "violation_type": violation_type,
                    "conflicting_regions": loadout.conflicting_regions,
                    "total_cosmetics": loadout.items.len(),
                    "cosmetics": items_data,
                    "duration_ticks": duration_ticks,
                    "valve_server": is_valve_server,
                    "server_name": server_name.clone(),
                }),
            });
        }
        detections
    }
}

impl<'a> CheatAlgorithm<'a> for InvalidEquipRegion {
    fn algorithm_name(&self) -> &str {
        "fidoo/invalid_equip_region"
    }

    // Never hidden by the global sliding window: 100% accuracy, a single detection is proof
    fn excluded_from_sliding_window(&self) -> bool {
        true
    }

    fn tooltip(&self) -> &'static str {
        "Detects impossible cosmetic loadouts with conflicting equip regions."
    }

    fn params(&mut self) -> Option<&mut Parameters> {
        self.config = None;
        Some(&mut self.params)
    }

    // Tracks wearable entities from their creation.
    fn needs_whole_demo(&self) -> bool {
        true
    }

    fn handled_messages(&self) -> Result<Vec<MessageType>, bool> {
        Ok(vec![
            MessageType::PacketEntities,
            MessageType::NetTick,
            MessageType::GameEvent,
            MessageType::ServerInfo,
            MessageType::SetConVar,
        ])
    }

    fn fast_props(&self) -> Option<Vec<PropInterest>> {
        Some(vec![PropInterest { class: is_wearable, props: WEARABLE_PROPS }])
    }

    fn on_entities(&mut self, frame: &Frame, _: &CheatAnalyserState, _: DemoTick) -> Result<Vec<Detection>, Error> {
        if !self.config().enabled || self.skips_server() {
            return Ok(Vec::new());
        }
        for &removed in frame.removed {
            self.set_wearable(removed as usize, WearableEntityState::default());
        }
        self.codes.sync(frame.tables, WEARABLE_PROPS);
        self.wearable_class.sync(frame.tables, is_wearable);
        for entity in frame.entities {
            let index = entity.index as usize;
            if entity.update == UpdateType::Delete {
                self.set_wearable(index, WearableEntityState::default());
                continue;
            }
            if !self.wearable_class.get(entity.class) {
                continue;
            }
            let mut owner_ent = None;
            let mut item_def = None;
            let Some(&known) = self.wearables.get(index) else { continue };
            let mut w = known;
            for prop in frame.props(entity) {
                let code = self.codes.get(prop);
                if code == 0 {
                    continue;
                }
                let Some(val) = prop.value.int() else { continue };
                match code {
                    // 0x7FF is no owner
                    1 | 2 => owner_ent = Some((val as u32 & 0x7FF) as u16).map(|ent| if ent == 0x7FF { 0 } else { ent }),
                    3 => item_def = Some(val as u16),
                    4 => w.account_id = val as u32,
                    5 => w.is_disguise = val > 0,
                    _ => w.nodraw = (val & 32) != 0, // EF_NODRAW
                }
            }
            match owner_ent {
                None => {}
                Some(0) => w.owner = 0,
                Some(owner) => {
                    let entering = entity.update == UpdateType::Enter;
                    // A PVS re-enter of an entity we already track with the same owner and
                    // item is the same (possibly stale) wearable resent after the player was
                    // out of PVS, not a freshly equipped one: keep its original generation so
                    // leftovers from a previous class/loadout are not revived.
                    let is_pvs_reenter = entering && owner == w.owner && item_def == Some(w.item_def_index);
                    if owner != w.owner || (entering && !is_pvs_reenter) {
                        w.owner = owner;
                        w.spawn_generation = player_state(&mut self.players, usize::from(owner)).generation;
                    }
                }
            }
            if let Some(def) = item_def {
                w.item_def_index = def;
            }
            self.set_wearable(index, w);
        }
        Ok(Vec::new())
    }

    fn on_message(
        &mut self,
        message: &Message,
        state: &CheatAnalyserState,
        _: &ParserState,
        tick: DemoTick,
    ) -> Result<Vec<Detection>, Error> {
        crate::fast::expect_frames(message);
        if !self.config().enabled {
            return Ok(vec![]);
        }
        match message {
            Message::ServerInfo(si) => {
                if self.server_name.is_empty() {
                    self.server_name = si.server_name.trim().to_string();
                }
            }
            Message::SetConVar(cvar) => {
                for cv in &cvar.vars {
                    if cv.key == "hostname" && self.server_name.is_empty() {
                        self.server_name = cv.value.trim().to_string();
                    }
                }
            }
            Message::GameEvent(event_msg) => match &event_msg.event {
                GameEvent::RoundStart(_) | GameEvent::TeamPlayRoundStart(_) => {
                    self.wearables.fill(WearableEntityState::default());
                    self.players.clear();
                }
                GameEvent::PlayerDeath(death) => {
                    if let Some(player) = player_by_userid(state, death.user_id) {
                        self.advance_generation(player.entity, false);
                    }
                }
                GameEvent::PlayerSpawn(spawn) => {
                    if let Some(player) = player_by_userid(state, spawn.user_id) {
                        self.advance_generation(player.entity, player.in_pvs);
                    }
                }
                GameEvent::PostInventoryApplication(inv) => {
                    if let Some(player) = player_by_userid(state, inv.user_id) {
                        let p = player_state(&mut self.players, usize::from(player.entity));
                        p.conflict_ticks = 0;
                        p.post_reset_conflict_ticks = 0;
                        p.witnessed_in_pvs_reset = player.in_pvs;
                    }
                }
                _ => {}
            },
            Message::NetTick(_) => return Ok(self.check_players(state, u32::from(tick))),
            _ => {}
        }
        Ok(vec![])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::cheat_analyser_base::Player;
    use tf_demo_parser::demo::message::NetTickMessage;

    #[test]
    fn test_valve_servers_only_filter_enabled_community() {
        let mut algo = InvalidEquipRegion::new();
        algo.server_name = "UGC.TF | Trade #11 | FREE ITEMS!".to_string();
        algo.params.insert("valve_servers_only".to_string(), Parameter::Bool(true));

        let state = CheatAnalyserState::default();
        let pstate = ParserState::new(24, |_| false, false);
        let msg = Message::NetTick(NetTickMessage {
            tick: 100.into(),
            frame_time: 15,
            std_dev: 0,
        });

        let res = algo.on_message(&msg, &state, &pstate, DemoTick::from(100)).unwrap();
        assert!(res.is_empty(), "Community server should be skipped when valve_servers_only is true");
    }

    #[test]
    fn test_valve_servers_only_filter_disabled_community() {
        let mut algo = InvalidEquipRegion::new();
        algo.server_name = "UGC.TF | Trade #11 | FREE ITEMS!".to_string();
        algo.params.insert("valve_servers_only".to_string(), Parameter::Bool(false));
        algo.params.insert("min_persistence_ticks".to_string(), Parameter::Int(1));
        algo.params.insert("ignore_preset_swap".to_string(), Parameter::Bool(false));

        let player_ent = EntityId::from(10u32);
        let mut state = CheatAnalyserState::default();
        let mut p = Player::default();
        p.entity = player_ent;
        p.state = PlayerState::Alive;
        p.class = Class::Heavy;
        let mut uinfo = tf_demo_parser::demo::data::UserInfo::default();
        uinfo.player_info.steam_id = "[U:1:1]".to_string();
        p.info = Some(uinfo.into());
        state.players.push(p);
        state.refresh_fast();

        algo.set_wearable(101, WearableEntityState {
            owner: u32::from(player_ent) as u16,
            item_def_index: 378, // Team Captain (hat)
            account_id: 1,
            is_disguise: false,
            nodraw: false,
            spawn_generation: 0,
        });
        algo.set_wearable(102, WearableEntityState {
            owner: u32::from(player_ent) as u16,
            item_def_index: 538, // Killer Exclusive (hat)
            account_id: 1,
            is_disguise: false,
            nodraw: false,
            spawn_generation: 0,
        });

        let pstate = ParserState::new(24, |_| false, false);
        let msg = Message::NetTick(NetTickMessage {
            tick: 1.into(),
            frame_time: 15,
            std_dev: 0,
        });

        let res = algo.on_message(&msg, &state, &pstate, DemoTick::from(1)).unwrap();
        assert_eq!(res.len(), 1, "Community server should flag when valve_servers_only is false");
        assert_eq!(res[0].data["valve_server"], false);
        assert_eq!(res[0].data["server_name"], "UGC.TF | Trade #11 | FREE ITEMS!");
    }

    #[test]
    fn test_valve_servers_only_valve_server() {
        let mut algo = InvalidEquipRegion::new();
        algo.server_name = "Valve Matchmaking Server (Stockholm srcds2015-sto1 #69)".to_string();
        algo.params.insert("valve_servers_only".to_string(), Parameter::Bool(true));
        algo.params.insert("min_persistence_ticks".to_string(), Parameter::Int(1));
        algo.params.insert("ignore_preset_swap".to_string(), Parameter::Bool(false));

        let player_ent = EntityId::from(10u32);
        let mut state = CheatAnalyserState::default();
        let mut p = Player::default();
        p.entity = player_ent;
        p.state = PlayerState::Alive;
        p.class = Class::Heavy;
        let mut uinfo = tf_demo_parser::demo::data::UserInfo::default();
        uinfo.player_info.steam_id = "[U:1:1]".to_string();
        p.info = Some(uinfo.into());
        state.players.push(p);
        state.refresh_fast();

        algo.set_wearable(101, WearableEntityState {
            owner: u32::from(player_ent) as u16,
            item_def_index: 378, // Team Captain (hat)
            account_id: 1,
            is_disguise: false,
            nodraw: false,
            spawn_generation: 0,
        });
        algo.set_wearable(102, WearableEntityState {
            owner: u32::from(player_ent) as u16,
            item_def_index: 538, // Killer Exclusive (hat)
            account_id: 1,
            is_disguise: false,
            nodraw: false,
            spawn_generation: 0,
        });

        let pstate = ParserState::new(24, |_| false, false);
        let msg = Message::NetTick(NetTickMessage {
            tick: 1.into(),
            frame_time: 15,
            std_dev: 0,
        });

        let res = algo.on_message(&msg, &state, &pstate, DemoTick::from(1)).unwrap();
        assert_eq!(res.len(), 1, "Valve server should flag when valve_servers_only is true");
        assert_eq!(res[0].data["valve_server"], true);
        assert_eq!(res[0].data["server_name"], "Valve Matchmaking Server (Stockholm srcds2015-sto1 #69)");
    }

    #[test]
    fn test_account_id_filtering() {
        let mut algo = InvalidEquipRegion::new();
        algo.server_name = "Valve Matchmaking Server (test)".to_string();
        algo.params.insert("min_persistence_ticks".to_string(), Parameter::Int(1));

        let player_ent = EntityId::from(13u32);
        let steam_id64 = 76561199232172054u64; // account_id = 1271906326
        let player_account_id = (steam_id64 & 0xFFFFFFFF) as u32;

        let mut state = CheatAnalyserState::default();
        let mut p = Player::default();
        p.entity = player_ent;
        p.state = PlayerState::Alive;
        p.class = Class::Pyro;
        let mut uinfo = tf_demo_parser::demo::data::UserInfo::default();
        uinfo.player_info.steam_id = "[U:1:1271906326]".to_string();
        p.info = Some(uinfo.into());
        state.players.push(p);
        state.refresh_fast();

        // Wearable 1: owned by player, def 940 (Ghostly Gibus, hat)
        algo.set_wearable(101, WearableEntityState {
            owner: u32::from(player_ent) as u16,
            item_def_index: 940,
            account_id: player_account_id,
            is_disguise: false,
            nodraw: false,
            spawn_generation: 0,
        });

        // Wearable 2: orphaned entity with different account_id (e.g. 345727541 from disconnected player), def 471 (hat)
        algo.set_wearable(102, WearableEntityState {
            owner: u32::from(player_ent) as u16,
            item_def_index: 471,
            account_id: 345727541, // Mismatch!
            is_disguise: false,
            nodraw: false,
            spawn_generation: 0,
        });

        let pstate = ParserState::new(24, |_| false, false);
        let msg = Message::NetTick(NetTickMessage {
            tick: 1.into(),
            frame_time: 15,
            std_dev: 0,
        });

        let res = algo.on_message(&msg, &state, &pstate, DemoTick::from(1)).unwrap();
        assert!(res.is_empty(), "Orphaned wearable with mismatching account_id must be ignored and not cause conflict");
    }
}

