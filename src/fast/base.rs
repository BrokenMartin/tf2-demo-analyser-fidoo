//! The entity handling of `CheatAnalyser` for the fast parser: the same state updates as
//! `handle_entity` and friends in `cheat_analyser_base.rs`, driven by decoded frames.

use tf_demo_parser::demo::data::DemoTick;
use tf_demo_parser::demo::message::packetentities::{EntityId, UpdateType};
use tf_demo_parser::demo::message::{Message, NetTickMessage};
use tf_demo_parser::demo::sendprop::SendPropIdentifier;
use tf_demo_parser::{MessageType, ParserState};
use web_time::Instant;

use super::entities::{Entity, Frame, TempFrame};
use super::props::Prop;
use super::tables::{KeyInfo, Tables};
use crate::base::cheat_analyser_base::{
    decode_simtick, mask_contains, Building, BuildingClass, CheatAnalyser, Class, ClassKind, EntityHandler, PlayerState,
    ResourceField, Team, UserId, WeaponEntity, World,
};
use crate::lib::algorithm::Detection;
use crate::lib::algorithm_costs;
use crate::util::helpers::handle_to_entid;

/// What a prop of a CTFPlayer means for the base analyser. `Named` ones are matched by name in
/// any table and keep the old value when the type is wrong, the others reset it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum PlayerProp {
    #[default]
    None,
    ActiveWeapon,
    Cond,
    CondEx,
    CondEx2,
    CondEx3,
    InvisChangeCompleteTime,
    Flags,
    NamedYaw,
    NamedPitch,
    Yaw,
    Pitch,
    Health,
    MaxHealth,
    LifeState,
    OriginXY,
    OriginZ,
    SimulationTime,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum BuildingProp {
    #[default]
    None,
    Origin,
    Team,
    Angle,
    Sapped,
    Building,
    Level,
    Builder,
    MaxHealth,
    Health,
    Placing,
    Carried,
    SentryAngle,
    SentryMini,
    SentryControlled,
    SentryTarget,
    SentryShells,
    SentryRockets,
    TeleporterRechargeTime,
    TeleporterRechargeDuration,
    TeleporterTimesUsed,
    TeleporterOtherEnd,
    TeleporterYawToExit,
    TeleporterIsEntrance,
    DispenserMetal,
    DispenserHealing,
}

const fn id(table: &str, prop: &str) -> SendPropIdentifier {
    SendPropIdentifier::new(table, prop)
}

const WORLD_MINS: SendPropIdentifier = id("DT_WORLD", "m_WorldMins");
const WORLD_MAXS: SendPropIdentifier = id("DT_WORLD", "m_WorldMaxs");

const PLAYER_IDS: [(SendPropIdentifier, PlayerProp); 12] = [
    (id("DT_BasePlayer", "m_iHealth"), PlayerProp::Health),
    (id("DT_BasePlayer", "m_iMaxHealth"), PlayerProp::MaxHealth),
    (id("DT_BasePlayer", "m_lifeState"), PlayerProp::LifeState),
    (id("DT_TFLocalPlayerExclusive", "m_vecOrigin"), PlayerProp::OriginXY),
    (id("DT_TFNonLocalPlayerExclusive", "m_vecOrigin"), PlayerProp::OriginXY),
    (id("DT_TFLocalPlayerExclusive", "m_vecOrigin[2]"), PlayerProp::OriginZ),
    (id("DT_TFNonLocalPlayerExclusive", "m_vecOrigin[2]"), PlayerProp::OriginZ),
    (id("DT_TFLocalPlayerExclusive", "m_angEyeAngles[1]"), PlayerProp::Yaw),
    (id("DT_TFNonLocalPlayerExclusive", "m_angEyeAngles[1]"), PlayerProp::Yaw),
    (id("DT_TFLocalPlayerExclusive", "m_angEyeAngles[0]"), PlayerProp::Pitch),
    (id("DT_TFNonLocalPlayerExclusive", "m_angEyeAngles[0]"), PlayerProp::Pitch),
    (id("DT_BaseEntity", "m_flSimulationTime"), PlayerProp::SimulationTime),
];

const BUILDING_IDS: [(SendPropIdentifier, BuildingProp); 25] = [
    (id("DT_BaseEntity", "m_vecOrigin"), BuildingProp::Origin),
    (id("DT_BaseEntity", "m_iTeamNum"), BuildingProp::Team),
    (id("DT_BaseEntity", "m_angRotation"), BuildingProp::Angle),
    (id("DT_BaseObject", "m_bHasSapper"), BuildingProp::Sapped),
    (id("DT_BaseObject", "m_bBuilding"), BuildingProp::Building),
    (id("DT_BaseObject", "m_iUpgradeLevel"), BuildingProp::Level),
    (id("DT_BaseObject", "m_hBuilder"), BuildingProp::Builder),
    (id("DT_BaseObject", "m_iMaxHealth"), BuildingProp::MaxHealth),
    (id("DT_BaseObject", "m_iHealth"), BuildingProp::Health),
    (id("DT_BaseObject", "m_bPlacing"), BuildingProp::Placing),
    (id("DT_BaseObject", "m_bCarried"), BuildingProp::Carried),
    (id("DT_TFNonLocalPlayerExclusive", "m_angEyeAngles[1]"), BuildingProp::SentryAngle),
    (id("DT_BaseObject", "m_bMiniBuilding"), BuildingProp::SentryMini),
    (id("DT_ObjectSentrygun", "m_bPlayerControlled"), BuildingProp::SentryControlled),
    (id("DT_ObjectSentrygun", "m_hAutoAimTarget"), BuildingProp::SentryTarget),
    (id("DT_ObjectSentrygun", "m_iAmmoShells"), BuildingProp::SentryShells),
    (id("DT_ObjectSentrygun", "m_iAmmoRockets"), BuildingProp::SentryRockets),
    (id("DT_ObjectTeleporter", "m_flRechargeTime"), BuildingProp::TeleporterRechargeTime),
    (id("DT_ObjectTeleporter", "m_flCurrentRechargeDuration"), BuildingProp::TeleporterRechargeDuration),
    (id("DT_ObjectTeleporter", "m_iTimesUsed"), BuildingProp::TeleporterTimesUsed),
    (id("DT_ObjectTeleporter", "m_bMatchBuilding"), BuildingProp::TeleporterOtherEnd),
    (id("DT_ObjectTeleporter", "m_flYawToExit"), BuildingProp::TeleporterYawToExit),
    (id("DT_BaseObject", "m_iObjectMode"), BuildingProp::TeleporterIsEntrance),
    (id("DT_ObjectDispenser", "m_iAmmoMetal"), BuildingProp::DispenserMetal),
    (id("DT_ObjectDispenser", "healing_array"), BuildingProp::DispenserHealing),
];

fn player_prop(info: &KeyInfo) -> PlayerProp {
    if let Some((_, prop)) = PLAYER_IDS.iter().find(|(identifier, _)| *identifier == info.identifier) {
        return *prop;
    }
    match info.names.map_or("", |(_, prop)| prop) {
        "m_hActiveWeapon" => PlayerProp::ActiveWeapon,
        "m_nPlayerCond" | "_condition_bits" => PlayerProp::Cond,
        "m_nPlayerCondEx" => PlayerProp::CondEx,
        "m_nPlayerCondEx2" => PlayerProp::CondEx2,
        "m_nPlayerCondEx3" => PlayerProp::CondEx3,
        "m_flInvisChangeCompleteTime" => PlayerProp::InvisChangeCompleteTime,
        "m_fFlags" => PlayerProp::Flags,
        "m_angEyeAngles[1]" => PlayerProp::NamedYaw,
        "m_angEyeAngles[0]" => PlayerProp::NamedPitch,
        _ => PlayerProp::None,
    }
}

fn building_prop(info: &KeyInfo) -> BuildingProp {
    BUILDING_IDS
        .iter()
        .find(|(identifier, _)| *identifier == info.identifier)
        .map_or(BuildingProp::None, |(_, prop)| *prop)
}

/// CTFPlayerResource arrays: the table is the array, the prop name the player's entity index.
fn resource_prop(info: &KeyInfo) -> Option<(u32, ResourceField)> {
    let (table, prop) = info.names?;
    let player: u32 = prop.parse().ok()?;
    Some((player, ResourceField::new(table)))
}

fn is_item_definition(info: &KeyInfo) -> bool {
    info.names.is_some_and(|(_, prop)| prop == "m_iItemDefinitionIndex")
}

impl ClassKind {
    /// Whether the base analyser itself reads this prop of the class.
    pub(super) fn base_reads(&self, info: &KeyInfo) -> bool {
        is_item_definition(info)
            || match self.handler {
                EntityHandler::None => false,
                EntityHandler::Player => player_prop(info) != PlayerProp::None,
                EntityHandler::PlayerResource => resource_prop(info).is_some(),
                EntityHandler::World => info.identifier == WORLD_MINS || info.identifier == WORLD_MAXS,
                EntityHandler::Sentry | EntityHandler::Dispenser | EntityHandler::Teleporter => {
                    building_prop(info) != BuildingProp::None
                }
            }
    }
}

/// Meaning of every key (`Prop::key`) for the base analyser.
#[derive(Default)]
pub struct BaseKeys {
    generation: u32,
    item_definition: Vec<bool>,
    player: Vec<PlayerProp>,
    building: Vec<BuildingProp>,
    resource: Vec<Option<(u32, ResourceField)>>,
}

impl BaseKeys {
    fn sync(&mut self, tables: &Tables) {
        if self.generation == tables.generation {
            return;
        }
        self.generation = tables.generation;
        self.item_definition = tables.keys.iter().map(is_item_definition).collect();
        self.player = tables.keys.iter().map(player_prop).collect();
        self.building = tables.keys.iter().map(building_prop).collect();
        self.resource = tables.keys.iter().map(resource_prop).collect();
    }
}

fn int(prop: &Prop) -> i64 {
    prop.value.int().unwrap_or_default()
}

fn float(prop: &Prop) -> f32 {
    prop.value.float().unwrap_or_default()
}

impl CheatAnalyser<'_> {
    /// Base part of a `svc_PacketEntities` message. The caller then runs the algorithms.
    pub(super) fn fast_entities(&mut self, keys: &mut BaseKeys, frame: &Frame) {
        keys.sync(frame.tables);
        for &removed in frame.removed {
            self.fast_remove(EntityId::from(removed));
        }
        for entity in frame.entities {
            match entity.update {
                UpdateType::Delete => self.fast_remove(entity.id()),
                UpdateType::Leave => {
                    if let Some(index) = self.state.fast.player_index(entity.id()) {
                        self.state.players[index].in_pvs = false;
                    }
                }
                UpdateType::Enter | UpdateType::Preserve => self.fast_update(keys, frame, entity),
            }
        }
        self.state.update_fast_players();
    }

    fn fast_remove(&mut self, entity: EntityId) {
        if let Some(index) = self.state.fast.player_index(entity) {
            self.state.players[index].in_pvs = false;
        }
        if self.state.fast.weapon_removed(entity) {
            self.state.weapons.remove(&entity);
        }
        if !self.state.buildings.is_empty() {
            self.state.remove_building(entity);
        }
    }

    fn fast_update(&mut self, keys: &BaseKeys, frame: &Frame, entity: &Entity) {
        let Some(class) = frame.tables.classes.get(usize::from(entity.class)) else {
            return;
        };
        let props = frame.props(entity);
        let entity_id = entity.id();

        let mut item_def = None;
        for prop in props {
            if keys.item_definition[usize::from(prop.key)] {
                if let Some(value) = prop.value.int() {
                    item_def = Some(value as u16);
                }
            }
        }
        if (item_def.is_some() || class.kind.is_weapon)
            && self.state.fast.weapon_updated(entity_id, entity.class, item_def)
        {
            let entry: &mut WeaponEntity = self.state.weapons.entry(entity_id).or_default();
            entry.entity = entity_id;
            if entry.class_name != class.name {
                entry.class_name = class.name.clone();
            }
            if item_def.is_some() {
                entry.item_def_index = item_def;
            }
        }

        match class.kind.handler {
            EntityHandler::None => {}
            EntityHandler::Player => self.fast_player(keys, entity, props),
            EntityHandler::PlayerResource => self.fast_player_resource(keys, props),
            EntityHandler::World => self.fast_world(props),
            EntityHandler::Sentry => self.fast_building(keys, frame, entity_id, props, BuildingClass::Sentry),
            EntityHandler::Dispenser => self.fast_building(keys, frame, entity_id, props, BuildingClass::Dispenser),
            EntityHandler::Teleporter => self.fast_building(keys, frame, entity_id, props, BuildingClass::Teleporter),
        }
    }

    fn fast_player(&mut self, keys: &BaseKeys, entity: &Entity, props: &[Prop]) {
        self.state.get_or_create_player(entity.id());
        let Some(index) = self.state.fast.player_index(entity.id()) else {
            return;
        };
        let player = &mut self.state.players[index];
        player.in_pvs = entity.in_pvs;
        let mut simtime_received = false;
        for prop in props {
            let value = prop.value;
            match keys.player[usize::from(prop.key)] {
                PlayerProp::None => {}
                PlayerProp::OriginXY => {
                    let xy = value.vector_xy().unwrap_or_default();
                    player.position.x = xy.x;
                    player.position.y = xy.y;
                }
                PlayerProp::OriginZ => player.position.z = float(prop),
                PlayerProp::Yaw => player.view_angle = float(prop),
                PlayerProp::Pitch => player.pitch_angle = float(prop),
                PlayerProp::SimulationTime => {
                    player.simtime = int(prop) as u16;
                    simtime_received = true;
                }
                PlayerProp::Health => player.health = int(prop) as u16,
                PlayerProp::MaxHealth => player.max_health = int(prop) as u16,
                PlayerProp::LifeState => player.state = PlayerState::new(int(prop)),
                PlayerProp::ActiveWeapon => {
                    if let Some(value) = value.int() {
                        let weapon = handle_to_entid(value as u32);
                        player.active_weapon = (weapon != 0x7FF && weapon != 0).then_some(weapon);
                    }
                }
                PlayerProp::Cond => player.cond = value.int().map_or(player.cond, |v| v as u32),
                PlayerProp::CondEx => player.cond_ex = value.int().map_or(player.cond_ex, |v| v as u32),
                PlayerProp::CondEx2 => player.cond_ex2 = value.int().map_or(player.cond_ex2, |v| v as u32),
                PlayerProp::CondEx3 => player.cond_ex3 = value.int().map_or(player.cond_ex3, |v| v as u32),
                PlayerProp::Flags => player.flags = value.int().map_or(player.flags, |v| v as u32),
                PlayerProp::InvisChangeCompleteTime => {
                    player.invis_change_complete_time = value.float().unwrap_or(player.invis_change_complete_time);
                }
                PlayerProp::NamedYaw => player.view_angle = value.float().unwrap_or(player.view_angle),
                PlayerProp::NamedPitch => player.pitch_angle = value.float().unwrap_or(player.pitch_angle),
            }
        }
        if simtime_received {
            self.state.fast.simtime_received.push(index as u16);
        }
    }

    fn fast_player_resource(&mut self, keys: &BaseKeys, props: &[Prop]) {
        for prop in props {
            let Some((player_id, field)) = keys.resource[usize::from(prop.key)] else {
                continue;
            };
            let entity_id = EntityId::from(player_id);
            match field {
                ResourceField::UserId => {
                    match int(prop) as u16 {
                        0 => self.state.resource_user_ids.remove(&entity_id),
                        user_id => self.state.resource_user_ids.insert(entity_id, user_id),
                    };
                    continue;
                }
                ResourceField::AccountId => {
                    match int(prop) as u32 {
                        0 => self.state.resource_account_ids.remove(&entity_id),
                        account_id => self.state.resource_account_ids.insert(entity_id, account_id),
                    };
                    continue;
                }
                _ => {}
            }
            let Some(index) = self.state.fast.player_index(entity_id) else {
                continue;
            };
            let player = &mut self.state.players[index];
            let user_id = player.info.as_ref().map(|info| info.user_id);
            match field {
                ResourceField::Team => player.team = Team::new(int(prop)),
                ResourceField::MaxHealth => player.max_health = int(prop) as u16,
                ResourceField::Class => player.class = Class::new(int(prop)),
                ResourceField::Charge => player.charge = int(prop) as u8,
                ResourceField::Ping => player.ping = int(prop) as u16,
                ResourceField::UserId | ResourceField::AccountId | ResourceField::Other => {}
            }
            if let Some(user_id) = user_id {
                if self.state.fast.userid(entity_id) != Some(user_id) {
                    self.state.set_entid_to_userid(entity_id, user_id);
                }
            }
        }
    }

    fn fast_world(&mut self, props: &[Prop]) {
        let find = |identifier| props.iter().find(|prop| prop.identifier == identifier).and_then(|prop| prop.value.vector());
        if let (Some(boundary_min), Some(boundary_max)) = (find(WORLD_MINS), find(WORLD_MAXS)) {
            self.state.world = Some(World { boundary_min, boundary_max });
        }
    }

    fn fast_building(&mut self, keys: &BaseKeys, frame: &Frame, entity_id: EntityId, props: &[Prop], class: BuildingClass) {
        // An entity index can still belong to a building of another class. Like in the original
        // handlers, only the common props are applied then.
        let same_class = |building: &Building| {
            matches!(
                (building, &class),
                (Building::Sentry(_), BuildingClass::Sentry)
                    | (Building::Dispenser(_), BuildingClass::Dispenser)
                    | (Building::Teleporter(_), BuildingClass::Teleporter)
            )
        };
        if !self.state.buildings.contains_key(&entity_id) {
            let new_class = match class {
                BuildingClass::Sentry => BuildingClass::Sentry,
                BuildingClass::Dispenser => BuildingClass::Dispenser,
                BuildingClass::Teleporter => BuildingClass::Teleporter,
            };
            self.state.get_or_create_building(entity_id, new_class);
        }
        let Some(building) = self.state.buildings.get_mut(&entity_id) else {
            return;
        };
        let same_class = same_class(building);
        let kinds = || props.iter().map(|prop| (keys.building[usize::from(prop.key)], prop));
        macro_rules! common {
            ($building:expr) => {
                for (kind, prop) in kinds() {
                    match kind {
                        BuildingProp::Origin => $building.position = prop.value.vector().unwrap_or_default(),
                        BuildingProp::Team => $building.team = Team::new(int(prop)),
                        BuildingProp::Angle => $building.angle = float(prop),
                        BuildingProp::Sapped => $building.sapped = int(prop) > 0,
                        BuildingProp::Building => $building.building = int(prop) > 0,
                        BuildingProp::Placing => $building.placing = int(prop) > 0,
                        BuildingProp::Carried => $building.carried = int(prop) > 0,
                        BuildingProp::Level => $building.level = int(prop) as u8,
                        BuildingProp::Builder => $building.builder = UserId::from(int(prop) as u16),
                        BuildingProp::MaxHealth => $building.max_health = int(prop) as u16,
                        BuildingProp::Health => $building.health = int(prop) as u16,
                        _ => {}
                    }
                }
                if !same_class {
                    return;
                }
            };
        }
        // The class-specific props come second: a sentry's eye yaw replaces `m_angRotation`
        match building {
            Building::Sentry(sentry) => {
                common!(sentry);
                for (kind, prop) in kinds() {
                    match kind {
                        BuildingProp::SentryAngle => sentry.angle = float(prop),
                        BuildingProp::SentryMini => sentry.is_mini = int(prop) > 0,
                        BuildingProp::SentryControlled => sentry.player_controlled = int(prop) > 0,
                        BuildingProp::SentryTarget => sentry.auto_aim_target = UserId::from(int(prop) as u16),
                        BuildingProp::SentryShells => sentry.shells = int(prop) as u16,
                        BuildingProp::SentryRockets => sentry.rockets = int(prop) as u16,
                        _ => {}
                    }
                }
            }
            Building::Dispenser(dispenser) => {
                common!(dispenser);
                for (kind, prop) in kinds() {
                    match kind {
                        BuildingProp::DispenserMetal => dispenser.metal = int(prop) as u16,
                        BuildingProp::DispenserHealing => {
                            dispenser.healing = frame
                                .array(prop)
                                .iter()
                                .map(|value| UserId::from(i64::try_from(value).unwrap_or_default() as u16))
                                .collect();
                        }
                        _ => {}
                    }
                }
            }
            Building::Teleporter(teleporter) => {
                common!(teleporter);
                for (kind, prop) in kinds() {
                    match kind {
                        BuildingProp::TeleporterRechargeTime => teleporter.recharge_time = float(prop),
                        BuildingProp::TeleporterRechargeDuration => teleporter.recharge_duration = float(prop),
                        BuildingProp::TeleporterTimesUsed => teleporter.times_used = int(prop) as u16,
                        BuildingProp::TeleporterOtherEnd => teleporter.other_end = EntityId::from(int(prop) as u32),
                        BuildingProp::TeleporterYawToExit => teleporter.yaw_to_exit = float(prop),
                        BuildingProp::TeleporterIsEntrance => teleporter.is_entrance = int(prop) == 0,
                        _ => {}
                    }
                }
            }
        }
    }

    /// Runs the algorithms on a `svc_PacketEntities` message. Algorithms that aren't rewritten get
    /// `message`, the same message from the original parser.
    pub(super) fn run_entities(&mut self, frame: &Frame, message: Option<&Message>, parser_state: &ParserState, tick: DemoTick) {
        self.run_algorithms(MessageType::PacketEntities, |analyser, index| {
            if analyser.fast_native[index] {
                analyser.algorithms[index].on_entities(frame, &analyser.state, tick)
            } else if let Some(message) = message {
                analyser.algorithms[index].on_message(message, &analyser.state, parser_state, tick)
            } else {
                Ok(Vec::new())
            }
        });
    }

    /// The same for `svc_TempEntities`.
    pub(super) fn run_temp_entities(&mut self, frame: &TempFrame, message: Option<&Message>, parser_state: &ParserState, tick: DemoTick) {
        self.state.guard_temp_entities(frame, u32::from(tick));
        self.run_algorithms(MessageType::TempEntities, |analyser, index| {
            if analyser.fast_native[index] {
                analyser.algorithms[index].on_temp_entities(frame, &analyser.state, tick)
            } else if let Some(message) = message {
                analyser.algorithms[index].on_message(message, &analyser.state, parser_state, tick)
            } else {
                Ok(Vec::new())
            }
        });
    }

    /// The `NetTick` message: the game state of this packet is complete.
    pub(super) fn fast_net_tick(&mut self, message: &NetTickMessage, parser_state: &ParserState, tick: DemoTick) {
        self.state.server_tick = u32::from(message.tick);
        self.decode_simtimes();
        self.state.update_fast_players();
        self.state.guard_tick();
        self.check_progress();
        self.update_running();
        for index in 0..self.algorithms.len() {
            if !self.in_signon && !self.running[index] {
                continue;
            }
            let start = self.cost_sampling.then(Instant::now);
            if let Ok(detections) = self.algorithms[index].on_tick(&self.state, parser_state) {
                self.record(detections);
            }
            if let Some(start) = start {
                self.algorithm_sampled_nanos[index] += start.elapsed().as_nanos() as u64;
            }
        }
        self.state.user_cmds.clear();
        self.state.console_cmds.clear();
        if algorithm_costs::COST_LEARNING {
            self.cost_sample_ticks = self.cost_sample_ticks.wrapping_add(1);
            self.cost_sampling = self.cost_sample_ticks % algorithm_costs::SAMPLE_INTERVAL == 0;
        }
        if self.algorithm_message_masks.iter().any(|&mask| mask_contains(mask, MessageType::NetTick)) {
            let message = Message::NetTick(message.clone());
            self.run_algorithms(MessageType::NetTick, |analyser, index| {
                analyser.algorithms[index].on_message(&message, &analyser.state, parser_state, tick)
            });
        }
    }

    fn decode_simtimes(&mut self) {
        for index in 0..self.state.fast.simtime_received.len() {
            let index = usize::from(self.state.fast.simtime_received[index]);
            let Some(player) = self.state.players.get(index) else {
                continue;
            };
            let sim_tick = decode_simtick(self.state.server_tick, player);
            let entity = player.entity;
            self.state.fast.set_sim_tick(index, sim_tick);
            if self.state.fast.original_maps {
                self.state.sim_ticks.insert(entity, sim_tick);
            }
        }
        self.state.fast.simtime_received.clear();
    }

    /// Calls `f` for every algorithm that gets this message type now (see `handle_message`).
    fn run_algorithms(
        &mut self,
        message_type: MessageType,
        mut f: impl FnMut(&mut Self, usize) -> Result<Vec<Detection>, anyhow::Error>,
    ) {
        self.update_running();
        for index in 0..self.algorithms.len() {
            if (!self.in_signon && !self.running[index])
                || !mask_contains(self.algorithm_message_masks[index], message_type)
            {
                continue;
            }
            let start = self.cost_sampling.then(Instant::now);
            if let Ok(detections) = f(self, index) {
                self.record(detections);
            }
            if let Some(start) = start {
                self.algorithm_sampled_nanos[index] += start.elapsed().as_nanos() as u64;
            }
        }
    }

    #[inline]
    fn record(&mut self, detections: Vec<Detection>) {
        if !detections.is_empty() {
            self.detections.extend(detections);
        }
    }
}
