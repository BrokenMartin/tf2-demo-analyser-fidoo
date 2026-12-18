//! Per-player data computed once per tick for all algorithms (`CheatAnalyserState::fast`).

use steamid_ng::SteamID;
use tf_demo_parser::demo::gamevent::GameEvent;
use tf_demo_parser::demo::message::packetentities::EntityId;
use tf_demo_parser::demo::sendprop::SendPropIdentifier;
use tf_demo_parser::demo::vector::Vector;

use super::entities::{TempFrame, MAX_ENTITIES};
use super::math::UnitVectors;
use super::tables::PropPattern;
use crate::base::cheat_analyser_base::{CheatAnalyserState, Player, PlayerState, UserId};
use crate::util::helpers::{handle_to_entid, FxHashMap};

/// `FastPlayer::pid` of players without a valid SteamID (bots, SourceTV, no userinfo yet).
pub const NO_PID: u16 = u16::MAX;
const NONE: u16 = u16::MAX;
const NO_USER: u32 = u32::MAX;

/// Extra data of a player, at the same index as in `CheatAnalyserState::players`.
#[derive(Debug, Clone)]
pub struct FastPlayer {
    /// Small number of the SteamID (0, 1, 2, ...), for `Vec`s instead of maps keyed by SteamID.
    /// It belongs to the SteamID, not to the entity: a player who reconnects keeps it.
    pub pid: u16,
    /// `SteamID::from_steam3(&info.steam_id)` as u64, 0 when that fails or there is no `info`
    pub sid: u64,
    /// `info.steam_id == "BOT"`
    pub is_bot: bool,
    /// Index of `CheatAnalyserState::get_player_weapon(player)` in `FastState::weapon_names`
    pub weapon: u16,
    /// `helpers::angles_to_unit_vec(view_angle, pitch_angle)`
    pub eye: (f32, f32, f32),
    sim_tick: Option<i64>,
    eye_source: (u32, u32),
    weapon_source: (u32, u32, u8),
}

impl Default for FastPlayer {
    fn default() -> Self {
        FastPlayer {
            pid: NO_PID,
            sid: 0,
            is_bot: false,
            weapon: 0,
            eye: (0.0, 0.0, 0.0),
            sim_tick: None,
            eye_source: (u32::MAX, u32::MAX),
            weapon_source: (u32::MAX, u32::MAX, u8::MAX),
        }
    }
}

/// A weapon or wearable entity (`CheatAnalyserState::weapons`).
#[derive(Debug, Clone, Copy)]
pub struct FastWeapon {
    pub present: bool,
    /// Server class id, see `Tables::class_name`
    pub class: u16,
    pub item_def_index: Option<u16>,
    version: u32,
}

/// The state of `JankGuard`, kept once for all algorithms. Updated before the algorithms get the
/// tick or message, like an algorithm that calls its own `JankGuard` first.
#[derive(Debug, Clone, Default)]
pub struct Guard {
    players: Vec<GuardPlayer>, // by pid
    seen: Vec<u16>,
    previous: Vec<u16>,
}

#[derive(Debug, Clone, Copy, Default)]
struct GuardPlayer {
    last_spawn: u32,
    last_teleport: u32,
    last_fire: u32,
    position: Option<Vector>,
    next_position: Option<Vector>,
}

impl Guard {
    #[inline(always)]
    fn get(&self, pid: u16) -> GuardPlayer {
        self.players.get(usize::from(pid)).copied().unwrap_or_default()
    }

    /// Ticks since the player spawned or touched a resupply cabinet (`JankGuard::spawned`)
    #[inline]
    pub fn spawned(&self, pid: u16, tick: u32) -> u32 {
        tick.saturating_sub(self.get(pid).last_spawn)
    }

    /// Ticks since the player teleported (`JankGuard::teleported`)
    #[inline]
    pub fn teleported(&self, pid: u16, tick: u32) -> u32 {
        tick.saturating_sub(self.get(pid).last_teleport)
    }

    /// Ticks since the player's last shot (`JankGuard::fired`). Needs `MessageType::TempEntities`
    /// in `handled_messages`.
    #[inline]
    pub fn fired(&self, pid: u16, tick: u32) -> u32 {
        tick.saturating_sub(self.get(pid).last_fire)
    }

    fn entry(&mut self, pid: u16) -> &mut GuardPlayer {
        let index = usize::from(pid);
        if self.players.len() <= index {
            self.players.resize(index + 1, GuardPlayer::default());
        }
        &mut self.players[index]
    }
}

/// See the module documentation. All tables are indexed by entity index unless noted.
#[derive(Clone)]
pub struct FastState {
    /// Same order as `CheatAnalyserState::players`
    pub players: Vec<FastPlayer>,
    /// SteamID64 of every pid
    pub sids: Vec<u64>,
    /// Weapon names by `FastPlayer::weapon`; 0 is "unknown"
    pub weapon_names: Vec<String>,
    pub guard: Guard,
    pid_of_sid: FxHashMap<u64, u16>,
    player_of_entity: Box<[u16]>,
    userid_of_entity: Box<[u32]>,
    pid_of_userid: FxHashMap<u16, u16>,
    weapons: Box<[FastWeapon]>,
    weapon_name_ids: FxHashMap<String, u16>,
    weapon_version: u32,
    pub(crate) simtime_received: Vec<u16>,
    /// Some algorithm has no `fast_props`: keep the maps only those use up to date.
    pub(crate) original_maps: bool,
    unit_vectors: UnitVectors,
}

impl Default for FastState {
    fn default() -> Self {
        let no_weapon = FastWeapon {
            present: false,
            class: NONE,
            item_def_index: None,
            version: 0,
        };
        FastState {
            players: Vec::new(),
            sids: Vec::new(),
            weapon_names: vec!["unknown".to_string()],
            guard: Guard::default(),
            pid_of_sid: FxHashMap::default(),
            player_of_entity: vec![NONE; MAX_ENTITIES].into_boxed_slice(),
            userid_of_entity: vec![NO_USER; MAX_ENTITIES].into_boxed_slice(),
            pid_of_userid: FxHashMap::default(),
            weapons: vec![no_weapon; MAX_ENTITIES].into_boxed_slice(),
            weapon_name_ids: std::iter::once(("unknown".to_string(), 0)).collect(),
            weapon_version: 0,
            simtime_received: Vec::new(),
            original_maps: true,
            unit_vectors: UnitVectors::default(),
        }
    }
}

impl std::fmt::Debug for FastState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastState").finish_non_exhaustive()
    }
}

/// Derived from the other fields of `CheatAnalyserState`, so it never makes two states different.
impl PartialEq for FastState {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl FastState {
    /// Index of the player with this entity in `CheatAnalyserState::players`.
    #[inline(always)]
    pub fn player_index(&self, entity: EntityId) -> Option<usize> {
        match self.player_of_entity.get(usize::from(entity)) {
            Some(&index) if index != NONE => Some(usize::from(index)),
            _ => None,
        }
    }

    /// The pid of a SteamID, or `NO_PID` for one that wasn't seen.
    #[inline]
    pub fn pid(&self, sid: u64) -> u16 {
        self.pid_of_sid.get(&sid).copied().unwrap_or(NO_PID)
    }

    /// The pid of `get_id64_from_userid(userid)`, e.g. of a player in a game event.
    #[inline]
    pub fn pid_of_userid(&self, userid: u16) -> Option<u16> {
        self.pid_of_userid.get(&userid).copied()
    }

    /// The pid of `get_id64_from_userid(get_userid_from_entid(entity))`.
    #[inline]
    pub fn pid_of_entity(&self, entity: EntityId) -> Option<u16> {
        let userid = self.userid_of_entity.get(usize::from(entity)).copied().filter(|&id| id != NO_USER)?;
        self.pid_of_userid(userid as u16)
    }

    /// The SteamID64 of a pid.
    #[inline]
    pub fn sid(&self, pid: u16) -> u64 {
        self.sids.get(usize::from(pid)).copied().unwrap_or(0)
    }

    /// `get_id64_from_userid(get_userid_from_entid(entity))`
    #[inline]
    pub fn sid_of_entity(&self, entity: EntityId) -> Option<u64> {
        self.pid_of_entity(entity).map(|pid| self.sid(pid))
    }

    /// The weapon entity, if `CheatAnalyserState::weapons` has it.
    #[inline]
    pub fn weapon(&self, entity: EntityId) -> Option<&FastWeapon> {
        self.weapons.get(usize::from(entity)).filter(|weapon| weapon.present)
    }

    pub(crate) fn intern_sid(&mut self, sid: u64) -> u16 {
        if let Some(&pid) = self.pid_of_sid.get(&sid) {
            return pid;
        }
        let pid = self.sids.len() as u16;
        self.sids.push(sid);
        self.pid_of_sid.insert(sid, pid);
        pid
    }

    pub(crate) fn player_added(&mut self, entity: EntityId, index: usize) {
        if self.players.len() <= index {
            self.players.resize(index + 1, FastPlayer::default());
        }
        if let Some(slot) = self.player_of_entity.get_mut(usize::from(entity)) {
            *slot = index as u16;
        }
    }

    pub(crate) fn info_changed(&mut self, index: usize, steam_id: &str) {
        let sid = SteamID::from_steam3(steam_id).ok().map(u64::from);
        let pid = sid.map_or(NO_PID, |sid| self.intern_sid(sid));
        if let Some(player) = self.players.get_mut(index) {
            player.pid = pid;
            player.sid = sid.unwrap_or(0);
            player.is_bot = steam_id == "BOT";
        }
    }

    pub(crate) fn userid_changed(&mut self, entity: EntityId, userid: UserId) {
        if let Some(slot) = self.userid_of_entity.get_mut(usize::from(entity)) {
            *slot = u32::from(userid);
        }
    }

    #[inline]
    pub(crate) fn userid(&self, entity: EntityId) -> Option<UserId> {
        self.userid_of_entity
            .get(usize::from(entity))
            .copied()
            .filter(|&id| id != NO_USER)
            .map(UserId::from)
    }

    pub(crate) fn sid_changed(&mut self, userid: UserId, sid: u64) {
        let pid = self.intern_sid(sid);
        self.pid_of_userid.insert(u16::from(userid), pid);
    }

    /// Notes the weapon data of an entity; false when it already had exactly this data.
    #[inline]
    pub(crate) fn weapon_updated(&mut self, entity: EntityId, class: u16, item_def_index: Option<u16>) -> bool {
        let Some(weapon) = self.weapons.get_mut(usize::from(entity)) else {
            return true;
        };
        if weapon.present && weapon.class == class && (item_def_index.is_none() || weapon.item_def_index == item_def_index) {
            return false;
        }
        if !weapon.present {
            weapon.item_def_index = None;
        }
        self.weapon_version += 1;
        weapon.present = true;
        weapon.class = class;
        weapon.item_def_index = item_def_index.or(weapon.item_def_index);
        weapon.version = self.weapon_version;
        true
    }

    /// False when the entity wasn't a weapon.
    #[inline]
    pub(crate) fn weapon_removed(&mut self, entity: EntityId) -> bool {
        match self.weapons.get_mut(usize::from(entity)) {
            Some(weapon) if weapon.present => {
                self.weapon_version += 1;
                weapon.present = false;
                weapon.version = self.weapon_version;
                true
            }
            Some(_) => false,
            None => true,
        }
    }

    #[inline]
    pub(crate) fn sim_tick_of(&self, entity: EntityId) -> Option<i64> {
        self.player_index(entity).and_then(|index| self.players.get(index)?.sim_tick)
    }

    #[inline]
    pub(crate) fn set_sim_tick(&mut self, index: usize, sim_tick: i64) {
        if let Some(player) = self.players.get_mut(index) {
            player.sim_tick = Some(sim_tick);
        }
    }

    fn weapon_name_id(&mut self, name: String) -> u16 {
        if let Some(&id) = self.weapon_name_ids.get(&name) {
            return id;
        }
        let id = self.weapon_names.len() as u16;
        self.weapon_names.push(name.clone());
        self.weapon_name_ids.insert(name, id);
        id
    }
}

/// A value per weapon name that is computed once, e.g. "is a sniper rifle", instead of comparing
/// strings every tick.
#[derive(Debug, Clone)]
pub struct WeaponMap<T> {
    values: Vec<T>,
}

impl<T> Default for WeaponMap<T> {
    fn default() -> Self {
        WeaponMap { values: Vec::new() }
    }
}

impl<T: Copy> WeaponMap<T> {
    /// `f(name)` of a `FastPlayer::weapon`.
    #[inline]
    pub fn get(&mut self, state: &CheatAnalyserState, weapon: u16, f: impl Fn(&str) -> T) -> T {
        let index = usize::from(weapon);
        while self.values.len() <= index {
            let name = state.fast.weapon_names.get(self.values.len()).map_or("unknown", |name| name.as_str());
            self.values.push(f(name));
        }
        self.values[index]
    }
}

/// Data of an algorithm per player, by `FastPlayer::pid`. Replaces maps keyed by SteamID.
#[derive(Debug, Clone)]
pub struct PerPlayer<T> {
    items: Vec<T>,
}

impl<T> Default for PerPlayer<T> {
    fn default() -> Self {
        PerPlayer { items: Vec::new() }
    }
}

impl<T: Default> PerPlayer<T> {
    #[inline(always)]
    pub fn get(&self, pid: u16) -> Option<&T> {
        self.items.get(usize::from(pid))
    }

    /// The data of a player, created when needed. Don't call it with `NO_PID`.
    #[inline]
    pub fn entry(&mut self, pid: u16) -> &mut T {
        debug_assert_ne!(pid, NO_PID);
        let index = usize::from(pid);
        if self.items.len() <= index {
            self.items.resize_with(index + 1, T::default);
        }
        &mut self.items[index]
    }

    /// All players up to the highest pid used, in pid order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (u16, &mut T)> {
        self.items.iter_mut().enumerate().map(|(pid, item)| (pid as u16, item))
    }

    pub fn iter(&self) -> impl Iterator<Item = (u16, &T)> {
        self.items.iter().enumerate().map(|(pid, item)| (pid as u16, item))
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }
}

/// Props of the temp entities that show who fired.
pub(super) const FIRE_PLAYER_PROPS: &[PropPattern] = &[PropPattern::Id(BULLETS_PLAYER), PropPattern::Id(ANIM_PLAYER)];
const BULLETS_PLAYER: SendPropIdentifier = SendPropIdentifier::new("DT_TEFireBullets", "m_iPlayer");
const ANIM_PLAYER: SendPropIdentifier = SendPropIdentifier::new("DT_TEPlayerAnimEvent", "m_hPlayer");

pub(super) fn is_fire_event(class_name: &str) -> bool {
    matches!(class_name, "CTEFireBullets" | "CTEPlayerAnimEvent")
}

impl CheatAnalyserState {
    /// The players with their extra data.
    #[inline]
    pub fn fast_players(&self) -> impl Iterator<Item = (&Player, &FastPlayer)> {
        self.players.iter().zip(&self.fast.players)
    }

    /// Name of the player's active weapon, `get_player_weapon` without building a String.
    #[inline]
    pub fn weapon_name(&self, player: &FastPlayer) -> &str {
        self.fast.weapon_names.get(usize::from(player.weapon)).map_or("unknown", |name| name.as_str())
    }

    /// `sim_tick(player)` for a player of `fast_players`.
    #[inline(always)]
    pub fn fast_sim_tick(&self, player: &Player, fast: &FastPlayer) -> i64 {
        match fast.sim_tick {
            Some(sim_tick) => sim_tick,
            None => self.sim_tick(player),
        }
    }

    /// Updates the data derived from the players and weapons. Called after entity updates.
    pub(crate) fn update_fast_players(&mut self) {
        for (index, player) in self.players.iter().enumerate() {
            let Some(fast) = self.fast.players.get(index) else {
                break;
            };
            let eye_source = (player.view_angle.to_bits(), player.pitch_angle.to_bits());
            let weapon_entity = player.active_weapon.map_or(u32::MAX, u32::from);
            let version = self.fast.weapons.get(weapon_entity as usize).map_or(0, |weapon| weapon.version);
            let weapon_source = (weapon_entity, version, player.class as u8);
            if fast.eye_source != eye_source {
                let eye = self.fast.unit_vectors.get(player.view_angle, player.pitch_angle);
                let fast = &mut self.fast.players[index];
                fast.eye_source = eye_source;
                fast.eye = eye;
            }
            if self.fast.players[index].weapon_source != weapon_source {
                let name = self.get_player_weapon(player);
                let id = self.fast.weapon_name_id(name);
                let fast = &mut self.fast.players[index];
                fast.weapon_source = weapon_source;
                fast.weapon = id;
            }
        }
    }

    /// Rebuilds `fast` from the public fields. For unit tests that fill the state by hand; the
    /// parser keeps it up to date itself. Call it after every change of the state.
    pub fn refresh_fast(&mut self) {
        let players = self.players.len();
        self.fast.players.resize(players, FastPlayer::default());
        for index in 0..players {
            let entity = self.players[index].entity;
            let steam_id = self.players[index].info.as_ref().map(|info| info.steam_id.clone());
            self.fast.player_added(entity, index);
            self.fast.info_changed(index, steam_id.as_deref().unwrap_or(""));
            self.fast.players[index].sim_tick = self.sim_ticks.get(&entity).copied();
            self.fast.players[index].weapon_source = (u32::MAX, u32::MAX, u8::MAX);
        }
        for (entity, userid) in &self.entid_to_userid {
            self.fast.userid_changed(*entity, *userid);
        }
        for (userid, sid) in &self.userid_to_id64 {
            self.fast.sid_changed(*userid, *sid);
        }
        for index in 0..MAX_ENTITIES {
            let entity = EntityId::from(index);
            match self.weapons.get(&entity) {
                Some(weapon) => {
                    self.fast.weapon_updated(entity, NONE, weapon.item_def_index);
                }
                None => {
                    self.fast.weapon_removed(entity);
                }
            }
        }
        self.update_fast_players();
    }

    /// `JankGuard::on_tick`
    pub(crate) fn guard_tick(&mut self) {
        let tick = u32::from(self.tick);
        let FastState { players, guard, .. } = &mut self.fast;
        guard.seen.clear();
        for (player, fast) in self.players.iter().zip(players.iter()) {
            if !player.in_pvs || player.state != PlayerState::Alive || fast.pid == NO_PID {
                continue;
            }
            let entry = guard.entry(fast.pid);
            if entry.position.is_some_and(|previous| {
                let diff = previous - player.position;
                diff.x.powi(2) + diff.y.powi(2) + diff.z.powi(2) > TELEPORT_DIST.powi(2)
            }) {
                entry.last_teleport = tick;
            }
            entry.next_position = Some(player.position);
            guard.seen.push(fast.pid);
        }
        for index in 0..guard.previous.len() {
            let pid = guard.previous[index];
            guard.entry(pid).position = None;
        }
        for index in 0..guard.seen.len() {
            let pid = guard.seen[index];
            let entry = guard.entry(pid);
            entry.position = entry.next_position;
        }
        std::mem::swap(&mut guard.previous, &mut guard.seen);
    }

    /// `JankGuard::on_message` for game events
    pub(crate) fn guard_game_event(&mut self, event: &GameEvent, tick: u32) {
        let (userid, spawned) = match event {
            GameEvent::PlayerSpawn(spawn) => (spawn.user_id, true),
            GameEvent::PostInventoryApplication(application) => (application.user_id, true),
            GameEvent::PlayerTeleported(teleport) => (teleport.user_id, false),
            _ => return,
        };
        if let Some(pid) = self.fast.pid_of_userid(userid) {
            let entry = self.fast.guard.entry(pid);
            if spawned {
                entry.last_spawn = tick;
            } else {
                entry.last_teleport = tick;
            }
        }
    }

    /// `JankGuard::on_message` for temp entities
    pub(crate) fn guard_temp_entities(&mut self, frame: &TempFrame, tick: u32) {
        for event in frame.events {
            if !is_fire_event(frame.class_name(event)) {
                continue;
            }
            let player = frame
                .props(event)
                .iter()
                .find(|prop| prop.identifier == BULLETS_PLAYER || prop.identifier == ANIM_PLAYER);
            let pid = player
                .and_then(|prop| prop.value.int())
                .and_then(|handle| u32::try_from(handle).ok())
                .and_then(|handle| self.fast.pid_of_entity(handle_to_entid(handle)));
            if let Some(pid) = pid {
                self.fast.guard.entry(pid).last_fire = tick;
            }
        }
    }
}

const TELEPORT_DIST: f32 = 256.0;
