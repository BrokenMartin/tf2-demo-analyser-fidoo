//! Names of the send props known at compile time.

use std::cell::RefCell;

use tf_demo_parser::demo::sendprop::SendPropIdentifier;

use crate::util::helpers::FxHashMap;

type Names = Option<(&'static str, &'static str)>;

thread_local! {
    static CACHE: RefCell<FxHashMap<SendPropIdentifier, Names>> = RefCell::default();
}

/// `SendPropIdentifier::names()` with plain strings. The lookups are remembered per thread, so
/// scanning many demos doesn't repeat them.
pub fn prop_names(identifier: SendPropIdentifier) -> Names {
    CACHE.with(|cache| {
        *cache.borrow_mut().entry(identifier).or_insert_with(|| {
            // The names are static, but the original parser only hands them out as owned types
            identifier.names().map(|(table, prop)| {
                let table: &'static str = intern(table.as_str());
                let prop: &'static str = intern(prop.as_str());
                (table, prop)
            })
        })
    })
}

/// Keeps one copy of every name for the rest of the process (a few thousand short strings).
fn intern(text: &str) -> &'static str {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut names = match NAMES.get_or_init(Default::default).lock() {
        Ok(names) => names,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(name) = names.get(text) {
        return name;
    }
    let name: &'static str = Box::leak(text.to_string().into_boxed_str());
    names.insert(name);
    name
}
