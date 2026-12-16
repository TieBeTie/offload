//! The owners backend: each unit's load and unload are its owner's (a recognizer's thread, a voice), registered once
//! after the scheduler starts; each pool's headroom is a function of the program's.

use predictive_offloading::owners::{Owner, Owners};
use predictive_offloading::run::Backend;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn a_unit_without_an_owner_does_not_load_and_an_owner_is_registered_once() {
    let owners = Owners::new(2, vec![Box::new(|| 7), Box::new(|| -3)]);
    assert!(owners.load(0).unwrap_err().contains("no owner"));
    let loads = Arc::new(AtomicUsize::new(0));
    let (l, u) = (loads.clone(), loads.clone());
    owners
        .own(0, Owner::new(move || { l.fetch_add(1, Ordering::SeqCst); Ok(()) }, move || { u.fetch_add(10, Ordering::SeqCst); }))
        .unwrap();
    assert!(owners.own(0, Owner::new(|| Ok(()), || {})).is_err(), "one owner per unit");
    assert!(owners.own(5, Owner::new(|| Ok(()), || {})).is_err(), "no unit 5");
    owners.load(0).unwrap();
    owners.unload(0);
    assert_eq!(loads.load(Ordering::SeqCst), 11);
    assert_eq!((owners.headroom(0), owners.headroom(1)), (7, -3));
    assert_eq!(owners.headroom(2), 0, "a pool with no function has no room");
}
