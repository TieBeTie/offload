use predictive_offloading::budget::{fits, headroom};

#[test]
fn reserve_is_of_total_and_existing_allocations_are_not_charged_twice() {
    assert_eq!(headroom(16 << 30, 3 << 30, 0.125), 1 << 30);
    assert_eq!(headroom(16 << 30, 1 << 30, 0.125), 0);
}

#[test]
fn transition_respects_reserve_and_peak_not_final_size() {
    assert!(!fits(5, 4, 2));
    assert!(fits(6, 4, 2));
    assert!(!fits(usize::MAX, usize::MAX, 1));
}

#[test]
fn the_machine_reports_its_memory() {
    let (total, available) = predictive_offloading::budget::physical_ram().unwrap();
    assert!(total > 0 && available <= total);
}
