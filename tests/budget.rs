use predictive_offloading::budget::headroom;

#[test]
fn reserve_is_of_total_and_existing_allocations_are_not_charged_twice() {
    assert_eq!(headroom(16 << 30, 3 << 30, 0.125), 1 << 30);
    assert_eq!(headroom(16 << 30, 1 << 30, 0.125), 0);
}

#[test]
fn the_machine_reports_its_memory() {
    let (total, available) = predictive_offloading::budget::physical_ram().unwrap();
    assert!(total > 0 && available <= total);
}
