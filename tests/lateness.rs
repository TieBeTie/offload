use predictive_offloading::lateness::Lateness;

#[test]
fn a_wait_over_the_tolerance_is_late() {
    let mut l = Lateness::new(0.001);
    for w in [0.0, 0.0005, 0.02, 0.1] {
        l.record(w);
    }
    assert_eq!((l.requests, l.late), (4, 2));
    assert!((l.wait_s_total - 0.1205).abs() < 1e-12);
    assert_eq!(l.wait_s_max, 0.1);
    assert_eq!(l.ready_share(), 0.5, "ready at request: half");
    assert_eq!(Lateness::new(0.0).ready_share(), 1.0, "no request, nothing late");
}
