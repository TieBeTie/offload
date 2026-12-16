use predictive_offloading::pipeline::{choose, simulate, Candidate, Costs, Producer};

/// A card: submitting a block takes no time of the submitting thread.
fn c(read: f64, copy: f64, compute: f64) -> Costs {
    Costs { read, copy, compute, host: 0.0 }
}

/// The processor: the submitting thread computes the block itself.
fn cpu(read: f64, compute: f64) -> Costs {
    Costs { read, copy: 0.0, compute, host: compute }
}

// wan-dit-lab's prefetch.rs tests, the same numbers
#[test]
fn producer_stall_is_visible_even_when_dependency_wait_is_small() {
    let one = simulate(30, 1, 2, c(8.0, 7.0, 10.0), true, Producer::Inline).unwrap();
    let two = simulate(30, 2, 2, c(8.0, 7.0, 10.0), true, Producer::Inline).unwrap();
    assert!(one > two, "one={one}, two={two}");
}

#[test]
fn extra_buffers_do_not_help_when_compute_already_hides_loading() {
    let one = simulate(30, 1, 2, c(2.0, 7.0, 20.0), true, Producer::Inline).unwrap();
    let two = simulate(30, 2, 2, c(2.0, 7.0, 20.0), true, Producer::Inline).unwrap();
    assert!((one - two).abs() < 1e-9);
}

#[test]
fn rejects_invalid_costs_and_depths() {
    assert!(simulate(30, 0, 2, c(1.0, 1.0, 1.0), true, Producer::Inline).is_none());
    assert!(simulate(30, 1, 2, c(f64::NAN, 1.0, 1.0), true, Producer::Inline).is_none());
}

/// The improvement: a producer thread reads while the blocks are computed. Inline, the thread that computes on the
/// processor also reads, and each block costs its read and its compute; without a disk both are the same.
#[test]
fn a_producer_thread_hides_the_reads_the_inline_one_waits_for() {
    let inline = simulate(30, 2, 0, cpu(8.0, 10.0), true, Producer::Inline).unwrap();
    let thread = simulate(30, 2, 0, cpu(8.0, 10.0), true, Producer::Thread).unwrap();
    assert!((inline - 30.0 * 0.018).abs() < 1e-9, "read then compute: {inline}");
    assert!((thread - 0.3).abs() < 1e-9, "compute bound: 30 blocks of 10 ms, {thread}");
    let card = simulate(30, 2, 2, c(8.0, 4.0, 10.0), true, Producer::Inline).unwrap();
    assert!((card - 0.3).abs() < 1e-9, "on a card the launches are free and inline keeps up: {card}");
    let a = simulate(30, 1, 2, c(0.0, 4.0, 10.0), false, Producer::Inline).unwrap();
    let b = simulate(30, 1, 2, c(0.0, 4.0, 10.0), false, Producer::Thread).unwrap();
    assert!((a - b).abs() < 1e-9);
}

/// The tutor's case: RAM only (no device slots), the compute reads the RAM slot itself, which is free again only
/// when its block is done: one slot reads and computes in turn, two hide the reads.
#[test]
fn ram_only_reads_hide_behind_compute_with_two_slots() {
    let one = simulate(24, 1, 0, cpu(10.0, 17.0), true, Producer::Thread).unwrap();
    let two = simulate(24, 2, 0, cpu(10.0, 17.0), true, Producer::Thread).unwrap();
    assert!((one - 24.0 * 0.027).abs() < 1e-9, "{one}");
    assert!((two - 24.0 * 0.017).abs() < 1e-9, "{two}");
}

#[test]
fn selector_uses_fps_tolerance_and_both_memory_limits() {
    let slow = Candidate { host: 1, device: 2, host_bytes: 100, device_bytes: 200, seconds: 4.0 };
    let enough = Candidate { host: 2, device: 2, host_bytes: 200, device_bytes: 200, seconds: 2.0 };
    let extra = Candidate { host: 3, device: 3, host_bytes: 300, device_bytes: 300, seconds: 1.99 };
    assert_eq!(choose(&[slow, enough, extra], 1000, 1000, 32.0, 0.5), Some(enough));
    assert_eq!(choose(&[slow, enough, extra], 100, 1000, 32.0, 0.5), Some(slow));
    assert_eq!(choose(&[extra], 1000, 200, 32.0, 0.5), None);
}
