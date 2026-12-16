use predictive_offloading::stats::{Batched, Estimate, Series};

#[test]
fn each_estimate_over_its_window() {
    let feed = |e: Estimate| {
        let mut s = Series::new(4, e);
        for x in [9.0, 1.0, 4.0, 2.0, 3.0] {
            s.observe(x);
        }
        s.estimate().unwrap()
    };
    // the window keeps the last 4: 1, 4, 2, 3
    assert_eq!(feed(Estimate::Max), 4.0);
    assert_eq!(feed(Estimate::Min), 1.0);
    assert_eq!(feed(Estimate::Mean), 2.5);
    assert_eq!(feed(Estimate::Median), 2.5);
    assert_eq!(feed(Estimate::Quantile { q: 1.0 }), 4.0);
    assert_eq!(feed(Estimate::Quantile { q: 0.0 }), 1.0);
    // EWMA over every value seen, not the window: 9, 5, 4.5, 3.25, 3.125
    assert_eq!(feed(Estimate::Ewma { alpha: 0.5 }), 3.125);
    assert_eq!(Series::new(4, Estimate::Max).estimate(), None, "nothing measured, nothing estimated");
}

#[test]
fn a_batch_counts_as_one_observation_of_its_sum() {
    let mut b = Batched::new(Series::new(8, Estimate::Mean));
    for x in [1.0, 2.0, 3.0] {
        b.add(x);
    }
    b.end_batch();
    b.add(10.0);
    b.end_batch();
    b.end_batch(); // an empty batch is not an observation
    assert_eq!(b.series().len(), 2);
    assert_eq!(b.series().estimate(), Some(8.0));
}

#[test]
fn the_estimate_is_read_from_the_configuration() {
    let e: Estimate = serde_json::from_str(r#"{"kind":"quantile","q":0.9}"#).unwrap();
    assert_eq!(e, Estimate::Quantile { q: 0.9 });
    let e: Estimate = serde_json::from_str(r#"{"kind":"median"}"#).unwrap();
    assert_eq!(e, Estimate::Median);
}
