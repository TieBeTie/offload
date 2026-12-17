use predictive_offloading::stats::{Estimate, Series};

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
fn the_estimate_is_read_from_the_configuration() {
    let e: Estimate = serde_json::from_str(r#"{"kind":"quantile","q":0.9}"#).unwrap();
    assert_eq!(e, Estimate::Quantile { q: 0.9 });
    let e: Estimate = serde_json::from_str(r#"{"kind":"median"}"#).unwrap();
    assert_eq!(e, Estimate::Median);
}
