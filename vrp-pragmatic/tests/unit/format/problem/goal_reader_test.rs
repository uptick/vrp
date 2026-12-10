use super::*;
use crate::helpers::*;
use vrp_core::construction::clustering::vicinity::ClusterInfo;
use vrp_core::models::common::{Dimensions, TimeWindow};
use vrp_core::models::problem::ActorDetail;
use vrp_core::models::solution::Commute;

fn create_job(value: Option<Float>, multipliers: &[(&str, Float)]) -> CoreJob {
    let mut dimens = Dimensions::default();
    if let Some(value) = value {
        dimens.set_job_value(value);
    }
    if !multipliers.is_empty() {
        dimens.set_job_value_multipliers(
            multipliers.iter().map(|(vehicle_id, multiplier)| (vehicle_id.to_string(), *multiplier)).collect(),
        );
    }

    CoreJob::Single(Arc::new(Single { places: vec![], dimens }))
}

fn create_cluster(own_value: Option<Float>, members: Vec<CoreJob>) -> CoreJob {
    let CoreJob::Single(cluster) = create_job(own_value, &[]) else { unreachable!() };
    let mut dimens = cluster.dimens.clone();
    dimens.set_cluster_info(
        members
            .into_iter()
            .map(|job| ClusterInfo { job, service_time: 0., place_idx: 0, commute: Commute::default() })
            .collect(),
    );

    CoreJob::Single(Arc::new(Single { places: vec![], dimens }))
}

/// An actor of the vehicle `v1`.
fn create_actor(shift_value_multiplier: Option<Float>) -> Actor {
    let mut vehicle = test_vehicle("v1");
    if let Some(shift_value_multiplier) = shift_value_multiplier {
        vehicle.dimens.set_shift_value_multiplier(shift_value_multiplier);
    }

    Actor {
        vehicle: Arc::new(vehicle),
        driver: Arc::new(test_driver()),
        detail: ActorDetail { start: None, end: None, time: TimeWindow::max() },
    }
}

parameterized_test! {can_get_job_value, (job, expected), {
    assert_eq!(get_job_value(&create_actor(None), &job), expected);
}}

can_get_job_value! {
    case01_valued_job: (create_job(Some(10.), &[]), 10.),
    case02_job_without_value: (create_job(None, &[]), 0.),
    case03_multiplier_for_vehicle: (create_job(Some(10.), &[("v2", 3.), ("v1", 1.2)]), 12.),
    case04_multiplier_for_other_vehicle: (create_job(Some(10.), &[("v2", 1.2)]), 10.),
    case05_multiplier_without_value: (create_job(None, &[("v1", 1.2)]), 0.),
    // a cluster keeps its first job's dimensions, which must not be counted on top of its jobs
    case06_cluster: (
        create_cluster(Some(10.), vec![create_job(Some(10.), &[]), create_job(Some(5.), &[]), create_job(None, &[])]),
        15.),
    case07_cluster_with_multipliers: (
        create_cluster(Some(10.), vec![create_job(Some(10.), &[("v1", 1.2)]), create_job(Some(5.), &[("v2", 2.)])]),
        17.),
}

parameterized_test! {can_apply_shift_value_multiplier, (job, expected), {
    assert_eq!(get_job_value(&create_actor(Some(0.5)), &job), expected);
}}

can_apply_shift_value_multiplier! {
    case01_job: (create_job(Some(10.), &[]), 5.),
    case02_on_top_of_job_multiplier: (create_job(Some(10.), &[("v1", 1.2)]), 6.),
    case03_cluster: (create_cluster(Some(10.), vec![create_job(Some(10.), &[]), create_job(Some(5.), &[])]), 7.5),
}
