use crate::format::problem::Objective::*;
use crate::format::problem::*;
use crate::format_time;
use crate::helpers::*;

fn with_multiplier(job: Job, vehicle_id: &str, multiplier: f64) -> Job {
    Job {
        value_multipliers: Some(vec![JobValueMultiplier { vehicle_ids: vec![vehicle_id.to_string()], multiplier }]),
        ..job
    }
}

/// A fleet of two vehicles: `near_1` is based at the origin and `far_1` at `far_depot`.
fn create_two_depot_problem(jobs: Vec<Job>, far_depot: (f64, f64), objectives: Vec<Objective>) -> Problem {
    Problem {
        plan: Plan { jobs, ..create_empty_plan() },
        fleet: Fleet {
            vehicles: vec![
                create_default_vehicle("near"),
                VehicleType {
                    shifts: vec![create_default_vehicle_shift_with_locations(far_depot, far_depot)],
                    ..create_default_vehicle("far")
                },
            ],
            ..create_default_fleet()
        },
        objectives: Some(objectives),
    }
}

fn solve_for_vehicle_ids(problem: Problem) -> Vec<String> {
    let matrix = create_matrix_from_problem(&problem);
    let solution = solve_with_metaheuristic(problem, Some(vec![matrix]));

    solution.tours.iter().map(|tour| tour.vehicle_id.clone()).collect()
}

#[test]
fn can_round_trip_job_with_value_multipliers() {
    let json = r#"{"id":"job1","value":10.0,"valueMultipliers":[{"vehicleIds":["v1"],"multiplier":1.2}]}"#;

    let job: Job = serde_json::from_str(json).expect("cannot deserialize job");

    assert_eq!(serde_json::to_string(&job).expect("cannot serialize job"), json);
}

parameterized_test! {can_prefer_vehicle_with_value_multiplier, (multiplier, expected), {
    // `near_1` is 1 away from the job and `far_1` is 19 away, so cost alone picks `near_1`
    let job = create_delivery_job_with_value("job1", (1., 0.), 10.);
    let job = match multiplier {
        Some((vehicle_id, multiplier)) => with_multiplier(job, vehicle_id, multiplier),
        None => job,
    };
    let objectives = vec![MinimizeUnassigned { breaks: None }, MaximizeValue { breaks: None }, MinimizeCost];

    assert_eq!(solve_for_vehicle_ids(create_two_depot_problem(vec![job], (20., 0.), objectives)), vec![expected]);
}}

can_prefer_vehicle_with_value_multiplier! {
    case_01_no_multiplier: (None, "near_1"),
    case_02_prefer_far_vehicle: (Some(("far_1", 1.2)), "far_1"),
    case_03_avoid_near_vehicle: (Some(("near_1", 0.5)), "far_1"),
}

parameterized_test! {can_trade_value_multiplier_against_other_job, (multiplier, expected), {
    // only one job fits: `job1` is worth 10, and `job2` 9 times the multiplier of the only vehicle
    let jobs = vec![
        create_delivery_job_with_value("job1", (1., 0.), 10.),
        with_multiplier(create_delivery_job_with_value("job2", (2., 0.), 9.), "my_vehicle_1", multiplier),
    ];
    let problem = Problem {
        plan: Plan { jobs, ..create_empty_plan() },
        fleet: Fleet {
            vehicles: vec![VehicleType { capacity: vec![1], ..create_default_vehicle_type() }],
            ..create_default_fleet()
        },
        objectives: Some(vec![MinimizeUnassigned { breaks: None }, MaximizeValue { breaks: None }, MinimizeCost]),
    };
    let matrix = create_matrix_from_problem(&problem);

    let solution = solve_with_metaheuristic(problem, Some(vec![matrix]));

    let unassigned = solution.unassigned.unwrap_or_default().into_iter().map(|job| job.job_id).collect::<Vec<_>>();
    assert_eq!(unassigned, vec![expected]);
}}

can_trade_value_multiplier_against_other_job! {
    case_01_worth_more_than_other_job: (1.2, "job1"),
    case_02_worth_less_than_other_job: (1.05, "job2"),
}

parameterized_test! {can_trade_value_multiplier_against_travel, (travel_penalty, expected), {
    // the job is worth 100 with `near_1` for 20 of travel, and 120 with `far_1` for 80
    let job = with_multiplier(create_delivery_job_with_value("job1", (10., 0.), 100.), "far_1", 1.2);
    let objectives = vec![MinimizeUnassigned { breaks: None }, MaximizeNetValue { travel_penalty }, MinimizeCost];

    assert_eq!(solve_for_vehicle_ids(create_two_depot_problem(vec![job], (50., 0.), objectives)), vec![expected]);
}}

can_trade_value_multiplier_against_travel! {
    case_01_multiplier_outweighs_travel: (0.1, "far_1"),
    case_02_travel_outweighs_multiplier: (0.5, "near_1"),
}

fn create_shift(start: f64, end: f64, value_multiplier: Option<f64>) -> VehicleShift {
    VehicleShift {
        start: ShiftStart { earliest: format_time(start), latest: None, location: (0., 0.).to_loc() },
        end: Some(ShiftEnd { earliest: None, latest: format_time(end), location: (0., 0.).to_loc() }),
        value_multiplier,
        ..create_default_vehicle_shift()
    }
}

fn create_problem_with_vehicles(job: Job, vehicles: Vec<VehicleType>) -> Problem {
    Problem {
        plan: Plan { jobs: vec![job], ..create_empty_plan() },
        fleet: Fleet { vehicles, ..create_default_fleet() },
        objectives: Some(vec![MinimizeUnassigned { breaks: None }, MaximizeValue { breaks: None }, MinimizeCost]),
    }
}

#[test]
fn can_read_shift_value_multiplier() {
    let json =
        r#"{"start":{"earliest":"1970-01-01T00:00:00Z","location":{"lat":0.0,"lng":0.0}},"valueMultiplier":0.9}"#;

    let shift: VehicleShift = serde_json::from_str(json).expect("cannot deserialize shift");

    assert_eq!(shift.value_multiplier, Some(0.9));
    assert!(serde_json::to_string(&shift).expect("cannot serialize shift").contains(r#""valueMultiplier":0.9"#));
}

parameterized_test! {can_prefer_shift_with_value_multiplier, (value_multipliers, expected), {
    // the job fits either shift of the only vehicle, and costs the same in both
    let (first, second) = value_multipliers;
    let vehicle = VehicleType {
        shifts: vec![create_shift(0., 100., first), create_shift(200., 300., second)],
        ..create_default_vehicle_type()
    };
    let problem = create_problem_with_vehicles(create_delivery_job_with_value("job1", (1., 0.), 10.), vec![vehicle]);
    let matrix = create_matrix_from_problem(&problem);

    let solution = solve_with_metaheuristic(problem, Some(vec![matrix]));

    assert_eq!(solution.tours.iter().map(|tour| tour.shift_index).collect::<Vec<_>>(), vec![expected]);
}}

can_prefer_shift_with_value_multiplier! {
    case_01_earlier_shift: ((None, Some(0.5)), 0),
    case_02_later_shift: ((Some(0.5), None), 1),
}

parameterized_test! {can_trade_shift_value_multiplier_against_vehicle_preference, (later_shift, expected), {
    // the job is worth 10 with `other_1` in the earlier shift, and 12 times the multiplier of the
    // later shift with `preferred_1`, which only works then
    let job = with_multiplier(create_delivery_job_with_value("job1", (1., 0.), 10.), "preferred_1", 1.2);
    let vehicles = vec![
        VehicleType { shifts: vec![create_shift(0., 100., None)], ..create_default_vehicle("other") },
        VehicleType { shifts: vec![create_shift(200., 300., Some(later_shift))], ..create_default_vehicle("preferred") },
    ];

    assert_eq!(solve_for_vehicle_ids(create_problem_with_vehicles(job, vehicles)), vec![expected]);
}}

can_trade_shift_value_multiplier_against_vehicle_preference! {
    case_01_preference_outweighs_later_shift: (0.9, "preferred_1"),
    case_02_later_shift_outweighs_preference: (0.8, "other_1"),
}
