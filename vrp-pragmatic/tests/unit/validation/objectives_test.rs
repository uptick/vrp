use super::*;
use crate::format::problem::Objective::*;
use crate::helpers::create_empty_problem;
use crate::helpers::*;
use vrp_core::prelude::Float;

#[test]
fn can_fallback_to_default() {
    let problem = Problem { objectives: None, ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);

    let result = validate_objectives(&ctx);

    assert!(result.is_ok());
}

parameterized_test! {can_detect_empty_objective, (objectives, expected), {
    can_detect_empty_objective_impl(objectives, expected);
}}

can_detect_empty_objective! {
    case01: (Some(vec![]), Some(())),
    case03: (Some(vec![MinimizeCost]), None),
}

fn can_detect_empty_objective_impl(objectives: Option<Vec<Objective>>, expected: Option<()>) {
    let problem = Problem { objectives, ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);
    let objectives = get_objectives(&ctx).unwrap();

    let result = check_e1600_empty_objective(&objectives);

    assert_eq!(result.err().map(|err| err.code), expected.map(|_| "E1600".to_string()));
}

parameterized_test! {can_detect_duplicates, (objectives, expected), {
    can_detect_duplicates_impl(objectives, expected);
}}

can_detect_duplicates! {
    case01: (Some(vec![MinimizeCost]), None),
    case02: (Some(vec![MinimizeCost, MinimizeCost]), Some("minimize-cost".to_owned())),
    case03: (Some(vec![
                MinimizeCost,
                BalanceDistance,
                MultiObjective {
                    strategy: MultiStrategy::Sum,
                    objectives: vec![MinimizeCost, BalanceDistance],}
            ]),
        Some("balance-distance,minimize-cost".to_owned())),
}

fn can_detect_duplicates_impl(objectives: Option<Vec<Objective>>, expected: Option<String>) {
    let problem = Problem { objectives, ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);
    let objectives = get_objectives(&ctx).unwrap();

    let result = check_e1601_duplicate_objectives(&objectives);

    assert_eq!(result.err().map(|err| err.code), expected.map(|_| "E1601".to_string()));
}

parameterized_test! {can_detect_missing_cost_objective, (objectives, expected), {
    can_detect_missing_cost_objective_impl(objectives, expected);
}}

can_detect_missing_cost_objective! {
    case01: (Some(vec![MinimizeCost]), None),
    case02: (Some(vec![MinimizeDuration]), None),
    case03: (Some(vec![MinimizeDistance]), None),
    case04: (Some(vec![BalanceDistance]), Some(())),
}

fn can_detect_missing_cost_objective_impl(objectives: Option<Vec<Objective>>, expected: Option<()>) {
    let problem = Problem { objectives, ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);
    let objectives = get_objectives(&ctx).unwrap();

    let result = check_e1602_no_cost_objective(&objectives);

    assert_eq!(result.err().map(|err| err.code), expected.map(|_| "E1602".to_string()));
}

parameterized_test! {can_detect_missing_value_jobs, objectives, {
    let problem = Problem { objectives: Some(objectives), ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);
    let objectives = get_objectives(&ctx).unwrap();

    let result = check_e1603_no_jobs_with_value_objective(&ctx, &objectives);

    assert_eq!(result.err().unwrap().code, "E1603".to_string());
}}

can_detect_missing_value_jobs! {
    case01_top_level: vec![MinimizeUnassigned { breaks: None }, MaximizeValue { breaks: None }, MinimizeCost],
    case02_in_multi_objective: vec![
        MinimizeUnassigned { breaks: None },
        MultiObjective {
            strategy: MultiStrategy::WeightedSum { weights: vec![1., 1.] },
            objectives: vec![MaximizeValue { breaks: None }, MinimizeTours],
        },
        MinimizeCost,
    ],
    case03_net_value: vec![MinimizeUnassigned { breaks: None }, MaximizeNetValue { travel_penalty: 0.1 }, MinimizeCost],
}

parameterized_test! {can_detect_missing_order_jobs, objectives, {
    let problem = Problem { objectives: Some(objectives), ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);
    let objectives = get_objectives(&ctx).unwrap();

    let result = check_e1604_no_jobs_with_order_objective(&ctx, &objectives);

    assert_eq!(result.err().unwrap().code, "E1604".to_string());
}}

can_detect_missing_order_jobs! {
    case01_top_level: vec![MinimizeUnassigned { breaks: None }, TourOrder, MinimizeCost],
    case02_in_multi_objective: vec![
        MinimizeUnassigned { breaks: None },
        MultiObjective { strategy: MultiStrategy::Sum, objectives: vec![TourOrder, MinimizeTours] },
        MinimizeCost,
    ],
}

parameterized_test! {can_detect_invalid_value_or_order, (value, order, expected), {
    can_detect_invalid_value_or_order_impl(value, order, expected);
}}

can_detect_invalid_value_or_order! {
    case01: (Some(0.), Some(1), Some("E1605".to_string())),
    case02: (Some(1.), Some(1), None),
    case03: (Some(0.), None, Some("E1605".to_string())),
    case04: (None, Some(0), Some("E1605".to_string())),
}

fn can_detect_invalid_value_or_order_impl(value: Option<Float>, order: Option<i32>, expected: Option<String>) {
    let problem = Problem {
        plan: Plan {
            jobs: vec![Job {
                deliveries: Some(vec![JobTask { order, ..create_task((1., 0.), None) }]),
                value,
                ..create_job("job1")
            }],
            ..create_empty_plan()
        },
        ..create_empty_problem()
    };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);

    let result = check_e1605_check_positive_value_and_order(&ctx);

    assert_eq!(result.err().map(|e| e.code), expected);
}

parameterized_test! {can_detect_multiple_cost_objective, (objectives, expected), {
    can_detect_multiple_cost_objective_impl(objectives, expected);
}}

can_detect_multiple_cost_objective! {
    case01: (Some(vec![MinimizeCost]), None),
    case02: (Some(vec![MinimizeCost, MinimizeCost]), Some(())),
    case03: (Some(vec![MinimizeCost, MinimizeDuration]), Some(())),
    case04: (Some(vec![MinimizeCost, MinimizeDistance]), Some(())),
    case05: (Some(vec![MinimizeDuration, MinimizeDistance]), Some(())),
}

fn can_detect_multiple_cost_objective_impl(objectives: Option<Vec<Objective>>, expected: Option<()>) {
    let problem = Problem { objectives, ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);
    let objectives = get_objectives(&ctx).unwrap();

    let result = check_e1606_check_multiple_cost_objectives(&objectives);

    assert_eq!(result.err().map(|err| err.code), expected.map(|_| "E1606".to_string()));
}

parameterized_test! {can_detect_missing_value_objective, (objectives, expected), {
    can_detect_missing_value_objective_impl(objectives, expected);
}}

can_detect_missing_value_objective! {
    case01: (Some(vec![
                MinimizeUnassigned { breaks: None },
                MinimizeCost,
            ]), Some("E1607".to_string())),
    case02: (Some(vec![
                MinimizeUnassigned { breaks: None },
                MaximizeValue { breaks: None },
                MinimizeCost,
            ]), None),
    case03: (None, None),
    case04_in_multi_objective: (Some(vec![
                MinimizeUnassigned { breaks: None },
                MultiObjective {
                    strategy: MultiStrategy::WeightedSum { weights: vec![1., 1.] },
                    objectives: vec![MaximizeValue { breaks: None }, MinimizeTours],
                },
                MinimizeCost,
            ]), None),
    case05_net_value: (Some(vec![
                MinimizeUnassigned { breaks: None },
                MaximizeNetValue { travel_penalty: 0.1 },
                MinimizeCost,
            ]), None),
}

fn can_detect_missing_value_objective_impl(objectives: Option<Vec<Objective>>, expected: Option<String>) {
    let problem = Problem {
        plan: Plan {
            jobs: vec![Job {
                deliveries: Some(vec![create_task((1., 0.), None)]),
                value: Some(1.),
                ..create_job("job1")
            }],
            ..create_empty_plan()
        },
        objectives,
        ..create_empty_problem()
    };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);
    let objectives = get_objectives(&ctx).unwrap_or_default();

    let result = check_e1607_jobs_with_value_but_no_objective(&ctx, objectives.as_slice());

    assert_eq!(result.err().map(|e| e.code), expected);
}

parameterized_test! {can_detect_unguarded_prefer_early_tours, (objectives, expected), {
    can_detect_unguarded_prefer_early_tours_impl(objectives, expected);
}}

can_detect_unguarded_prefer_early_tours! {
    case01_no_guard: (vec![PreferEarlyTours, MinimizeTours, MinimizeDuration], Some("E1608".to_string())),
    case02_guarded_by_unassigned: (
        vec![MinimizeUnassigned { breaks: None }, PreferEarlyTours, MinimizeDuration], None),
    case03_guarded_by_value: (
        vec![MaximizeValue { breaks: None }, PreferEarlyTours, MinimizeDuration], None),
    // a guard ranked below never gets consulted: the first differing layer decides
    case04_guard_below_is_not_a_guard: (
        vec![PreferEarlyTours, MinimizeUnassigned { breaks: None }, MinimizeDuration],
        Some("E1608".to_string())),
    // the same tier is not "above": neither outranks the other inside one layer
    case05_guard_in_same_tier: (
        vec![
            MultiObjective {
                strategy: MultiStrategy::Sum,
                objectives: vec![MinimizeUnassigned { breaks: None }, PreferEarlyTours],
            },
            MinimizeDuration,
        ],
        Some("E1608".to_string())),
    case06_guard_in_higher_tier: (
        vec![
            MultiObjective {
                strategy: MultiStrategy::Sum,
                objectives: vec![MinimizeUnassigned { breaks: None }, MinimizeTours],
            },
            PreferEarlyTours,
            MinimizeDuration,
        ],
        None),
    case07_objective_absent: (vec![MinimizeTours, MinimizeDuration], None),
    case08_guarded_by_net_value: (
        vec![MaximizeNetValue { travel_penalty: 0.1 }, PreferEarlyTours, MinimizeDuration], None),
    case09_guarded_by_utilization: (
        vec![MaximizeUtilization { travel_penalty: 0.25 }, PreferEarlyTours, MinimizeDuration], None),
    case10_guarded_by_utilization_in_higher_tier: (
        vec![
            MultiObjective {
                strategy: MultiStrategy::WeightedSum { weights: vec![1., 1.] },
                objectives: vec![MaximizeUtilization { travel_penalty: 0.25 }, MinimizeTours],
            },
            PreferEarlyTours,
            MinimizeDuration,
        ],
        None),
    case11_utilization_below_is_not_a_guard: (
        vec![PreferEarlyTours, MaximizeUtilization { travel_penalty: 0.25 }, MinimizeDuration],
        Some("E1608".to_string())),
    case12_guarded_by_capped_depot_travel: (
        vec![MinimizeDepotTravelTime { cap: Some(600.) }, PreferEarlyTours, MinimizeDuration], None),
    // without a cap it scores assigned jobs only, so it rewards assigning nothing as well
    case13_uncapped_depot_travel_is_not_a_guard: (
        vec![MinimizeDepotTravelTime { cap: None }, PreferEarlyTours, MinimizeDuration],
        Some("E1608".to_string())),
}

fn can_detect_unguarded_prefer_early_tours_impl(objectives: Vec<Objective>, expected: Option<String>) {
    let problem = Problem { objectives: Some(objectives), ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);
    let objectives = get_objectives(&ctx).unwrap();

    let result = check_e1608_unguarded_prefer_early_tours(&objectives);

    assert_eq!(result.err().map(|err| err.code), expected);
}

parameterized_test! {can_detect_unguarded_due_date_objectives, (objectives, expected), {
    let problem = Problem { objectives: Some(objectives), ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);

    let result = check_e1609_unguarded_due_date_objectives(&get_objectives(&ctx).unwrap());

    assert_eq!(result.err().map(|err| err.code), expected.then(|| "E1609".to_string()));
}}

can_detect_unguarded_due_date_objectives! {
    case01_no_guard: (vec![MinimizeLateJobs, MinimizeCost], true),
    case02_window_use_no_guard: (vec![MinimizeDueWindowUse, MinimizeCost], true),
    case03_guarded_by_unassigned: (
        vec![MinimizeUnassigned { breaks: None }, MinimizeLateJobs, MinimizeTardiness, MinimizeDueWindowUse], false),
    case04_guarded_by_value: (vec![MaximizeValue { breaks: None }, MinimizeTardiness, MinimizeCost], false),
    // the guard has to outrank every due-date objective, not just the first one
    case05_guard_between: (vec![MinimizeLateJobs, MinimizeUnassigned { breaks: None }, MinimizeTardiness], true),
    case06_guard_in_same_tier: (
        vec![
            MultiObjective {
                strategy: MultiStrategy::Sum,
                objectives: vec![MinimizeUnassigned { breaks: None }, MinimizeTardiness],
            },
            MinimizeCost,
        ],
        true),
    case07_objectives_absent: (vec![MinimizeUnassigned { breaks: None }, MinimizeCost], false),
    case08_guarded_by_net_value: (
        vec![MaximizeNetValue { travel_penalty: 0.1 }, MinimizeLateJobs, MinimizeCost], false),
    case09_guarded_by_utilization: (
        vec![MaximizeUtilization { travel_penalty: 0.25 }, MinimizeTardiness, MinimizeCost], false),
    case10_utilization_below_is_not_a_guard: (
        vec![MinimizeLateJobs, MaximizeUtilization { travel_penalty: 0.25 }, MinimizeCost], true),
    case11_guarded_by_capped_depot_travel: (
        vec![MinimizeDepotTravelTime { cap: Some(600.) }, MinimizeDueWindowUse, MinimizeCost], false),
    case12_uncapped_depot_travel_is_not_a_guard: (
        vec![MinimizeDepotTravelTime { cap: None }, MinimizeDueWindowUse, MinimizeCost], true),
}

parameterized_test! {can_detect_negative_travel_penalty, (objectives, expected), {
    let problem = Problem { objectives: Some(objectives), ..create_empty_problem() };
    let coord_index = CoordIndex::new(&problem);
    let ctx = ValidationContext::new(&problem, None, &coord_index);

    let result = check_e1610_negative_travel_penalty(&get_objectives(&ctx).unwrap());

    assert_eq!(result.err().map(|err| err.code), expected.then(|| "E1610".to_string()));
}}

can_detect_negative_travel_penalty! {
    case01_negative: (vec![MaximizeUtilization { travel_penalty: -0.25 }, MinimizeCost], true),
    case02_zero: (vec![MaximizeUtilization { travel_penalty: 0. }, MinimizeCost], false),
    case03_negative_in_multi_objective: (
        vec![
            MultiObjective {
                strategy: MultiStrategy::Sum,
                objectives: vec![MaximizeUtilization { travel_penalty: -1. }, MinimizeTours],
            },
            MinimizeCost,
        ],
        true),
    case04_net_value_negative: (vec![MaximizeNetValue { travel_penalty: -0.1 }, MinimizeCost], true),
}
