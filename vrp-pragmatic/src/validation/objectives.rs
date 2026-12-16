#[cfg(test)]
#[path = "../../tests/unit/validation/objectives_test.rs"]
mod objectives_test;

use super::*;
use crate::format::problem::Objective::*;
use crate::utils::combine_error_results;
use std::collections::HashSet;
use vrp_core::utils::Either;

/// Checks that objective is not empty when specified.
fn check_e1600_empty_objective(objectives: &[&Objective]) -> Result<(), FormatError> {
    if objectives.is_empty() {
        Err(FormatError::new(
            "E1600".to_string(),
            "an empty objective specified".to_string(),
            "remove objectives property completely to use default".to_string(),
        ))
    } else {
        Ok(())
    }
}

/// Checks that each objective type specified only once.
fn check_e1601_duplicate_objectives(objectives: &[&Objective]) -> Result<(), FormatError> {
    let original_count = get_objectives_flattened(objectives).count();
    let unique = get_objectives_flattened(objectives).map(std::mem::discriminant).collect::<HashSet<_>>();

    if unique.len() == original_count {
        Ok(())
    } else {
        Err(FormatError::new(
            "E1601".to_string(),
            "duplicate objective specified".to_string(),
            "remove duplicate objectives".to_string(),
        ))
    }
}

/// Checks that cost objective is specified.
fn check_e1602_no_cost_objective(objectives: &[&Objective]) -> Result<(), FormatError> {
    let no_min_cost = !get_objectives_flattened(objectives)
        .any(|objective| matches!(objective, MinimizeCost | MinimizeDistance | MinimizeDuration));

    if no_min_cost {
        Err(FormatError::new(
            "E1602".to_string(),
            "missing one of cost objectives".to_string(),
            "specify 'minimize-cost', 'minimize-duration' or 'minimize-distance' objective".to_string(),
        ))
    } else {
        Ok(())
    }
}

/// Checks that value objective can be specified only when job with value is used.
fn check_e1603_no_jobs_with_value_objective(
    ctx: &ValidationContext,
    objectives: &[&Objective],
) -> Result<(), FormatError> {
    let has_value_objective = has_value_objective(objectives);
    let has_no_jobs_with_value = !ctx.problem.plan.jobs.iter().filter_map(|job| job.value).any(|value| value > 0.);

    if has_value_objective && has_no_jobs_with_value {
        Err(FormatError::new(
            "E1603".to_string(),
            "redundant value objective".to_string(),
            "specify at least one non-zero valued job or delete 'maximize-value' and 'maximize-net-value' objectives"
                .to_string(),
        ))
    } else {
        Ok(())
    }
}

/// Checks that order objective can be specified only when job with order is used.
fn check_e1604_no_jobs_with_order_objective(
    ctx: &ValidationContext,
    objectives: &[&Objective],
) -> Result<(), FormatError> {
    let has_order_objective = get_objectives_flattened(objectives).any(|objective| matches!(objective, TourOrder));
    let has_no_jobs_with_order = !ctx
        .problem
        .plan
        .jobs
        .iter()
        .flat_map(|job| job.all_tasks_iter())
        .filter_map(|job| job.order)
        .any(|value| value > 0);

    if has_order_objective && has_no_jobs_with_order {
        Err(FormatError::new(
            "E1604".to_string(),
            "redundant tour order objective".to_string(),
            "specify at least one job with non-zero order or delete 'tour-order' objective".to_string(),
        ))
    } else {
        Ok(())
    }
}

fn check_e1605_check_positive_value_and_order(ctx: &ValidationContext) -> Result<(), FormatError> {
    let job_ids = ctx
        .problem
        .plan
        .jobs
        .iter()
        .filter(|job| {
            let has_invalid_order = job.all_tasks_iter().filter_map(|task| task.order).any(|value| value < 1);
            let has_invalid_value = job.value.is_some_and(|v| v < 1.);

            has_invalid_order || has_invalid_value
        })
        .map(|job| job.id.as_str())
        .collect::<Vec<_>>();

    if job_ids.is_empty() {
        Ok(())
    } else {
        Err(FormatError::new(
            "E1605".to_string(),
            "value or order of a job should be greater than zero".to_string(),
            format!("change value or order of jobs to be greater than zero: '{}'", job_ids.join(", ")),
        ))
    }
}

/// Checks that only one cost objective is specified.
fn check_e1606_check_multiple_cost_objectives(objectives: &[&Objective]) -> Result<(), FormatError> {
    let cost_objectives = objectives
        .iter()
        .filter(|objective| matches!(objective, MinimizeCost | MinimizeDistance | MinimizeDuration))
        .count();

    if cost_objectives > 1 {
        Err(FormatError::new(
            "E1606".to_string(),
            "multiple cost objectives specified".to_string(),
            format!("keep only one cost objective: was specified: '{cost_objectives}'"),
        ))
    } else {
        Ok(())
    }
}

/// Checks that value objective is specified when some jobs have value property set.
fn check_e1607_jobs_with_value_but_no_objective(
    ctx: &ValidationContext,
    objectives: &[&Objective],
) -> Result<(), FormatError> {
    if objectives.is_empty() {
        return Ok(());
    }

    let has_no_value_objective = !has_value_objective(objectives);
    let has_jobs_with_vlue = ctx.problem.plan.jobs.iter().filter_map(|job| job.value).any(|value| value > 0.);

    if has_no_value_objective && has_jobs_with_vlue {
        Err(FormatError::new(
            "E1607".to_string(),
            "missing value objective".to_string(),
            "specify 'maximize-value' or 'maximize-net-value' objective, remove objectives property or remove value \
             property from jobs"
                .to_string(),
        ))
    } else {
        Ok(())
    }
}

/// Checks that an objective forcing assignment is ranked above `prefer-early-tours`.
///
/// `prefer-early-tours` scores assigned jobs only, so with nothing above it to reward assignment
/// the cheapest solution is the empty one. See [`forces_assignment`] for what counts as a guard.
/// The guard has to be *ranked higher*: objectives resolve layer by layer and the first layer that
/// differs decides, so a guard below this objective never gets consulted.
fn check_e1608_unguarded_prefer_early_tours(objectives: &[&Objective]) -> Result<(), FormatError> {
    let Some(early_tours_tier) = get_tier(objectives, |objective| matches!(objective, PreferEarlyTours)) else {
        return Ok(());
    };
    let guard_tier = get_tier(objectives, forces_assignment);

    if guard_tier.is_some_and(|guard_tier| guard_tier < early_tours_tier) {
        Ok(())
    } else {
        Err(FormatError::new(
            "E1608".to_string(),
            "missing an objective which forces assignment above 'prefer-early-tours'".to_string(),
            format!(
                "add {ASSIGNMENT_GUARDS} before 'prefer-early-tours': on its own it scores assigned jobs only, so \
                 assigning nothing wins"
            ),
        ))
    }
}

/// Checks that an objective forcing assignment is ranked above every due-date objective.
///
/// They score a dropped job as served when the plan ends, so dropping due work never helps them,
/// but dropping work which is not yet due costs them little or nothing: ranked above every guard,
/// they would drop it to serve due work sooner. See [`forces_assignment`] for what counts as a
/// guard.
fn check_e1609_unguarded_due_date_objectives(objectives: &[&Objective]) -> Result<(), FormatError> {
    let Some(due_date_tier) = get_tier(objectives, |objective| {
        matches!(objective, MinimizeLateJobs | MinimizeTardiness | MinimizeDueWindowUse)
    }) else {
        return Ok(());
    };
    let guard_tier = get_tier(objectives, forces_assignment);

    if guard_tier.is_some_and(|guard_tier| guard_tier < due_date_tier) {
        Ok(())
    } else {
        Err(FormatError::new(
            "E1609".to_string(),
            "missing an objective which forces assignment above due-date objectives".to_string(),
            format!(
                "add {ASSIGNMENT_GUARDS} before 'minimize-late-jobs', 'minimize-tardiness' and \
                 'minimize-due-window-use': otherwise they drop jobs which are not yet due to serve due ones sooner"
            ),
        ))
    }
}

/// Checks that the travel penalty of `maximize-utilization` and `maximize-net-value` is not
/// negative: a negative one would reward travel.
fn check_e1610_negative_travel_penalty(objectives: &[&Objective]) -> Result<(), FormatError> {
    let negative = get_objectives_flattened(objectives).find_map(|objective| {
        let (name, travel_penalty) = match objective {
            MaximizeUtilization { travel_penalty } => ("maximize-utilization", *travel_penalty),
            MaximizeNetValue { travel_penalty } => ("maximize-net-value", *travel_penalty),
            _ => return None,
        };

        (travel_penalty < 0.).then_some((name, travel_penalty))
    });

    match negative {
        Some((name, travel_penalty)) => Err(FormatError::new(
            "E1610".to_string(),
            format!("negative travel penalty in '{name}' objective"),
            format!("set 'travelPenalty' to zero or more, was specified: '{travel_penalty}'"),
        )),
        None => Ok(()),
    }
}

/// The objectives [`forces_assignment`] accepts, as the errors name them. The capped
/// `minimize-depot-travel-time` is left out: it is a guard, but not one to reach for as a fix.
const ASSIGNMENT_GUARDS: &str =
    "'minimize-unassigned', 'maximize-value', 'maximize-net-value' or 'maximize-utilization'";

/// Tells whether an objective is better off with jobs assigned, so that ranked above an objective
/// which is cheapest with nothing assigned, it stops the empty solution from winning.
///
/// `minimize-unassigned` guards every job outright. The others guard the jobs they gain from:
///
/// * `maximize-value` and `maximize-net-value`, the jobs which carry a value;
/// * `maximize-utilization`, the jobs with service time;
/// * `minimize-depot-travel-time` with a `cap`, the jobs within the cap of a depot. Without one it
///   scores assigned jobs only and needs a guard itself.
///
/// The travel-penalised ones leave out a job which is not worth its travel. That is their own
/// decision, made before any objective ranked below them is consulted, so they still guard it.
fn forces_assignment(objective: &Objective) -> bool {
    match objective {
        MinimizeUnassigned { .. } | MaximizeValue { .. } | MaximizeNetValue { .. } | MaximizeUtilization { .. } => true,
        MinimizeDepotTravelTime { cap } => cap.is_some_and(|cap| cap > 0.),
        _ => false,
    }
}

/// Returns the rank of the first tier with an objective matching the predicate, on its own or
/// within a multi objective.
fn get_tier(objectives: &[&Objective], predicate: fn(&Objective) -> bool) -> Option<usize> {
    objectives.iter().position(|objective| match objective {
        MultiObjective { objectives, .. } => objectives.iter().any(predicate),
        objective => predicate(objective),
    })
}

/// Checks whether an objective which reads job values is specified, on its own or within a multi
/// objective.
fn has_value_objective(objectives: &[&Objective]) -> bool {
    get_objectives_flattened(objectives)
        .any(|objective| matches!(objective, MaximizeValue { .. } | MaximizeNetValue { .. }))
}

fn get_objectives<'a>(ctx: &'a ValidationContext) -> Option<Vec<&'a Objective>> {
    ctx.problem.objectives.as_ref().map(|objectives| objectives.iter().collect())
}

fn get_objectives_flattened<'a>(objectives: &'a [&Objective]) -> impl Iterator<Item = &'a Objective> + 'a {
    objectives.iter().flat_map(|&o| match o {
        MultiObjective { objectives, .. } => Either::Left(objectives.iter()),
        _ => Either::Right(std::iter::once(o)),
    })
}

pub fn validate_objectives(ctx: &ValidationContext) -> Result<(), MultiFormatError> {
    if let Some(objectives) = get_objectives(ctx) {
        combine_error_results(&[
            check_e1600_empty_objective(&objectives),
            check_e1601_duplicate_objectives(&objectives),
            check_e1602_no_cost_objective(&objectives),
            check_e1603_no_jobs_with_value_objective(ctx, &objectives),
            check_e1604_no_jobs_with_order_objective(ctx, &objectives),
            check_e1605_check_positive_value_and_order(ctx),
            check_e1606_check_multiple_cost_objectives(&objectives),
            check_e1607_jobs_with_value_but_no_objective(ctx, &objectives),
            check_e1608_unguarded_prefer_early_tours(&objectives),
            check_e1609_unguarded_due_date_objectives(&objectives),
            check_e1610_negative_travel_penalty(&objectives),
        ])
        .map_err(From::from)
    } else {
        Ok(())
    }
}
