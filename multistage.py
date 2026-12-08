from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from waitlist_model import Parameters, equilibrium, equilibrium_grid


@lru_cache(None)
def _single_batch(k, parameters):
    return equilibrium(k, parameters)


@dataclass(frozen=True)
class BatchEnvironment:
    parameters: Parameters = Parameters(theta=1)
    invitation_cost: float = 0.005
    round_cost: float = 0.0
    discount: float = 1.0

    def __post_init__(self):
        if self.parameters.theta != 1:
            raise ValueError("Batch comparisons require the same confirmed-vacancy baseline.")
        if min(self.invitation_cost, self.round_cost) < 0 or not 0 < self.discount <= 1:
            raise ValueError("Costs must be nonnegative and discount in (0,1].")


def batch_outcome(batches, environment=BatchEnvironment()):
    sizes = np.asarray(tuple(batches), dtype=int)
    if np.any(sizes <= 0):
        raise ValueError("List nonempty batches only; an empty policy means stop.")
    if not len(sizes):
        return dict(failure=1.0, log_failure=0.0, fill=0.0, expected_invitations=0.0,
                    expected_rounds=0.0, conditional_admission_round=float("nan"),
                    admission_round_moment=0.0, waiting_cost=0.0, student_surplus=0.0,
                    college_utility=0.0, welfare=0.0, discounted_fill=0.0, budget=0)
    scalar = [_single_batch(int(k), environment.parameters) for k in sizes]
    state = {key: np.array([row[key] for row in scalar]) for key in scalar[0]}
    before = np.r_[0.0, np.cumsum(state["log_failure"][:-1])]
    reach = np.exp(before)
    discount = environment.discount**np.arange(len(sizes))
    log_failure = float(state["log_failure"].sum())
    fill = float(-np.expm1(log_failure))
    weighted = reach*discount
    discounted_fill = float(weighted@state["fill_given_seat"])
    invitations = float(reach@sizes)
    rounds = float(reach.sum())
    moment = float((reach*state["fill_given_seat"])@np.arange(1, len(sizes)+1))
    waiting = environment.parameters.eta*environment.parameters.value*discounted_fill
    students = environment.parameters.gamma*environment.parameters.value*discounted_fill
    college = (environment.parameters.college_value*discounted_fill
               - environment.invitation_cost*float(weighted@sizes)
               - environment.round_cost*float(weighted.sum()))
    return dict(failure=float(np.exp(log_failure)), log_failure=log_failure, fill=fill,
                expected_invitations=invitations, expected_rounds=rounds,
                admission_round_moment=moment,
                conditional_admission_round=moment/fill if fill else float("nan"),
                waiting_cost=waiting, student_surplus=students, college_utility=college,
                welfare=college+students, discounted_fill=discounted_fill, budget=int(sizes.sum()))


def balanced_batches(budget, rounds):
    rounds = min(budget, rounds)
    if rounds <= 0:
        return ()
    q, remainder = divmod(budget, rounds)
    return (q+1,)*remainder+(q,)*(rounds-remainder)


def reliability_exponents(budget, rounds, parameters=Parameters(theta=1)):
    failure_exponent = -equilibrium_grid(np.arange(budget+1), parameters)["log_failure"]
    scores = np.zeros((rounds+1, budget+1))
    for r in range(1, rounds+1):
        for n in range(1, budget+1):
            choices = failure_exponent[:n+1]+scores[r-1, n-np.arange(n+1)]
            scores[r, n] = choices.max()
    return scores


@lru_cache(None)
def enumerate_policies(population, rounds):
    result = [()]
    if rounds:
        for first in range(1, population+1):
            result.extend((first,)+tail for tail in enumerate_policies(population-first, rounds-1))
    return tuple(result)
