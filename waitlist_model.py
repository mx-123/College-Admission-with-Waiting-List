from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Parameters:
    theta: float = 0.5
    value: float = 2.0
    cost_scale: float = 4.0
    beta: float = 1.0
    college_value: float = 1.0

    def __post_init__(self):
        if not (0 < self.theta <= 1):
            raise ValueError("theta must lie in (0, 1].")
        if min(self.value, self.cost_scale, self.beta, self.college_value) <= 0:
            raise ValueError("Values, cost scale, and beta must be positive.")
        if not (0 < self.alpha < 1):
            raise ValueError("The proved interior regime requires 0 < theta*v/c0 < 1.")

    @property
    def alpha(self):
        return self.theta * self.value / self.cost_scale

    @property
    def eta(self):
        return self.beta / (self.beta + 1)

    @property
    def gamma(self):
        return 1 / (self.beta + 1)

    @property
    def private_benefit(self):
        return self.theta * self.college_value

    @property
    def social_benefit(self):
        return self.theta * (self.college_value + self.gamma * self.value)


def admission_probability(k, p):
    k, p = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(p, dtype=float))
    result = np.ones(k.shape)
    mask = p > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        result[mask] = -np.expm1(k[mask] * np.log1p(-p[mask])) / (k[mask] * p[mask])
    return result


def equilibrium_grid(k, parameters=Parameters(), iterations=85):
    sizes = np.atleast_1d(np.asarray(k, dtype=float))
    if np.any(sizes < 0) or np.any(sizes != np.floor(sizes)):
        raise ValueError("Invitation counts must be nonnegative integers.")
    active = sizes > 0
    counts = sizes[active]
    lo = np.zeros(counts.shape)
    hi = np.full(counts.shape, parameters.alpha ** parameters.beta)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        rhs = (parameters.alpha * admission_probability(counts, mid)) ** parameters.beta
        too_low = mid < rhs
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    p = np.zeros(sizes.shape)
    p[active] = (lo + hi) / 2
    log_failure = np.zeros(sizes.shape)
    log_failure[active] = counts * np.log1p(-p[active])
    fill_given_seat = -np.expm1(log_failure)
    cutoff = parameters.cost_scale * p ** (1 / parameters.beta)
    expected_cost = (
        sizes * parameters.eta * parameters.cost_scale
        * p ** (1 + 1 / parameters.beta)
    )
    fill = parameters.theta * fill_given_seat
    surplus = parameters.value * fill - expected_cost
    result = {
        "k": sizes,
        "p": p,
        "cutoff": cutoff,
        "expected_entrants": sizes * p,
        "log_failure": log_failure,
        "failure": np.exp(log_failure),
        "fill_given_seat": fill_given_seat,
        "fill": fill,
        "expected_cost": expected_cost,
        "student_surplus": surplus,
    }
    return result


def equilibrium(k, parameters=Parameters()):
    return {key: float(value[0]) for key, value in equilibrium_grid([k], parameters).items()}


def optimize_grid(grid, benefit, invitation_cost, population=None):
    if benefit <= 0 or invitation_cost <= 0:
        raise ValueError("Both benefit and invitation cost must be positive.")
    ks = grid["k"]
    expected_sizes = np.arange(int(ks[-1]) + 1)
    if not np.array_equal(ks, expected_sizes):
        raise ValueError("The search grid must contain every integer from zero.")
    allowed = np.ones(ks.shape, dtype=bool) if population is None else ks <= population
    positions = np.flatnonzero(allowed)
    loss = benefit * np.exp(grid["log_failure"][allowed]) + invitation_cost * ks[allowed]
    index = positions[int(np.argmin(loss))]
    best_loss = float(loss.min())
    last = int(ks[positions[-1]])
    cap_reached = population is not None and last >= population
    certified = cap_reached or invitation_cost * (last + 1) > best_loss
    if not certified:
        raise RuntimeError("Increase the integer search grid: the tail is not excluded.")
    return {
        "k": int(ks[index]),
        "loss": best_loss,
        "objective": benefit - best_loss,
        "fill_given_seat": float(grid["fill_given_seat"][index]),
        "log_failure": float(grid["log_failure"][index]),
        "student_surplus": float(grid["student_surplus"][index]),
        "expected_entrants": float(grid["expected_entrants"][index]),
        "certified": bool(certified),
    }


def simulate(k, parameters, invitation_cost, repetitions, rng, batch_size=2500):
    state = equilibrium(k, parameters)
    names = ["p", "fill", "cost", "student_surplus", "college_payoff", "welfare"]
    sums = np.zeros(len(names))
    squares = np.zeros(len(names))
    done = 0
    while done < repetitions:
        batch = min(batch_size, repetitions - done)
        costs = parameters.cost_scale * rng.random((batch, k)) ** (1 / parameters.beta)
        joins = costs <= state["cutoff"]
        entrants = joins.sum(axis=1)
        total_cost = (costs * joins).sum(axis=1)
        vacancy = rng.random(batch) < parameters.theta
        fills = (vacancy & (entrants > 0)).astype(float)
        student = parameters.value * fills - total_cost
        college = parameters.college_value * fills - invitation_cost * k
        observed_p = entrants / k if k else np.zeros(batch)
        values = np.column_stack([observed_p, fills, total_cost, student, college, student + college])
        sums += values.sum(axis=0)
        squares += np.square(values).sum(axis=0)
        done += batch
    means = sums / repetitions
    variances = np.maximum((squares - repetitions * means**2) / (repetitions - 1), 0)
    errors = np.sqrt(variances / repetitions)
    return {name: {"mean": float(m), "se": float(s)} for name, m, s in zip(names, means, errors)}
