import numpy as np

from multistage import BatchEnvironment, batch_outcome, enumerate_policies
from pareto import pareto_indices
from waitlist_model import equilibrium_grid


def solve_dp(population, rounds, environment=BatchEnvironment(), student_weight=0.0):
    states = equilibrium_grid(np.arange(population+1), environment.parameters)
    q, s = states["fill_given_seat"], states["failure"]
    benefit = environment.parameters.college_value+student_weight*environment.parameters.gamma*environment.parameters.value
    values = np.zeros((rounds+1, population+1))
    actions = np.zeros((rounds+1, population+1), dtype=int)
    for r in range(1, rounds+1):
        for n in range(1, population+1):
            ks = np.arange(1, n+1)
            options = (benefit*q[ks]-environment.invitation_cost*ks-environment.round_cost
                       + environment.discount*s[ks]*values[r-1, n-ks])
            index = int(np.argmax(options))
            if options[index] > 1e-13:
                values[r, n], actions[r, n] = options[index], ks[index]
    batches, n = [], population
    for r in range(rounds, 0, -1):
        k = int(actions[r, n])
        if k == 0:
            break
        batches.append(k)
        n -= k
    return dict(values=values, actions=actions, batches=tuple(batches),
                outcome=batch_outcome(batches, environment))


def greedy_policy(population, rounds, environment):
    q = equilibrium_grid(np.arange(population+1), environment.parameters)["fill_given_seat"]
    sizes, n = [], population
    for _ in range(rounds):
        ks = np.arange(1, n+1)
        if not len(ks):
            break
        scores = environment.parameters.college_value*q[ks]-environment.invitation_cost*ks-environment.round_cost
        index = int(np.argmax(scores))
        if scores[index] <= 1e-13:
            break
        k = int(ks[index])
        sizes.append(k)
        n -= k
    return tuple(sizes)


def exact_policy_frontier(population, rounds, environment):
    policies = enumerate_policies(population, rounds)
    outcomes = [batch_outcome(policy, environment) for policy in policies]
    points = np.array([[out["college_utility"], out["student_surplus"]] for out in outcomes])
    efficient = pareto_indices(points)
    return policies, points, efficient
