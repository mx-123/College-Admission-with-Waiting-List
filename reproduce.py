import csv
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

from dynamic_programming import exact_policy_frontier, greedy_policy, solve_dp
from multistage import BatchEnvironment, balanced_batches, batch_outcome, reliability_exponents
from pareto import pareto_indices, supported_frontier, weighted_choice
from waitlist_model import Parameters, equilibrium_grid, optimize_grid, simulate

matplotlib.use("Agg")
from matplotlib import pyplot as plt


RESULTS = Path(__file__).resolve().parent / "results"


def save_figure(figure, name):
    figure.savefig(RESULTS / f"{name}.pdf")
    plt.close(figure)


def save_table(name, rows):
    with (RESULTS / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def utility_points(grid, parameters, cost):
    college = parameters.private_benefit * grid["fill_given_seat"] - cost * grid["k"]
    return np.column_stack((college, grid["student_surplus"]))


def static_policies(parameters, cost, grid):
    sizes = np.arange(121)
    baseline = {name: values[sizes] for name, values in grid.items()}
    points = utility_points(baseline, parameters, cost)
    college = optimize_grid(baseline, parameters.private_benefit, cost)["k"]
    welfare = optimize_grid(baseline, parameters.social_benefit, cost)["k"]
    subsidy = parameters.gamma * parameters.value
    subsidized = optimize_grid(baseline, parameters.theta * (parameters.college_value + subsidy), cost)["k"]
    efficient = pareto_indices(points)
    save_table("static_outcomes", [
        dict(policy=label, k=k, p=grid["p"][k], Q=grid["fill_given_seat"][k],
             U_C=points[k, 0], U_S=points[k, 1], W=points[k].sum())
        for label, k in [("College", college), ("Welfare", welfare)]
    ])

    example = Parameters(theta=1, value=0.9, cost_scale=1)
    alternate = utility_points(equilibrium_grid(np.arange(6), example), example, 0.05)
    alternate_efficient = pareto_indices(alternate)
    vertices, supported = supported_frontier(alternate)
    weights = np.r_[0, np.logspace(-2, 3, 220)]

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    axes[0].scatter(*points.T, s=10, color="0.7", label="Feasible")
    axes[0].plot(*points[efficient].T, label="Pareto")
    axes[0].scatter(*points[college], marker="s", label="College")
    axes[0].scatter(*points[welfare], marker="*", label="Welfare")
    axes[0].set(xlabel="College utility", ylabel="Student surplus", title="Static baseline")
    axes[0].legend(fontsize=8)
    axes[1].scatter(*alternate[alternate_efficient].T)
    axes[1].plot(*alternate[vertices].T, "--", label="Public randomization")
    for k in alternate_efficient:
        axes[1].annotate(f"k={k}", alternate[k], xytext=(4, 4), textcoords="offset points")
    axes[1].set(xlabel="College utility", ylabel="Student surplus", title="Unsupported efficient k=4")
    axes[1].margins(0.2)
    axes[1].legend(fontsize=8)
    axes[2].step(weights, [weighted_choice(points, w) for w in weights], where="post")
    axes[2].set_xscale("symlog", linthresh=0.1)
    axes[2].set(xlabel="Student-surplus weight", ylabel="Optimal count", title="Weighted objective")
    save_figure(figure, "pareto")

    costs = np.logspace(-7, -1, 41)
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for label, benefit in [("College", parameters.private_benefit), ("Welfare", parameters.social_benefit)]:
        counts = [optimize_grid(grid, benefit, price)["k"] for price in costs]
        axes[0].loglog(costs, counts, label=label)
    axes[0].set(xlabel="Invitation cost", ylabel="Optimal count", title="Cost sensitivity")
    axes[0].legend()
    axes[1].plot(sizes, points[:, 0], label="College utility")
    axes[1].plot(sizes, points.sum(axis=1), label="Welfare")
    for k in (college, welfare):
        axes[1].axvline(k, color="0.5", linestyle=":")
    axes[1].set(xlabel="Invitations", ylabel="Expected payoff", title="Baseline objectives")
    axes[1].legend()
    save_figure(figure, "static_policy")
    print(f"Static optima: college {college}, welfare {welfare}")
    print(f"College optimum with an admission subsidy of {subsidy:g}: {subsidized}")
    print(f"Pareto example: efficient {alternate_efficient.tolist()}, supported {supported.tolist()}")


def equilibrium_simulation(parameters, cost, grid):
    repetitions = 200_000
    sizes = [4, 16, 23, 64]
    rng = np.random.default_rng(2112026)
    profiles = [simulate(k, parameters, cost, repetitions, rng)["fill"] for k in sizes]
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    axes[0].errorbar(sizes, [row["mean"] for row in profiles],
                     yerr=[1.96 * row["se"] for row in profiles], fmt="o", capsize=3,
                     label="Simulation (95% MC interval)")
    axes[0].plot(sizes, grid["fill"][sizes], "x", label="Exact")
    axes[0].set(xlabel="Invitations", ylabel="Unconditional fill probability", title="Independent profiles")
    axes[0].legend(fontsize=8)

    rng = np.random.default_rng(2112027)
    k = 16
    cutoff = grid["cutoff"][k]
    rivals = rng.binomial(k - 1, grid["p"][k], repetitions)
    rewards = parameters.value * (rng.random(repetitions) < parameters.theta / (1 + rivals))
    ratios = np.array([0.5, 1, 1.5])
    cost_range = np.array([0.4, 1.6])
    axes[1].plot(cost_range, (1 - cost_range) * cutoff, label="Exact entry payoff")
    axes[1].errorbar(ratios, rewards.mean() - ratios * cutoff,
                     yerr=1.96 * rewards.std(ddof=1) / np.sqrt(repetitions), fmt="o", capsize=3,
                     label="Simulation (95% MC interval)")
    axes[1].axhline(0, color="0.5", linewidth=0.8)
    axes[1].set(xlabel="Own cost / cutoff", ylabel="Expected payoff from entry", title="Unilateral entry")
    axes[1].legend(fontsize=8)
    save_figure(figure, "equilibrium_simulation")


def asymptotic_reliability(parameters, grid):
    sizes = np.unique(np.rint(np.logspace(1, 8, 120))).astype(int)
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for beta in (0.5, 1, 2):
        model = replace(parameters, beta=beta)
        exponent = -equilibrium_grid(sizes, model)["log_failure"]
        leading = model.alpha ** model.eta * sizes ** model.gamma
        axes[0].semilogx(sizes, exponent / leading, label=f"β = {beta:g}")
    axes[0].set(xlabel="Invitations", ylabel="Log failure exponent / leading term", title="Equilibrium scaling")
    axes[0].legend()

    powers = [2, 4, 8, 12, 20, 30]
    exponents = np.array(powers) * np.log(10)
    counts = np.searchsorted(-grid["log_failure"], exponents)
    fixed = np.ceil(exponents / -np.log1p(-parameters.alpha)).astype(int)
    leading = parameters.alpha ** (-parameters.beta) * exponents ** (parameters.beta + 1)
    ratios = counts / leading
    save_table("reliability", [
        dict(delta=10.0 ** (-power), strategic=k, fixed=k_fixed, leading_ratio=ratio)
        for power, k, k_fixed, ratio in zip(powers, counts, fixed, ratios)
    ])
    axes[1].plot(powers, ratios, "o-")
    axes[1].set(xlabel="x for failure target δ = 10⁻ˣ", ylabel="Strategic count / leading term",
                title="Reliability inversion")
    for axis in axes:
        axis.axhline(1, color="0.5", linestyle=":")
    save_figure(figure, "asymptotic_reliability")


def multistage_reliability(parameters):
    budgets = np.arange(1, 121)
    exponents = reliability_exponents(120, 8, parameters)
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for rounds in (1, 2, 4, 8):
        axes[0].semilogy(budgets, np.exp(-exponents[rounds, 1:]), label=f"At most R = {rounds}")
    singleton_failure = np.exp(-exponents[1, 1])
    axes[0].semilogy(budgets, singleton_failure ** budgets, "--", label="Sequential, R = K")
    axes[0].set(xlabel="Worst-case invitation budget", ylabel="Failure probability", title="Finite-budget optimum")
    axes[0].legend(fontsize=8)

    large_budgets = np.unique(np.rint(np.logspace(2, 6, 90))).astype(int)
    for rounds in (1, 2, 4):
        batches = np.array([balanced_batches(int(budget), rounds) for budget in large_budgets])
        log_failure = equilibrium_grid(batches.ravel(), parameters)["log_failure"]
        balanced = -log_failure.reshape(batches.shape).sum(axis=1)
        leading = (parameters.alpha * rounds) ** parameters.eta * large_budgets ** parameters.gamma
        axes[1].semilogx(large_budgets, balanced / leading, label=f"Balanced, R = {rounds}")
    axes[1].axhline(1, color="0.5", linestyle=":")
    axes[1].set(xlabel="Worst-case invitation budget", ylabel="Log failure exponent / leading term",
                title="Fixed-R asymptotics")
    axes[1].legend(fontsize=8)
    save_figure(figure, "multistage_reliability")
    example = Parameters(theta=1, value=0.9, cost_scale=1)
    failure = equilibrium_grid(np.arange(4), example)["failure"]
    print(f"Finite-budget failure: (1, 3) = {failure[1] * failure[3]:.5f}, (2, 2) = {failure[2] ** 2:.5f}")


def dynamic_policies(environment):
    population, rounds = 40, 8
    policies = {
        "Static": solve_dp(population, 1, environment)["batches"],
        "Equal": balanced_batches(population, rounds),
        "Greedy": greedy_policy(population, rounds, environment),
        "College DP": solve_dp(population, rounds, environment)["batches"],
        "Welfare DP": solve_dp(population, rounds, environment, student_weight=1)["batches"],
        "Sequential": (1,) * rounds,
    }
    rows = []
    for name, batches in policies.items():
        outcome = batch_outcome(batches, environment)
        rows.append(dict(policy=name, batches=",".join(map(str, batches)), failure=outcome["failure"],
                         E_N=outcome["expected_invitations"], E_H=outcome["expected_rounds"],
                         U_C=outcome["college_utility"], U_S=outcome["student_surplus"], W=outcome["welfare"]))
    save_table("dynamic_outcomes", rows)

    figure, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for axis, key, label in zip(axes, ("U_C", "E_N"), ("College utility", "Expected invitations")):
        axis.bar(list(policies), [row[key] for row in rows])
        axis.tick_params(axis="x", labelrotation=35)
        axis.set_ylabel(label)
    axes[0].set_ylim(0.8, 0.96)
    save_figure(figure, "dynamic_comparison")

    small = replace(environment, invitation_cost=0.04)
    feasible, points, efficient = exact_policy_frontier(12, 4, small)
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    axes[0].scatter(*points.T, s=8, color="0.7", label=f"All {len(feasible)} policies")
    axes[0].scatter(*points[efficient].T, s=17, label=f"{len(efficient)} efficient policies")
    axes[0].set(xlabel="College utility", ylabel="Student surplus", title="Dynamic Pareto frontier")
    axes[0].legend(fontsize=8)
    for cost in (0, 0.03, 0.1):
        values = solve_dp(population, 12, replace(environment, round_cost=cost))["values"]
        axes[1].plot(np.arange(1, 13), values[1:, population], ".-", label=f"h = {cost:g}")
    axes[1].set(xlabel="Available rounds", ylabel="Optimal college value", title="Deadline and round cost")
    axes[1].legend(fontsize=8)
    save_figure(figure, "dynamic_frontier")
    print(f"College-optimal multistage policy: {policies['College DP']}")


def main():
    RESULTS.mkdir(exist_ok=True)
    parameters = Parameters()
    cost = 0.005
    grid = equilibrium_grid(np.arange(100_001), parameters)
    static_policies(parameters, cost, grid)
    equilibrium_simulation(parameters, cost, grid)
    asymptotic_reliability(parameters, grid)
    environment = BatchEnvironment(parameters=replace(parameters, theta=1), round_cost=0.03)
    multistage_reliability(environment.parameters)
    dynamic_policies(environment)
    print(f"Results written to {RESULTS}")


if __name__ == "__main__":
    main()
