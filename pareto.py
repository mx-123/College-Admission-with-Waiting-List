import numpy as np


def pareto_indices(points, tolerance=1e-11):
    points = np.asarray(points, dtype=float)
    order = np.lexsort((-points[:, 0], -points[:, 1]))
    keep, best = [], -np.inf
    at = 0
    while at < len(order):
        end = at + 1
        while end < len(order) and abs(points[order[end], 1]-points[order[at], 1]) <= tolerance:
            end += 1
        group = order[at:end]
        largest = points[group, 0].max()
        if largest > best + tolerance:
            keep.extend(int(i) for i in group if points[i, 0] >= largest-tolerance)
        best = max(best, largest)
        at = end
    return np.array(sorted(keep), dtype=int)


def supported_frontier(points, tolerance=1e-10):
    points = np.asarray(points, dtype=float)
    efficient = pareto_indices(points, tolerance)
    order = sorted(efficient, key=lambda i: (points[i, 1], -points[i, 0]))
    vertices = []
    for i in order:
        if vertices and np.linalg.norm(points[i]-points[vertices[-1]]) <= tolerance:
            continue
        while len(vertices) >= 2:
            a, b = points[vertices[-2]], points[vertices[-1]]
            cross = (b[1]-a[1])*(points[i, 0]-b[0])-(b[0]-a[0])*(points[i, 1]-b[1])
            if cross < -tolerance:
                break
            vertices.pop()
        vertices.append(int(i))
    supported = []
    for i in efficient:
        if len(vertices) == 1:
            on_hull = np.linalg.norm(points[i]-points[vertices[0]]) <= tolerance
        else:
            on_hull = False
            for left, right in zip(vertices[:-1], vertices[1:]):
                lo, hi = points[left], points[right]
                if lo[1]-tolerance <= points[i, 1] <= hi[1]+tolerance:
                    w = (points[i, 1]-lo[1])/(hi[1]-lo[1])
                    on_hull = abs(points[i, 0]-((1-w)*lo[0]+w*hi[0])) <= tolerance
                    if on_hull:
                        break
        if on_hull:
            supported.append(int(i))
    return np.array(vertices, dtype=int), np.array(supported, dtype=int)


def weighted_choice(points, weight, tolerance=1e-11):
    points = np.asarray(points, dtype=float)
    values = points[:, 0]+weight*points[:, 1]
    tied = np.flatnonzero(values >= values.max()-tolerance)
    return int(tied[np.argmax(points[tied, 1])])
