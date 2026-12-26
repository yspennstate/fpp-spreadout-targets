"""First-passage percolation on the spread-out line: simulations and checks.

Vertices are integers, edges join x<y with y-x <= l, weights are i.i.d. with
P(w > x) = x^(-g) for x >= 1.  Writes three figures and checks.json.
"""
import heapq
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.markersize": 4.5, "pdf.fonttype": 42})


def sample(n, l, g, rng, pad=None):
    """Return weights w[d-1][i] of the edge (i, i+d) on 0..N-1 and the origin index."""
    pad = 60 * l if pad is None else pad
    size = n + 2 * pad
    w = [(1.0 - rng.random(size)) ** (-1.0 / g) for _ in range(l)]
    return w, pad, size


def passage(w, origin, size):
    l = len(w)
    cols = [x.tolist() for x in w]
    dist = [float("inf")] * size
    dist[origin] = 0.0
    heap = [(0.0, origin)]
    done = bytearray(size)
    while heap:
        t, v = heapq.heappop(heap)
        if done[v]:
            continue
        done[v] = 1
        for d in range(1, l + 1):
            col = cols[d - 1]
            u = v + d
            if u < size:
                s = t + col[v]
                if s < dist[u]:
                    dist[u] = s
                    heapq.heappush(heap, (s, u))
            u = v - d
            if u >= 0:
                s = t + col[u]
                if s < dist[u]:
                    dist[u] = s
                    heapq.heappush(heap, (s, u))
    return np.array(dist)


def check_local_bound(w, origin, dist, n):
    """|T(j+1) - T(j) - C_j| <= 6 M_j for range 2, every j in [0, n)."""
    w1, w2 = w
    j = origin + np.arange(n)
    cut = np.minimum(np.minimum(w2[j - 1], w1[j]), w2[j])
    nine = np.stack([w1[j - 2], w1[j - 1], w1[j], w1[j + 1], w1[j + 2],
                     w2[j - 2], w2[j - 1], w2[j], w2[j + 1]])
    fourth = np.sort(nine, axis=0)[-4]
    gap = np.abs(dist[j + 1] - dist[j] - cut)
    slack = 1e-9 * np.abs(dist[j + 1])
    return int(np.sum(gap > 6 * fourth + slack)), float(np.max(gap / fourth))


def spikes(dist, origin, n):
    j = origin + np.arange(2, n)
    return np.maximum(dist[j] - np.maximum(dist[j - 1], dist[j + 1]), 0.0)


def plant_and_check_spikes(w, origin, size, n, l, level, bound, step=50):
    """Plant the event E_m at every step-th vertex m (all 2l edges at m equal to
    level, all other edges inside [m-l, m+l] clipped at bound), then test
    T(m) - max(T(m-1), T(m+1)) >= level - (l+1) * bound."""
    centres = range(step, n - step, step)
    for m in centres:
        v = origin + m
        for d in range(1, l + 1):
            for x in range(v - l, v + l - d + 1):
                if x != v and x + d != v:
                    w[d - 1][x] = min(w[d - 1][x], bound)
            w[d - 1][v] = level
            w[d - 1][v - d] = level
    dist = passage(w, origin, size)
    floor = level - (l + 1) * bound
    gaps = [dist[origin + m] - max(dist[origin + m - 1], dist[origin + m + 1]) for m in centres]
    bad = sum(1 for x in gaps if x < floor - 1e-6)
    return len(gaps), bad, float(min(gaps)), float(floor)


def cut_quantile(n, l, g):
    """a_n with n P(w > a_n)^(l(l+1)/2) = 1."""
    return n ** (1.0 / (g * l * (l + 1) / 2))


def figure_paths(alpha, n, seed):
    fig, axes = plt.subplots(4, 1, figsize=(6.3, 7.6), sharex=True)
    for ax, l in zip(axes, (2, 3, 4, 5)):
        g = alpha / (l * (l + 1) / 2)
        rng = np.random.default_rng([seed, l])
        w, origin, size = sample(n, l, g, rng)
        dist = passage(w, origin, size)[origin:origin + n + 1]
        m = np.arange(n + 1)
        slope = dist[-1] / n
        y = (dist - slope * m) / cut_quantile(n, l, g)
        ax.plot(m / n, y, lw=0.6, color="0.15", rasterized=True)
        ax.set_ylabel(r"$\ell=%d$" % l)
    axes[-1].set_xlabel(r"$t$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "paths.pdf"), dpi=300)
    plt.close(fig)


def figure_spikes(alpha, sizes, reps, seed):
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    table = {}
    styles = {2: ("o", "-"), 3: ("s", "--"), 4: ("^", "-."), 5: ("D", ":")}
    for l, (mark, line) in styles.items():
        g = alpha / (l * (l + 1) / 2)
        med, lo, hi = [], [], []
        for n in sizes:
            vals = []
            for r in range(reps):
                rng = np.random.default_rng([seed, l, n, r])
                w, origin, size = sample(n, l, g, rng)
                dist = passage(w, origin, size)
                vals.append(float(spikes(dist, origin, n).max()) / cut_quantile(n, l, g))
            q = np.quantile(vals, [0.25, 0.5, 0.75])
            lo.append(q[0])
            med.append(q[1])
            hi.append(q[2])
        table[l] = {"sizes": sizes, "median": med, "q25": lo, "q75": hi}
        ax.plot(sizes, med, marker=mark, ls=line, color="0.15", label=r"$\ell=%d$" % l)
        ax.fill_between(sizes, lo, hi, color="0.88", lw=0, zorder=0)
        ref = np.array(sizes, dtype=float) ** (((l + 1) / 4 - 1) / alpha)
        ax.plot(sizes, med[-1] * ref / ref[-1], color="0.6", lw=0.8, ls=(0, (1, 1)))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"largest spike up to $n$, divided by $a_n$")
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "spikes.pdf"))
    plt.close(fig)
    return table


def figure_gauss(g, l, sizes, reps, seed):
    """Largest spike divided by sqrt(n) in the finite-variance window."""
    med, lo, hi = [], [], []
    for n in sizes:
        vals = []
        for r in range(reps):
            rng = np.random.default_rng([seed, l, n, r])
            w, origin, size = sample(n, l, g, rng)
            dist = passage(w, origin, size)
            vals.append(float(spikes(dist, origin, n).max()) / np.sqrt(n))
        q = np.quantile(vals, [0.25, 0.5, 0.75])
        lo.append(q[0])
        med.append(q[1])
        hi.append(q[2])
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.plot(sizes, med, "o-", color="0.15", label="median")
    ax.fill_between(sizes, lo, hi, color="0.88", lw=0, zorder=0, label="quartiles")
    ref = np.array(sizes, dtype=float) ** (1.0 / (2 * l * g) - 0.5)
    ax.plot(sizes, med[0] * ref / ref[0], "--", color="0.45", label=r"slope $1/(2\ell\gamma)-1/2$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"largest spike up to $n$, divided by $\sqrt{n}$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gauss.pdf"))
    plt.close(fig)
    return {"l": l, "g": g, "sizes": sizes, "median": med, "q25": lo, "q75": hi}


def main():
    os.makedirs(OUT, exist_ok=True)
    checks = {"local_bound": [], "spike_lemma": []}
    n = 100000
    for g in (0.2, 0.4, 0.6, 1.5):
        rng = np.random.default_rng([1, int(g * 10)])
        w, origin, size = sample(n, 2, g, rng)
        dist = passage(w, origin, size)
        bad, worst = check_local_bound(w, origin, dist, n)
        checks["local_bound"].append({"g": g, "n": n, "violations": bad, "largest_ratio": worst})
    for l in (2, 3, 4, 5):
        rng = np.random.default_rng([2, l])
        w, origin, size = sample(n, l, 1.0, rng)
        count, bad, low, floor = plant_and_check_spikes(w, origin, size, n, l, 1000.0, 40.0)
        checks["spike_lemma"].append({"l": l, "planted": count, "violations": bad,
                                      "smallest_gap": low, "floor": floor})
    failed = 0
    for row in checks["local_bound"]:
        ok = row["violations"] == 0
        failed += not ok
        print("local bound g=%s: largest |gap|/M4 %.3f, threshold 6: %s"
              % (row["g"], row["largest_ratio"], "PASS" if ok else "FAIL"))
    for row in checks["spike_lemma"]:
        ok = row["violations"] == 0 and row["planted"] > 0 and row["floor"] > 0
        failed += not ok
        print("spike lemma l=%d: %d planted, smallest gap %.1f, floor %.1f: %s"
              % (row["l"], row["planted"], row["smallest_gap"], row["floor"], "PASS" if ok else "FAIL"))
    if failed:
        sys.exit("%d check(s) failed" % failed)
    figure_paths(1.5, 2 ** 16, 7)
    sizes = [2 ** k for k in range(9, 18, 2)]
    checks["spikes"] = figure_spikes(1.5, sizes, 40, 11)
    print("spikes done")
    checks["gauss"] = figure_gauss(0.07, 8, sizes, 40, 13)
    with open(os.path.join(OUT, "checks.json"), "w") as f:
        json.dump(checks, f, indent=1)
    print("done")


if __name__ == "__main__":
    main()
