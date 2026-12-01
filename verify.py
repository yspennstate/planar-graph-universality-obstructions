#!/usr/bin/env python3
"""Finite independent checks for planar_graph_universality_obstructions; no finite test proves an asymptotic theorem.

Run: OMP_NUM_THREADS=1 python3 verify.py > VERIFICATION.txt 2>&1
Python >=3.10; dependencies: networkx, numpy, matplotlib.
All output/artifacts are relative to this script. No network or OS-specific APIs.
"""
import os
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, permutations
from math import comb, exp, factorial, lgamma, log, log1p, sqrt
from pathlib import Path
import hashlib
import json
import platform
import sys
import time

import networkx as nx
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SEED = 393171
RNG = np.random.default_rng(SEED)
RESULTS = {}


def report(*args):
    print(*args, flush=True)


def density_cap(delta):
    return {0: Q(0), 1: Q(1), 2: Q(3, 2), 3: Q(2),
            4: Q(12, 5), 5: Q(30, 11)}.get(delta, Q(3))


def induced_density_scan(g):
    """All vertex subsets; induced graphs dominate every edge-deleted subgraph."""
    vertices = list(g)
    n = len(vertices)
    adj = [sum(1 << j for j in range(n) if g.has_edge(vertices[i], vertices[j]))
           for i in range(n)]
    edges = [0] * (1 << n)
    best = Q(0)
    proper = Q(0)
    for mask in range(1, 1 << n):
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rest = mask ^ lsb
        edges[mask] = edges[rest] + (adj[i] & rest).bit_count()
        if mask.bit_count() >= 2:
            val = Q(edges[mask], mask.bit_count() - 1)
            best = max(best, val)
            if mask != (1 << n) - 1:
                proper = max(proper, val)
    return best, proper


def tube(k):
    """Independent edge description of a capped triangular cylinder T_k."""
    assert k >= 1
    g = nx.Graph()
    g.add_nodes_from(range(3 * k + 2))
    for i in range(k):
        for j in range(3):
            g.add_edge(3 * i + j, 3 * i + (j + 1) % 3)
            if i + 1 < k:
                g.add_edge(3 * i + j, 3 * (i + 1) + j)
                g.add_edge(3 * i + j, 3 * (i + 1) + (j + 1) % 3)
    for j in range(3):
        g.add_edge(3 * k, j)
        g.add_edge(3 * k + 1, 3 * (k - 1) + j)
    return g


def check_density_and_tubes():
    report("\n[1] Exact density profile: exhaustive graph atlas through 7 vertices")
    atlas = nx.graph_atlas_g()
    planar = [g for g in atlas if nx.check_planarity(g)[0]]
    checked = 0
    maxima = {d: Q(0) for d in range(8)}
    for g in planar:
        if len(g) < 2:
            continue
        degree = max(dict(g.degree()).values(), default=0)
        best, _ = induced_density_scan(g)
        assert best <= density_cap(degree), (g, best, degree)
        for delta in range(degree, 8):
            maxima[delta] = max(maxima[delta], best)
        checked += 1
    report("atlas graphs =", len(atlas), "; planar graphs =", len(planar),
           "; nontrivial planar graphs checked =", checked)
    report("observed m1 maxima (finite atlas only):", {d: str(v) for d, v in maxima.items()})
    # Check the analytic envelope on many integer orders, using exact arithmetic.
    for delta in range(1, 13):
        for v in range(2, 2001):
            cap_edges = min(Q(v * (v - 1), 2), Q(delta * v, 2))
            if v >= 3:
                cap_edges = min(cap_edges, Q(3 * v - 6))
            assert cap_edges / (v - 1) <= density_cap(delta)
    report("Euler/degree/clique envelope checked for Delta=1..12, v=2..2000")
    graphs = [nx.complete_graph(2), nx.complete_graph(3), nx.complete_graph(4),
              nx.octahedral_graph(), nx.icosahedral_graph()]
    rows = []
    for delta, g in enumerate(graphs, start=1):
        h, e = len(g), g.number_of_edges()
        best, proper = induced_density_scan(g)
        a = sum(1 for _ in nx.algorithms.isomorphism.GraphMatcher(g, g).isomorphisms_iter())
        assert nx.check_planarity(g)[0]
        assert max(dict(g.degree()).values()) == delta
        assert best == density_cap(delta) == Q(e, h - 1)
        # Proper edge-deletions on the full vertex set also strictly lower density.
        assert max(proper, Q(e - 1, h - 1)) < best
        assert a == [2, 6, 24, 48, 120][delta - 1]
        row = dict(delta=delta, v=h, e=e, aut=a, m1=str(best),
                   proper_induced_max=str(proper), exponent=str(Q(h - 1, e)),
                   sharp_constant_base=str(Q(a, h)))
        rows.append(row)
        report("witness:", row)
    RESULTS["density_witnesses"] = rows

    report("\n[2] Capped cylinders, all triangular faces and padded spanning witnesses")
    for k in range(1, 61):
        g = tube(k)
        ok, embedding = nx.check_planarity(g)
        assert ok and nx.is_connected(g)
        assert len(g) == 3 * k + 2 and g.number_of_edges() == 9 * k
        assert max(dict(g.degree()).values()) <= 6
        seen = set()
        face_sizes = []
        for u, v in embedding.edges():
            if (u, v) not in seen:
                face_sizes.append(len(embedding.traverse_face(u, v, seen)))
        assert len(face_sizes) == 6 * k and set(face_sizes) == {3}
        assert Q(g.number_of_edges(), len(g) - 1) == Q(3) - Q(3, 3 * k + 1)
        if k <= 3:
            assert induced_density_scan(g)[0] == Q(9 * k, 3 * k + 1)
    for n in range(5, 501):
        k = (n - 2) // 3
        s = 3 * k + 2
        e = 9 * k
        assert 0 <= n - s <= 2 and 3 * n - 12 <= e <= 3 * n - 6
    report("T_k checked k=1..60 (up to 182 vertices); padded order n=5..500")
    constants = [1.0, 1.3, exp(1 / 3) * .99, exp(1 / 3) * 1.01]
    table = []
    for n in (101, 1001, 10001):
        e = 9 * ((n - 2) // 3)
        vals = [lgamma(n + 1) + e * (log(c) - log(n) / 3) for c in constants]
        table.append(dict(n=n, c_values=constants, log_first_moment_bounds=vals))
        report("n =", n, "log(n! p^e) for c =", constants, ":", [round(x, 5) for x in vals])
    RESULTS["first_moment"] = table


def root_moments(N, m, d, p):
    """Exact formulas, rational when p is Fraction."""
    M = comb(N, d)
    a = 1 - p ** d
    mu = M * a ** m
    f2 = 0
    for r in range(d):
        if d - r <= N - d:
            count = comb(d, r) * comb(N - d, d - r)
            f2 += M * count * (1 - 2 * p ** d + p ** (2 * d - r)) ** m
    return mu, f2


def root_distribution(N, m, d):
    """Enumerate every bipartite edge configuration; independent of moment formula."""
    subsets = list(combinations(range(N), d))
    hist = Counter()
    for host in range(1 << (N * m)):
        neighbors = [(host >> (i * m)) & ((1 << m) - 1) for i in range(N)]
        z = 0
        for s in subsets:
            common = (1 << m) - 1
            for i in s:
                common &= neighbors[i]
            z += common == 0
        hist[(host.bit_count(), z)] += 1
    return hist


def falling(x, t):
    out = 1
    for i in range(t):
        out *= x - i
    return out


def ie_factorial_moment(N, m, d, p, t):
    """Direct inclusion/exclusion for all ordered t-tuples, t<=3 in checks."""
    total = 0
    for ss in permutations([frozenset(s) for s in combinations(range(N), d)], t):
        avoid = 0
        for mask in range(1 << t):
            union = set()
            for i in range(t):
                if mask & (1 << i):
                    union.update(ss[i])
            avoid += (-1) ** mask.bit_count() * p ** len(union)
        total += avoid ** m
    return total


def check_roots():
    report("\n[3] Exhaustive rooted-star laws and finite probability bounds")
    cases = [(3, 2, 1), (3, 3, 2), (4, 3, 2), (4, 3, 3), (3, 2, 3)]
    total_hosts = 0
    for N, m, d in cases:
        hist = root_distribution(N, m, d)
        total_hosts += 1 << (N * m)
        for p in (Q(0), Q(1, 5), Q(1, 2), Q(4, 5), Q(1)):
            weight = {(e, z): count * p ** e * (1 - p) ** (N * m - e)
                      for (e, z), count in hist.items()}
            assert sum(weight.values()) == 1
            mu = sum(z * w for (e, z), w in weight.items())
            f2 = sum(z * (z - 1) * w for (e, z), w in weight.items())
            assert (mu, f2) == root_moments(N, m, d, p)
            success = sum(w for (e, z), w in weight.items() if z == 0)
            if mu:
                lower = max(Q(0), 1 - mu)
                upper = 1 - mu ** 2 / (mu + f2)
                assert lower <= success <= upper
            else:
                assert success == 1
            for t in (1, 2, 3):
                exact = sum(falling(z, t) * w for (e, z), w in weight.items())
                assert exact == ie_factorial_moment(N, m, d, p, t)
        report("N,m,d =", (N, m, d), "; configurations =", 1 << (N * m),
               "; exact rational moments t=1,2,3 and probability bounds PASS")
    report("Total bipartite configurations =", total_hosts)
    # The distinction between rooted and ordinary containment is checked explicitly.
    d = 4
    g = nx.Graph()
    g.add_nodes_from(range(2 * d + 1))
    g.add_edges_from((2 * d, i) for i in range(d))
    assert nx.algorithms.isomorphism.GraphMatcher(g, nx.star_graph(d)).subgraph_is_monomorphic()
    assert set.intersection(*(set(g[i]) for i in range(d, 2 * d))) == set()
    report("Planar K_1,4 host has an ordinary star and an unextendable prescribed leaf set: PASS")

    report("\n[4] Exact first/second factorial moments along the critical window")
    convergence = []
    for d in (1, 2, 3, 4):
        lam = 1 / factorial(d)
        for N in (10**3, 10**6, 10**12, 10**24, 10**48):
            m = N
            q = d * log(N) / m
            p = q ** (1 / d)
            # Stable exact ratios avoid loss from (1-q)^m at huge N.
            mu = exp(sum(log(N - j) for j in range(d)) - lgamma(d + 1)
                     + m * log1p(-q))
            ratio = 0.0
            for r in range(d):
                if d - r > N - d:
                    continue
                coefficient = comb(d, r) * comb(N - d, d - r) / comb(N, d)
                b = p ** (2 * d - r)
                # log[(1-2q+b)/(1-q)^2] = log(1+(b-q^2)/(1-q)^2)
                exponent = m * log1p((b - q * q) / ((1 - q) ** 2))
                ratio += coefficient * exp(exponent)
            assert mu > 0 and ratio >= 0
            convergence.append(dict(d=d, N=str(N), mu=mu,
                                    poisson_mean=lam, f2_over_mu2=ratio))
            report("d=%d N=%s EZ=%.10g target=%.10g E(Z)_2/(EZ)^2=%.10g" %
                   (d, N, mu, lam, ratio))
        assert abs(mu / lam - 1) < 1e-10
        assert abs(ratio - 1) < 1e-6
    RESULTS["root_moment_convergence"] = convergence


def root_graph_patterns(N, rgraph):
    d = len(rgraph)
    edge_index = {uv: i for i, uv in enumerate(combinations(range(N), 2))}
    patterns = set()
    for image in permutations(range(N), d):
        vertex_mask = sum(1 << i for i in image)
        edge_mask = 0
        for u, v in rgraph.edges():
            edge_mask |= 1 << edge_index[tuple(sorted((image[u], image[v])))]
        patterns.add((vertex_mask, edge_mask))
    return sorted(patterns)


def cone_moment_from_patterns(patterns, m, p, t):
    total = 0
    for chosen in permutations(patterns, t):
        required_edges = 0
        for _, edges in chosen:
            required_edges |= edges
        avoid = 0
        for mask in range(1 << t):
            vertex_union = 0
            for i in range(t):
                if mask & (1 << i):
                    vertex_union |= chosen[i][0]
            avoid += (-1) ** mask.bit_count() * p ** vertex_union.bit_count()
        total += p ** required_edges.bit_count() * avoid ** m
    return total


def check_rooted_cones():
    report("\n[4b] Present root graphs: general cone theorem and planar wheel barrier")
    cases = [("triangle", nx.cycle_graph(3)), ("square", nx.cycle_graph(4)),
             ("edge plus isolated root", nx.empty_graph(3))]
    cases[-1][1].add_edge(0, 1)
    for name, rgraph in cases:
        N, m, d = 4, 2, len(rgraph)
        patterns = root_graph_patterns(N, rgraph)
        E = comb(N, 2)
        hist = Counter()
        # Every internal-root graph and every reservoir bipartite graph independently.
        for internal in range(1 << E):
            present_sets = [v for v, edges in patterns if internal & edges == edges]
            for cross in range(1 << (N * m)):
                neighborhoods = [(cross >> (i * m)) & ((1 << m) - 1) for i in range(N)]
                bad = 0
                for vmask in present_sets:
                    common = (1 << m) - 1
                    for i in range(N):
                        if vmask & (1 << i):
                            common &= neighborhoods[i]
                    bad += common == 0
                hist[(internal.bit_count() + cross.bit_count(), bad)] += 1
        aut = sum(1 for _ in nx.algorithms.isomorphism.GraphMatcher(rgraph, rgraph).isomorphisms_iter())
        for p in (Q(0), Q(1, 5), Q(1, 2), Q(4, 5), Q(1)):
            weights = {(e, z): count * p ** e * (1 - p) ** (E + N * m - e)
                       for (e, z), count in hist.items()}
            assert sum(weights.values()) == 1
            mean = sum(z * w for (_, z), w in weights.items())
            formula = Q(factorial(N), factorial(N - d) * aut) * p ** rgraph.number_of_edges() * (1 - p ** d) ** m
            assert mean == formula
            present_mean = Q(factorial(N), factorial(N - d) * aut) * p ** rgraph.number_of_edges()
            assert present_mean - mean <= m * p ** d * present_mean
            for t in (1, 2, 3):
                exact = sum(falling(z, t) * w for (_, z), w in weights.items())
                assert exact == cone_moment_from_patterns(patterns, m, p, t)
        # Test the asymptotic overlap exponent with all pairs and triples of root copies.
        a = Q(d) - Q(rgraph.number_of_edges(), d)
        checked_patterns = 0
        for t in (2, 3):
            for chosen in permutations(patterns, t):
                vertices = edges = 0
                root_sets = set()
                disjoint = True
                for vs, es in chosen:
                    disjoint &= vertices & vs == 0
                    vertices |= vs
                    edges |= es
                    root_sets.add(vs)
                exponent = Q(vertices.bit_count()) - Q(edges.bit_count(), d) - len(root_sets) * a
                assert exponent <= 0
                assert (exponent == 0) == disjoint
                if not disjoint:
                    assert exponent <= -Q(1, d)
                if t == 2 and not disjoint:
                    for gamma in (a / 2, 3 * a / 4):
                        relative = (Q(vertices.bit_count()) - Q(edges.bit_count(), d)
                                    - len(root_sets) * gamma - 2 * (a - gamma))
                        assert relative < 0
                checked_patterns += 1
        report(name, ":", 1 << (E + N * m), "hosts; rational t=1,2,3 moments PASS;",
               checked_patterns, "overlap patterns PASS")
    # Adding internal root edges can break this property. Do not use monotonicity!
    rim = nx.cycle_graph(3)
    patterns = root_graph_patterns(3, rim)
    def all_extend(internal, spokes):
        return all((internal & edges != edges) or (spokes & vertices == vertices)
                   for vertices, edges in patterns)
    assert all_extend(0, 0)
    assert not all_extend(7, 0)
    assert all_extend(7, 7)
    report("Cone property is NOT monotone: empty -> bad rim -> completed cone; PASS")
    # Independent overlap check used for the sparse-wheel proposition.
    sparse_pattern_count = 0
    for d in (3, 4, 5):
        pats = root_graph_patterns(d + 1, nx.cycle_graph(d))
        for first, second in combinations(pats, 2):
            r = (first[0] & second[0]).bit_count()
            s = (first[1] & second[1]).bit_count()
            if r:
                assert s <= r - 1
            sparse_pattern_count += 1
    report("Sparse wheel common-edge forest inequality checked on", sparse_pattern_count, "cycle pairs")
    rows = []
    for d in (3, 4, 5, 6):
        for N in (10**3, 10**6, 10**12):
            m = N
            L = (d - 1) * log(N) + log(log(N))
            q = L / m
            mu = exp(sum(log(N - j) for j in range(d)) - log(2 * d)
                     + log(q) + m * log1p(-q))
            target = (d - 1) / (2 * d)
            row = dict(d=d, N=N, L=L, exact_mean=mu, limiting_mean=target)
            rows.append(row)
            report("wheel critical mean:", row)
    RESULTS["wheel_critical_means"] = rows
    general_rows = []
    for name, rgraph in cases + [("K4", nx.complete_graph(4))]:
        d, b = len(rgraph), rgraph.number_of_edges()
        aut = sum(1 for _ in nx.algorithms.isomorphism.GraphMatcher(rgraph, rgraph).isomorphisms_iter())
        a = d - b / d
        for rho in (1, 3):
            N = 10**24
            m = rho * N
            L = a * log(N) + b / d * log(log(N))
            q = L / m
            mu = exp(sum(log(N - j) for j in range(d)) - log(aut)
                     + b / d * log(q) + m * log1p(-q))
            target = (a / rho) ** (b / d) / aut
            row = dict(root=name, rho=rho, N=str(N), exact_mean=mu, limit=target)
            general_rows.append(row)
            report("general cone critical mean:", row)
    RESULTS["general_cone_critical_means"] = general_rows


def graph_masks(g, n):
    """All distinct labelled embeddings on n vertices, using explicit permutations."""
    edges = list(combinations(range(n), 2))
    index = {pair: i for i, pair in enumerate(edges)}
    out = set()
    for perm in permutations(range(n)):
        mask = 0
        for u, v in g.edges():
            pair = tuple(sorted((perm[u], perm[v])))
            mask |= 1 << index[pair]
        out.add(mask)
    return out


def all_superset_events(patterns, edge_count):
    has = [False] * (1 << edge_count)
    for pattern in patterns:
        has[pattern] = True
    # Boolean subset zeta transform gives existence of ANY required subgraph.
    for bit in range(edge_count):
        for host in range(1 << edge_count):
            if host & (1 << bit):
                has[host] |= has[host ^ (1 << bit)]
    return has


def check_small_universality():
    report("\n[5] Full unlabelled-target / labelled-host universality enumeration n=1..5")
    rows = []
    for n in range(1, 6):
        targets = [g for g in nx.graph_atlas_g() if len(g) == n and nx.check_planarity(g)[0]]
        E = comb(n, 2)
        events = [(max(dict(g.degree()).values(), default=0), g.number_of_edges(),
                   all_superset_events(graph_masks(g, n), E)) for g in targets]
        for delta in range(0, min(n, 5)):
            chosen = [event for degree, _, event in events if degree <= delta]
            universal = [all(event[host] for event in chosen) for host in range(1 << E)]
            counts = [0] * (E + 1)
            for host, good in enumerate(universal):
                if good:
                    counts[host.bit_count()] += 1
                for bit in range(E):
                    assert not good or universal[host | (1 << bit)]
            if delta == 0:
                assert all(universal)
            if delta == 1:
                matching = nx.Graph()
                matching.add_nodes_from(range(n))
                matching.add_edges_from((i, i + 1) for i in range(0, n - 1, 2))
                assert universal == all_superset_events(graph_masks(matching, n), E)
            p = Q(1, 2)
            prob = Q(sum(counts), 1 << E)
            # Packing first-moment bound on actual universality for each applicable witness.
            for h in (nx.complete_graph(2), nx.complete_graph(3), nx.complete_graph(4)):
                v, e = len(h), h.number_of_edges()
                if n >= v and v - 1 <= delta:
                    a = factorial(v)
                    expected_copies = Q(factorial(n), factorial(n - v) * a) * p ** e
                    assert prob <= expected_copies / (n // v)
            row = dict(n=n, delta=delta, targets=len(chosen), counts_by_host_edges=counts,
                       universal_probability_at_half=str(prob))
            rows.append(row)
            report(row)
        # Check fixed-target first moment (count distinct copies, not just vertex sets).
        for degree, e, event in events:
            # graph_masks count reconstructed from minimal successful hosts of exactly e edges.
            copies = sum(event[mask] for mask in range(1 << E) if mask.bit_count() == e)
            for p in (Q(1, 5), Q(1, 2), Q(4, 5)):
                actual = sum(p ** host.bit_count() * (1 - p) ** (E - host.bit_count())
                             for host in range(1 << E) if event[host])
                assert actual <= copies * p ** e
    RESULTS["small_universality"] = rows
    report("All finite monotonicity, Delta<=1 characterization, packing and fixed-target bounds PASS")


def simulate_and_plot():
    report("\n[6] Seeded measurements; illustrative, not proofs")
    N, m, d, trials = 128, 2048, 2, 400
    simulation = []
    for c in (-2.0, -1.0, 0.0, 1.0, 2.0):
        p = ((d * log(N) + c) / m) ** (1 / d)
        zs = []
        for _ in range(trials):
            bits = np.packbits(RNG.random((N, m)) < p, axis=1)
            neighbors = [int.from_bytes(row.tobytes(), "little") for row in bits]
            z = sum((neighbors[i] & neighbors[j]) == 0
                    for i in range(N) for j in range(i))
            zs.append(z)
        mu, f2 = root_moments(N, m, d, p)
        var = f2 + mu - mu * mu
        mean = float(np.mean(zs))
        success = sum(z == 0 for z in zs) / trials
        # A deliberately broad diagnostic for implementation errors; not a statistical proof.
        assert abs(mean - mu) <= 8 * sqrt(max(var, 0) / trials) + .02
        row = dict(N=N, m=m, d=d, c=c, trials=trials, p=p, measured_mean=mean,
                   exact_mean=mu, measured_success=success,
                   asymptotic_poisson_success=exp(-exp(-c) / factorial(d)))
        simulation.append(row)
        report(row)
    RESULTS["simulation"] = simulation
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    cs = np.linspace(-3, 3, 240)
    ax.plot(cs, np.exp(-np.exp(-cs) / 2), label="Proved limiting curve (d=2)")
    xx = [r["c"] for r in simulation]
    yy = [r["measured_success"] for r in simulation]
    err = [1.96 * sqrt(y * (1 - y) / trials) for y in yy]
    ax.errorbar(xx, yy, yerr=err, fmt="o", capsize=4,
                label=f"Seeded measurements: N={N}, m={m}, {trials} trials")
    ax.set(xlabel=r"c in $m p^2=2\log N+c$", ylabel="Probability all root pairs extend",
           ylim=(-.02, 1.02), title="Arbitrary-root completion has its own threshold")
    ax.legend(fontsize=8, loc="lower right")
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / ("rooted_window." + suffix))
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), constrained_layout=True)
    for ax, (name, g, density) in zip(axes, [
        ("Tetrahedron", nx.complete_graph(4), "2"),
        ("Octahedron", nx.octahedral_graph(), "12/5"),
        ("Icosahedron", nx.icosahedral_graph(), "30/11")]):
        nx.draw_networkx(g, pos=nx.planar_layout(g), ax=ax, with_labels=False,
                         node_size=110, node_color="#186b91", edge_color="#617282", width=1)
        ax.set_title(f"{name}\nDelta={max(dict(g.degree()).values())}, m1={density}")
        ax.set_axis_off()
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / ("density_witnesses." + suffix))
    plt.close(fig)


def main():
    start = time.perf_counter()
    (ROOT / "figures").mkdir(exist_ok=True)
    report("planar_graph_universality_obstructions / the full open problem finite verification")
    report("Deterministic seed:", SEED)
    report("Python:", sys.version.replace("\n", " "))
    report("Platform:", platform.system(), platform.machine())
    report("NetworkX / NumPy / Matplotlib:", nx.__version__, np.__version__, matplotlib.__version__)
    report("OMP_NUM_THREADS:", os.environ["OMP_NUM_THREADS"])
    report("Largest exhaustive host space: 16384 root+cross configurations; 1024 full graph hosts.")
    report("Graph atlas includes all 1253 unlabelled simple graphs through 7 vertices.")
    report("Largest simulation matrix: 128x2048 doubles (~2.1 MB); no large jobs or network.")
    check_density_and_tubes()
    check_roots()
    check_rooted_cones()
    check_small_universality()
    simulate_and_plot()
    RESULTS["seed"] = SEED
    (ROOT / "verification_data.json").write_text(json.dumps(RESULTS, indent=2) + "\n", encoding="utf-8")
    report("\nFinite checks PASS. Infinite/asymptotic claims rely on the manuscript proofs.")
    report("External literature theorems are not computationally certified by this program.")
    for path in [Path(__file__), *sorted((ROOT / "figures").glob("*")), ROOT / "verification_data.json"]:
        report("SHA256", path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    report("Elapsed seconds:", round(time.perf_counter() - start, 3))
    report("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
