"""The shared pipeline, exercised without any physics.

These tests use a toy observable so that what is being checked is the library's
own bookkeeping -- caching, class assignment, subtraction order -- and not some
model's perturbation theory.  The physics lives in the studies, and is tested
there.
"""

from fractions import Fraction as F

import pytest

from nlce.core.lattice import TRIANGULAR
from nlce.expansion import cache, geometry
from nlce.expansion.classify import PLAIN, SignedClassifier
from nlce.expansion.clusters import BOND, KINDS, SITE
from nlce.expansion.cumulant import SeriesShape, cumulants
from nlce.expansion.driver import compute_classes
from nlce.expansion.engine import Observable, run


# ------------------------------------------------------- a toy observable ---

def count_kernel(cert, order, v):
    """Number of edges, as a constant series -- trivial but real work."""
    from nlce.core.graphs import edges_from_cert
    if not isinstance(cert, tuple):        # the resolve test passes a sentinel
        return [F(0)] * (order + 1)
    nv, edges = edges_from_cert(cert)
    return [F(len(edges))] * (order + 1)


class EdgeCount(Observable):
    """Sums cluster edge counts over the lattice.  Exercises the pipeline."""

    name = "edges"
    kernel = "tests.test_expansion:count_kernel"
    shape = SeriesShape()
    needs_pairs = False

    def reliable_order(self, kind, size):
        return size

    def assemble(self, kind, lat, geo, weights, order):
        out = [F(0)] * (order + 1)
        for key, m in geo["mult"].items():
            for k in range(order + 1):
                out[k] += m * weights[key][k]
        return {"edges": out}


TOY = EdgeCount()


# ---------------------------------------------------------------- cache ----

def test_cache_dir_follows_env(isolated, monkeypatch):
    assert cache.cache_dir().startswith(str(isolated))
    monkeypatch.setenv("NLCE_CACHE", str(isolated / "elsewhere"))
    assert cache.cache_dir().endswith("elsewhere")


def test_legacy_env_names_still_work(isolated, monkeypatch):
    monkeypatch.delenv("NLCE_CHECKPOINT_EVERY", raising=False)
    monkeypatch.setenv("LCE_CHECKPOINT_EVERY", "7")
    assert cache.checkpoint_every() == 7


def test_atomic_dump_leaves_no_temp_file(isolated):
    import os
    path = str(isolated / "x.pkl")
    cache.atomic_dump({"a": 1}, path)
    assert cache.load_pickle(path) == {"a": 1}
    assert os.listdir(isolated) == ["x.pkl"]


def test_missing_cache_returns_default(isolated):
    assert cache.load_pickle(str(isolated / "no.pkl"), "fallback") == "fallback"


def test_require_geometry_refuses_to_build(isolated, monkeypatch):
    monkeypatch.setenv("NLCE_REQUIRE_GEOMETRY", "1")
    with pytest.raises(RuntimeError, match="REQUIRE_GEOMETRY"):
        geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, verbose=False)


def test_vtag_is_filename_safe():
    assert cache.vtag(F(3, 20)) == "3over20"
    assert cache.vtag(F(0)) == "0"


# ------------------------------------------------------------- clusters ----

def test_bond_and_site_subclusters_of_a_triangle():
    """A site cluster's subclusters are induced; a bond cluster's are not."""
    edges = [(0, 1), (1, 2), (0, 2)]
    bond_subs = [tuple(sub) for _, sub, _ in BOND.subclusters(3, edges)]
    site_subs = [tuple(sub) for _, sub, _ in SITE.subclusters(3, edges)]
    # the bond expansion sees the 2-bond path 0-1-2, which is missing (0,2)
    assert ((0, 1), (1, 2)) in bond_subs
    # the site expansion never does: any 2 of the 3 sites carry exactly 1 bond
    assert all(len(s) <= 1 for s in site_subs)


def test_subcluster_indices_point_into_the_parent():
    edges = [(0, 1), (1, 2), (0, 2)]
    for kind in (BOND, SITE):
        for _, sub, idx in kind.subclusters(3, edges):
            assert [edges[i] for i in idx] == list(sub)


def test_stream_is_ordered_by_size():
    for kind in (BOND, SITE):
        assert [lv for lv, _ in kind.stream(TRIANGULAR, 4)] == [1, 2, 3, 4]


def test_kinds_are_registered():
    assert set(KINDS) == {"bond", "site"}


# ------------------------------------------------------------- classify ----

def _alternating(p, q):
    """A toy sign rule: parity of the first coordinate of the target."""
    return 1 if (q[0] - p[0]) >= 0 else -1


def test_plain_classifier_merges_what_signed_keeps_apart():
    """The point of decoration: strictly finer classes, same graphs."""
    signed = SignedClassifier(_alternating, tag="toy")
    geo_plain = geometry._build(BOND, 3, TRIANGULAR, PLAIN, False, False)
    geo_signed = geometry._build(BOND, 3, TRIANGULAR, signed, False, False)
    assert len(geo_signed["keys"]) >= len(geo_plain["keys"])
    certs = {signed.cert_of(k) for k in geo_signed["keys"]}
    assert certs == set(geo_plain["keys"])


def test_signed_classifier_is_even_under_a_global_flip():
    """Observables built on this are quadratic, so +pattern == -pattern."""
    from nlce.expansion.classify import canon_pattern
    from nlce.core.graphs import graph_key
    sites = [(0, 0), (1, 0), (0, 1)]
    bonds = [((0, 0), (1, 0)), ((0, 0), (0, 1)), ((0, 1), (1, 0))]
    cert, m = graph_key(sites, bonds)
    ed = {}
    for (p, q) in bonds:
        i, j = m[p], m[q]
        ed[(i, j) if i < j else (j, i)] = 1
    flipped = {e: -s for e, s in ed.items()}
    assert canon_pattern(cert, ed) == canon_pattern(cert, flipped)


def test_classifier_tag_separates_caches(isolated):
    signed = SignedClassifier(_alternating, tag="toy")
    geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, pairs=False, verbose=False)
    geometry.geometry(BOND, 3, TRIANGULAR, signed, pairs=False, verbose=False)
    import os
    names = os.listdir(cache.cache_dir())
    assert any("plain" in n for n in names) and any("toy" in n for n in names)


# ------------------------------------------------------------- geometry ----

def test_geometry_is_cached_not_rebuilt(isolated):
    a = geometry.geometry(BOND, 4, TRIANGULAR, PLAIN, verbose=False)
    b = geometry.geometry(BOND, 4, TRIANGULAR, PLAIN, verbose=False)
    assert a["keys"] == b["keys"] and a["mult"] == b["mult"]


def test_geometry_multiplicities_match_cluster_counts(isolated):
    """Every enumerated cluster lands in exactly one class."""
    geo = geometry.geometry(BOND, 4, TRIANGULAR, PLAIN, verbose=False)
    total = sum(orb for _, level in BOND.stream(TRIANGULAR, 4)
                for _, _, orb in level)
    assert sum(geo["mult"].values()) == total


def test_pair_table_is_skipped_when_not_needed(isolated):
    with_pairs = geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, pairs=True,
                                   verbose=False)
    without = geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, pairs=False,
                                verbose=False)
    assert with_pairs["accp"] and without["accp"] is None


def test_pair_table_includes_the_zero_displacement(isolated):
    geo = geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, verbose=False)
    assert (0, 0) in geo["accp"]


# --------------------------------------------------------------- driver ----

def test_driver_resumes_from_its_cache(isolated):
    geo = geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    path = str(isolated / "pt.pkl")
    first = compute_classes(TOY.kernel, geo["keys"], 3, F(0), path, nproc=1,
                            verbose=False)
    # a second call must be a pure cache read, and must not lose anything
    again = compute_classes(TOY.kernel, geo["keys"], 3, F(0), path, nproc=1,
                            verbose=False)
    assert first == again and set(again) == set(geo["keys"])


def test_driver_only_computes_what_is_missing(isolated):
    geo = geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    path = str(isolated / "pt.pkl")
    keys = dict(geo["keys"])
    one = dict(list(keys.items())[:1])
    compute_classes(TOY.kernel, one, 3, F(0), path, nproc=1, verbose=False)
    assert len(cache.load_pickle(path)) == 1
    compute_classes(TOY.kernel, keys, 3, F(0), path, nproc=1, verbose=False)
    assert len(cache.load_pickle(path)) == len(keys)


def test_kernel_paths_resolve():
    """Kernels travel as "module:function" so that spawned workers re-import.

    Identity is not the assertion: under a spawn start method the worker holds
    a different module object by design, exactly as pytest does here.  What
    must hold is that the path names the same callable.
    """
    from nlce.expansion.driver import _resolve
    got = _resolve(TOY.kernel)
    assert got.__name__ == count_kernel.__name__
    assert got("...", 2, F(0)) == count_kernel("...", 2, F(0))


# -------------------------------------------------------------- cumulant ----

def test_single_bond_weight_is_its_raw_value(isolated):
    """The smallest cluster has no subclusters, so nothing is subtracted."""
    geo = geometry.geometry(BOND, 2, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    raw = compute_classes(TOY.kernel, geo["keys"], 2, F(0),
                          str(isolated / "pt.pkl"), nproc=1, verbose=False)
    w = cumulants(BOND, geo["keys"], raw, 2, SeriesShape(), PLAIN)
    one_bond = [k for k, n in geo["keys"].items() if n == 1]
    assert len(one_bond) == 1
    assert w[one_bond[0]] == raw[one_bond[0]]


def test_cumulants_run_smallest_first(isolated):
    """Otherwise a subcluster weight would be read before it exists."""
    geo = geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    raw = compute_classes(TOY.kernel, geo["keys"], 3, F(0),
                          str(isolated / "pt.pkl"), nproc=1, verbose=False)
    # a KeyError here is exactly the ordering bug this guards against
    w = cumulants(BOND, geo["keys"], raw, 3, SeriesShape(), PLAIN)
    assert set(w) == set(geo["keys"])


# ------------------------------------------------- cached subtraction table ----

def test_cached_table_reproduces_the_on_the_fly_subtraction(isolated):
    """The table is an optimisation, so it must change nothing at all."""
    geo = geometry.geometry(BOND, 4, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    keys = geo["keys"]
    raw = compute_classes(TOY.kernel, keys, 4, F(0),
                          str(isolated / "pt.pkl"), nproc=1, verbose=False)
    shape = SeriesShape()
    subs = geometry.subtractions(BOND, 4, TRIANGULAR, PLAIN, keys,
                                 shape.needs_vmap, verbose=False)
    assert (cumulants(BOND, keys, raw, 4, shape, PLAIN)
            == cumulants(BOND, keys, raw, 4, shape, PLAIN, subs=subs))


def test_cached_table_reproduces_it_for_a_pair_resolved_shape(isolated):
    """The vmap variant carries a correspondence, not just a count."""
    from nlce.core.graphs import edges_from_cert
    from nlce.expansion.cumulant import TableShape
    geo = geometry.geometry(SITE, 5, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    keys = geo["keys"]
    raw = {}
    for k in keys:
        nv, _ = edges_from_cert(PLAIN.cert_of(k))
        raw[k] = {(u, w): [F(1 + u + 3 * w, 7)] * 5
                  for u in range(nv) for w in range(nv)}
    shape = TableShape(include_diagonal=True)
    assert shape.needs_vmap
    subs = geometry.subtractions(SITE, 5, TRIANGULAR, PLAIN, keys,
                                 shape.needs_vmap, verbose=False)
    assert (cumulants(SITE, keys, raw, 4, shape, PLAIN)
            == cumulants(SITE, keys, raw, 4, shape, PLAIN, subs=subs))


def test_whole_cluster_shapes_collapse_repeats_into_a_count(isolated):
    """The saving: one subtraction per distinct subclass, not per embedding."""
    from nlce.expansion.cumulant import subtraction_list
    from nlce.core.graphs import edges_from_cert
    geo = geometry.geometry(SITE, 6, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    keys = geo["keys"]
    subs = geometry.subtractions(SITE, 6, TRIANGULAR, PLAIN, keys, False,
                                 verbose=False)
    collapsed = embeddings = 0
    for key, lst in subs["subs"].items():
        nv, edges = edges_from_cert(PLAIN.cert_of(key))
        collapsed += len(lst)
        embeddings += sum(c for _, _, c in lst)
        # the counts must account for every embedding, exactly once each
        assert sum(c for _, _, c in lst) == sum(
            1 for _ in SITE.subclusters(nv, edges))
        assert [k2 for k2, _, _ in lst] == [
            k2 for k2, _, _ in subtraction_list(SITE, PLAIN, key, nv, edges,
                                                False)]
    assert collapsed < embeddings


def test_subtraction_table_is_cached_not_rebuilt(isolated):
    geo = geometry.geometry(BOND, 4, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    a = geometry.subtractions(BOND, 4, TRIANGULAR, PLAIN, geo["keys"], False,
                              verbose=False)
    b = geometry.subtractions(BOND, 4, TRIANGULAR, PLAIN, geo["keys"], False,
                              verbose=False)
    assert a["subs"] == b["subs"]


def test_the_two_table_variants_do_not_share_a_file(isolated):
    """A count-collapsed table would silently corrupt a pair-resolved run."""
    import os
    geo = geometry.geometry(BOND, 3, TRIANGULAR, PLAIN, pairs=False,
                            verbose=False)
    for vmaps in (True, False):
        geometry.subtractions(BOND, 3, TRIANGULAR, PLAIN, geo["keys"], vmaps,
                              verbose=False)
    names = [n for n in os.listdir(cache.cache_dir()) if n.startswith("subs_")]
    assert len(names) == 2


# ---------------------------------------------------------------- engine ----

def test_run_reports_its_own_provenance(isolated):
    res = run(TOY, BOND, 3, v=F(1, 4), lat=TRIANGULAR, verbose=False)
    assert res["observable"] == "edges" and res["kind"] == "bond"
    assert res["size"] == 3 and res["lattice"] == "triangular"
    assert res["v"] == F(1, 4) and res["reliable_order"] == 3


def test_run_accepts_a_kind_by_name(isolated):
    a = run(TOY, "bond", 3, lat=TRIANGULAR, verbose=False)
    b = run(TOY, BOND, 3, lat=TRIANGULAR, verbose=False)
    assert a["edges"] == b["edges"]


def test_prebuilt_geometry_satisfies_a_locked_down_run(isolated, monkeypatch):
    """build_geometry must prebuild everything a run reads, the table included.

    Array jobs prebuild once and then set NLCE_REQUIRE_GEOMETRY, so anything
    the run still has to construct itself becomes a hard failure there.
    """
    from nlce.expansion.engine import build_geometry
    build_geometry(TOY, BOND, 3, TRIANGULAR, verbose=False)
    monkeypatch.setenv("NLCE_REQUIRE_GEOMETRY", "1")
    assert run(TOY, BOND, 3, lat=TRIANGULAR, verbose=False)["edges"]


def test_run_requires_a_lattice():
    with pytest.raises(ValueError, match="lattice"):
        run(TOY, BOND, 3, verbose=False)


def test_default_order_differs_by_kind(isolated):
    assert TOY.default_order(BOND, 8) == 8
    assert TOY.default_order(SITE, 8) == 8       # this toy is exact to `size`


def test_exact_order_defaults_to_nominal():
    assert TOY.exact_order(BOND, 8, F(1, 4)) == TOY.reliable_order(BOND, 8)
