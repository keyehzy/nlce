"""Migration of pre-refactor results, and the study CLI surface."""

import pickle
from fractions import Fraction as F

import pytest

from nlce import results
from nlce_triangular import migrate
from nlce_triangular.cli import build_parser, main as cli_main


def _fake(observable="gap", kind="bond", size=8, v=F(1, 20)):
    return {"observable": observable, "kind": kind, "lattice": "triangular",
            "size": size, "order": size, "v": v, "reliable_order": size,
            "exact_order": 4, "EN": [F(0), F(-1)], "Hp": {}, "Hh": {}}


@pytest.mark.parametrize("old,want", [
    ("res_tri_o8_v1over20.pkl", ("gap", "bond", 8)),
    ("res_site_tri_s10_v0.pkl", ("gap", "site", 10)),
    ("chi_tri_nb8_v3over20.pkl", ("chi", "bond", 8)),
    ("chi_site_tri_s9_v1over4.pkl", ("chi", "site", 9)),
    ("m0_tri_nb8_v0.pkl", ("m0", "bond", 8)),
    ("m0_site_tri_s10_v1over5.pkl", ("m0", "site", 10)),
    ("sq_tri_o8_v1over10.pkl", ("sq", "bond", 8)),
    ("sq_site_tri_s10_v1over4.pkl", ("sq", "site", 10)),
])
def test_migration_classifies_old_filenames(old, want):
    assert migrate.classify(old) == want


def test_migration_ignores_unrelated_files():
    assert migrate.classify("geom_triangular_o8.pkl") is None
    assert migrate.classify("notes.txt") is None


def test_migration_rewrites_payload_and_reach(isolated, tmp_path):
    src = tmp_path / "old"
    src.mkdir()
    legacy = {"order": 8, "v": F(1, 4), "lattice": "triangular",
              "chi": [F(1), F(2), F(3)], "reliable_order": 6}
    with open(src / "chi_tri_nb8_v1over4.pkl", "wb") as f:
        pickle.dump(legacy, f)
    written = migrate.migrate_dir(str(src), verbose=False)
    assert len(written) == 1
    with open(written[0], "rb") as f:
        new = pickle.load(f)
    assert new["observable"] == "chi" and new["kind"] == "bond"
    assert new["chi"] == legacy["chi"]
    assert new["reliable_order"] == 6        # nominal, as before
    assert new["exact_order"] == 3           # honest figure at V/U = 1/4


# ------------------------------------------------------------------ cli ----

def test_cli_parses_the_documented_invocations():
    p = build_parser()
    a = p.parse_args(["run", "gap", "--kind", "site", "--size", "10"])
    assert (a.observable, a.kind, a.size) == ("gap", "site", 10)
    a = p.parse_args(["report", "summary", "--kind", "bond", "--size", "8"])
    assert a.which == "summary"
    a = p.parse_args(["figures", "neutral"])
    assert a.which == "neutral"


def test_cli_rejects_unknown_observable():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "nonsense"])


def test_cli_default_v_sweep_parses():
    from nlce_triangular.cli import DEFAULT_VS, _vlist
    assert _vlist(DEFAULT_VS) == [F(0), F(1, 20), F(1, 10), F(3, 20), F(1, 5),
                                  F(1, 4)]


def test_cli_run_writes_a_result(isolated, capsys):
    assert cli_main(["run", "chi", "--kind", "site", "--size", "4",
                     "--v", "0", "--nproc", "1", "--quiet"]) == 0
    got = results.load("chi", "site", 4)
    assert len(got) == 1 and got[0]["observable"] == "chi"
    assert "exact through" in capsys.readouterr().out


def test_cli_ls_reports_stored_runs(isolated, capsys):
    results.save(_fake())
    cli_main(["ls"])
    assert "gap_bond_triangular_o8" in capsys.readouterr().out


def test_study_cli_has_no_generic_subcommands():
    """Cluster enumeration is the library's job, not this study's."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["enumerate", "tri", "3"])
