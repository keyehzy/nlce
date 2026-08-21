"""The library command line: cluster bookkeeping, no model."""

import pytest

from nlce.cli import build_parser, main


def test_enumerate_counts_clusters(isolated, capsys):
    assert main(["enumerate", "tri", "3"]) == 0
    assert "reps=      12" in capsys.readouterr().out


def test_enumerate_supports_site_clusters(isolated, capsys):
    assert main(["enumerate", "tri", "4", "--kind", "site"]) == 0
    out = capsys.readouterr().out
    assert "reps=       7" in out          # 7 four-site clusters


def test_cache_path_reports_the_active_directory(isolated, capsys):
    main(["cache-path"])
    assert str(isolated) in capsys.readouterr().out


def test_unknown_lattice_is_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["enumerate", "hexagonal", "3"])


def test_library_cli_has_no_model_subcommands():
    """Running observables belongs to a study, not to the library."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "gap"])
