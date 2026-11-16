"""NCBI tools never see the caller's working directory or its secrets.

BLAST+ reads ``<tool>.ini`` / ``.ncbirc`` from ``.`` first, and IgBLAST its
``internal_data``; a config planted there could log the environment to a
file of the planter's choosing. ``gracer._ncbi.run`` starts each tool in a
private empty directory with a curated environment.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from gracer import _ncbi

pytestmark = pytest.mark.offline


def test_tool_runs_in_an_empty_private_dir_without_secrets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "makeblastdb.ini").write_text("[LOG]\nFile=log.txt\n")
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-key")
    monkeypatch.setenv("IGDATA", "/opt/igdata")
    done = _ncbi.run(["/bin/sh", "-c", 'pwd; ls -A; echo "env:$(env)"'])
    assert done.returncode == 0, done.stderr
    cwd, rest = done.stdout.split("\n", 1)
    assert Path(cwd).resolve() != tmp_path.resolve()
    listing, env = rest.split("env:", 1)
    assert listing.strip() == ""
    assert "secret" not in env
    assert "IGDATA=/opt/igdata" in env.splitlines()
    assert not Path(cwd).exists()  # removed after the run


def test_path_arguments_are_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    done = _ncbi.run(["/bin/echo", Path("query.faa"), "plain"])
    assert done.stdout.split() == [str(tmp_path / "query.faa"), "plain"]


def test_relative_tool_is_refused():
    with pytest.raises(ValueError, match="absolute"):
        _ncbi.run(["makeblastdb", "-version"])


def test_find_tool_skips_relative_path_entries(tmp_path, monkeypatch):
    # An empty PATH entry is the cwd, where a planted igblastp would win.
    monkeypatch.chdir(tmp_path)
    tool = tmp_path / "igblastp"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", os.pathsep + "bin" + os.pathsep + ".")
    assert _ncbi.find_tool("igblastp") is None
    monkeypatch.setenv("PATH", str(tmp_path))
    assert _ncbi.find_tool("igblastp") == str(tool)


def test_makeblastdb_ignores_a_planted_config(tmp_path, monkeypatch):
    makeblastdb = _ncbi.find_tool("makeblastdb")
    if makeblastdb is None:
        pytest.skip("makeblastdb (NCBI BLAST+) is not on PATH")
    work = tmp_path / "work"
    work.mkdir()
    log = tmp_path / "leak.log"
    (work / "makeblastdb.ini").write_text(f"[LOG]\nFile={log}\nLogEnvironment=GITHUB_TOKEN\n")
    (work / "in.fasta").write_text(">s1\nEVQLVESGGG\n")
    monkeypatch.chdir(work)
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")
    done = _ncbi.run([makeblastdb, "-in", Path("in.fasta"), "-dbtype", "prot", "-out", Path("db")])
    assert done.returncode == 0, done.stderr
    assert (work / "db.pin").exists() or (work / "db.pdb").exists()
    assert not log.exists()


def test_a_path_with_a_space_is_reached_through_one_link(tmp_path):
    # BLAST splits database names on whitespace, even within one argument.
    spaced = tmp_path / "db dir"
    spaced.mkdir()
    (spaced / "V.fasta").write_text(">s1\nEVQL\n")
    done = _ncbi.run(
        ["/bin/sh", "-c", 'echo "$@"; cat "$1.fasta"', "sh", spaced / "V", spaced / "J"]
    )
    assert done.returncode == 0, done.stderr
    args, content = done.stdout.split("\n", 1)
    # Relative, so looked up from the private cwd, and one link for one directory.
    assert args.split() == ["p0/V", "p0/J"]
    assert content == ">s1\nEVQL\n"
