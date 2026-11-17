"""available_cpus: the pool sizes itself from the CPUs a process may use.

os.cpu_count() counts the host, so under ``docker --cpus 2`` on a large host
every "use all cores" default started one worker per host core, which the
quota then throttled (review M22).
"""

import pytest

from gracer._parallel import available_cpus


@pytest.fixture
def host(tmp_path):
    """CPUs with no cgroup information: the affinity mask or cpu_count."""
    return available_cpus(tmp_path / "none", tmp_path / "no-proc-cgroup")


def _v2(tmp_path, path, files):
    root = tmp_path / "cgroup"
    for rel, text in files.items():
        f = root / rel / "cpu.max"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    proc = tmp_path / "proc-cgroup"
    proc.write_text(f"0::{path}\n")
    return root, proc


@pytest.mark.parametrize(
    "files, expected",
    [
        ({"": "200000 100000\n"}, 2),  # docker --cpus 2, cgroup namespace root
        ({"": "150000 100000\n"}, 2),  # fractional quota rounds up
        ({"": "50000 100000\n"}, 1),  # below one CPU still runs one
        ({"": "max 100000\n"}, None),  # no limit
    ],
    ids=["two", "fraction", "under-one", "max"],
)
def test_cgroup_v2_quota(tmp_path, host, files, expected):
    root, proc = _v2(tmp_path, "/", files)
    assert available_cpus(root, proc) == (min(host, expected) if expected else host)


def test_cgroup_v2_parent_quota_counts(tmp_path, host):
    """A limit on a parent cgroup (a Slurm job, a systemd slice) binds the
    process's own cgroup too."""
    root, proc = _v2(
        tmp_path,
        "/job/step",
        {"": "max 100000\n", "job": "100000 100000\n", "job/step": "max 100000\n"},
    )
    assert available_cpus(root, proc) == 1


def test_cgroup_v1_quota(tmp_path, host):
    root = tmp_path / "cgroup"
    d = root / "cpu,cpuacct"
    d.mkdir(parents=True)
    (d / "cpu.cfs_quota_us").write_text("200000\n")
    (d / "cpu.cfs_period_us").write_text("100000\n")
    proc = tmp_path / "proc-cgroup"
    # The host path of a container's cgroup, absent inside the container.
    proc.write_text("4:cpu,cpuacct:/docker/abc123\n1:name=systemd:/docker/abc123\n")
    assert available_cpus(root, proc) == min(host, 2)
    (d / "cpu.cfs_quota_us").write_text("-1\n")
    assert available_cpus(root, proc) == host


def test_no_cgroup_filesystem_is_the_host_count(tmp_path, host):
    assert host >= 1
    assert available_cpus(tmp_path, tmp_path / "missing") == host
