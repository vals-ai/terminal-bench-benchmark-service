"""Contract for grading in a separate, network-blocked sandbox."""

import subprocess
import tarfile
from pathlib import Path

import pytest

from terminal_bench_benchmark_service import isolated_verifier


def test_prepare_creates_the_directories_graders_assume() -> None:
    command = isolated_verifier.prepare_logs_command()

    # Several upstream graders write straight into /logs/verifier without
    # creating it, because the harness is expected to have done so.
    assert "/logs/verifier" in command
    assert isolated_verifier.CONVENTION_ARTIFACT_DIR in command


def _run_grade(tmp_path: Path, environ: bytes, path: str) -> str:
    """Run GRADE_COMMAND with a fake /tests/test.sh that reports its PATH, from a shell whose PATH was clobbered."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test.sh").write_text('printf %s "$PATH"\n')
    environ_file = tmp_path / "environ"
    environ_file.write_bytes(environ)
    command = isolated_verifier.grade_command(str(environ_file)).replace(
        "bash /tests/test.sh", f"bash {tests_dir}/test.sh"
    )
    result = subprocess.run(["bash", "-c", command], capture_output=True, text=True, env={"PATH": path}, check=True)
    return result.stdout


def test_grader_sees_the_image_path_after_a_login_shell_clobbered_it(tmp_path: Path) -> None:
    """roy-polymorph-cn's verifier image sets ENV PATH=/opt/venv/bin:... for pytest; Debian's
    /etc/profile resets PATH in the login shell the grader runs in, so `python` lost pytest."""
    image_path = "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin"
    environ = b"HOME=/root\0PATH=" + image_path.encode() + b"\0TERM=dumb\0"

    assert _run_grade(tmp_path, environ, "/usr/local/bin:/usr/bin:/bin") == image_path


def test_grader_keeps_the_shell_path_when_pid1_has_none(tmp_path: Path) -> None:
    assert _run_grade(tmp_path, b"HOME=/root\0", "/usr/local/bin:/usr/bin:/bin") == "/usr/local/bin:/usr/bin:/bin"


def test_grade_command_reads_pid1_environ() -> None:
    assert isolated_verifier.GRADE_COMMAND.startswith("_image_path=\"$(tr '\\0' '\\n' </proc/1/environ ")
    assert isolated_verifier.GRADE_COMMAND.endswith('PATH="${_image_path:-$PATH}" bash /tests/test.sh')


def test_sandbox_name_is_provider_safe_and_bounded() -> None:
    assert isolated_verifier.verifier_sandbox_name("some/task.id", "run id!", "ab12") == (
        "tb-verifier-some-task-id-run-id--ab12"
    )
    assert len(isolated_verifier.verifier_sandbox_name("x" * 200, "y" * 200, "ab12")) <= 120


def test_each_attempt_gets_its_own_sandbox_name() -> None:
    """Daytona returns the existing sandbox on a name conflict, so names cannot repeat."""
    first = isolated_verifier.verifier_sandbox_name("3x2pt-inference", "run-1", "ab12")
    second = isolated_verifier.verifier_sandbox_name("3x2pt-inference", "run-1", "cd34")

    assert first != second


def test_auto_stop_outlasts_the_task_verifier_timeout() -> None:
    """A grader that runs quietly for hours must not be reaped as idle."""
    assert isolated_verifier.auto_stop_minutes(12000) > 12000 / 60
    assert isolated_verifier.auto_stop_minutes(120) >= isolated_verifier.VERIFIER_AUTO_STOP_MARGIN_MINUTES


def test_pack_carries_resolving_symlinks_but_not_dangling_ones() -> None:
    """A submission that links to its own output must still carry it."""
    command = isolated_verifier.pack_command("/app/out", "/tmp/a.tar.gz")

    assert "find -L " in command, "the listing follows links so a symlinked directory's subtree is enumerated"
    assert "-type f -o -type d" in command
    assert "-czhf" in command, "a listed symlink is stored as its target's content"


@pytest.mark.parametrize("image", ["debian:bookworm-slim", "alpine:3.20"])
def test_pack_follows_a_symlinked_directory(tmp_path: Path, image: str) -> None:
    """A virtualenv in the artifact ships ``lib64 -> lib``; its subtree must be graded, not dropped.

    vba-userform-port and ks-solver-cpp errored as ungradeable on sonnet-5 for exactly this.
    Covers GNU and BusyBox find/tar, since compose sidecars run alpine.
    """
    source = tmp_path / "generated_app"
    (source / ".venv" / "lib" / "site").mkdir(parents=True)
    (source / ".venv" / "lib" / "site" / "mod.py").write_text("x = 1")
    (source / ".venv" / "lib64").symlink_to("lib")
    (source / "dangling").symlink_to("nowhere")
    archive = tmp_path / "artifact.tar.gz"

    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{tmp_path}:/work",
            image,
            "sh",
            "-c",
            isolated_verifier.pack_command("/work/generated_app", "/work/artifact.tar.gz"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with tarfile.open(archive, "r:gz") as tar:
        members = {member.name.removeprefix("work/generated_app/"): member for member in tar.getmembers()}
    assert members[".venv/lib64"].isdir(), "the symlinked directory is stored as a directory"
    # GNU tar stores the second sighting of an inode as a hard link to the first, and find's
    # directory order decides which path is seen first; both extract as regular files.
    for path in (".venv/lib64/site/mod.py", ".venv/lib/site/mod.py"):
        assert members[path].isfile() or members[path].islnk(), "and its subtree is carried"
    assert "dangling" not in members
    assert not any(member.issym() for member in members.values())


@pytest.mark.parametrize("image", ["debian:bookworm-slim", "alpine:3.20"])
def test_pack_refuses_a_newline_name_reached_through_a_symlinked_directory(tmp_path: Path, image: str) -> None:
    """The newline guard must walk the same dereferenced tree as the member listing."""
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "part\n2.json").write_text("{}")
    source = tmp_path / "generated_app"
    source.mkdir()
    (source / "external").symlink_to(tmp_path / "elsewhere")

    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{tmp_path}:{tmp_path}",
            image,
            "sh",
            "-c",
            isolated_verifier.pack_command(str(source), str(tmp_path / "artifact.tar.gz")),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert "contains a newline" in result.stdout
    assert not (tmp_path / "artifact.tar.gz").exists()


def test_pack_reports_no_size_of_its_own() -> None:
    """Bounds are enforced on bytes the service holds, not on the agent's word."""
    assert "wc -c" not in isolated_verifier.pack_command("/app/out", "/tmp/a.tar.gz")


def test_existence_is_reported_in_output_not_exit_status() -> None:
    """A failed check is a grading fault, not a submission the agent never made."""
    command = isolated_verifier.exists_command("/app/out")

    assert isolated_verifier.PRESENT in command
    assert "ABSENT" in command


def test_pack_tolerates_a_file_changing_while_it_is_read() -> None:
    """An agent process still writing during the pack must not fault the grade."""
    command = isolated_verifier.pack_command("/app/out", "/tmp/a.tar.gz")

    # tar exit 1 means a file changed; the archive is complete.
    assert '[ "$status" -le 1 ] || exit "$status"' in command


def test_pack_does_not_take_its_status_from_the_last_pipeline_stage() -> None:
    """A find that fails part-way must not yield a truncated archive reporting success."""
    command = isolated_verifier.pack_command("/app/out", "/tmp/a.tar.gz")

    assert command.startswith("set -e; ")
    assert "| tar" not in command


def test_unsupported_artifact_keys_are_refused() -> None:
    """Unknown artifact fields are still rejected rather than silently ignored."""
    with pytest.raises(isolated_verifier.UnsupportedArtifactError, match="unknown"):
        isolated_verifier.parse_artifacts([{"source": "/logs/artifacts", "unknown": "elsewhere"}])


def test_exclude_patterns_are_preserved() -> None:
    artifacts = isolated_verifier.parse_artifacts(
        [{"source": "/workspace/generated_app", "exclude": ["node_modules", "*.pyc"]}]
    )

    assert artifacts[0].exclude == ("node_modules", "*.pyc")
    assert "--exclude" in isolated_verifier.pack_command(artifacts[0].source, "/tmp/a.tar.gz", artifacts[0].exclude)


def test_exclude_patterns_are_applied_by_tar(tmp_path: Path) -> None:
    source = tmp_path / "generated_app"
    (source / "src").mkdir(parents=True)
    (source / "node_modules" / "package").mkdir(parents=True)
    (source / "src" / "keep.txt").write_text("keep")
    (source / "node_modules" / "package" / "drop.txt").write_text("drop")
    archive = tmp_path / "artifact.tar.gz"

    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{tmp_path}:/work",
            "debian:bookworm-slim",
            "sh",
            "-c",
            isolated_verifier.pack_command("/work/generated_app", "/work/artifact.tar.gz", ("node_modules",)),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()
    assert any(name.endswith("src/keep.txt") for name in names)
    assert not any("node_modules" in name for name in names)


def test_destination_is_metadata_for_verifier_transfer() -> None:
    artifacts = isolated_verifier.parse_artifacts([{"source": "/app/result", "destination": "/artifacts/result"}])

    assert artifacts[0].destination == "/artifacts/result"


def test_parse_artifacts_splits_local_from_sidecar() -> None:
    artifacts = isolated_verifier.parse_artifacts(
        ["/app/result.npz", {"source": "/app/sim/probe.json", "service": "sim"}]
    )

    assert [a.source for a in isolated_verifier.local_artifacts(artifacts)] == ["/app/result.npz"]
    assert [(a.service, a.source) for a in isolated_verifier.sidecar_artifacts(artifacts)] == [
        ("sim", "/app/sim/probe.json")
    ]


def test_parse_artifacts_handles_a_task_that_declares_none() -> None:
    assert isolated_verifier.parse_artifacts(None) == []


def test_parse_artifacts_rejects_an_entry_with_no_source() -> None:
    with pytest.raises(ValueError, match="no usable source"):
        isolated_verifier.parse_artifacts([{"service": "sim"}])


def test_a_task_with_sidecar_artifacts_is_kept_for_compose_collection() -> None:
    """A compose task's output is carried from its declared service."""
    artifacts = isolated_verifier.parse_artifacts([{"source": "/app/out.json", "service": "sim"}])

    assert isolated_verifier.local_artifacts(artifacts) == []
    assert isolated_verifier.sidecar_artifacts(artifacts) == artifacts


def test_collect_hooks_default_to_main_and_preserve_timeouts() -> None:
    hooks = isolated_verifier.parse_collect_hooks([{"command": "git diff", "timeout_sec": 12}, {"command": "true"}])

    assert [(hook.command, hook.service, hook.timeout_sec) for hook in hooks] == [
        ("git diff", "main", 12.0),
        ("true", "main", 60.0),
    ]


def test_unpack_never_extracts_at_the_filesystem_root() -> None:
    """The archive is written by the agent, so its members are attacker-chosen."""
    command = isolated_verifier.unpack_command("/app/result.npz", "/tmp/a.tar.gz")

    assert " -C / " not in command
    assert "-C /tmp/a.tar.gz.stage" in command


def test_unpack_copies_only_the_declared_path_out_of_staging() -> None:
    command = isolated_verifier.unpack_command("/app/out", "/tmp/a.tar.gz")

    # Extra members land in staging and are discarded with it.
    assert "cp -a /tmp/a.tar.gz.stage/app/out /app/out" in command
    assert command.startswith("rm -rf /tmp/a.tar.gz.stage")
    assert "rm -rf /tmp/a.tar.gz.stage /tmp/a.tar.gz" in command


def test_unpack_opens_the_parent_dir_to_unprivileged_graders(tmp_path: Path) -> None:
    """formal-crypto drops to `nobody` to run /app/solve.sage, and `sage` must
    write the preparsed solve.sage.py beside it; Harbor chmod 777s the parent."""
    command = isolated_verifier.unpack_command("/app/solve.sage", "/tmp/a.tar.gz")
    assert "mkdir -p /app && chmod 777 /app && " in command

    source = tmp_path / "verifier" / "app" / "solve.sage"
    staged = tmp_path / "agent" / source.relative_to("/")
    staged.parent.mkdir(parents=True)
    staged.write_text("print(1)\n")
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staged, arcname=str(source.relative_to("/")))
    subprocess.run(["bash", "-ec", isolated_verifier.unpack_command(str(source), str(archive))], check=True)

    assert source.read_text() == "print(1)\n"
    assert source.parent.stat().st_mode & 0o777 == 0o777


def test_unpack_leaves_the_filesystem_root_closed() -> None:
    """rewardkit refuses to grade under a world-writable `/`, the parent of an artifact like /app."""
    command = isolated_verifier.unpack_command("/app", "/tmp/a.tar.gz")

    assert "chmod 777" not in command
    assert "cp -a /tmp/a.tar.gz.stage/app /app" in command


@pytest.mark.parametrize(
    ("task", "line", "fixed"),
    [
        (
            "cumulative-layout-shift",
            "            uid = secrets.randbelow(2**30) + 10000\n",
            "            uid = secrets.randbelow(50000) + 10000\n",
        ),
        (
            "vba-userform-port",
            "        uid = 10000 + secrets.randbelow(1000000000)\n",
            "        uid = 10000 + secrets.randbelow(50000)\n",
        ),
    ],
)
def test_uid_range_fix_keeps_the_worker_uid_inside_the_sandbox_id_map(
    tmp_path: Path, task: str, line: str, fixed: str
) -> None:
    """A user-namespaced sandbox maps UIDs 0-65535; chown to anything above fails with EINVAL."""
    command = isolated_verifier.uid_range_fix_command(task)
    assert command is not None
    grader = tmp_path / "worker.py"
    grader.write_text(f"import secrets\n{line}")
    path = command.rsplit(" ", 1)[1]

    subprocess.run(["sh", "-c", command.replace(path, str(grader))], check=True)
    assert grader.read_text() == f"import secrets\n{fixed}"

    datasets = Path(__file__).resolve().parents[1] / "datasets"
    original = (datasets / "terminal-bench-4.1" / "tasks" / task / path.lstrip("/")).read_text()
    dockerfile = (datasets / "images" / f"{task}-verifier.Dockerfile").read_text()
    build_step = next(step.removeprefix("RUN ") for step in dockerfile.splitlines() if step.startswith("RUN "))
    assert line in original
    grader.write_text(original)
    subprocess.run(["sh", "-c", build_step.replace(path, str(grader))], check=True)
    assert grader.read_text() == original.replace(line, fixed)

    grader.unlink()
    subprocess.run(["sh", "-c", command.replace(path, str(grader))], check=True)
    assert isolated_verifier.uid_range_fix_command("formal-crypto") is None


def test_verifier_env_is_exported_to_the_grader() -> None:
    """live-database-cutover's grader boots the app with the task's [verifier.env]."""
    command = isolated_verifier.with_verifier_env(
        "bash /tests/test.sh", {"POSTGRES_HOST": "127.0.0.1", "SEED_USERS": 50000, "PW": "a b'c"}
    )

    assert command == "export POSTGRES_HOST=127.0.0.1 SEED_USERS=50000 PW='a b'\"'\"'c'; bash /tests/test.sh"
    probe = isolated_verifier.with_verifier_env(
        'echo "$POSTGRES_HOST|$PW"', {"POSTGRES_HOST": "127.0.0.1", "PW": "a b'c"}
    )
    assert subprocess.run(["bash", "-c", probe], capture_output=True, text=True).stdout == "127.0.0.1|a b'c\n"


def test_no_verifier_env_leaves_the_grade_command_alone() -> None:
    assert isolated_verifier.with_verifier_env("bash /tests/test.sh", {}) == "bash /tests/test.sh"


def test_thread_limit_defers_to_a_value_the_verifier_image_already_set() -> None:
    """vpp-loss-divergence's grader trains twice inside 900s: a thread per host core
    starves its 2-CPU quota. batched-eval-parity's image pins its own value and keeps it."""
    probe = isolated_verifier.with_thread_limit('echo "$OMP_NUM_THREADS"', "OMP_NUM_THREADS", 2)

    assert probe == 'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"; echo "$OMP_NUM_THREADS"'
    env = {"PATH": "/usr/bin:/bin"}
    assert subprocess.run(["bash", "-c", probe], capture_output=True, text=True, env=env).stdout == "2\n"
    pinned = {**env, "OMP_NUM_THREADS": "1"}
    assert subprocess.run(["bash", "-c", probe], capture_output=True, text=True, env=pinned).stdout == "1\n"


def test_unpack_clears_the_destination_before_writing_it() -> None:
    """A symlink left at the destination must not be written through."""
    command = isolated_verifier.unpack_command("/app/out", "/tmp/a.tar.gz")

    assert "rm -rf /app/out" in command
    assert command.index("rm -rf /app/out") < command.index("cp -a")


def test_pack_and_unpack_quote_hostile_paths() -> None:
    hostile = "/app/a b; rm -rf /"
    packed = isolated_verifier.pack_command(hostile, "/tmp/a.tar.gz")
    unpacked = isolated_verifier.unpack_command(hostile, "/tmp/a.tar.gz")

    for command in (packed, unpacked):
        assert "'/app/a b; rm -rf /'" in command or "'app/a b; rm -rf /'" in command
        assert "; rm -rf / &&" not in command


def test_prepare_logs_opens_the_verifier_directory_to_unprivileged_graders() -> None:
    """live-database-cutover starts postgres as `postgres` with -l /logs/verifier/pg.log;
    Harbor chmods the directory to 777 before grading, so the grader relies on it."""
    command = isolated_verifier.prepare_logs_command()

    assert "rm -rf /logs/verifier" not in command
    assert "find /logs/verifier -mindepth 1 -delete" in command
    assert command.endswith("&& chmod 777 /logs/verifier")


def test_staged_archive_rejects_members_packing_could_not_produce() -> None:
    """A symlink member means the agent replaced tar; it can redirect the grader."""
    command = isolated_verifier.unpack_command("/app/out", "/tmp/a.tar.gz")

    assert "! -type f ! -type d" in command
    # The check must gate the copy, not follow it.
    assert command.index("! -type f ! -type d") < command.index("cp -a")


def test_find_failure_fails_the_gate() -> None:
    """`test` sees only the string a command substitution produced, not its status."""
    command = isolated_verifier.reject_irregular_members_command("/tmp/s")

    assert command.startswith("irregular=$(find ")
    assert command.endswith('&& test -z "$irregular"')


def test_setuid_bits_are_stripped_before_the_grader_runs() -> None:
    """Graders drop privileges to run the submission; a setuid file undoes that."""
    command = isolated_verifier.unpack_command("/app/out", "/tmp/a.tar.gz")

    assert "chmod -R a-s /tmp/a.tar.gz.stage" in command
    assert command.index("chmod -R a-s") < command.index("cp -a")
    assert "--no-same-permissions" in command


def test_reward_outside_the_unit_interval_is_refused() -> None:
    """A reward is meaned into a percentage, so 100 would inflate the board."""
    assert isolated_verifier.parse_reward("1.0\n") == 1.0
    assert isolated_verifier.parse_reward("0\n") == 0.0
    for bad in ("100", "-1", "1.5"):
        with pytest.raises(ValueError, match="outside"):
            isolated_verifier.parse_reward(bad)


def test_reward_json_is_preferred_over_reward_txt() -> None:
    """Harbor reads reward.json first; several v4 graders write only that file."""
    command = isolated_verifier.read_reward_command()

    assert command.index(isolated_verifier.REWARD_JSON_PATH) < command.index(isolated_verifier.REWARD_PATH)
    assert isolated_verifier.parse_reward('{"reward": 1}\n') == 1.0
    assert isolated_verifier.parse_reward('{\n  "reward": 0.0\n}\n') == 0.0
    with pytest.raises(ValueError, match="outside"):
        isolated_verifier.parse_reward('{"reward": 2}')
    with pytest.raises(ValueError, match="not a number"):
        isolated_verifier.parse_reward('{"reward": "1"}')
    with pytest.raises(KeyError):
        isolated_verifier.parse_reward('{"score": 1}')


def test_reward_json_is_found_behind_the_pty_echoed_command_line() -> None:
    """The PTY exec echoes the shell's own setup line before `cat` prints the file.

    medical-claims-processing wrote a valid reward.json and was still scored as an
    error: `float('{"reward": 0.0}')`.
    """
    pty_output = 'root@tb-verifier:/# stty -echo; unset _CBS_PTY_CREATE_MARKER\r\n{"reward": 0.0}\r\n'

    assert isolated_verifier.parse_reward(pty_output) == 0.0
    assert (
        isolated_verifier.parse_reward("root@tb-verifier:/# stty -echo; unset _CBS_PTY_CREATE_MARKER\r\n1\r\n") == 1.0
    )


def test_artifact_commands_run_on_busybox_sidecars() -> None:
    """redis:alpine and kafka-native ship BusyBox: no `find -xtype`, no `tar --null`.

    BusyBox `find` exits 1 on `-xtype`.
    """
    pack = isolated_verifier.pack_command("/data", "/tmp/a.tar.gz")

    assert "-xtype" not in pack
    assert "--null" not in pack
    assert "-print0" not in pack
    # A newline-delimited list would split such a name into two missing members
    # and ship the archive without it under the status-1 allowance.
    assert pack.index("printf '*\\n*'") < pack.index("-print >")
    assert "exit 2" in pack


def test_pack_skips_a_member_that_disappeared() -> None:
    """Writing to a temp name and renaming it removes a file between listing and packing."""
    assert "--ignore-failed-read" in isolated_verifier.pack_command("/app/out", "/tmp/a.tar.gz")


def test_a_shrinking_member_is_detected_as_fabricated() -> None:
    """tar pads it to its listed length, so the grader sees a right-sized file of zeros."""
    assert isolated_verifier.fabricated_content("tar: /app/out/f: File shrank by 40 bytes; padding with zeros")
    assert not isolated_verifier.fabricated_content("tar: /app/out/f: file changed as we read it")
    assert not isolated_verifier.fabricated_content("")


def test_expanded_size_is_measured_without_extracting() -> None:
    """A packed bound does not bound what unpacking writes: ratios beat it easily."""
    command = isolated_verifier.expanded_size_command("/tmp/a.tar.gz")

    # Not from `tar -tv` columns: its owner and group come from the header the
    # agent wrote, and a name holding a space shifts the size column away.
    assert "-tzvf" not in command
    assert "gzip -dc /tmp/a.tar.gz" in command
    assert f"head -c {isolated_verifier.MAX_EXPANDED_ARTIFACT_BYTES + 1}" in command
    # No bashisms: the verifier image is the task's, and dash aborts on `set -o pipefail`.
    assert "pipefail" not in command
    # Listing only: nothing is written while measuring.
    assert "-x" not in command
