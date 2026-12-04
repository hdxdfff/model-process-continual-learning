"""Verify the frozen publication study on native Windows."""

from argparse import ArgumentParser
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
from json import dumps, loads
from pathlib import Path
from platform import system
from shutil import disk_usage
from subprocess import run
from sys import argv, executable
from tarfile import open as open_tar
from tempfile import TemporaryDirectory, gettempdir


HORIZON = "scripts.study_model_process_publication_horizon"
READ_ONLY_BOOTSTRAP = """
import sys
from runpy import run_module
from types import ModuleType

module, phase, *remaining = sys.argv[1:]
assert module == "scripts.study_model_process_publication_horizon" and phase == "score"

def reject_live_ledger(*args, **kwargs):
    raise RuntimeError("Frozen scoring cannot open a live stream ledger")

ledger = ModuleType("mpbench.stream_ledger")
ledger.open_stream = reject_live_ledger
sys.modules[ledger.__name__] = ledger
sys.argv = [module, phase, *remaining]
run_module(module, run_name="__main__", alter_sys=True)
"""


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def marker(stdout):
    records = [line.removeprefix("PACK_CHECK ") for line in stdout.splitlines()
               if line.startswith("PACK_CHECK ")]
    assert len(records) == 1
    return loads(records[0])


def call_frozen_replay(tree, results):
    spec = spec_from_file_location("frozen_publication_replay", tree / "replay.py")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)

    def call(command, **settings):
        if command[1:5] == ["-B", "-m", HORIZON, "score"]:
            # The capture module imports Linux locking even though scoring reads only sealed data.
            command = [command[0], "-B", "-c", READ_ONLY_BOOTSTRAP, *command[3:]]
        return run(command, **settings)

    replay.run = call
    argv[:] = [str(tree / "replay.py"), "--output", str(results)]
    replay.main()


def verify(target, scratch):
    assert system() == "Windows"
    data = target / "复现包.tar.gz"
    expected = (target / "复现包.sha256").read_text(encoding="utf-8").split()[0]
    assert digest(data) == expected
    before = disk_usage(scratch).free
    with TemporaryDirectory(prefix="gate-clean-extraction-", dir=scratch) as temp_name:
        temp = Path(temp_name).resolve()
        assert temp.parent == scratch
        tree = temp / "archive"
        tree.mkdir()
        with open_tar(data, "r:gz") as archive:
            entries = archive.getmembers()
            expanded = sum(entry.size for entry in entries)
            score_copy = sum(entry.size for entry in entries if entry.name.startswith(
                ("evidence/horizon-development/", "evidence/disjoint-audit/")))
            upper_bound = expanded + score_copy
            if upper_bound >= 2**31 or disk_usage(temp).free - upper_bound <= 20 * 2**30:
                raise RuntimeError(f"Verification needs {upper_bound} temporary bytes on {scratch}")
            archive.extractall(tree, members=entries, filter="data")
        results = temp / "results"
        native = run([executable, "-B", str(Path(__file__).resolve()), "--score-tree",
                      str(tree), str(results)], cwd=tree, capture_output=True,
                     text=True, encoding="utf-8", errors="replace")
        if native.returncode:
            (target / "Windows复算错误.log").write_text(native.stdout + native.stderr,
                                                        encoding="utf-8", newline="\n")
            native.check_returncode()
        observed = marker(native.stdout)
        assert observed == marker((target / "WSL复算.log").read_text(encoding="utf-8"))
        assert observed["reports"] == {path.name: digest(path) for path in results.glob("*.json")}
        assert observed["report_sha256"] == digest(results / "阶段报告.md") == digest(target / "阶段报告.md")
        (target / "Windows复算.log").write_text(native.stdout, encoding="utf-8", newline="\n")
        temporary_payload = sum(path.stat().st_size for path in temp.rglob("*") if path.is_file())
        before_cleanup = disk_usage(temp).free
    after = disk_usage(scratch).free
    proof = {"sha256": expected, "bytes": data.stat().st_size, **observed,
             "wsl_assembled_tree_scored": True, "windows_clean_extraction": True,
             "reports_byte_identical": True, "uncompressed": expanded,
             "temporary_upper_bound": upper_bound,
             "windows_scratch_payload_removed": temporary_payload,
             "windows_volume_free_before": before, "windows_volume_free_after": after,
             "windows_volume_free_increase_after_cleanup": after - before_cleanup,
             "windows_live_ledger_disabled_for_read_only_horizon": True,
             "windows_launcher_sha256": digest(Path(__file__).resolve())}
    record_path = target / "双端核验.json"
    if record_path.exists():
        previous = loads(record_path.read_text(encoding="utf-8"))
        for key in ("sha256", "reports", "report_sha256", "files"):
            assert proof[key] == previous[key], key
    record_path.write_text(dumps(proof, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(dumps(proof, sort_keys=True), flush=True)


def main():
    if len(argv) == 4 and argv[1] == "--score-tree":
        call_frozen_replay(Path(argv[2]), Path(argv[3]))
        return
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path(gettempdir()))
    parser.add_argument("--target", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    verify(args.target.resolve(), args.scratch.resolve())


if __name__ == "__main__":
    main()
