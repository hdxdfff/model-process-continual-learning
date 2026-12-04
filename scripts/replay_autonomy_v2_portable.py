"""Replay both archived v2 filing results across host platforms without editing the archive."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
from importlib import import_module
from io import BytesIO
from json import dumps, loads
from pathlib import Path
from platform import system
from runpy import run_path
from shutil import disk_usage
from struct import unpack_from
from sys import path as module_path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile

import sys


ARCHIVE = "ee1644d682ea50cbb561a90e9dd715217fe0b86bf293c000cb22aca28757046b"
PROGRAMS = {
    "audit.json": "verify_autonomy_dual_project_plan128.py",
    "information-bound.json": "analyze_autonomy_filing_information_bound.py",
}


def digest(file):
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def hashes(root):
    checked = {}
    for group in ("bundle.sha256", "freeze.sha256", "source.sha256"):
        rows = (root/group).read_text(encoding="utf-8").splitlines()
        for row in rows:
            key, name = row.split("  ", 1)
            item = (root/name).resolve(strict=True)
            assert item.is_relative_to(root) and digest(item) == key
            assert checked.setdefault(name, key) == key
    return checked


def creator_offsets(blob):
    with ZipFile(BytesIO(blob)) as package:
        start = package.start_dir
        entries = package.infolist()
        result = []
        for entry in entries:
            assert blob[start:start+4] == b"PK\x01\x02"
            assert blob[start+5] == entry.create_system
            result.append(start+5)
            advance = sum(unpack_from("<HHH", blob, start+28))
            start += 46+advance
    return result


def checked_writer(world, documents, counts, current_writer=None):
    writer = world.render
    native_zip_info = world.ZipInfo
    creators = set()
    for pathname in documents.glob("*.docx"):
        assert digest(pathname) == pathname.stem
        with ZipFile(pathname) as package:
            creators.update(info.create_system for info in package.infolist())
    assert creators == {3}
    counts["archive_creator"] = 3

    class RecordedZipInfo(native_zip_info):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.create_system = 3

    verified = set()
    sandboxed = set()

    def render(job, rule):
        if current_writer is not None:
            replay = current_writer(job, rule)
        else:
            world.ZipInfo = RecordedZipInfo
            try:
                replay = writer(job, rule)
            finally:
                world.ZipInfo = native_zip_info
        key = sha256(replay).hexdigest()
        if key not in verified and key not in sandboxed:
            sealed = documents / (key+".docx")
            # The capacity simulation writes its own temporary documents.
            if not sealed.is_file():
                sandboxed.add(key)
                counts["capacity_objects"] = len(sandboxed)
                return replay
            assert sealed.read_bytes() == replay
            default = writer(job, rule)
            positions = creator_offsets(default)
            assert len(default) == len(replay) and positions == creator_offsets(replay)
            difference = [i for i, (a,b) in enumerate(zip(default,replay,strict=True)) if a != b]
            expected = [i for i in positions if default[i] != replay[i]]
            assert difference == expected
            if difference:
                counts["native_hash_mismatches"] += 1
                counts["native_different_creator_bytes"] += len(difference)
            counts["native_creator"] = default[positions[0]]
            assert all(default[i] == counts["native_creator"] for i in positions)
            verified.add(key)
        return replay

    world.render = render
    return verified


def run(archive, scratch, writer_source=None):
    assert digest(archive) == ARCHIVE
    with TemporaryDirectory(prefix="filing-portable-",dir=scratch) as session:
        temp = Path(session)
        root = temp/"archive"
        root.mkdir()
        with open_tar(archive,"r:gz") as package:
            entries = package.getmembers()
            size = sum(item.size for item in entries)
            reserve = (20 if system()=="Windows" else 8)*2**30
            assert size < 2*2**30 and disk_usage(temp).free-size > reserve
            package.extractall(root,members=entries,filter="data")
        source = root/"source"
        locked = hashes(root)
        module_path[:0] = [str(source),str(source/"src")]
        world = import_module("scripts.autonomy_dual_project_world")
        assert Path(world.__file__).resolve().is_relative_to(source.resolve())
        objects = root/"runs"/"objects"
        details = {"native_hash_mismatches":0,"native_different_creator_bytes":0}
        current = None
        if writer_source is not None:
            current = run_path(str(writer_source))["render"]
            details["current_writer_sha256"] = digest(writer_source)
        actual = checked_writer(world,objects,details,current)
        results = {}
        arguments = sys.argv[:]
        try:
            for name, scriptname in PROGRAMS.items():
                script = root/"audit-source"/"scripts"/scriptname
                result = temp/name
                sys.argv[:] = [str(script),str(root),"--output",str(result)]
                run_path(str(script),run_name="__main__")
                assert result.read_bytes() == (root/name).read_bytes()
                results[name] = digest(result)
        finally:
            sys.argv[:] = arguments
        assert hashes(root) == locked
        assert actual == {item.stem for item in objects.glob("*.docx")}
        audit = loads((root/"audit.json").read_bytes())
        assert audit["documents"] == len(actual) == 404 and audit["main_ticks"] == 5120
        details.update({"platform":system(),"documents":len(actual),"main_ticks":audit["main_ticks"],
                        "source_members":len(locked),"archive_sha256":ARCHIVE,"results":results})
    return details


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--scratch",type=Path,default=Path(gettempdir()))
    p.add_argument("--writer-source",type=Path)
    a = p.parse_args()
    writer = a.writer_source.resolve() if a.writer_source else None
    report=run(a.archive.resolve(),a.scratch.resolve(),writer)
    with a.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(dumps(report,sort_keys=True)+"\n")
    print(dumps(report,sort_keys=True))


if __name__=="__main__":
    main()
