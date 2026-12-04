"""Check every member of a decompressed tar stream against a SHA-256 file manifest."""

from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from re import fullmatch
from sys import stdin
from tarfile import open as open_tar


def member_name(raw):
    name = PurePosixPath(raw)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError(f"Unsafe archive member name: {raw!r}")
    return str(name)


def load_manifest(path):
    expected = {}
    for line in path.read_text().splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not name or not fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Malformed SHA-256 manifest entry: {line!r}")
        name = member_name(name)
        if name in expected:
            raise ValueError(f"Duplicate manifest member: {name}")
        expected[name] = digest
    if not expected:
        raise ValueError("The archive manifest is empty.")
    return expected


def verify(archive_stream, expected):
    remaining = dict(expected)
    total = 0
    with open_tar(fileobj=archive_stream, mode="r|") as archive:
        for member in archive:
            name = member_name(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Expected a regular file: {name}")
            if name not in remaining:
                raise ValueError(f"Unexpected or duplicate archive member: {name}")
            with archive.extractfile(member) as contents:
                actual = file_digest(contents, "sha256").hexdigest()
            if actual != remaining.pop(name):
                raise ValueError(f"SHA-256 mismatch: {name}")
            total += member.size
    if remaining:
        example = next(iter(remaining))
        raise ValueError(f"Archive is missing {len(remaining)} manifest members, including {example}")
    return total


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    options = parser.parse_args()
    files = load_manifest(options.manifest)
    num_bytes = verify(stdin.buffer, files)
    print(f"Verified {len(files)} files and {num_bytes} uncompressed bytes.")
