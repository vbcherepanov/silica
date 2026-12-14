"""Helpers of scripts/engine-runtime.sh and scripts/bundle.sh. Run with the runtime's own interpreter, `-I`.

Subcommands:
  macho <dir>                      print every Mach-O file below <dir>, one path per NUL-terminated record
  scrub <dir> <prefix>             remove build-host paths from the runtime (sysconfig data, direct_url.json)
  audit <dir> <marker>...          exit 1 and list files whose bytes contain one of the markers
  prune <runtime> <list>           apply Packaging/engine-prune.txt: `dist NAME` must not be installed (it is left out of
                                   the requirements by engine-runtime.sh), `path GLOB` deletes what the glob matches below site-packages
                                   (`keep GLOB` lines exempt files from every path line); nothing matched = error
  manifest <runtime> <lock-sha> <extras>   write <runtime>/runtime.json
  leftovers <dir>                  exit 1 and list files that must not ship (console scripts, include trees,
                                   timestamp-based bytecode)
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

MACHO_MAGICS = {b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\xce\xfa\xed\xfe"}
BUILD_TEMP_PATH = re.compile(r"/(?:var/folders|private/var/folders|tmp)/[^\s'\"]*")
PLACEHOLDER_PREFIX = "/install"


def walk_files(root: Path):
    for base, _dirs, names in os.walk(root):
        for name in sorted(names):
            path = Path(base) / name
            if not path.is_symlink():
                yield path


def is_macho(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) in MACHO_MAGICS
    except OSError as exc:
        raise SystemExit(f"tool.py: cannot read {path}: {exc}") from exc


def cmd_macho(root: Path) -> int:
    out = sys.stdout.buffer
    for path in walk_files(root):
        if is_macho(path):
            out.write(os.fsencode(path) + b"\0")
    return 0


def scrub_text(text: str, prefix: str) -> str:
    return BUILD_TEMP_PATH.sub("", text.replace(prefix, PLACEHOLDER_PREFIX))


def cmd_scrub(root: Path, prefix: str) -> int:
    changed = 0
    for path in walk_files(root):
        name = path.name
        if name == "direct_url.json" or (name.startswith("_sysconfigdata") and name.endswith(".py")):
            if name == "direct_url.json":
                path.unlink()
            else:
                text = path.read_text()
                path.write_text(scrub_text(text, prefix))
            changed += 1
    print(f"scrubbed {changed} files")
    return 0


def cmd_audit(root: Path, markers: list[str]) -> int:
    needles = [m.encode() for m in markers]
    hits = []
    for path in walk_files(root):
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise SystemExit(f"tool.py: cannot read {path}: {exc}") from exc
        if any(n in data for n in needles):
            hits.append(path)
    for path in hits:
        print(path)
    return 1 if hits else 0


HASH_BASED_FLAGS = {1, 3}


def cmd_leftovers(root: Path) -> int:
    """Lists what must not ship: console scripts, headers, and bytecode that is not hash-based.

    A timestamp-based .pyc is rewritten by Python when its source looks newer, which would break the seal.
    """
    bad: list[Path] = []
    bin_dir = root / "bin"
    if bin_dir.is_dir():
        bad += [p for p in bin_dir.iterdir() if not p.name.startswith("python")]
    bad += [root / name for name in ("include", "share") if (root / name).exists()]
    for path in walk_files(root):
        if path.suffix != ".pyc":
            continue
        with path.open("rb") as handle:
            header = handle.read(8)
        if len(header) < 8 or int.from_bytes(header[4:8], "little") not in HASH_BASED_FLAGS:
            bad.append(path)
    for path in bad:
        print(path)
    return 1 if bad else 0


def site_packages(runtime: Path) -> Path:
    found = sorted((runtime / "lib").glob("python3.*/site-packages"))
    if len(found) != 1:
        raise SystemExit(f"tool.py: expected one site-packages below {runtime}, found {len(found)}")
    return found[0]


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def remove_empty_dirs(root: Path) -> None:
    for base, _dirs, _files in os.walk(root, topdown=False):
        path = Path(base)
        if path != root and not any(path.iterdir()):
            path.rmdir()


def tree_size(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(p.lstat().st_size for p in path.rglob("*") if not p.is_dir())


def installed(sp: Path, name: str) -> list[Path]:
    wanted = normalise(name)
    return [d for d in sp.glob("*.dist-info") if normalise(d.stem.rsplit("-", 1)[0]) == wanted]


def cmd_prune(runtime: Path, listing: Path) -> int:
    sp = site_packages(runtime)
    total = 0
    lines = listing.read_text().splitlines()
    keep = [
        raw.split("#", 1)[0].strip().partition(" ")[2].strip()
        for raw in lines
        if raw.split("#", 1)[0].strip().startswith("keep ")
    ]
    for number, raw in enumerate(lines, 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        kind, _, argument = line.partition(" ")
        argument = argument.strip()
        if kind == "dist" and argument:
            if installed(sp, argument):
                raise SystemExit(f"tool.py: {listing.name}:{number}: {argument} is installed but must be left out")
            continue
        elif kind == "path" and argument:
            matches = [
                m
                for m in sorted(sp.glob(argument))
                if not any(fnmatch.fnmatchcase(m.relative_to(sp).as_posix(), pattern) for pattern in keep)
            ]
            if not matches:
                raise SystemExit(f"tool.py: {listing.name}:{number}: nothing matches {argument!r}")
            freed = 0
            for match in matches:
                if sp.resolve() not in match.resolve().parents:
                    raise SystemExit(f"tool.py: {listing.name}:{number}: {match} is outside site-packages")
                freed += tree_size(match)
                shutil.rmtree(match) if match.is_dir() and not match.is_symlink() else match.unlink()
        elif kind == "keep" and argument:
            continue
        else:
            raise SystemExit(f"tool.py: {listing.name}:{number}: cannot read {raw!r}")
        total += freed
        print(f"  {kind} {argument}: {freed / 1e6:.1f} MB")
    remove_empty_dirs(sp)
    print(f"pruned {total / 1e6:.1f} MB")
    return 0


def cmd_manifest(runtime: Path, lock_sha: str, extras: str) -> int:
    sp = site_packages(runtime)
    engine = next(iter(metadata.distributions(name="silica-engine", path=[str(sp)])), None)
    if engine is None:
        raise SystemExit("tool.py: silica-engine is not installed in the runtime")
    python = ".".join(str(part) for part in sys.version_info[:3])
    interpreter = f"bin/python{sys.version_info.major}.{sys.version_info.minor}"
    if not (runtime / interpreter).is_file():
        raise SystemExit(f"tool.py: {interpreter} is missing in {runtime}")
    document = {
        "python": python,
        "engine": engine.version,
        "interpreter": interpreter,
        "lock_sha256": lock_sha,
        "extras": extras.split(),
    }
    (runtime / "runtime.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    command, root = argv[1], Path(argv[2])
    if command == "macho":
        return cmd_macho(root)
    if command == "scrub" and len(argv) == 4:
        return cmd_scrub(root, argv[3])
    if command == "audit" and len(argv) >= 4:
        return cmd_audit(root, argv[3:])
    if command == "prune" and len(argv) == 4:
        return cmd_prune(root, Path(argv[3]))
    if command == "manifest" and len(argv) == 5:
        return cmd_manifest(root, argv[3], argv[4])
    if command == "leftovers":
        return cmd_leftovers(root)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
