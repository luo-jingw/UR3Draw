#!/usr/bin/env bash
# Downloads the Phase 2 selection of the BURGER dataset anonymously at the pinned revision, verifies every file,
# extracts the maniskill/single shards next to their archives and makes data/burger_hf/ read-only.
#
# Selection (owned by this script):
#   - all of svg_samples/;
#   - painter-real/real_10class_100/ without videos;
#   - for the 10 categories of real_10class_100/meta/tasks.jsonl: painter-libero-single-v6/<category>/ without
#     videos, and maniskill/single/shards/<category>.tar with maniskill/single/{SHA256SUMS,archives.json,manifest.json}.
#
# Checks:
#   - every downloaded file against the Hub tree at the pinned revision: size, and the LFS SHA-256 (LFS files) or the
#     git blob SHA-1 (other files);
#   - the checksum files the dataset ships: svg_samples/SHA256SUMS, maniskill/single/SHA256SUMS;
#   - every extracted shard member against the shard's _archive_manifest.json (size and SHA-256).
#
# Usage: bash scripts/download_burger_data.sh [report_dir]
# A second run needs write access again: chmod -R u+w data/burger_hf
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT_DIR/.venv/bin/python"
DATA_DIR="$ROOT_DIR/data/burger_hf"
REPORT_DIR="${1:-$ROOT_DIR/runs/burger/published}/download"
REPO_ID=Zhaosying66/BURGER
REVISION=98ca7f88225faa7048769664db160c7d8af672e6
REAL_SUBSET=painter-real/real_10class_100
# Anonymous access: no stored or environment token is read.
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

mkdir -p "$DATA_DIR" "$REPORT_DIR"

# fetch <label> <exclude_regex> <repo path>...: resolves each repo path (a folder is listed recursively) at the pinned
# revision, drops files matching the exclude regex, downloads the rest into DATA_DIR and verifies each file against
# the tree entry. Writes REPORT_DIR/<label>.json and fails when any file does not match.
fetch() {
  "$PY" -I - "$REPO_ID" "$REVISION" "$DATA_DIR" "$REPORT_DIR" "$@" <<'PY'
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile, RepoFolder

CHUNK_BYTES: int = 1 << 24
WORKERS: int = 8


@dataclass(frozen=True)
class RemoteFile:
    path: str
    size: int
    lfs_sha256: str  # empty for files stored in git
    blob_id: str     # git blob SHA-1


@dataclass(frozen=True)
class FileCheck:
    path: str
    size: int
    method: str      # "lfs-sha256" | "git-blob-sha1"
    expected: str
    measured: str
    ok: bool


def remote_files(api: HfApi, repo_id: str, revision: str, repo_paths: list[str]) -> list[RemoteFile]:
    infos = api.get_paths_info(repo_id, repo_paths, repo_type="dataset", revision=revision, token=False)
    found = {info.path for info in infos}
    missing = sorted(set(repo_paths) - found)
    if missing:
        raise SystemExit(f"not found at {revision}: {missing}")
    entries: list[RepoFile] = []
    for info in infos:
        if isinstance(info, RepoFolder):
            entries.extend(e for e in api.list_repo_tree(repo_id, path_in_repo=info.path, repo_type="dataset",
                                                         revision=revision, recursive=True, token=False)
                           if isinstance(e, RepoFile))
        else:
            entries.append(info)
    return [RemoteFile(path=e.path, size=int(e.size), lfs_sha256=e.lfs.sha256 if e.lfs else "", blob_id=e.blob_id)
            for e in entries]


def check(local: Path, remote: RemoteFile) -> FileCheck:
    size = local.stat().st_size
    if remote.lfs_sha256:
        digest = hashlib.sha256()
        expected, method = remote.lfs_sha256, "lfs-sha256"
    else:
        digest = hashlib.sha1(f"blob {size}\0".encode())
        expected, method = remote.blob_id, "git-blob-sha1"
    with local.open("rb") as handle:
        while block := handle.read(CHUNK_BYTES):
            digest.update(block)
    measured = digest.hexdigest()
    return FileCheck(path=remote.path, size=size, method=method, expected=expected, measured=measured,
                     ok=size == remote.size and measured == expected)


def main(argv: list[str]) -> None:
    repo_id, revision, data_dir, report_dir, label, exclude = argv[:6]
    repo_paths = argv[6:]
    api = HfApi(token=False)
    files = remote_files(api, repo_id, revision, repo_paths)
    if exclude:
        files = [f for f in files if not re.search(exclude, f.path)]
    t0 = time.time()

    def download(remote: RemoteFile) -> FileCheck:
        local = Path(hf_hub_download(repo_id, remote.path, repo_type="dataset", revision=revision,
                                     local_dir=data_dir, token=False))
        return check(local, remote)

    with ThreadPoolExecutor(WORKERS) as pool:
        checks = list(pool.map(download, files))
    failed = [c.path for c in checks if not c.ok]
    report = dict(label=label, repo_id=repo_id, revision=revision, repo_paths=repo_paths, exclude=exclude,
                  files=len(checks), bytes=sum(c.size for c in checks), failed=failed,
                  methods={m: sum(c.method == m for c in checks) for m in ("lfs-sha256", "git-blob-sha1")},
                  wall_s=round(time.time() - t0, 1), checks=[asdict(c) for c in checks])
    Path(report_dir, f"{label}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"[fetch] {label}: {report['files']} files, {report['bytes']:,d} bytes, {report['methods']}, "
          f"{len(failed)} failed, {report['wall_s']} s")
    if failed:
        raise SystemExit(f"{label}: {len(failed)} files do not match the Hub tree, e.g. {failed[:3]}")


main(sys.argv[1:])
PY
}

# 1. SVG samples and the real subset, whose tasks name the 10 categories.
fetch svg_samples "" svg_samples
fetch real_10class_100 "/videos/" "$REAL_SUBSET"

# 2. Categories: "a backpack" -> backpack, "an alarm clock" -> alarm_clock.
mapfile -t CATEGORIES < <("$PY" -I - "$DATA_DIR/$REAL_SUBSET/meta/tasks.jsonl" <<'PY'
import json
import re
import sys

for line in open(sys.argv[1], encoding="utf-8"):
    task = json.loads(line)["task"]
    match = re.fullmatch(r"(?:a|an) ([a-z ]+)", task)
    if match is None:
        raise SystemExit(f"task {task!r} is not 'a <category>' or 'an <category>'")
    print(match.group(1).replace(" ", "_"))
PY
)
echo "[categories] ${#CATEGORIES[@]}: ${CATEGORIES[*]}"
if [[ ${#CATEGORIES[@]} -ne 10 ]]; then
  echo "expected 10 categories in $REAL_SUBSET/meta/tasks.jsonl" >&2
  exit 1
fi
printf '%s\n' "${CATEGORIES[@]}" > "$REPORT_DIR/categories.txt"

# 3. LIBERO categories and maniskill/single shards.
LIBERO_PATHS=()
SHARD_PATHS=()
for category in "${CATEGORIES[@]}"; do
  LIBERO_PATHS+=("painter-libero-single-v6/$category")
  SHARD_PATHS+=("maniskill/single/shards/$category.tar")
done
fetch painter-libero-single-v6 "/videos/" "${LIBERO_PATHS[@]}"
fetch maniskill_single "" maniskill/single/SHA256SUMS maniskill/single/archives.json maniskill/single/manifest.json \
  "${SHARD_PATHS[@]}"

# 4. Checksum files shipped with the dataset.
(cd "$DATA_DIR/svg_samples" && sha256sum -c SHA256SUMS) > "$REPORT_DIR/svg_samples.sha256sum.txt"
(cd "$DATA_DIR/maniskill/single" && sha256sum --ignore-missing -c SHA256SUMS) > "$REPORT_DIR/maniskill_single.sha256sum.txt"
echo "[sha256sum] svg_samples: $(grep -c ': OK$' "$REPORT_DIR/svg_samples.sha256sum.txt") OK;" \
  "maniskill/single: $(grep -c ': OK$' "$REPORT_DIR/maniskill_single.sha256sum.txt") OK"

# 5. Extract the shards into DATA_DIR (each holds maniskill/single/<category>/) and verify every member.
"$PY" -I - "$DATA_DIR" "$REPORT_DIR" "${CATEGORIES[@]}" <<'PY'
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path

CHUNK_BYTES: int = 1 << 24


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def extract(data_dir: Path, category: str) -> dict[str, object]:
    root = f"maniskill/single/{category}/"
    shard = data_dir / "maniskill/single/shards" / f"{category}.tar"
    t0 = time.time()
    with tarfile.open(shard, "r:") as tar:
        members = tar.getmembers()
        outside = [m.name for m in members if not m.name.startswith(root) or not (m.isfile() or m.isdir())]
        if outside:
            raise SystemExit(f"{shard}: members outside {root} or not regular files: {outside[:3]}")
        tar.extractall(data_dir, filter="data")
    manifest = json.loads((data_dir / root / "_archive_manifest.json").read_text())
    expected = manifest["files"]
    extracted = {m.name for m in members if m.isfile()} - {root + "_archive_manifest.json"}
    mismatched = [name for name, entry in expected.items()
                  if (data_dir / name).stat().st_size != entry["size"] or sha256(data_dir / name) != entry["sha256"]]
    return dict(category=category, members=len(expected), bytes=sum(e["size"] for e in expected.values()),
                not_in_manifest=sorted(extracted - set(expected)), not_extracted=sorted(set(expected) - extracted),
                mismatched=mismatched, wall_s=round(time.time() - t0, 1))


data_dir, report_dir, categories = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
results = [extract(data_dir, c) for c in categories]
(report_dir / "maniskill_single_extract.json").write_text(json.dumps(results, indent=1) + "\n")
for r in results:
    print(f"[extract] {r['category']}: {r['members']} members, {r['bytes']:,d} bytes, "
          f"{len(r['mismatched'])} mismatched, {len(r['not_in_manifest'])} unlisted, "
          f"{len(r['not_extracted'])} missing, {r['wall_s']} s")
bad = [r["category"] for r in results if r["mismatched"] or r["not_in_manifest"] or r["not_extracted"]]
if bad:
    raise SystemExit(f"shard members do not match _archive_manifest.json: {bad}")
PY

# 6. Downloaded data is read-only from here on.
chmod -R a-w "$DATA_DIR"
du -sb "$DATA_DIR" | tee "$REPORT_DIR/du.txt"
echo "[done] $DATA_DIR is read-only; reports in $REPORT_DIR"
