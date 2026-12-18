"""Fetch only the manifest-selected SMHI PNGs via Figshare range requests.

The annotated-images zip is 1.30 GB; the frozen split needs 3,779 PNGs
(~65 MB compressed). Entries are coalesced into range groups (gap <=256 KB)
using the cached zip central directory, fetched concurrently, decompressed,
and verified (uncompressed size + PNG signature). MD5s are recorded in
results/smhi_fetch_report.json. Images land in data/smhi/images/ (gitignored).
Already-present verified files are skipped, so reruns resume.
"""
import hashlib
import json
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "results/smhi_split_manifest.json").read_text())
CENTRAL = {e["name"]: e for e in
           json.loads((ROOT / "data/smhi/zip_central_directory.json").read_text())}
OUT = ROOT / "data/smhi/images"
URL = "https://ndownloader.figshare.com/files/70912263"
GAP = 262144
HEADER_SLACK = 30 + 512  # local header + name + extra field allowance

_local = threading.local()


def session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def entry_span(e):
    return e["lhoff"], e["lhoff"] + HEADER_SLACK + e["csize"]


def build_groups(entries):
    groups, current, current_end = [], [], None
    for e in entries:
        start, end = entry_span(e)
        if current and start - current_end > GAP:
            groups.append(current)
            current, current_end = [], None
        current.append(e)
        current_end = max(current_end or end, end)
    if current:
        groups.append(current)
    return groups


def extract(blob: bytes, group_start: int, e) -> bytes:
    off = e["lhoff"] - group_start
    sig, *_rest, nlen, elen = struct.unpack("<IHHHHHIIIHH", blob[off:off + 30])
    assert sig == 0x04034B50, (e["name"], hex(sig))
    data_start = off + 30 + nlen + elen
    comp = blob[data_start:data_start + e["csize"]]
    raw = zlib.decompress(comp, -15) if e["method"] == 8 else comp
    assert len(raw) == e["usize"], (e["name"], len(raw), e["usize"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", e["name"]
    return raw


def fetch_group(group):
    start = group[0]["lhoff"]
    end = max(entry_span(e)[1] for e in group)
    last_err = None
    for attempt in range(4):
        try:
            r = session().get(URL, headers={"Range": f"bytes={start}-{end - 1}"},
                              timeout=120)
            r.raise_for_status()
            assert r.status_code == 206, r.status_code
            blob = r.content
            break
        except Exception as err:  # retry transient network/redirect failures
            last_err = err
    else:
        raise RuntimeError(f"group at {start} failed: {last_err}")
    out = {}
    for e in group:
        raw = extract(blob, start, e)
        dest = OUT / e["name"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        out[e["name"]] = hashlib.md5(raw).hexdigest()
    return out


def main():
    paths = [i["path"] for items in MANIFEST["splits"].values() for i in items]
    entries, already = [], {}
    for p in paths:
        dest = OUT / p
        e = CENTRAL[p]
        if dest.exists() and dest.stat().st_size == e["usize"]:
            already[p] = hashlib.md5(dest.read_bytes()).hexdigest()
        else:
            entries.append(e)
    entries.sort(key=lambda e: e["lhoff"])
    groups = build_groups(entries)
    print(f"{len(paths)} selected, {len(already)} already present, "
          f"{len(entries)} to fetch in {len(groups)} range groups", flush=True)
    hashes = dict(already)
    done = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        for result in pool.map(fetch_group, groups):
            hashes.update(result)
            done += len(result)
            if done % 500 < len(result):
                print(f"fetched {done}/{len(entries)}", flush=True)
    assert len(hashes) == len(paths), (len(hashes), len(paths))
    report = {"files": len(hashes), "md5": dict(sorted(hashes.items()))}
    (ROOT / "results/smhi_fetch_report.json").write_text(json.dumps(report, indent=2))
    total_mb = sum((OUT / p).stat().st_size for p in paths) / 1e6
    print(f"done: {len(hashes)} PNGs, {total_mb:.1f} MB uncompressed")


if __name__ == "__main__":
    main()
