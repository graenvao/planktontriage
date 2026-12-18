"""Clean-clone preparation for SMHI v2 without the 1.30 GB download.

Fetches, via HTTP range requests against the Figshare annotated-images
zip (v7, file 70912263, CC BY 4.0, DOI 10.17044/SCILIFELAB.25883455):
  1. the zip end-of-central-directory + central directory
     -> data/smhi/zip_central_directory.json
  2. every metadata TSV entry -> data/smhi/metadata/<class>/*.tsv
Creates data dirs. The frozen split manifest in results/ is included
in the repo and is NOT regenerated here (regenerating could change
the frozen split); scripts/build_smhi_split.py is provenance only.
Then: scripts/fetch_smhi_images.py, scripts/train_eval_smhi.py.
"""
import json
import struct
import zlib
from pathlib import Path

import threading
from concurrent.futures import ThreadPoolExecutor

import requests

_local = threading.local()

ROOT = Path(__file__).resolve().parents[1]
URL = "https://ndownloader.figshare.com/files/70912263"
ZIP_SIZE = 1297432203  # v7 annotated images; verify if dataset updates


def range_get(start: int, end: int) -> bytes:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    r = _local.s.get(URL, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
    r.raise_for_status()
    assert r.status_code == 206, r.status_code
    return r.content


def parse_central_directory() -> list[dict]:
    tail = range_get(ZIP_SIZE - 65557, ZIP_SIZE)
    eocd = tail.rfind(b"PK\x05\x06")
    assert eocd >= 0, "EOCD not found; ZIP_SIZE may be stale for a new version"
    _, _, _, n_entries, cd_size, cd_offset, _ = struct.unpack(
        "<HHHHIIH", tail[eocd + 4:eocd + 22])
    if n_entries == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        # ZIP64: locator (PK0607) precedes EOCD, points to ZIP64 EOCD (PK0606)
        loc = tail.rfind(b"PK\x06\x07", 0, eocd)
        assert loc >= 0, "ZIP64 locator not found"
        z64_offset = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
        rec = range_get(z64_offset, z64_offset + 56)
        assert rec[:4] == b"PK\x06\x06"
        n_entries, cd_size, cd_offset = struct.unpack("<QQQ", rec[32:56])
    # Central directory is ~12 MB and single range requests are slow;
    # fetch in parallel 1 MB chunks.
    chunks = [(cd_offset + i, min(cd_offset + i + 1_000_000, cd_offset + cd_size))
              for i in range(0, cd_size, 1_000_000)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        cd = b"".join(pool.map(lambda se: range_get(*se), chunks))
    entries, off = [], 0
    while off < len(cd):
        assert cd[off:off + 4] == b"PK\x01\x02", off
        fields = struct.unpack("<HHHHHHIIIHHHHHII", cd[off + 4:off + 46])
        method, csize, usize = fields[3], fields[7], fields[8]
        nlen, elen, clen, lhoff = fields[9], fields[10], fields[11], fields[15]
        name = cd[off + 46:off + 46 + nlen].decode()
        # ZIP64 extra field (tag 0x0001): values present, in order, for
        # each of usize/csize/lhoff that is 0xFFFFFFFF in the header.
        extra = cd[off + 46 + nlen:off + 46 + nlen + elen]
        eoff = 0
        while eoff + 4 <= len(extra):
            tag, size = struct.unpack("<HH", extra[eoff:eoff + 4])
            if tag == 0x0001:
                vals = struct.unpack(f"<{size // 8}Q", extra[eoff + 4:eoff + 4 + size])
                vi = 0
                if usize == 0xFFFFFFFF:
                    usize = vals[vi]; vi += 1
                if csize == 0xFFFFFFFF:
                    csize = vals[vi]; vi += 1
                if lhoff == 0xFFFFFFFF:
                    lhoff = vals[vi]; vi += 1
            eoff += 4 + size
        entries.append({"name": name, "method": method, "csize": csize,
                        "usize": usize, "lhoff": lhoff})
        off += 46 + nlen + elen + clen
    assert len(entries) == n_entries, (len(entries), n_entries)
    return entries


def extract_entry(e: dict) -> bytes:
    blob = range_get(e["lhoff"], e["lhoff"] + 30 + 512 + e["csize"])
    sig, *_r, nlen, elen = struct.unpack("<IHHHHHIIIHH", blob[:30])
    assert sig == 0x04034B50
    comp = blob[30 + nlen + elen:30 + nlen + elen + e["csize"]]
    raw = zlib.decompress(comp, -15) if e["method"] == 8 else comp
    assert len(raw) == e["usize"]
    return raw


def main():
    for d in ["data/smhi/metadata", "data/smhi/images", "data/processed",
              "data/raw", "models"]:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    cd_path = ROOT / "data/smhi/zip_central_directory.json"
    if cd_path.exists():
        entries = json.loads(cd_path.read_text())
        print(f"central directory cached: {len(entries)} entries")
    else:
        entries = parse_central_directory()
        cd_path.write_text(json.dumps(entries))
        print(f"central directory fetched: {len(entries)} entries")
    tsvs = [e for e in entries if e["name"].endswith(".tsv")]
    def fetch_tsv(e):
        dest = ROOT / "data/smhi/metadata" / e["name"]
        if dest.exists() and dest.stat().st_size == e["usize"]:
            return 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(extract_entry(e))
        return 1
    with ThreadPoolExecutor(max_workers=12) as pool:
        fetched = sum(pool.map(fetch_tsv, tsvs))
    print(f"metadata TSVs: {len(tsvs)} total, {fetched} fetched")
    manifest = ROOT / "results/smhi_split_manifest.json"
    assert manifest.exists(), "frozen split manifest missing from repo"
    print("frozen manifest present:", manifest.name)


if __name__ == "__main__":
    main()
