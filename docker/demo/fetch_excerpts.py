"""Download short excerpts of the public BorealHDR sequences.

The sequences are 0.3 to 25 GB zip files. The server accepts byte ranges, so
this script reads only the left images of a few bracketing cycles: the first
START cycles and WINDOW consecutive cycles from the middle of the sequence.
The links come from the README; they need https, because the server refuses
connections on port 80.

Usage: fetch_excerpts.py <output directory> [number of sequences]
Environment: START (default 4), WINDOW (default 15), JOBS (default 8)
"""
import http.client
import io
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

README = Path(__file__).resolve().parents[2] / "README.md"
BRACKETS = ("1.0", "2.0", "4.0", "8.0", "16.0", "32.0")
HOST = "https://norlab2.s3.valeria.science/"
START = int(os.environ.get("START", "4"))
WINDOW = int(os.environ.get("WINDOW", "15"))
JOBS = int(os.environ.get("JOBS", "8"))


class RemoteFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests."""

    def __init__(self, url):
        super().__init__()
        if not url.startswith(HOST):
            raise ValueError(f"unexpected host: {url}")
        self.url = url
        self.position = 0
        self.length = 0
        self.length = int(self.request(0, 0)[1].split("/")[1])

    def request(self, first, last):
        for attempt in range(8):
            try:
                request = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={first}-{last}"})
                with urllib.request.urlopen(request, timeout=90) as reply:
                    data = reply.read()
                    if len(data) != last - first + 1:
                        raise OSError("short reply")
                    return data, reply.headers["Content-Range"]
            except (urllib.error.URLError, http.client.HTTPException,
                    OSError) as error:
                print(f"retry {attempt + 1}: {error}", flush=True)
                time.sleep(3 * (attempt + 1))
        raise OSError(f"cannot read {self.url.split('?')[0]}")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        base = {0: 0, 1: self.position, 2: self.length}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer):
        if self.position >= self.length:
            return 0
        last = min(self.length, self.position + len(buffer)) - 1
        data, _ = self.request(self.position, last)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def sequence_links():
    """Return {sequence name: https link} from the tables of the README."""
    links = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        found = re.match(r"\| (backpack_\S+) .*\((http[^)]*)\)", line)
        if found:
            links[found.group(1)] = re.sub("^http:", "https:", found.group(2))
    return links


def read_member(remote, info):
    """Read one archive member with a single range request."""
    first = info.header_offset
    # 30-byte header, name and an extra field of at most a few hundred bytes
    last = min(remote.length - 1, first + 30 + len(info.filename) + 512
               + info.compress_size)
    block = remote.request(first, last)[0]
    if block[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(info.filename)
    begin = 30 + sum(struct.unpack("<HH", block[26:30]))
    data = block[begin:begin + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise zipfile.BadZipFile(f"CRC error in {info.filename}")
    return data


def fetch(item):
    """Download the excerpt of one sequence, unless it is already there."""
    name, url, output, images_pool = item
    folder = output / name
    if (folder / "excerpt.json").is_file():
        return 0
    remote = RemoteFile(url)
    archive = zipfile.ZipFile(io.BufferedReader(remote, 1 << 18))
    # some archives have the sequence name as top folder, others do not
    images = {b: sorted((i for i in archive.infolist()
                         if re.fullmatch(rf"({name}/)?camera_left/{b}/\d+\.png",
                                         i.filename)),
                        key=lambda i: i.filename) for b in BRACKETS}
    cycles = min(len(v) for v in images.values())
    middle = max(START, (cycles - WINDOW) // 2)
    chosen = list(range(START)) + list(range(middle,
                                             min(cycles, middle + WINDOW)))

    def save(info):
        target = folder / info.filename.removeprefix(f"{name}/")
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".part")
            partial.write_bytes(read_member(remote, info))
            partial.rename(target)
        return target.stat().st_size

    size = sum(images_pool.map(
        save, [images[b][c] for b in BRACKETS for c in chosen]))
    (folder / "excerpt.json").write_text(json.dumps(
        {"cycles_in_sequence": cycles, "start": START, "cycles": chosen}))
    print(f"{name}: {len(chosen)} of {cycles} cycles, {size / 1e6:.0f} MB",
          flush=True)
    return size


def spread_order(index):
    """Sort key that spreads any first part of a list over the whole list."""
    return int(f"{index:08b}"[::-1], 2)


def main():
    """Fetch the excerpts in parallel."""
    output = Path(sys.argv[1])
    links = sequence_links()
    names = sorted(links)
    if len(sys.argv) > 2:  # evenly spaced over the recording days
        count = int(sys.argv[2])
        names = [names[int(k * len(names) / count)] for k in range(count)]
    # so that an interrupted download still covers all the recording days
    names = [names[k] for k in sorted(range(len(names)), key=spread_order)]
    with ThreadPoolExecutor(3) as pool, ThreadPoolExecutor(JOBS) as images:
        sizes = list(pool.map(fetch, [(n, links[n], output, images)
                                      for n in names]))
    print(f"{len(sizes)} sequences, {sum(sizes) / 1e9:.2f} GB downloaded")


if __name__ == "__main__":
    main()
