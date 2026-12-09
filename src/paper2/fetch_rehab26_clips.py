"""Fetch only selected video files out of REHAB26's 8.4 GB videos.zip (Zenodo 10.5281/zenodo.23018128, CC BY-NC 4.0)
using HTTP range requests, without downloading the whole archive.
Usage: python src/paper2/fetch_rehab26_clips.py list <substring>
       python src/paper2/fetch_rehab26_clips.py get <member> [<member> ...]
Files are written to data/rehab26-viewangles/videos_subset/<member basename>."""
import io
import sys
import zipfile
from pathlib import Path

import requests

URL = "https://zenodo.org/api/records/23018128/files/videos.zip/content"
OUT = Path(__file__).resolve().parents[2] / "data" / "rehab26-viewangles" / "videos_subset"


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url; self.pos = 0; self.s = requests.Session()
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=120); self.url = r.url
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n == 0:
            return b""
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=120)
        assert r.status_code == 206, r.status_code
        self.pos += len(r.content); return r.content

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


z = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=1 << 20))
if sys.argv[1] == "list":
    for i in z.infolist():
        if sys.argv[2] in i.filename:
            print(i.filename, i.file_size)
else:
    OUT.mkdir(parents=True, exist_ok=True)
    for m in sys.argv[2:]:
        info = z.getinfo(m); dst = OUT / Path(m).name
        with z.open(info) as src, open(dst, "wb") as f:
            while True:
                b = src.read(1 << 20)
                if not b:
                    break
                f.write(b)
        print("saved", dst, dst.stat().st_size, "CRC checked by zipfile")
