"""
download_visign.py
------------------
Tải riêng video góc CHÍNH DIỆN của ViSign-V1 (Zenodo 23457803, CC BY 4.0) mà
không phải tải cả file zip 18 GB: đọc mục lục zip trên server rồi lấy từng video
bằng HTTP Range.

    python3 scripts/download_visign.py           # chỉ video chính diện (3,7 GB)
    python3 scripts/download_visign.py --full    # thêm phần còn lại, ra đủ file zip 18 GB

Với --full, các byte đã tải cho video chính diện được ghi luôn vào đúng chỗ trong
data/visign/ViSign-v1.zip nên không phải tải lại; cuối cùng kiểm MD5.

Lưu vào data/visign/front/<từ>/<từ>_region_XX_SNNN.mp4. Chạy lại thì bỏ qua file
đã có. Mỗi file được kiểm CRC trước khi ghi.
"""
import hashlib
import io
import os
import pathlib
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from visign_vocab import load_folder_map, normalize

URL = "https://zenodo.org/records/23457803/files/ViSign-v1.zip?download=1"
SIZE = 18209623330
OUT = pathlib.Path("data/visign")
WORKERS = 16
MD5 = "c96181d043fcb2c0f1fa4761ad482c63"
ZIP = OUT / "ViSign-v1.zip"
LOG = OUT / "ViSign-v1.zip.done"  # mỗi dòng "đầu cuối": đoạn đã có trong ZIP
CHUNK = 8 << 20
log_lock = threading.Lock()


def keep(offset, data):
    """Ghi một đoạn vào file zip (nếu đang chạy --full) rồi mới đánh dấu đã có."""
    if not ZIP.exists():
        return
    fd = os.open(ZIP, os.O_WRONLY)
    try:
        os.pwrite(fd, data, offset)
    finally:
        os.close(fd)
    with log_lock, open(LOG, "a") as f:
        f.write(f"{offset} {offset + len(data)}\n")


def missing_ranges():
    have = sorted(tuple(map(int, line.split())) for line in LOG.read_text().splitlines() if line) \
        if LOG.exists() else []
    gaps, pos = [], 0
    for start, end in have:
        if start > pos:
            gaps.append((pos, start))
        pos = max(pos, end)
    if pos < SIZE:
        gaps.append((pos, SIZE))
    return [(s, min(s + CHUNK, end)) for start, end in gaps for s in range(start, end, CHUNK)]


def fill_zip(session):
    pieces = missing_ranges()
    total = sum(e - s for s, e in pieces)
    print(f"[full] còn {total / 1e9:.2f} GB để đủ file zip", flush=True)
    done, t0 = 0, time.time()
    last = t0
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(lambda s, e: keep(s, get_range(session, s, e - 1)), s, e): e - s for s, e in pieces}
        for job in as_completed(jobs):
            job.result()
            done += jobs[job]
            if time.time() - last >= 60:
                last = time.time()
                speed = done / (last - t0)
                print(f"[full] {done / 1e9:.2f}/{total / 1e9:.2f} GB, {speed / 1e6:.2f} MB/s, "
                      f"còn ~{(total - done) / speed / 60:.0f} phút", flush=True)
    digest = hashlib.md5()
    with open(ZIP, "rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    if digest.hexdigest() != MD5:
        sys.exit(f"[full] MD5 SAI: {digest.hexdigest()}")
    LOG.unlink(missing_ok=True)
    print("[full] XONG: đủ 18 GB, MD5 khớp", flush=True)


def get_range(session, start, end):
    for attempt in range(25):
        try:
            r = session.get(URL, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
            if r.status_code == 429:  # server yêu cầu chậm lại
                time.sleep(int(r.headers.get("retry-after", 60)))
                continue
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(min(60, 3 * (attempt + 1)))
    raise RuntimeError(f"không tải được đoạn {start}-{end}")


class RemoteFile(io.RawIOBase):
    """Đủ để zipfile đọc mục lục và các file nhỏ."""
    BLOCK = 1 << 20

    def __init__(self):
        self.session, self.pos, self.cache = requests.Session(), 0, {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0 if whence == 0 else self.pos if whence == 1 else SIZE)
        return self.pos

    def read(self, n=-1):
        end = SIZE if n is None or n < 0 else min(SIZE, self.pos + n)
        out = bytearray()
        while self.pos < end:
            block = self.pos // self.BLOCK
            if block not in self.cache:
                lo = block * self.BLOCK
                self.cache[block] = get_range(self.session, lo, min(SIZE, lo + self.BLOCK) - 1)
            off = self.pos - block * self.BLOCK
            piece = self.cache[block][off:off + end - self.pos]
            out += piece
            self.pos += len(piece)
        return bytes(out)


def destination(info):
    """ViSign-v1/<từ>/<vùng>/<người ký>/front/<tên>.mp4 -> front/<từ>/<tên>.mp4"""
    parts = info.filename.split("/")
    word, name = parts[1], parts[-1]
    if any(p in ("", ".", "..") or "\\" in p for p in (word, name)):
        raise ValueError(f"đường dẫn lạ trong zip: {info.filename!r}")
    return OUT / "front" / word / name


def fetch(info, session):
    dest = destination(info)
    if dest.exists() and dest.stat().st_size == info.file_size:
        return 0
    # header cục bộ: 30 byte + tên + phần mở rộng (lấy dư 1 KB cho phần này)
    guess = 30 + len(info.filename.encode("utf-8")) + 1024 + info.compress_size
    blob = get_range(session, info.header_offset, min(SIZE, info.header_offset + guess) - 1)
    if blob[:4] != b"PK\x03\x04":
        raise RuntimeError(f"header zip sai: {info.filename}")
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    start = 30 + name_len + extra_len
    raw = blob[start:start + info.compress_size]
    data = zlib.decompress(raw, -15) if info.compress_type == zipfile.ZIP_DEFLATED else raw
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise RuntimeError(f"CRC không khớp: {info.filename}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    keep(info.header_offset, blob[:start + info.compress_size])
    return info.compress_size


def main():
    archive = zipfile.ZipFile(RemoteFile())
    infos = archive.infolist()
    OUT.mkdir(parents=True, exist_ok=True)
    full = "--full" in sys.argv[1:]
    if full and not ZIP.exists():
        with open(ZIP, "wb") as f:
            f.truncate(SIZE)  # file thưa: chỉ tốn đĩa cho phần đã ghi
        LOG.unlink(missing_ok=True)
    for info in infos:  # 2 bảng mô tả ở gốc: danh mục từ và thông tin vùng
        parts = info.filename.split("/")
        if len(parts) == 2 and parts[1].endswith(".csv"):
            (OUT / parts[1]).write_bytes(archive.read(info))
    front = [i for i in infos if "/front/" in i.filename and i.filename.endswith(".mp4")]
    total = sum(i.compress_size for i in front)
    print(f"{len(front)} video chính diện, {total / 1e9:.2f} GB", flush=True)

    # video của các từ trong configs/vocab.json tải trước để demo được sớm
    wanted = set(load_folder_map().values())
    front.sort(key=lambda i: normalize(i.filename.split("/")[1]) not in wanted)
    first = [i for i in front if normalize(i.filename.split("/")[1]) in wanted]
    print(f"Ưu tiên {len(first)} video của vocab", flush=True)

    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=WORKERS))
    done_bytes, done, failed, last = 0, 0, [], time.time()
    pending = set(first)
    t0 = last
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(fetch, i, session): i for i in front}
        for job in as_completed(jobs):
            info = jobs[job]
            try:
                job.result()
                done += 1
                done_bytes += info.compress_size
                if info in pending:
                    pending.discard(info)
                    if not pending:
                        print("VOCAB XONG", flush=True)
            except Exception as e:
                failed.append(info.filename)
                print(f"LỖI {info.filename}: {e}", flush=True)
            if time.time() - last >= 60:
                last = time.time()
                speed = done_bytes / (last - t0)
                eta = (total - done_bytes) / speed / 60 if speed else 0
                print(f"{done}/{len(front)} video, {speed / 1e6:.2f} MB/s, còn ~{eta:.0f} phút", flush=True)
    if failed:
        sys.exit(f"Còn {len(failed)} video lỗi, chạy lại để tải tiếp.")
    print(f"XONG: {done} video", flush=True)
    if full:
        fill_zip(session)


if __name__ == "__main__":
    main()
