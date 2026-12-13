"""Tải tiếp một file bằng nhiều kết nối HTTP Range. Cách dùng:
python3 -I pdl.py URL DEST TOTAL_BYTES MD5
Phần đầu đã có trong DEST được giữ nguyên; phần còn lại chia thành các đoạn 64 MB
trong DEST.parts/, mỗi đoạn tự tải tiếp được, rồi nối vào DEST và kiểm MD5."""
import hashlib
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

WORKERS = 16
CHUNK = 64 * 1024 * 1024

url, dest, total, md5 = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
parts = dest.with_name(dest.name + ".parts")
parts.mkdir(exist_ok=True)
offset_file = parts / "offset"
if not offset_file.exists():  # cố định điểm bắt đầu để chạy lại vẫn chia đoạn y hệt
    offset_file.write_text(str(dest.stat().st_size if dest.exists() else 0))
offset = int(offset_file.read_text())
ranges = [(s, min(s + CHUNK, total) - 1) for s in range(offset, total, CHUNK)]
lock = threading.Lock()
pause_until = 0.0


def fetch(start, end):
    global pause_until
    part = parts / f"{start:012d}"
    want = end - start + 1
    failures = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have == want:
            return
        if have > want:
            part.unlink()
            continue
        time.sleep(max(0.0, pause_until - time.time()))
        try:
            with requests.get(url, headers={"Range": f"bytes={start + have}-{end}"},
                              stream=True, timeout=60) as r:
                if r.status_code == 429:  # server yêu cầu chậm lại: tất cả cùng nghỉ
                    wait = int(r.headers.get("retry-after", 60))
                    with lock:
                        pause_until = time.time() + wait
                    print(f"429: nghỉ {wait}s", flush=True)
                    continue
                expected = f"bytes {start + have}-{end}/{total}"
                if r.status_code != 206 or r.headers.get("content-range") != expected:
                    raise RuntimeError(f"HTTP {r.status_code} {r.headers.get('content-range')}")
                with open(part, "ab") as f:
                    for block in r.iter_content(1 << 16):
                        f.write(block)
        except Exception as e:
            failures += 1
            if failures > 30:
                raise
            print(f"đoạn {start}: {e} (thử lại {failures})", flush=True)
            time.sleep(min(60, 3 * failures))


def done_bytes():
    return offset + sum(p.stat().st_size for p in parts.glob("0*"))


def report():
    last, t0 = done_bytes(), time.time()
    while True:
        time.sleep(30)
        now, t1 = done_bytes(), time.time()
        speed = (now - last) / (t1 - t0)
        eta = (total - now) / speed / 60 if speed > 0 else float("inf")
        print(f"{now / 1e9:.2f}/{total / 1e9:.2f} GB  {speed / 1e6:.2f} MB/s  còn ~{eta:.0f} phút", flush=True)
        last, t0 = now, t1


threading.Thread(target=report, daemon=True).start()
with ThreadPoolExecutor(WORKERS) as pool:
    for job in as_completed([pool.submit(fetch, s, e) for s, e in ranges]):
        job.result()

print("Đang nối các đoạn...", flush=True)
with open(dest, "r+b") as out:
    out.truncate(offset)
    out.seek(offset)
    for start, _ in ranges:
        with open(parts / f"{start:012d}", "rb") as f:
            while block := f.read(1 << 22):
                out.write(block)

digest = hashlib.md5()
with open(dest, "rb") as f:
    while block := f.read(1 << 22):
        digest.update(block)
if dest.stat().st_size != total or digest.hexdigest() != md5:
    sys.exit(f"SAI: {dest.stat().st_size} byte, md5 {digest.hexdigest()} (giữ lại các đoạn để kiểm tra)")
for p in parts.iterdir():
    p.unlink()
parts.rmdir()
print(f"XONG: {total} byte, md5 khớp", flush=True)
