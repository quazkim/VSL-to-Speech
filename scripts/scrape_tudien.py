"""
scrape_tudien.py
----------------
Lấy video mẫu từ tudienngonngukyhieu.com cho các từ trong configs/vocab.json.

    python3 scripts/scrape_tudien.py               # chỉ liệt kê, KHÔNG tải video
    python3 scripts/scrape_tudien.py --download    # tải video (cần: pip install yt-dlp)

Video lưu vào data/reference/<từ>/, tách khỏi data/raw/ (dữ liệu train) vì mỗi từ
trên trang thường chỉ có 1 video và các mục trùng tên có thể là biến thể vùng
miền khác nhau. Dùng cho chiều 2:

    python3 scripts/chieu2_voice_to_sign.py --raw-dir data/reference

Video nhúng từ Vimeo và thuộc về chủ trang / người quay: chỉ dùng cá nhân, học
tập; không đăng lại, không đưa vào sản phẩm công khai khi chưa được cho phép.
"""
import argparse
import csv
import html
import json
import pathlib
import re
import subprocess
import sys
import time
import unicodedata

import requests

BASE_URL = "https://tudienngonngukyhieu.com"
MAX_PAGES_PER_LETTER = 150


def normalize(name: str) -> str:
    """Chuẩn hoá để so tên: NFC, chữ thường, gộp khoảng trắng, thống nhất vị trí
    dấu thanh (khỏe -> khoẻ, hòa -> hoà, thủy -> thuỷ)."""
    s = unicodedata.normalize("NFC", name).lower()
    s = " ".join(s.split())
    for plain, marked, fixed in (("o", "òóỏõọ", "a"), ("o", "òóỏõọ", "e"), ("u", "ùúủũụ", "y")):
        for m in marked:
            tone = unicodedata.normalize("NFD", m)[1]
            old = m + fixed
            new = plain + unicodedata.normalize("NFC", fixed + tone)
            s = s.replace(old, new)
    return s


def base_name(name: str) -> str:
    return normalize(re.sub(r"\(.*?\)", "", name))


def first_letter(word: str) -> str:
    c = normalize(word)[0].replace("đ", "d")
    return unicodedata.normalize("NFD", c)[0]


def fetch(session: requests.Session, path: str, delay: float) -> str:
    time.sleep(delay)
    resp = session.get(BASE_URL + path, timeout=30)
    resp.raise_for_status()
    resp.encoding = "utf-8"
    return resp.text


def parse_index_page(text: str):
    """Mỗi mục trong trang danh mục là 1 <h3> (link + tên) kèm các nhãn vùng miền."""
    entries = []
    for block in text.split("<h3")[1:]:
        m = re.search(r'href="(/tu-ngu/[^"]+-(\d+))"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        card = block.split("Xem video")[0]
        entries.append({
            "path": m.group(1),
            "id": int(m.group(2)),
            "name": " ".join(html.unescape(m.group(3)).split()),
            "regions": re.findall(r'href="/vung-mien/([^"]+)"', card),
        })
    return entries


def load_index(session, letters, cache_path: pathlib.Path, delay: float):
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    for letter in sorted(letters):
        if letter in cache:
            continue
        found = {}
        for page in range(1, MAX_PAGES_PER_LETTER + 1):
            entries = parse_index_page(fetch(session, f"/tu-ngu-theo-bang-chu-cai?char={letter}&page={page}", delay))
            new = [e for e in entries if e["path"] not in found]
            if not new:  # quá trang cuối, site trả lại mục đã thấy hoặc trang rỗng
                break
            for e in new:
                found[e["path"]] = e
            print(f"\r[index] chữ '{letter}': trang {page}, {len(found)} mục", end="", flush=True)
        print()
        if not found:
            raise RuntimeError(f"Không đọc được mục nào cho chữ '{letter}' — cấu trúc trang có thể đã đổi.")
        cache[letter] = list(found.values())
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return [e for letter in cache for e in cache[letter]]


def pick(matches, region_priority, all_variants):
    def rank(e):
        ranks = [region_priority.index(r) for r in e["regions"] if r in region_priority]
        return (min(ranks) if ranks else len(region_priority), e["id"])
    ordered = sorted(matches, key=rank)
    return ordered if all_variants else ordered[:1]


def vimeo_url(session, entry, delay):
    text = fetch(session, entry["path"], delay)
    m = re.search(r'<iframe[^>]+src="(https://player\.vimeo\.com/video/\d+[^"]*)"', text)
    return html.unescape(m.group(1)) if m else None


def download(url: str, dest: pathlib.Path):
    # Chỉ lấy luồng hình (không cần tiếng) nên không phải cài ffmpeg.
    subprocess.run(
        [sys.executable, "-m", "yt_dlp", "--referer", BASE_URL + "/",
         "-f", "bv*[height<=720]/b[height<=720]/b", "--no-progress",
         "-o", str(dest), url],
        check=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="configs/vocab.json")
    ap.add_argument("--words", help="chỉ lấy các từ này, cách nhau bởi dấu phẩy (mặc định: toàn bộ vocab)")
    ap.add_argument("--out-dir", default="data/reference")
    ap.add_argument("--index-cache", default="data/tudien_index.json")
    ap.add_argument("--regions", default="ha-noi,toan-quoc", help="thứ tự ưu tiên vùng miền")
    ap.add_argument("--all-variants", action="store_true", help="lấy mọi mục trùng tên thay vì 1 mục/từ")
    ap.add_argument("--download", action="store_true", help="tải video (mặc định chỉ liệt kê)")
    ap.add_argument("--delay", type=float, default=1.0, help="giây nghỉ giữa các request")
    args = ap.parse_args()

    if args.download:
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            sys.exit("Chưa có yt-dlp. Cài bằng: python3 -m pip install yt-dlp")

    if args.words:
        words = [w.strip() for w in args.words.split(",") if w.strip()]
    else:
        words = json.loads(pathlib.Path(args.vocab).read_text(encoding="utf-8"))["words"]
    region_priority = [r.strip() for r in args.regions.split(",")]

    session = requests.Session()
    session.headers["User-Agent"] = "vsl-dictionary-fetcher/1.0"
    index = load_index(session, {first_letter(w) for w in words}, pathlib.Path(args.index_cache), args.delay)

    out_root = pathlib.Path(args.out_dir)
    rows, missing, failed = [], [], []
    for word in words:
        key = normalize(word)
        # ưu tiên trùng tên tuyệt đối; không có thì bỏ phần chú thích trong ngoặc
        matches = [e for e in index if normalize(e["name"]) == key] or \
                  [e for e in index if base_name(e["name"]) == key]
        if not matches:
            missing.append(word)
            continue
        for entry in pick(matches, region_priority, args.all_variants):
            region = entry["regions"][0] if entry["regions"] else "khong-ro"
            dest = out_root / word / f"tudien_{entry['id']}_{region}.mp4"
            try:
                url = vimeo_url(session, entry, args.delay)
                if url is None:
                    raise RuntimeError("trang không có video Vimeo")
                if args.download and not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    download(url, dest)
            except Exception as e:
                print(f"  ! '{word}' ({BASE_URL}{entry['path']}): {e}")
                failed.append(word)
                continue
            note = "  <-- tên có chú thích, kiểm tra đúng nghĩa" if normalize(entry["name"]) != key else ""
            print(f"  {word:<12} -> '{entry['name']}' [{region}] ({len(matches)} mục trùng tên){note}")
            rows.append([word, entry["name"], region, BASE_URL + entry["path"], url,
                         str(dest) if dest.exists() else ""])

    print(f"\n[scrape_tudien] Tìm thấy {len({r[0] for r in rows})}/{len(words)} từ.")
    if missing:
        print("Không có mục trùng tên (gợi ý để sửa vocab hoặc tự quay):")
        for word in missing:
            key = normalize(word)
            near = sorted({e["name"] for e in index
                           if f" {key} " in f" {base_name(e['name'])} "
                           or f" {base_name(e['name'])} " in f" {key} "}, key=len)[:5]
            print(f"  {word}: {', '.join(near) if near else '-'}")
    if failed:
        print(f"Lỗi ở {len(failed)} mục: {', '.join(failed)}")

    if args.download and rows:
        manifest = out_root / "manifest.csv"
        with open(manifest, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["word", "site_name", "region", "page_url", "video_url", "file"])
            w.writerows(rows)
        print(f"Nguồn từng video ghi ở {manifest}")
    elif not args.download:
        print("Chế độ liệt kê: chưa tải video nào. Thêm --download để tải.")


if __name__ == "__main__":
    main()
