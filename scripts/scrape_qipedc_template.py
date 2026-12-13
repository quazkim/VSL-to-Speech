"""
scrape_qipedc_template.py  — MẪU, CẦN CHỈNH SỬA TRƯỚC KHI DÙNG
-----------------------------------------------------------------
QIPEDC (qipedc.moet.gov.vn) là từ điển ký hiệu chính thức của Bộ GD&ĐT, công bố
có khoảng 4.000 từ vựng kèm video minh hoạ — nguồn dữ liệu thực tế tốt nhất
hiện có để mở rộng vocab lên hàng chục/hàng trăm từ cho VSL thật (so với việc
tự quay 1 người, vì đây là ký hiệu chuẩn hoá).

QUAN TRỌNG — vì sao đây chỉ là TEMPLATE chứ không phải script chạy ngay được:
  - Sandbox của Claude chặn mạng tới qipedc.moet.gov.vn, nên mình không thể tự
    mở trang này để xem cấu trúc HTML/API thật và viết selector chính xác.
  - Bạn cần chạy bước "khảo sát" dưới đây TRÊN MÁY MÌNH (có mạng thật) trước,
    rồi điền lại các giá trị CSS selector / API endpoint vào phần TODO.

BƯỚC 1 — Khảo sát trên máy bạn (làm 1 lần):
  1. Mở qipedc.moet.gov.vn trên trình duyệt, vào phần từ điển.
  2. Mở DevTools (F12) -> tab Network -> lọc theo "XHR"/"Fetch".
  3. Gõ tìm 1 từ bất kỽ, xem có request nào trả về JSON danh sách từ/video không.
     - Nếu CÓ API JSON: ghi lại URL + tham số, điền vào hàm `fetch_word_list()`
       và `fetch_video_url()` bên dưới — đây là cách nhanh và ổn định nhất.
     - Nếu KHÔNG có API rõ ràng (trang render HTML thuần hoặc video nhúng từ
       iframe/player che giấu nguồn), bạn sẽ cần dùng Selenium/Playwright để
       giả lập trình duyệt thật, tìm thẻ <video src="..."> hoặc <source src="...">
       sau khi trang load xong, rồi tải file đó bằng requests.

BƯỚC 2 — Điền lại phần TODO rồi chạy trên máy bạn:
    python scrape_qipedc_template.py --words "xin chào,cảm ơn,..." --out-dir data/raw

BƯỚC 3 — Copy/upload thư mục data/raw/ kết quả vào project này để
    extract_keypoints.py xử lý tiếp.

LƯU Ý PHÁP LÝ/ĐẠO ĐỨC: QIPEDC là tài liệu giáo dục công khai phục vụ cộng
đồng người điếc, nhưng hãy kiểm tra điều khoản sử dụng của trang trước khi tải
hàng loạt, và ghi nguồn gốc dữ liệu (nguồn: QIPEDC) khi báo cáo/công bố sản phẩm.
"""
import argparse
import pathlib
import time

import requests

BASE_URL = "https://qipedc.moet.gov.vn"  # TODO: xác nhận lại domain/API thật sau khi khảo sát


def fetch_word_list():
    """TODO: thay bằng lệnh gọi API thật (nếu tìm thấy ở Bước 1), trả về
    list các dict {"word": ..., "page_url" hoặc "video_url": ...}."""
    raise NotImplementedError(
        "Điền logic thật vào đây sau khi khảo sát DevTools trên máy bạn. "
        "Hiện tại hàm này chỉ là placeholder."
    )


def fetch_video_url(word_entry: dict) -> str:
    """TODO: nếu fetch_word_list() chỉ trả về page_url (trang HTML của từ đó),
    hàm này cần tải HTML trang đó và tìm ra URL video thật (thẻ <video>/<source>,
    hoặc gọi thêm 1 API con nếu trang dùng player JS)."""
    raise NotImplementedError("Điền logic thật vào đây.")


def download_file(url: str, dest: pathlib.Path, session: requests.Session):
    resp = session.get(url, stream=True, timeout=30)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", help="danh sách từ cần tải, cách nhau bởi dấu phẩy (để trống = tải hết fetch_word_list trả về)")
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--delay", type=float, default=1.0, help="giây nghỉ giữa các lần tải, tránh spam server")
    args = ap.parse_args()

    wanted = set(w.strip() for w in args.words.split(",")) if args.words else None

    session = requests.Session()
    entries = fetch_word_list()
    out_root = pathlib.Path(args.out_dir)

    for entry in entries:
        word = entry["word"]
        if wanted and word not in wanted:
            continue
        try:
            video_url = fetch_video_url(entry)
            dest_dir = out_root / word
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / "qipedc_01.mp4"
            download_file(video_url, dest, session)
            print(f"[scrape_qipedc] OK: '{word}' -> {dest}")
        except Exception as e:
            print(f"[scrape_qipedc] LỖI với từ '{word}': {e}")
        time.sleep(args.delay)


if __name__ == "__main__":
    main()
