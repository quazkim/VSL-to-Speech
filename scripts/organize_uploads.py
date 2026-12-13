"""
organize_uploads.py
--------------------
Khi quay nhiều video cho nhiều từ rồi upload lên 1 thư mục phẳng (không phân
loại), script này giúp sắp xếp lại vào data/raw/<từ>/ theo tên file.

Quy ước đặt tên file khi quay (khuyến nghị để script tự nhận diện được):
  <từ>_<người quay>_<số thứ tự>.mp4
  vd: xinchao_quan_01.mp4, camon_linh_02.mp4

Vì mở rộng vocab có dấu cách + dấu tiếng Việt (vd "xin chào"), script so khớp
theo bản không dấu + không cách để dễ đặt tên file hơn, và cảnh báo nếu có
file không khớp được từ nào trong vocab.json.
"""
import argparse
import json
import pathlib
import re
import shutil
import unicodedata


def strip_accents_and_spaces(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    no_accent = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", no_accent.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uploads-dir", required=True, help="thư mục chứa video phẳng chưa phân loại")
    ap.add_argument("--vocab", default="configs/vocab.json")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--copy", action="store_true", help="copy thay vì move (giữ nguyên bản gốc)")
    args = ap.parse_args()

    with open(args.vocab, "r", encoding="utf-8") as f:
        words = json.load(f)["words"]
    word_keys = {strip_accents_and_spaces(w): w for w in words}

    uploads = pathlib.Path(args.uploads_dir)
    raw_root = pathlib.Path(args.raw_dir)
    moved, unmatched = 0, []

    for file in sorted(uploads.iterdir()):
        if not file.is_file() or file.suffix.lower() not in (".mp4", ".mov", ".avi"):
            continue
        stem_key = strip_accents_and_spaces(file.stem.split("_")[0])
        matched_word = word_keys.get(stem_key)
        if matched_word is None:
            unmatched.append(file.name)
            continue
        dest_dir = raw_root / matched_word
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / file.name
        (shutil.copy2 if args.copy else shutil.move)(str(file), str(dest))
        moved += 1

    print(f"[organize_uploads] Đã sắp xếp {moved} file.")
    if unmatched:
        print(f"[organize_uploads] {len(unmatched)} file không khớp từ nào trong vocab.json "
              f"(kiểm tra lại tên file hoặc thêm từ mới vào vocab): {unmatched}")


if __name__ == "__main__":
    main()
