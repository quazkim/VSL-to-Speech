"""
chieu2_voice_to_sign.py  (Chiều 2: Giọng nói -> Ký hiệu)
----------------------------------------------------------
Bài toán tra cứu theo luật (rule-based), KHÔNG dùng model đã train:
  giọng nói / văn bản gõ tay -> ASR (hoặc input text) -> fuzzy match với
  vocab.json -> phát video ký hiệu mẫu đã quay sẵn tương ứng.

Nâng cấp so với bản demo 6 từ:
  - Đọc danh sách từ + đường dẫn video mẫu từ configs/vocab.json + data/raw/,
    nên khi thêm từ mới vào vocab, chỉ cần có sẵn 1 video mẫu đẹp trong
    data/raw/<từ>/ là chiều 2 tự động hỗ trợ từ đó — không cần train lại gì.
  - Fuzzy match dùng difflib (có sẵn trong Python, không cần cài thêm) để
    chịu được lỗi chính tả nhỏ hoặc cách nói hơi khác (vd: "cám ơn" vẫn khớp
    "cảm ơn").
"""
import argparse
import difflib
import json
import pathlib
import subprocess
import sys


def load_vocab_with_videos(vocab_path: str, raw_dir: str):
    with open(vocab_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    words = cfg["words"]
    raw_root = pathlib.Path(raw_dir)
    word_to_video = {}
    missing = []
    for w in words:
        word_dir = raw_root / w
        videos = []
        if word_dir.is_dir():
            videos = sorted(list(word_dir.glob("*.mp4")) + list(word_dir.glob("*.mov")))
        if videos:
            word_to_video[w] = str(videos[0])  # lấy video mẫu đầu tiên làm bản "chuẩn" để phát lại
        else:
            missing.append(w)
    if missing:
        print(f"[chieu2] Cảnh báo: {len(missing)} từ trong vocab chưa có video mẫu trong data/raw/: {missing}")
    return words, word_to_video


def fuzzy_match(query: str, words: list, cutoff: float = 0.6):
    matches = difflib.get_close_matches(query.strip().lower(), [w.lower() for w in words], n=1, cutoff=cutoff)
    if not matches:
        return None
    matched_lower = matches[0]
    return next(w for w in words if w.lower() == matched_lower)


def play_video(path: str):
    # dùng trình phát hệ thống có sẵn thay vì tự decode video — đơn giản & đủ dùng cho demo local
    if sys.platform == "darwin":
        subprocess.run(["open", path])
    elif sys.platform.startswith("linux"):
        subprocess.run(["xdg-open", path])
    else:
        subprocess.run(["start", path], shell=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="configs/vocab.json")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--text", help="Nếu truyền sẵn text thay vì dùng ASR micro (để test nhanh / tích hợp với module ASR khác)")
    args = ap.parse_args()

    words, word_to_video = load_vocab_with_videos(args.vocab, args.raw_dir)

    if args.text:
        query = args.text
    else:
        # Gợi ý: cắm module ASR tiếng Việt thật (vd: VAIS, FPT.AI Speech, hoặc
        # whisper chạy local) vào đây — để đơn giản, demo cho gõ tay trực tiếp.
        query = input("Nhập từ muốn chuyển thành ký hiệu (hoặc nối ASR ở đây): ")

    matched = fuzzy_match(query, words)
    if matched is None:
        print(f"[chieu2] Không tìm thấy từ phù hợp với '{query}' trong vocab.")
        return
    if matched not in word_to_video:
        print(f"[chieu2] Tìm thấy từ '{matched}' trong vocab nhưng CHƯA có video mẫu — hãy quay 1 video cho data/raw/{matched}/.")
        return

    print(f"[chieu2] Khớp: '{query}' -> '{matched}'. Đang phát video mẫu...")
    play_video(word_to_video[matched])


if __name__ == "__main__":
    main()
