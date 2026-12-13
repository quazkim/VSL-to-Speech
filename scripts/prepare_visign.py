"""
prepare_visign.py
-----------------
Đưa video ViSign của các từ trong configs/vocab.json vào data/raw/<từ>/ (liên kết,
không chép), để cả hai chiều dùng được: extract_keypoints.py -> train.py (chiều 1)
và chieu2_voice_to_sign.py (chiều 2).

    python3 scripts/prepare_visign.py
"""
import os
import pathlib

from visign_vocab import load_folder_map, normalize

FRONT = pathlib.Path("data/visign/front")
RAW = pathlib.Path("data/raw")


def main():
    folders = {normalize(d.name): d for d in FRONT.iterdir() if d.is_dir()}
    total, missing = 0, []
    for word, key in load_folder_map().items():
        videos = sorted(folders[key].glob("*.mp4")) if key in folders else []
        if not videos:
            missing.append(word)
            continue
        dest = RAW / word
        dest.mkdir(parents=True, exist_ok=True)
        for video in videos:
            link = dest / video.name
            if not link.exists():
                link.symlink_to(os.path.relpath(video, dest))
            total += 1
    print(f"[prepare_visign] {total} video trong {RAW}/")
    if missing:
        print(f"[prepare_visign] Chưa có video cho {len(missing)} từ: {', '.join(missing)}")


if __name__ == "__main__":
    main()
