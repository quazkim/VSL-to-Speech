"""
extract_keypoints.py
---------------------
Chuyển toàn bộ video thô trong data/raw/<từ>/*.mp4 thành sequence đặc trưng
225 chiều x 30 frame, lưu vào data/processed/<từ>/<tên video>.npy
(giữ tên video để còn biết người quay khi chia train/test).
Chạy 1 lần sau khi quay/organize xong video, trước khi train.py.

Dùng chung MPExtractor (đã chuẩn hoá vị trí/tỉ lệ) nên pipeline train và
pipeline suy luận trực tiếp (infer_live.py) luôn nhất quán với nhau.
"""
import argparse
import multiprocessing
import pathlib
import time

import cv2
import numpy as np

from mp_extractor import MPExtractor, FEATURE_DIM

SEQ_LEN = 30


def sample_video_to_sequence(video_path: str, extractor: MPExtractor, seq_len: int = SEQ_LEN) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames_rgb = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if len(frames_rgb) == 0:
        return None
    timestamps_ms = [int(i * (1000 / fps)) for i in range(len(frames_rgb))]
    return frames_to_sequence(frames_rgb, timestamps_ms, extractor, seq_len)


def frames_to_sequence(frames_rgb, timestamps_ms, extractor: MPExtractor, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Dùng chung cho train (đọc từ file) và web (frame gửi từ trình duyệt)."""
    # Lấy mẫu đều seq_len frame trên toàn bộ video (giữ được trọn vẹn cử chỉ
    # dù video dài/ngắn khác nhau giữa các lần quay)
    idxs = np.linspace(0, len(frames_rgb) - 1, seq_len).astype(int)
    seq = np.zeros((seq_len, FEATURE_DIM), dtype=np.float32)
    extractor.reset()  # mỗi video là một luồng mới
    features = {}  # video ngắn hơn seq_len: frame lặp lại chỉ trích một lần
    for out_i, frame_i in enumerate(idxs):
        if frame_i not in features:
            features[frame_i] = extractor.extract_frame(frames_rgb[frame_i], timestamps_ms[frame_i])
        seq[out_i] = features[frame_i]
    return seq


_extractor = None


def _init_worker(pose_model: str, hand_model: str):
    global _extractor
    _extractor = MPExtractor(pose_model, hand_model)


def _extract_one(job):
    """Trả về (thành công?, thông báo lỗi hoặc None). Chạy trong tiến trình con."""
    video_path, out_path = job
    try:
        seq = sample_video_to_sequence(str(video_path), _extractor)
    except Exception as e:  # một video hỏng không làm dừng cả đợt
        return False, f"  ! Lỗi khi trích {video_path}: {e}"
    if seq is None:
        return False, f"  ! Không đọc được video: {video_path}"
    no_pose = int((~seq.any(axis=1)).sum())
    if no_pose > SEQ_LEN // 2:
        return False, f"  ! Bỏ {video_path}: {no_pose}/{SEQ_LEN} frame không thấy vai"
    np.save(out_path, seq)
    return True, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--pose-model", default="models/pose_landmarker_full.task")
    ap.add_argument("--hand-model", default="models/hand_landmarker.task")
    ap.add_argument("--workers", type=int, default=1, help="số tiến trình chạy song song")
    ap.add_argument("--skip-existing", action="store_true", help="bỏ qua video đã có file .npy")
    args = ap.parse_args()

    raw_root = pathlib.Path(args.raw_dir)
    out_root = pathlib.Path(args.out_dir)
    jobs = []
    for word_dir in sorted(raw_root.iterdir()):
        if not word_dir.is_dir():
            continue
        out_word_dir = out_root / word_dir.name
        out_word_dir.mkdir(parents=True, exist_ok=True)
        saved = set()
        for video_path in sorted(p for p in word_dir.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")):
            name = video_path.stem
            if name in saved:  # a.mp4 và a.mov cùng thư mục
                name = f"{name}_{video_path.suffix[1:]}"
            saved.add(name)
            out_path = out_word_dir / f"{name}.npy"
            if not (args.skip_existing and out_path.exists()):
                jobs.append((video_path, out_path))
    print(f"[extract] {len(jobs)} video cần trích, {args.workers} tiến trình", flush=True)

    models = (args.pose_model, args.hand_model)
    pool = None
    if args.workers > 1:
        pool = multiprocessing.get_context("spawn").Pool(args.workers, _init_worker, models)
        results = pool.imap_unordered(_extract_one, jobs)
    else:
        _init_worker(*models)
        results = map(_extract_one, jobs)

    total_ok, total_fail, start = 0, 0, time.time()
    for ok, message in results:
        total_ok += ok
        total_fail += not ok
        if message:
            print(message, flush=True)
        done = total_ok + total_fail
        if done % 100 == 0:
            print(f"[extract] {done}/{len(jobs)}, {done / (time.time() - start):.1f} video/giây", flush=True)
    if pool:
        pool.close()
        pool.join()
    else:
        _extractor.close()
    print(f"[extract] Hoàn tất: {total_ok} sequence thành công, {total_fail} lỗi.")


if __name__ == "__main__":
    main()
