"""
infer_live.py  (Chiều 1: Ký hiệu -> Giọng nói)
------------------------------------------------
Nhấn SPACE để bắt đầu ghi, ký, nhấn SPACE lần nữa để dừng -> trích đặc trưng
(cùng pipeline chuẩn hoá như lúc train) -> model GRU -> softmax -> gTTS.

Nâng cấp so với bản demo 6 từ:
  - Đọc vocab/num_classes từ checkpoint (đã lưu kèm "words" lúc train.py chạy),
    không hard-code danh sách từ trong file này nữa.
  - Ngưỡng tin cậy (CONFIDENCE_THRESHOLD): với vài chục/hàng trăm từ, model sẽ
    có những lần không chắc chắn — thay vì luôn phát ra từ có xác suất cao
    nhất (có thể sai), hệ thống báo "không chắc chắn" nếu xác suất cao nhất
    dưới ngưỡng, và liệt kê top-3 khả năng để người dùng/người xem tự chọn.
"""
import argparse
import pathlib
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont

from model import model_from_checkpoint
from mp_extractor import MPExtractor, FEATURE_DIM

SEQ_LEN = 30
CONFIDENCE_THRESHOLD = 0.6  # dưới ngưỡng này -> báo "không chắc chắn" thay vì đoán liều


def speak(text: str):
    try:  # gTTS cần mạng; mất mạng thì vẫn hiện chữ, không làm sập demo
        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(pathlib.Path(tmp) / "vsl_tts.mp3")
            gTTS(text=text, lang="vi").save(out_path)
            if sys.platform == "darwin":
                subprocess.run(["afplay", out_path], check=True)
            else:
                import playsound
                playsound.playsound(out_path)
    except Exception as e:
        print(f"[infer_live] Không phát được giọng nói: {e}")


def draw_text(frame, text: str, color):
    """cv2.putText không vẽ được tiếng Việt có dấu nên vẽ bằng PIL."""
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 32)
    except OSError:
        font = ImageFont.load_default(32)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 52), fill=(0, 0, 0))
    draw.text((10, 6), text, font=font, fill=color)
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/vsl_gru.pt")
    ap.add_argument("--pose-model", default="models/pose_landmarker_full.task")
    ap.add_argument("--hand-model", default="models/hand_landmarker.task")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    words = ckpt["words"]
    model = model_from_checkpoint(ckpt).to(device)
    print(f"[infer_live] Đã load model với {len(words)} từ: {words}")

    extractor = MPExtractor(args.pose_model, args.hand_model)
    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        sys.exit("Không mở được webcam (macOS: cấp quyền Camera cho Terminal trong System Settings).")
    print("Nhấn SPACE để bắt đầu ghi, nhấn SPACE lần nữa để dừng. Nhấn 'q' để thoát.")
    recording = False
    buffer = []
    start_time = 0.0
    status, color = "SPACE: bắt đầu ký  |  q: thoát", (255, 255, 255)
    pending_speech = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if recording:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            buffer.append(extractor.extract_frame(rgb, int((time.time() - start_time) * 1000)))

        cv2.imshow("VSL - Chieu 1 (Ky hieu -> Giong noi)", draw_text(frame, status, color))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if pending_speech:  # phát sau khi khung hình đã hiện chữ
            speak(pending_speech)
            pending_speech = None
        if key != ord(" "):
            continue

        if not recording:
            recording, buffer, start_time = True, [], time.time()
            status, color = "Đang ghi... nhấn SPACE để dừng", (255, 80, 80)
            continue

        recording = False
        print(f"-- Dừng ghi ({len(buffer)} frame) --")
        visible = [f for f in buffer if f.any()]  # bỏ frame không thấy vai
        if len(visible) < 5:
            status, color = "Không thấy người, hãy lùi ra để lọt cả hai vai", (255, 200, 0)
        else:
            idxs = np.linspace(0, len(buffer) - 1, SEQ_LEN).astype(int)
            seq = np.stack([buffer[i] for i in idxs]).astype(np.float32)
            word, prob, top3 = predict(model, seq, words, device)
            if prob < CONFIDENCE_THRESHOLD:
                status, color = "Chưa chắc: " + " / ".join(top3), (255, 200, 0)
            else:
                status, color = f"{word}  ({prob * 100:.0f}%)", (80, 255, 80)
                pending_speech = word
        extractor.reset()  # chuẩn bị sẵn cho lần ghi sau

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()


def predict(model, seq: np.ndarray, words, device):
    """Trả về (từ, xác suất, 3 ứng viên cao nhất) và in ra terminal."""
    with torch.no_grad():
        x = torch.from_numpy(seq).unsqueeze(0).to(device)  # (1, seq_len, 225)
        probs = torch.softmax(model(x), dim=1)[0]
        top_probs, top_idxs = probs.topk(min(3, len(words)))
    top3 = [words[i] for i in top_idxs.tolist()]
    print("Top-3: " + ", ".join(f"{w} {p * 100:.1f}%" for w, p in zip(top3, top_probs.tolist())))
    return top3[0], top_probs[0].item(), top3


if __name__ == "__main__":
    main()
