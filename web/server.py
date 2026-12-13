"""
Web local hai chiều: ký hiệu -> giọng nói và giọng nói/văn bản -> ký hiệu.

    ./.venv/bin/python web/server.py        # mở http://localhost:8000
"""
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import urllib.parse

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from extract_keypoints import SEQ_LEN, frames_to_sequence  # noqa: E402
from model import model_from_checkpoint  # noqa: E402
from mp_extractor import MPExtractor  # noqa: E402
from text_to_signs import split_sentence  # noqa: E402
from visign_vocab import load_folder_map, normalize  # noqa: E402

VOCAB_PATH = ROOT / "configs" / "vocab.json"
CHECKPOINT = ROOT / "models" / "vsl_gru.pt"
CONFIDENCE_THRESHOLD = 0.6
MAX_FRAMES, MAX_FRAME_BYTES = 150, 1_000_000

CONFIG = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
WORDS = CONFIG["words"]

app = FastAPI(title="VSL local")
# chỉ nhận yêu cầu gửi tới chính máy này
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

_lock = threading.Lock()  # MediaPipe không an toàn khi nhiều luồng dùng chung
_extractor = None
_model = {"mtime": None, "net": None, "words": None}


def find_video(word: str):
    """Video mẫu của một từ: ưu tiên data/raw/<từ>/, không có thì lấy từ ViSign."""
    folders = [ROOT / "data" / "raw" / word]
    front = ROOT / "data" / "visign" / "front"
    if front.is_dir():
        key = load_folder_map(str(VOCAB_PATH))[word]
        folders += [d for d in front.iterdir() if normalize(d.name) == key]
    for folder in folders:
        videos = sorted(folder.glob("*.mp4")) if folder.is_dir() else []
        if videos:
            return videos[0]
    return None


def video_url(word: str):
    return "/api/video/" + urllib.parse.quote(word) if find_video(word) else None


def load_model():
    if not CHECKPOINT.exists():
        raise HTTPException(503, "Chưa có model. Hãy train xong rồi thử lại.")
    mtime = CHECKPOINT.stat().st_mtime
    if _model["mtime"] != mtime:  # train lại thì tự nạp bản mới
        ckpt = torch.load(CHECKPOINT, map_location="cpu")
        _model.update(mtime=mtime, net=model_from_checkpoint(ckpt), words=ckpt["words"])
    return _model["net"], _model["words"]


@app.get("/api/vocab")
def vocab():
    groups = CONFIG.get("groups") or {"Từ vựng": WORDS}
    return {
        "model_ready": CHECKPOINT.exists(),
        "groups": [{"name": name, "words": [{"word": w, "video": video_url(w)} for w in words]}
                   for name, words in groups.items()],
    }


@app.get("/api/video/{word}")
def video(word: str):
    if word not in WORDS:  # chỉ phục vụ từ trong vocab, không nhận đường dẫn
        raise HTTPException(404, "Không có từ này.")
    path = find_video(word)
    if path is None:
        raise HTTPException(404, "Chưa có video mẫu cho từ này.")
    return FileResponse(path.resolve(), media_type="video/mp4")


@app.post("/api/translate")
def translate(text: str = Form(..., max_length=500)):
    return {"parts": [{"word": w, "text": t, "video": video_url(w) if w else None}
                      for w, t in split_sentence(text, WORDS)]}


@app.post("/api/speak")
def speak(text: str = Form(..., max_length=300)):
    with tempfile.TemporaryDirectory() as tmp:
        try:
            if sys.platform == "darwin":  # giọng tiếng Việt có sẵn, chạy không cần mạng
                out = pathlib.Path(tmp) / "speech.wav"
                subprocess.run(["say", "-v", "Linh", "-o", str(out), "--data-format=LEI16@22050", "-f", "-"],
                               input=text.encode(), check=True, timeout=30)
                return Response(out.read_bytes(), media_type="audio/wav")
            from gtts import gTTS
            out = pathlib.Path(tmp) / "speech.mp3"
            gTTS(text=text, lang="vi").save(str(out))
            return Response(out.read_bytes(), media_type="audio/mpeg")
        except Exception as e:
            print(f"[web] Lỗi tạo giọng nói: {e}")
            raise HTTPException(500, "Không tạo được giọng nói.")


@app.post("/api/recognize")
def recognize(frames: list[UploadFile] = File(...), timestamps: str = Form(...)):
    """Nhận các khung JPEG của một lần ký, trả về từ đoán được."""
    global _extractor
    try:
        times = [int(t) for t in json.loads(timestamps)]
    except (ValueError, TypeError):
        raise HTTPException(400, "Mốc thời gian không hợp lệ.")
    if len(times) != len(frames) or not 5 <= len(frames) <= MAX_FRAMES:
        raise HTTPException(400, "Đoạn quay quá ngắn hoặc quá dài.")
    images = []
    for upload in frames:
        data = upload.file.read(MAX_FRAME_BYTES + 1)
        image = None
        if len(data) <= MAX_FRAME_BYTES:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(400, "Khung hình không hợp lệ.")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    with _lock:
        net, words = load_model()
        if _extractor is None:
            _extractor = MPExtractor(str(ROOT / "models" / "pose_landmarker_full.task"),
                                     str(ROOT / "models" / "hand_landmarker.task"))
        seq = frames_to_sequence(images, times, _extractor)

        if int((~seq.any(axis=1)).sum()) > SEQ_LEN // 2:
            return {"status": "no_person"}
        if not seq[:, 99:].any():
            return {"status": "no_hands"}
        with torch.no_grad():
            probs = torch.softmax(net(torch.from_numpy(seq).unsqueeze(0)), dim=1)[0]
        top = probs.topk(min(3, len(words)))

    candidates = [{"word": words[i], "prob": p} for p, i in zip(top.values.tolist(), top.indices.tolist())]
    status = "ok" if candidates[0]["prob"] >= CONFIDENCE_THRESHOLD else "unsure"
    return {"status": status, "candidates": candidates}


app.mount("/", StaticFiles(directory=ROOT / "web" / "static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
