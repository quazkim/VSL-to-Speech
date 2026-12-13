#!/usr/bin/env bash
# Chạy script này TRÊN MÁY BẠN (không chạy được trong sandbox Claude vì bị chặn mạng).
# Tải 2 model .task cần thiết cho MediaPipe Tasks API (PoseLandmarker + HandLandmarker).
set -e
cd "$(dirname "$0")"

echo "Đang tải pose_landmarker_full.task ..."
curl -L -o pose_landmarker_full.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"

echo "Đang tải hand_landmarker.task ..."
curl -L -o hand_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

echo "Xong. 2 file .task đã nằm trong thư mục models/."
