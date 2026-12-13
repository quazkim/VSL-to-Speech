"""
mp_extractor.py
----------------
Trích xuất đặc trưng (feature) 225 chiều/frame từ video, dùng MediaPipe Tasks API
(PoseLandmarker + HandLandmarker) — thay thế cho mp.solutions.holistic đã bị gỡ
bỏ trong mediapipe>=0.10.

Nâng cấp so với bản demo 6 từ:
  - Chuẩn hoá bất biến vị trí & tỉ lệ (position/scale normalization): toạ độ được
    dịch về tâm vai (mid-shoulder) và chia cho độ rộng vai (shoulder width).
    => Quan trọng khi mở rộng từ 6 từ lên hàng chục/hàng trăm từ, vì dữ liệu lúc
       đó thường đến từ NHIỀU người quay (không chỉ 1 người như demo), đứng xa/gần
       camera khác nhau, vóc dáng khác nhau. Nếu không chuẩn hoá, model dễ học
       nhầm "khoảng cách tới camera" thay vì học hình dạng cử chỉ thật sự.

Feature layout (225 chiều, giữ nguyên thứ tự để tương thích ngược):
  [0:99]    pose   (33 điểm x 3 toạ độ x,y,z)
  [99:162]  tay trái (21 điểm x 3)
  [162:225] tay phải (21 điểm x 3)
Điểm không phát hiện được giữ nguyên bằng 0.

Đơn vị x, y, z đều theo CHIỀU CAO khung hình (x, z của MediaPipe được nhân với
rộng/cao), để video 1:1, 16:9, 4:3 cho cùng một hình dạng cử chỉ.
"""
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

POSE_LANDMARKS = 33
HAND_LANDMARKS = 21
FEATURE_DIM = POSE_LANDMARKS * 3 + HAND_LANDMARKS * 3 * 2  # 225

LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
MIN_SHOULDER_DIST = 1e-4  # tránh chia cho 0 khi không phát hiện được vai
HAND_CROP_HALF = 1.8      # nửa cạnh vùng cắt dò tay, tính theo bề rộng vai
HAND_MIN_CONFIDENCE = 0.3


class MPExtractor:
    def __init__(self, pose_model_path: str, hand_model_path: str, num_hands: int = 2):
        self.pose_model_path = pose_model_path
        self.hand_model_path = hand_model_path
        self.num_hands = num_hands
        self._create()

    def _create(self):
        pose_options = mp_python.BaseOptions(model_asset_path=self.pose_model_path)
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=pose_options,
                running_mode=vision.RunningMode.VIDEO,
            )
        )
        hand_options = mp_python.BaseOptions(model_asset_path=self.hand_model_path)
        self.hand_landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=hand_options,
                # dò từng ảnh: vùng cắt thay đổi theo người nên không theo dõi qua frame
                running_mode=vision.RunningMode.IMAGE,
                num_hands=self.num_hands,
                min_hand_detection_confidence=HAND_MIN_CONFIDENCE,
                min_hand_presence_confidence=HAND_MIN_CONFIDENCE,
            )
        )
        self._last_timestamp_ms = -1

    def reset(self):
        """Gọi giữa hai video/hai lần ghi: bỏ trạng thái tracking của đoạn trước."""
        self.close()
        self._create()

    def close(self):
        self.pose_landmarker.close()
        self.hand_landmarker.close()

    def _pose_array(self, result) -> np.ndarray:
        arr = np.zeros(POSE_LANDMARKS * 3, dtype=np.float32)
        if result.pose_landmarks:
            lm = result.pose_landmarks[0]
            for i, p in enumerate(lm[:POSE_LANDMARKS]):
                arr[i * 3: i * 3 + 3] = [p.x, p.y, p.z]
        return arr

    def _hands_arrays(self, result):
        left = np.zeros(HAND_LANDMARKS * 3, dtype=np.float32)
        right = np.zeros(HAND_LANDMARKS * 3, dtype=np.float32)
        if result.hand_landmarks:
            filled = []
            for hand_lm, handedness in zip(result.hand_landmarks, result.handedness):
                label = handedness[0].category_name  # "Left" / "Right" (theo góc nhìn camera)
                target = left if label == "Left" else right
                # hai tay bị gán cùng nhãn -> đặt tay thứ hai vào ô còn trống, không ghi đè
                if any(target is t for t in filled):
                    target = right if target is left else left
                filled.append(target)
                for i, p in enumerate(hand_lm[:HAND_LANDMARKS]):
                    target[i * 3: i * 3 + 3] = [p.x, p.y, p.z]
        return left, right

    @staticmethod
    def _body_box(pose_result, width: int, height: int):
        """Ô vuông quanh thân trên; không thấy người thì dùng cả khung."""
        if not pose_result.pose_landmarks:
            return 0, 0, width, height
        lm = pose_result.pose_landmarks[0]
        left = np.array([lm[LEFT_SHOULDER_IDX].x * width, lm[LEFT_SHOULDER_IDX].y * height])
        right = np.array([lm[RIGHT_SHOULDER_IDX].x * width, lm[RIGHT_SHOULDER_IDX].y * height])
        shoulder = np.linalg.norm(left - right)
        cx, cy = (left + right) / 2 + [0, 0.3 * shoulder]
        half = HAND_CROP_HALF * shoulder
        x0, x1 = int(max(cx - half, 0)), int(min(cx + half, width))
        y0, y1 = int(max(cy - half, 0)), int(min(cy + half, height))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return 0, 0, width, height
        return x0, y0, x1, y1

    def extract_frame(self, rgb_frame: np.ndarray, timestamp_ms: int) -> np.ndarray:
        # chế độ VIDEO bắt buộc timestamp tăng dần
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        pose_result = self.pose_landmarker.detect_for_video(mp_image, timestamp_ms)
        height, width = rgb_frame.shape[:2]
        # người đứng xa thì bàn tay quá nhỏ trên cả khung -> cắt quanh thân rồi mới dò tay
        x0, y0, x1, y1 = self._body_box(pose_result, width, height)
        crop = np.ascontiguousarray(rgb_frame[y0:y1, x0:x1])
        hand_result = self.hand_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))

        pose_arr = self._pose_array(pose_result)
        left_arr, right_arr = self._hands_arrays(hand_result)
        # đưa toạ độ tay từ vùng cắt về toạ độ cả khung
        for hand in (left_arr, right_arr):
            if hand.any():
                hand[0::3] = (x0 + hand[0::3] * (x1 - x0)) / width
                hand[1::3] = (y0 + hand[1::3] * (y1 - y0)) / height
                hand[2::3] *= (x1 - x0) / width
        feature = np.concatenate([pose_arr, left_arr, right_arr])
        feature[0::3] *= width / height  # x
        feature[2::3] *= width / height  # z (MediaPipe dùng cùng thang với x)
        return normalize_feature(feature)


def normalize_feature(feature: np.ndarray) -> np.ndarray:
    """Dịch toạ độ về tâm vai và chia theo độ rộng vai.

    Bất biến với: vị trí đứng trong khung hình, khoảng cách tới camera, và một
    phần sự khác biệt vóc dáng giữa các người quay khác nhau.
    Chỉ biến đổi các điểm phát hiện được; điểm thiếu (toàn 0) giữ nguyên 0.
    Không thấy vai thì không có hệ quy chiếu -> trả về toàn 0 (frame thiếu),
    không để lẫn toạ độ ảnh thô vào dữ liệu đã chuẩn hoá.
    """
    points = feature.reshape(-1, 3).astype(np.float32)  # astype tạo bản sao
    left_shoulder = points[LEFT_SHOULDER_IDX].copy()
    right_shoulder = points[RIGHT_SHOULDER_IDX].copy()

    if np.all(left_shoulder == 0) or np.all(right_shoulder == 0):
        return np.zeros_like(feature, dtype=np.float32)

    center = (left_shoulder + right_shoulder) / 2.0
    scale = max(np.linalg.norm(left_shoulder[:2] - right_shoulder[:2]), MIN_SHOULDER_DIST)

    detected = np.any(points != 0, axis=1)
    offset = np.tile(center, (len(points), 1))
    offset[POSE_LANDMARKS:, 2] = 0  # z của bàn tay tính từ cổ tay, không cùng gốc với pose
    points[detected] = (points[detected] - offset[detected]) / scale
    return points.reshape(-1)
