"""
augment.py
----------
Data augmentation cho sequence đặc trưng (30, 225), lấy cảm hứng từ hướng tiếp
cận kiểu ViSL-One-shot: tạo thêm biến thể hợp lý từ dữ liệu gốc ít ỏi, để model
không học vẹt mà học được bản chất cử chỉ.

Khi vocab mở rộng lên hàng chục/hàng trăm từ, augmentation càng quan trọng vì
số lượng video gốc/từ thường không tăng tương ứng. Dùng augment_dataset() để
sinh thêm bản sao augmented cho MỌI lớp, ưu tiên các lớp có ít mẫu gốc hơn
mức khuyến nghị (min_samples_per_class_recommended trong vocab.json).
"""
import math

import numpy as np
import torch


def add_noise(seq: np.ndarray, std: float = 0.01) -> np.ndarray:
    """Giả lập rung tay / sai số nhận diện landmark."""
    noise = np.random.normal(0, std, seq.shape).astype(np.float32)
    return seq + noise * (seq != 0)  # điểm thiếu vẫn là 0


def time_warp(seq: np.ndarray, factor_range=(0.85, 1.15)) -> np.ndarray:
    """Co giãn trục thời gian rồi lấy mẫu lại về đúng seq_len ban đầu,
    giả lập người ký hiệu nhanh/chậm khác nhau."""
    seq_len = seq.shape[0]
    factor = np.random.uniform(*factor_range)
    warped_len = max(2, int(seq_len * factor))
    orig_idx = np.linspace(0, seq_len - 1, warped_len)
    warped = np.stack([np.interp(orig_idx, np.arange(seq_len), seq[:, d]) for d in range(seq.shape[1])], axis=1)
    out_idx = np.linspace(0, warped_len - 1, seq_len)
    resampled = np.stack([np.interp(out_idx, np.arange(warped_len), warped[:, d]) for d in range(seq.shape[1])], axis=1)
    return resampled.astype(np.float32)


def mirror(seq: np.ndarray) -> np.ndarray:
    """Lật trái-phải: đảo dấu toạ độ x và hoán đổi block tay trái <-> tay phải.
    CẢNH BÁO: chỉ dùng cho các từ mà lật gương không đổi nghĩa (nhiều từ VSL
    có thể bất đối xứng — nếu không chắc, loại từ đó khỏi augmentation này
    bằng cách gọi augment_dataset(..., allow_mirror_words=[...]))."""
    seq = seq.copy()
    points = seq.reshape(seq.shape[0], -1, 3)
    points[:, :, 0] *= -1  # đảo trục x cho mọi điểm (pose + 2 tay)
    pose = points[:, :33, :]
    left_hand = points[:, 33:54, :].copy()
    right_hand = points[:, 54:75, :].copy()
    points[:, 33:54, :] = right_hand
    points[:, 54:75, :] = left_hand
    return points.reshape(seq.shape[0], -1).astype(np.float32)


def augment_one(seq: np.ndarray, allow_mirror: bool = True) -> np.ndarray:
    out = seq
    choice = np.random.choice(["noise", "time_warp", "both"])
    if choice in ("noise", "both"):
        out = add_noise(out)
    if choice in ("time_warp", "both"):
        out = time_warp(out)
    if allow_mirror and np.random.rand() < 0.3:
        out = mirror(out)
    return out


def augment_dataset(sequences: list, labels: list, target_per_class: int,
                     mirror_unsafe_labels: set = frozenset()):
    """Sinh thêm bản augmented cho các lớp có ít hơn target_per_class mẫu.
    mirror_unsafe_labels: tập nhãn KHÔNG được áp dụng mirror (vì đổi nghĩa khi lật)."""
    from collections import defaultdict
    by_label = defaultdict(list)
    for seq, lab in zip(sequences, labels):
        by_label[lab].append(seq)

    new_seqs, new_labels = list(sequences), list(labels)
    for lab, seqs in by_label.items():
        deficit = target_per_class - len(seqs)
        if deficit <= 0:
            continue
        allow_mirror = lab not in mirror_unsafe_labels
        for i in range(deficit):
            base = seqs[i % len(seqs)]
            new_seqs.append(augment_one(base, allow_mirror=allow_mirror))
            new_labels.append(lab)
    return new_seqs, new_labels


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Augmentation cho một batch (batch, seq, 225) khi train; không lật gương.

    Cắt/co giãn thời gian (lấy frame gần nhất, không nội suy với điểm thiếu), xoay nhẹ,
    co giãn, xê dịch riêng từng tay và thêm nhiễu. Điểm thiếu vẫn bằng 0.
    """
    b, t, _ = x.shape
    start = torch.rand(b, 1) * 0.12 * t
    end = t - 1 - torch.rand(b, 1) * 0.12 * t
    u = torch.linspace(0, 1, t).expand(b, t) ** torch.exp(torch.rand(b, 1) * 0.5 - 0.25)
    idx = (start + u * (end - start)).round().long().clamp(0, t - 1)
    x = torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[2]))
    p = x.reshape(b, t, 75, 3).clone()
    seen = (p.abs().sum(-1, keepdim=True) > 0).float()
    angle = (torch.rand(b) - 0.5) * math.radians(20)
    cos, sin = angle.cos().view(b, 1, 1), angle.sin().view(b, 1, 1)
    px, py = p[..., 0].clone(), p[..., 1].clone()
    p[..., 0], p[..., 1] = cos * px - sin * py, sin * px + cos * py
    p = p * (1 + (torch.rand(b, 1, 1, 3) - 0.5) * 0.3)
    for hand in (slice(33, 54), slice(54, 75)):
        p[:, :, hand, :2] += (torch.rand(b, 1, 1, 2) - 0.5) * 0.16
    p += torch.randn_like(p) * 0.01
    return (p * seen).reshape(b, t, -1)
