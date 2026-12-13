"""
model.py
--------
Nâng cấp so với bản demo 6 từ (GRUClassifier 1 chiều, lấy timestep cuối):

  1. Bidirectional GRU: đọc sequence cả xuôi lẫn ngược, giúp model có ngữ cảnh
     đầy đủ cả 30 frame khi phân loại (hợp lý vì lúc suy luận ta đã có trọn vẹn
     cử chỉ, không bị ràng buộc real-time từng-frame-một như transcribe trực
     tiếp) -> hữu ích hơn khi số lớp tăng lên, các cử chỉ dễ nhầm cần nhiều
     thông tin phân biệt hơn.
  2. Attention pooling thay vì chỉ lấy timestep cuối: với 1 từ, frame "quan
     trọng nhất" (tay đạt hình dạng rõ nhất) không nhất thiết là frame cuối.
     Attention học một trọng số cho mỗi frame rồi lấy tổng có trọng số, thay vì
     ép model chỉ dựa vào frame cuối cùng.

Số lớp (num_classes) đọc từ configs/vocab.json qua tham số truyền vào — khi
thêm từ mới vào vocab, không cần sửa gì trong file này.
"""
import torch
import torch.nn as nn

# điểm pose dùng cho đặc trưng "eng": mặt + vai, khuỷu, cổ tay (bỏ hông, chân)
POSE_KEEP = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


def engineered_features(x: torch.Tensor) -> torch.Tensor:
    """(batch, seq, 225) -> đặc trưng tách riêng hình dạng tay, vị trí tay và chuyển động.

    Tính bên trong model nên train, web và infer_live luôn dùng giống nhau.
    """
    b, t, _ = x.shape
    p = x.reshape(b, t, 75, 3)
    pose, hands = p[:, :, :33], [p[:, :, 33:54], p[:, :, 54:75]]
    nose = pose[:, :, 0, :2]
    out, wrists = [], []
    for h in hands:
        present = (h.abs().sum((-1, -2)) > 0).float().unsqueeze(-1)
        wrist = h[:, :, 0]
        size = (h[:, :, 9, :2] - wrist[..., :2]).norm(dim=-1, keepdim=True).clamp_min(0.05)
        shape = (h - wrist.unsqueeze(2)) / size.unsqueeze(2)     # hình dạng, không phụ thuộc vị trí/cỡ
        pos = wrist[..., :2] * present
        velocity = torch.diff(pos, dim=1, prepend=pos[:, :1])
        both = present * torch.cat([present[:, :1], present[:, :-1]], 1)
        out += [shape.flatten(2) * present, pos, (wrist[..., :2] - nose) * present, present, velocity * both * 3]
        wrists.append(pos)
    body = pose[:, :, POSE_KEEP, :2]
    pose_wrists = body[:, :, -2:].flatten(2)
    out += [wrists[0] - wrists[1], body.flatten(2),
            torch.diff(pose_wrists, dim=1, prepend=pose_wrists[:, :1]) * 3]
    return torch.cat(out, -1)


class AttentionPool(nn.Module):
    """Gộp (batch, seq_len, hidden) -> (batch, hidden) bằng trọng số học được."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, seq_out: torch.Tensor) -> torch.Tensor:
        # seq_out: (batch, seq_len, hidden)
        scores = self.score(seq_out)                      # (batch, seq_len, 1)
        weights = torch.softmax(scores, dim=1)             # trọng số theo thời gian, tổng = 1
        context = torch.sum(weights * seq_out, dim=1)       # (batch, hidden)
        return context, weights.squeeze(-1)                 # trả cả weights để debug/visualize


class GRUClassifier(nn.Module):
    def __init__(self, input_dim: int = 225, hidden_dim: int = 128,
                 num_layers: int = 2, num_classes: int = 6, dropout: float = 0.3,
                 clean_features: bool = False, features: str = "raw"):
        super().__init__()
        self.features = features
        self.dropout = dropout
        # clean_features: bỏ điểm chân (25-32) và độ sâu z của pose — hầu hết ngoài
        # khung hình nên MediaPipe đoán, giá trị lớn và nhiễu. Đầu vào vẫn 225 chiều.
        mask = torch.ones(input_dim)
        if clean_features:
            mask[25 * 3: 33 * 3] = 0
            mask[2: 33 * 3: 3] = 0
        self.register_buffer("feature_mask", mask, persistent=False)
        gru_in_dim = input_dim
        if features == "eng":
            gru_in_dim = engineered_features(torch.zeros(1, 2, input_dim)).shape[-1]
        self.gru = nn.GRU(
            input_size=gru_in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        gru_out_dim = hidden_dim * 2  # bidirectional -> gấp đôi
        self.attn_pool = AttentionPool(gru_out_dim)
        self.fc = nn.Sequential(
            nn.Linear(gru_out_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x: (batch, seq_len=30, input_dim=225)
        x = engineered_features(x) if self.features == "eng" else x * self.feature_mask
        out, _ = self.gru(x)                 # (batch, seq_len, hidden*2)
        context, attn_weights = self.attn_pool(out)
        if self.features == "eng":
            context = nn.functional.dropout(context, self.dropout, self.training)
        logits = self.fc(context)            # (batch, num_classes)
        if return_attention:
            return logits, attn_weights
        return logits


def model_from_checkpoint(ckpt: dict) -> GRUClassifier:
    model = GRUClassifier(input_dim=ckpt["input_dim"], num_classes=ckpt["num_classes"],
                          clean_features=ckpt.get("clean_features", False),
                          features=ckpt.get("features", "raw"))
    model.load_state_dict(ckpt["model_state"])
    return model.eval()
