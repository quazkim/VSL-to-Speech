"""
train.py
--------
Cách chạy:
  python scripts/train.py --test-signers S005,S008,S012   # đo trên người chưa thấy
  python scripts/train.py --all                           # bản dùng cho demo, train trên tất cả

  - Vocab + num_classes đọc từ configs/vocab.json (mở rộng từ không cần sửa code)
  - Đặc trưng "eng" (hình dạng tay, vị trí, chuyển động) + augmentation theo batch
  - AdamW + OneCycleLR, số epoch cố định, label smoothing, class weighting.
    Cấu hình này được chọn bằng cross-validation theo người ký (không dùng người test).
"""
import argparse
import math
import pathlib

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight

from model import GRUClassifier
from dataset_utils import load_vocab, load_dataset, stratified_split, load_signers, signer_split
from augment import augment_batch


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    k = min(k, logits.size(1))
    topk = logits.topk(k, dim=1).indices
    return topk.eq(targets.unsqueeze(1)).any(dim=1).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--vocab", default="configs/vocab.json")
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="models/vsl_gru.pt")
    ap.add_argument("--test-signers", help="vd S005,S008,S012 — loại khỏi train và đo trên họ")
    ap.add_argument("--val-signers", help="tuỳ chọn: thêm người loại khỏi train để theo dõi")
    ap.add_argument("--all", action="store_true", help="train trên toàn bộ dữ liệu (không đánh giá)")
    ap.add_argument("--features", choices=["eng", "raw"], default="eng")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    words, word_to_idx = load_vocab(args.vocab)
    num_classes = len(words)
    X, y = load_dataset(args.processed_dir, word_to_idx)
    print(f"[train] {num_classes} lớp, {len(X)} mẫu.")

    val_signers = args.val_signers.split(",") if args.val_signers else []
    test_signers = args.test_signers.split(",") if args.test_signers else []
    empty = (X[:0], y[:0])
    if args.all:
        val_signers, test_signers = [], []
        splits = (X, y), empty, empty
    elif val_signers or test_signers:
        signers = load_signers(args.processed_dir, word_to_idx)
        splits = signer_split(X, y, signers, val_signers, test_signers)
    else:
        splits = stratified_split(X, y)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits
    print(f"[train] train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    # lớp chưa có mẫu train (vocab rộng hơn dữ liệu) giữ trọng số 1 thay vì làm crash
    present = np.unique(y_train)
    class_weights = np.ones(num_classes)
    class_weights[present] = compute_class_weight("balanced", classes=present, y=y_train)
    if len(present) < num_classes:
        print(f"[train] Cảnh báo: {num_classes - len(present)} lớp không có mẫu train nào.")

    Xt, yt = torch.from_numpy(X_train), torch.from_numpy(y_train)
    model = GRUClassifier(input_dim=X.shape[-1], num_classes=num_classes, features=args.features)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32), label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = math.ceil(len(Xt) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, epochs=args.epochs, steps_per_epoch=steps)

    def evaluate(X_, y_):
        model.eval()
        with torch.no_grad():
            logits, target = model(torch.from_numpy(X_)), torch.from_numpy(y_)
        return topk_accuracy(logits, target, 1), topk_accuracy(logits, target, 5)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for part in torch.randperm(len(Xt)).split(args.batch_size):
            xb = Xt[part] if args.no_augment else augment_batch(Xt[part])
            loss = criterion(model(xb), yt[part])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(part)
        if epoch % 20 == 0 or epoch == args.epochs:
            line = f"[epoch {epoch:03d}] train_loss={total / len(Xt):.4f}"
            if len(X_val):
                line += " val_top1={:.3f} val_top5={:.3f}".format(*evaluate(X_val, y_val))
            print(line, flush=True)

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "num_classes": num_classes,
        "input_dim": X.shape[-1],
        "words": words,
        "features": args.features,
        "val_signers": val_signers,
        "test_signers": test_signers,
        "trained_on_all": args.all,
    }, args.out)
    print(f"[train] Đã lưu {args.out}")
    if len(X_test):
        top1, top5 = evaluate(X_test, y_test)
        print(f"[train] TEST SET  top1={top1:.3f}  top5={top5:.3f}  (n={len(X_test)})")


if __name__ == "__main__":
    main()
