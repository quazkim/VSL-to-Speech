"""
evaluate.py
-----------
Phân tích chi tiết 1 checkpoint đã train: classification report (precision/
recall/F1 từng từ), confusion matrix (lưu ảnh heatmap), và liệt kê các cặp từ
hay bị nhầm lẫn nhất — hữu ích để biết nên quay thêm dữ liệu cho từ nào, hoặc
phát hiện cặp từ có cử chỉ quá giống nhau cần phân biệt rõ hơn lúc quay.
"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix

from model import model_from_checkpoint
from dataset_utils import load_vocab, load_dataset, stratified_split, load_signers, signer_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/vsl_gru.pt")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--vocab", default="configs/vocab.json")
    ap.add_argument("--out-heatmap", default="models/confusion_matrix.png")
    ap.add_argument("--top-confusions", type=int, default=10)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    words, word_to_idx = load_vocab(args.vocab)

    X, y = load_dataset(args.processed_dir, word_to_idx)
    # dùng cùng seed/split logic như train.py để lấy đúng test set đã "chưa thấy"
    ckpt = torch.load(args.checkpoint, map_location=device)
    if ckpt.get("trained_on_all"):
        raise SystemExit("Model này train trên toàn bộ dữ liệu nên không còn mẫu 'chưa thấy' để đánh giá.")
    if ckpt.get("test_signers"):
        signers = load_signers(args.processed_dir, word_to_idx)
        _, _, (X_test, y_test) = signer_split(X, y, signers, ckpt["val_signers"], ckpt["test_signers"])
    else:
        _, _, (X_test, y_test) = stratified_split(X, y)

    model = model_from_checkpoint(ckpt).to(device)

    loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)), batch_size=64)
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_true.extend(yb.numpy().tolist())

    present_labels = sorted(set(all_true) | set(all_preds))
    present_words = [words[i] for i in present_labels]

    print("\n=== Classification report (test set) ===")
    print(classification_report(all_true, all_preds, labels=present_labels,
                                 target_names=present_words, zero_division=0))

    cm = confusion_matrix(all_true, all_preds, labels=present_labels)

    # Liệt kê cặp từ hay nhầm lẫn nhất (off-diagonal lớn nhất)
    print(f"=== Top {args.top_confusions} cặp từ hay bị nhầm lẫn nhất ===")
    pairs = []
    for i in range(len(present_labels)):
        for j in range(len(present_labels)):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], present_words[i], present_words[j]))
    pairs.sort(reverse=True)
    if not pairs:
        print("Không có nhầm lẫn nào trên test set — model phân loại hoàn hảo trên tập này "
              "(lưu ý: test set có thể nhỏ, hãy diễn giải thận trọng).")
    for count, true_w, pred_w in pairs[: args.top_confusions]:
        print(f"  '{true_w}' bị đoán nhầm thành '{pred_w}': {count} lần")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_size = max(6, len(present_words) * 0.4)
        fig, ax = plt.subplots(figsize=(fig_size, fig_size))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(present_words)))
        ax.set_yticks(range(len(present_words)))
        ax.set_xticklabels(present_words, rotation=90, fontsize=7)
        ax.set_yticklabels(present_words, fontsize=7)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_title("Confusion matrix (test set)")
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(args.out_heatmap, dpi=150)
        print(f"\nĐã lưu heatmap: {args.out_heatmap}")
    except ImportError:
        print("\n(matplotlib chưa cài — bỏ qua bước lưu heatmap. `pip install matplotlib` nếu muốn.)")


if __name__ == "__main__":
    main()
