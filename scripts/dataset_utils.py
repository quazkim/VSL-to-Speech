"""
dataset_utils.py
-----------------
Tiện ích dùng chung cho train.py / evaluate.py: đọc vocab.json, load dữ liệu
đã trích xuất (sequences .npy) từ data/processed/, và chia stratified train/val/test.
"""
import json
import pathlib
import re
import numpy as np


def load_vocab(config_path: str = "configs/vocab.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    words = cfg["words"]
    word_to_idx = {w: i for i, w in enumerate(words)}
    return words, word_to_idx


def load_dataset(processed_dir: str, word_to_idx: dict):
    """processed_dir chứa 1 thư mục con / từ, mỗi thư mục con chứa các file
    sequence_XXX.npy có shape (SEQ_LEN, 225)."""
    X, y, skipped = [], [], []
    root = pathlib.Path(processed_dir)
    for word_dir in sorted(root.iterdir()):
        if not word_dir.is_dir():
            continue
        word = word_dir.name
        if word not in word_to_idx:
            skipped.append(word)
            continue
        label = word_to_idx[word]
        for npy_file in sorted(word_dir.glob("*.npy")):
            seq = np.load(npy_file)
            X.append(seq)
            y.append(label)
    if skipped:
        print(f"[dataset_utils] Cảnh báo: {len(skipped)} thư mục không khớp vocab.json, đã bỏ qua: {skipped}")
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)


def stratified_split(X, y, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Chia theo tỉ lệ, cố gắng giữ đều tỉ lệ mỗi lớp ở mỗi tập (stratify).
    Với lớp có quá ít mẫu (không đủ chia 3 tập), toàn bộ mẫu của lớp đó sẽ
    rơi vào tập train để tránh lỗi — nhưng lớp đó sẽ không được đánh giá công bằng,
    nên hãy cố gắng có ít nhất ~10-20 mẫu/lớp trước khi train nghiêm túc."""
    from sklearn.model_selection import train_test_split

    try:
        X_train, X_rest, y_train, y_rest = train_test_split(
            X, y, test_size=val_ratio + test_ratio, random_state=seed, stratify=y
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, test_size=rel_test, random_state=seed, stratify=y_rest
        )
    except ValueError as e:
        print(f"[dataset_utils] Stratify thất bại ({e}) — có lớp quá ít mẫu. "
              f"Dùng split ngẫu nhiên không stratify thay thế.")
        X_train, X_rest, y_train, y_rest = train_test_split(
            X, y, test_size=val_ratio + test_ratio, random_state=seed
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, test_size=rel_test, random_state=seed
        )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def load_signers(processed_dir: str, word_to_idx: dict):
    """Mã người ký (S001...) lấy từ tên file, CÙNG THỨ TỰ với load_dataset()."""
    signers = []
    for word_dir in sorted(pathlib.Path(processed_dir).iterdir()):
        if not word_dir.is_dir() or word_dir.name not in word_to_idx:
            continue
        for npy_file in sorted(word_dir.glob("*.npy")):
            m = re.search(r"_(S\d{3})(?:_\d+)?$", npy_file.stem)
            if m is None:
                raise ValueError(f"Không đọc được mã người ký từ tên file: {npy_file}")
            signers.append(m.group(1))
    return np.array(signers)


def signer_split(X, y, signers, val_signers, test_signers):
    """Người ký ở val/test không xuất hiện trong train."""
    unknown = (set(val_signers) | set(test_signers)) - set(signers)
    if unknown or set(val_signers) & set(test_signers):
        raise ValueError(f"Danh sách người ký val/test không hợp lệ: {unknown or 'bị trùng nhau'}")
    val = np.isin(signers, val_signers)
    test = np.isin(signers, test_signers)
    train = ~(val | test)
    return (X[train], y[train]), (X[val], y[val]), (X[test], y[test])
