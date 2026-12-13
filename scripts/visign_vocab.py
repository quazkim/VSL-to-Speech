"""Ghép từ trong configs/vocab.json với tên thư mục của ViSign-V1."""
import json
import pathlib
import unicodedata


def normalize(name: str) -> str:
    return " ".join(unicodedata.normalize("NFC", name).lower().replace("_", " ").split())


def load_folder_map(vocab_path: str = "configs/vocab.json") -> dict:
    """{từ trong vocab: khoá so khớp với tên thư mục ViSign}."""
    cfg = json.loads(pathlib.Path(vocab_path).read_text(encoding="utf-8"))
    alias = cfg.get("visign_folders", {})
    return {w: normalize(alias.get(w, w)) for w in cfg["words"]}
