# VSL Project — Ký hiệu ⇄ Giọng nói (bản mở rộng, hướng tới sản phẩm hoàn chỉnh)

Đây là bản nâng cấp từ demo 6 từ ban đầu, hướng tới vocab lớn hơn nhiều
(hàng chục → hàng trăm từ) và độ chính xác tốt hơn, vẫn chạy local bằng script
(không cần web/app riêng).

## Demo 40 từ: hỏi thăm và khám bệnh

Vocab trong `configs/vocab.json` lấy từ [ViSign-V1](https://zenodo.org/records/23457803)
(CC BY 4.0, PTIT — ghi nguồn khi trình bày). Danh sách cũ ở `configs/vocab_cu.json`.

```bash
source .venv/bin/activate
python scripts/download_visign.py            # video chính diện (3,7 GB)
python scripts/prepare_visign.py             # đưa video 40 từ vào data/raw/
python scripts/extract_keypoints.py --workers 6 --skip-existing
python scripts/train.py --test-signers S005,S008,S012   # đo trên người chưa thấy
python scripts/evaluate.py
python scripts/train.py --all                           # bản cho demo
python web/server.py                                    # web: http://localhost:8000
python scripts/infer_live.py                 # chiều 1: SPACE bắt đầu / dừng ghi
python scripts/chieu2_voice_to_sign.py --text "đau"   # chiều 2
```

Kịch bản demo: "xin chào" → "tôi" "đau" "bụng" → "sốt" "chóng mặt" → "bác sĩ" / "thuốc" /
"bệnh viện" → "cảm ơn" "tạm biệt". Hệ thống nhận từng từ một, chưa nhận câu.

## Những gì đã thay đổi so với bản demo

| Thành phần | Demo cũ (6 từ) | Bản này |
|---|---|---|
| Vocab | hard-code trong code | `configs/vocab.json` — thêm từ chỉ cần sửa 1 file |
| Feature | toạ độ thô từ MediaPipe | **chuẩn hoá** theo tâm vai + độ rộng vai (bất biến vị trí/khoảng cách/vóc dáng) |
| Model | GRU 1 chiều, lấy frame cuối | **Bidirectional GRU + attention pooling** |
| Train | train/val đơn giản | stratified split train/val/test, **class weighting**, LR scheduler, early stopping |
| Đánh giá | không có | `evaluate.py`: classification report, confusion matrix, top cặp từ hay nhầm |
| Suy luận | luôn phát âm thanh | có **ngưỡng tin cậy**, báo "không chắc chắn" + top-3 thay vì đoán liều |

## Quy trình làm việc (end-to-end)

```
1. Sửa configs/vocab.json — thêm các từ muốn hỗ trợ
2. models/download_models.sh        (chạy trên máy bạn, cần mạng thật)
3. Quay/thu thập video cho data/raw/<từ>/*.mp4
      - Mỗi từ nên có >= 20 mẫu (vocab.json có ghi min_samples_per_class_recommended)
      - Nếu quay nhiều người cùng lúc, nhiều lần quay rồi gom lại:
        dùng organize_uploads.py để tự sắp xếp theo tên file
4. python extract_keypoints.py       -> sinh data/processed/<từ>/*.npy
5. python train.py                   -> models/vsl_gru.pt
6. python evaluate.py                -> xem model yếu ở từ nào, cặp nào hay nhầm
7. python infer_live.py              (Chiều 1: ký hiệu -> giọng nói)
   python chieu2_voice_to_sign.py    (Chiều 2: giọng nói -> ký hiệu, không cần train)
```

## Nguồn dữ liệu để mở rộng vocab

Tự quay 1 người (như demo cũ) **không scale được** lên hàng trăm từ — vừa tốn
công, vừa khiến model chỉ học được dáng ký hiệu của đúng 1 người (dễ fail khi
người khác dùng thử). Vài hướng thực tế:

1. **QIPEDC (qipedc.moet.gov.vn)** — từ điển ký hiệu chính thức của Bộ GD&ĐT,
   công bố ~4.000 từ kèm video minh hoạ, đây là ký hiệu đã chuẩn hoá quốc gia.
   Có `scripts/scrape_qipedc_template.py` làm sẵn khung — **nhưng đây chỉ là
   template**, cần bạn tự khảo sát cấu trúc trang bằng DevTools trên máy mình
   (sandbox này bị chặn mạng tới trang đó nên không tự viết chính xác được) rồi
   điền nốt logic. Đọc kỹ docstring đầu file để biết các bước.
   - Nhược điểm: thường chỉ có 1 người mẫu quay cho mỗi từ -> vẫn là dữ liệu
     "ít người", cần augmentation mạnh (`augment.py`) để tránh overfit vào
     đúng 1 phong cách ký hiệu.
2. **Tự quay nhiều người** (khuyến nghị kết hợp với QIPEDC): rủ thêm vài người
   trong nhóm/bạn bè, mỗi người quay vài lần mỗi từ, ở góc máy/khoảng cách khác
   nhau — chuẩn hoá trong `mp_extractor.py` sẽ giúp các biến thể này không làm
   hỏng model, ngược lại giúp model tổng quát hoá tốt hơn.
3. Tài liệu tham khảo (không có dữ liệu công khai sẵn dùng được ngay, nhưng có
   thể liên hệ nhóm nghiên cứu nếu cần): nghiên cứu Đại học Cần Thơ xây dựng
   từ điển 2.558 từ dựa trên mã HamNoSys (dùng cho avatar 3D, không phải video
   người thật); một nghiên cứu khác ghi nhận bộ dữ liệu 98 từ/4.709 video quay
   bởi 18 học sinh Trường Khuyết tật Lâm Đồng (MoViNet-A2) — đây là ví dụ cho
   thấy quy mô dữ liệu cần có nếu muốn độ chính xác cao ở vài chục từ.

## Kỳ vọng thực tế khi tăng số lớp

Tăng từ 6 lên hàng chục/hàng trăm từ **không chỉ là vấn đề code** — đây là lúc
lượng dữ liệu/lớp quyết định chất lượng nhiều hơn cả kiến trúc model:

- 6 từ, ~20-30 mẫu/từ, 1 người quay → có thể đạt độ chính xác cao (gần như
  thuộc lòng dáng người đó).
- 50-100 từ với CÙNG mức 20-30 mẫu/từ, nhiều người quay khác nhau → độ chính
  xác sẽ thấp hơn đáng kể, và các cặp từ có cử chỉ gần giống nhau sẽ bị nhầm
  nhiều hơn (dùng `evaluate.py` để biết chính xác cặp nào).
- Chiến lược khuyến nghị: **mở rộng dần, không nhảy thẳng lên hàng trăm từ**.
  Thêm 10-20 từ mỗi đợt, chạy `evaluate.py`, xem cặp nào hay nhầm → quay thêm
  dữ liệu có chủ đích cho đúng những từ/cặp đó, rồi mới mở rộng tiếp.

## Chiều 2 không cần train lại khi thêm từ

Vì Chiều 2 (giọng nói → ký hiệu) chỉ là tra cứu + phát video mẫu, thêm từ mới
vào `vocab.json` + có 1 video mẫu trong `data/raw/<từ>/` là dùng được ngay,
không phụ thuộc vào tiến độ train model Chiều 1.
