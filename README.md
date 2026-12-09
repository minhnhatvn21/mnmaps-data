# Dữ liệu cảnh báo cho MNmaps

App MNmaps đọc `manifest.json` ở đây để tự tải bản dữ liệu mới:

- `data/osm_road_hazards.json`: camera tốc độ, giao cắt đường sắt, trạm thu phí.
- `data/osm_road_hazards.json` (khoá `h2`): cửa hầm và trạm dừng nghỉ.
- `data/osm_road_rules.json`: đoạn đường có biển giới hạn tốc độ và cấm vượt; khoá `x` có tốc độ tối thiểu, theo làn, theo loại xe, theo giờ; khoá `r` là các ô khu dân cư (ước lượng từ landuse=residential).

Tác vụ GitHub Actions `update-data.yml` chạy mỗi sáng thứ Hai (03:00 giờ Việt Nam),
tải lại dữ liệu từ OpenStreetMap, và chỉ tăng `version` khi dữ liệu thực sự thay đổi.
Có thể chạy tay trong tab **Actions → Cập nhật dữ liệu cảnh báo → Run workflow**.

Chạy trên máy: `python scripts/update_data.py`

## Giấy phép

Dữ liệu © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
cấp phép theo [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Muốn bổ sung camera hay biển báo còn thiếu, hãy sửa trực tiếp trên openstreetmap.org;
bản cập nhật tuần sau sẽ tự đưa vào app.

## Mô hình AI cho camera hành trình

- `models/vn_signs.tflite`: nhận diện 23 loại biển báo Việt Nam. App tự tải bản mới khi `models.vn_signs.tflite.version` trong manifest tăng.
- Cách huấn luyện lại và phát hành: xem [training/README.md](training/README.md).
- Mô hình huấn luyện trên bộ ảnh Vietnamese Traffic Sign Detection của T. P. Huân và P. P. C. Lĩnh (CC BY 4.0).
