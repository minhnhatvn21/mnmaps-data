# Huấn luyện mô hình nhận diện biển báo Việt Nam

Mô hình dùng trong "Camera hành trình AI" của MNmaps: CenterNet trên nền MobileNetV3-Large
(torchvision), ảnh vào 512x512, nhận 23 loại biển. Bản hiện tại đạt mAP@0.5 = 0.97 trên tập test.

## Bộ ảnh

Vietnamese Traffic Sign Detection, T. P. Huân và P. P. C. Lĩnh, giấy phép
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Nguồn: https://github.com/ttlenh04/vietnamese-traffic-sign-detection (Zenodo: https://zenodo.org/records/24690273).
Bộ ảnh không chép vào repo này; tải file COCO rồi giải nén:

```
curl -L -o vnts.zip https://github.com/ttlenh04/vietnamese-traffic-sign-detection/releases/download/dataset-v8-coco/vietnamese-traffic-signs-roboflow-v8-coco.zip
# SHA-256: b30ba5650dd3fd40e03a8d7af792782309d8b525f88ac76c99a464501c418849
```

## Các bước

1. Môi trường huấn luyện: Python 3.14 + PyTorch CUDA, `pip install torch torchvision pillow numpy onnx`.
2. Huấn luyện (khoảng 1 giờ trên RTX 4060):
   `python training/train.py <thư mục bộ ảnh> signnet.pt 60`
3. Đo trên tập test: `python training/eval_test.py signnet.pt <thư mục bộ ảnh>`
4. Xuất ONNX: `python training/export.py signnet.pt signnet.onnx`
5. Chuyển TFLite (môi trường Python 3.12 có `tensorflow-cpu onnx2tf onnxsim onnx_graphsurgeon sng4onnx ai_edge_litert`):
   `onnx2tf -i signnet.onnx -o signnet_tf`, dùng file `signnet_tf/signnet_float32.tflite`.
6. Kiểm tra khớp bản gốc: `python training/ref_out.py ...` rồi `python training/check_tflite.py ...`.
7. Phát hành cho app: `python training/publish_model.py signnet_tf/signnet_float32.tflite`, rồi commit và push.

Thứ tự lớp (đầu ra kênh 0..22) phải khớp `signCodes` trong `vehicle_detector.dart` của app.
Thêm loại biển mới thì phải cập nhật cả app.
