"""Đưa mô hình biển báo mới vào repo và tăng phiên bản trong manifest.json.

    python training/publish_model.py <file .tflite>

App MNmaps kiểm tra manifest mỗi ngày; thấy `models.vn_signs.tflite.version` lớn hơn
bản đang có thì tải về (kiểm tra SHA-256) và dùng thay bản trong APK.
Sau đó commit và push repo này.
"""
import hashlib, json, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "manifest.json")
NAME = "vn_signs.tflite"
URL = f"https://raw.githubusercontent.com/minhnhatvn21/mnmaps-data/main/models/{NAME}"

src = sys.argv[1]
dst = os.path.join(ROOT, "models", NAME)
os.makedirs(os.path.dirname(dst), exist_ok=True)
if os.path.abspath(src) != os.path.abspath(dst):
    shutil.copyfile(src, dst)
raw = open(dst, "rb").read()
with open(MANIFEST, encoding="utf-8") as f:
    m = json.load(f)
models = m.setdefault("models", {})
old = models.get(NAME, {})
sha = hashlib.sha256(raw).hexdigest()
if old.get("sha256") == sha:
    print("Mô hình không đổi, giữ nguyên phiên bản", old.get("version"))
    sys.exit(0)
# Lần đầu = phiên bản 1, trùng bản đóng gói trong APK nên app không tải lại.
ver = int(old["version"]) + 1 if old else 1
models[NAME] = {"version": ver, "url": URL, "sha256": sha, "size": len(raw)}
with open(MANIFEST, "w", encoding="utf-8") as f:
    json.dump(m, f, ensure_ascii=False, indent=2)
    f.write("\n")
print("models", NAME, "version", models[NAME]["version"])
