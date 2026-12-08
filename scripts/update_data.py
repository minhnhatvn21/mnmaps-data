"""Làm mới dữ liệu cảnh báo cho MNmaps từ OpenStreetMap (Overpass API).

Chạy:  python scripts/update_data.py
Tạo lại data/osm_road_hazards.json, data/osm_road_rules.json và manifest.json.
Chỉ tăng version trong manifest khi nội dung dữ liệu thực sự thay đổi.

Dữ liệu © OpenStreetMap contributors, giấy phép ODbL.
"""
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MANIFEST = os.path.join(ROOT, "manifest.json")
BASE_URL = os.environ.get(
    "MNMAPS_BASE_URL",
    "https://raw.githubusercontent.com/minhnhatvn21/mnmaps-data/main/data",
)
FILES = ["osm_road_hazards.json", "osm_road_rules.json"]

SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
UA = "MNmaps-data-updater/1.0 (+https://github.com/minhnhatvn21/mnmaps-data)"
TODAY = datetime.date.today().isoformat()


# ------------------------------------------------------------------ Overpass
def overpass(query, timeout=400):
    body = urllib.parse.urlencode({"data": query}).encode()
    last = None
    for attempt in range(3):
        for url in SERVERS:
            try:
                req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    raw = r.read().decode("utf-8")
                data = json.loads(raw)  # lỗi nếu bị cắt cụt
                if "remark" in data and "error" in data["remark"].lower():
                    raise RuntimeError(data["remark"][:200])
                return data
            except Exception as e:  # thử máy chủ khác
                last = e
                print(f"  ! {url.split('/')[2]}: {str(e)[:120]}", flush=True)
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"Overpass thất bại: {last}")


# ------------------------------------------------------------------ Lọc lãnh thổ
def in_vn(lat, lng):
    """Khung bao gần đúng lãnh thổ Việt Nam (bỏ bớt đường nước láng giềng)."""
    if lat > 23.4 or lat < 8.4 or lng > 109.7 or lng < 102.1:
        return False
    if 17.0 < lat < 21.0 and lng < 103.0:
        return False  # Lào
    if 13.0 < lat < 17.0 and lng < 106.0 - (17.0 - lat) * 0.25:
        return False  # Lào / Thái
    if 10.4 < lat < 11.6 and lng < 104.4:
        return False  # Campuchia (trừ Phú Quốc)
    if 11.6 <= lat < 13.0 and lng < 106.4 - (lat - 11.6) * 0.2:
        return False  # Campuchia
    if lat > 21.6 and lng > 106.0 and lat > 22.0 + (lng - 106.0) * 0.12:
        return False  # Trung Quốc
    return True


def parse_speed(raw):
    if not raw:
        return 0
    m = re.match(r"^(\d+)\s*(mph)?", raw.split(";")[0].strip().lower())
    if not m:
        return 0
    v = int(m.group(1))
    if v <= 0 or v > 150:
        return 0
    return round(v * 1.609) if m.group(2) else v


def simplify(pts, tol=3e-5):
    """Douglas-Peucker trên toạ độ độ (tol ~3 m)."""
    if len(pts) < 3:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        ax, ay = pts[a]
        bx, by = pts[b]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        best, idx = 0.0, -1
        for i in range(a + 1, b):
            px, py = pts[i]
            if l2 == 0:
                d = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
                d = (px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2
            if d > best:
                best, idx = d, i
        if idx >= 0 and best > tol * tol:
            keep[idx] = True
            stack.append((a, idx))
            stack.append((idx, b))
    return [p for p, k in zip(pts, keep) if k]


# ------------------------------------------------------------------ Điểm cảnh báo
def build_hazards():
    print("Tải điểm cảnh báo (camera, đường sắt, trạm thu phí)...", flush=True)
    q = """[out:json][timeout:300];
area["ISO3166-1"="VN"][admin_level=2]->.vn;
(
  node["highway"="speed_camera"](area.vn);
  node["railway"="level_crossing"](area.vn);
  node["barrier"="toll_booth"](area.vn);
);
out body;"""
    data = overpass(q)
    rows = []
    for el in data.get("elements", []):
        t = el.get("tags", {})
        if t.get("highway") == "speed_camera":
            typ = 0
        elif t.get("railway") == "level_crossing":
            typ = 1
        elif t.get("barrier") == "toll_booth":
            typ = 2
        else:
            continue
        ms = parse_speed(t.get("maxspeed")) or None
        rows.append([f"osm_{el['id']}", typ, round(el["lat"], 6), round(el["lon"], 6),
                     ms, t.get("name")])
    rows.sort(key=lambda r: int(r[0][4:]))
    print(f"  {len(rows)} điểm", flush=True)
    return {
        "source": "OpenStreetMap contributors (ODbL)",
        "fetched": TODAY,
        "fields": "id,type(0=camera,1=rail,2=toll),lat,lng,maxspeed,name",
        "h": rows,
    }


# ------------------------------------------------------------------ Đoạn đường
WAY_Q = """[out:json][timeout:300];
(
  way["highway"]["maxspeed"]({s},{w},{n},{e});
  way["highway"]["overtaking"="no"]({s},{w},{n},{e});
);
out geom;"""


def fetch_band(s, n, w=102.0, e=110.0, depth=0):
    try:
        return overpass(WAY_Q.format(s=s, w=w, n=n, e=e)).get("elements", [])
    except Exception:
        if depth >= 2:
            raise
        # chia đôi theo kinh độ rồi thử lại
        mid = round((w + e) / 2, 2)
        print(f"  chia nhỏ {s}-{n} / {w}-{e}", flush=True)
        return fetch_band(s, n, w, mid, depth + 1) + fetch_band(s, n, mid, e, depth + 1)


def build_rules():
    seen, ways = set(), []
    for s in range(8, 24):
        print(f"Tải đoạn đường vĩ độ {s}-{s + 1}...", flush=True)
        for el in fetch_band(s, s + 1):
            if el.get("type") != "way" or el["id"] in seen:
                continue
            geom = el.get("geometry") or []
            if len(geom) < 2:
                continue
            tags = el.get("tags", {})
            ms = parse_speed(tags.get("maxspeed"))
            no_ov = 1 if tags.get("overtaking") == "no" else 0
            if not ms and not no_ov:
                continue
            mid = geom[len(geom) // 2]
            if not in_vn(mid["lat"], mid["lon"]):
                continue
            seen.add(el["id"])
            row, pla, plo = [ms, no_ov], 0, 0
            for lat, lng in simplify([(g["lat"], g["lon"]) for g in geom]):
                ila, ilo = round(lat * 1e5), round(lng * 1e5)
                row += [ila - pla, ilo - plo]
                pla, plo = ila, ilo
            ways.append(row)
        time.sleep(5)
    print(f"  {len(ways)} đoạn, {sum(1 for w in ways if w[1])} cấm vượt", flush=True)
    return {
        "source": "OpenStreetMap contributors (ODbL)",
        "fetched": TODAY,
        "fields": "maxspeed(0=khong ro), cam_vuot(0/1), lat0*1e5, lng0*1e5, dlat, dlng, ...",
        "w": ways,
    }


# ------------------------------------------------------------------ Ghi & manifest
def payload(doc, key):
    """Phần nội dung để so sánh (bỏ ngày tải)."""
    return json.dumps(doc[key], ensure_ascii=False, separators=(",", ":"))


def old_doc(name):
    try:
        with open(os.path.join(DATA, name), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def check_size(name, new_n, old):
    """Chặn bản cập nhật hỏng: không chấp nhận mất quá 20% dữ liệu."""
    if old is None:
        return
    key = "h" if "h" in old else "w"
    old_n = len(old[key])
    if old_n and new_n < old_n * 0.8:
        sys.exit(f"{name}: chỉ còn {new_n}/{old_n} phần tử, nghi lỗi tải - dừng.")


def main():
    os.makedirs(DATA, exist_ok=True)
    docs = {"osm_road_hazards.json": (build_hazards(), "h"),
            "osm_road_rules.json": (build_rules(), "w")}

    changed = False
    for name, (doc, key) in docs.items():
        old = old_doc(name)
        check_size(name, len(doc[key]), old)
        if old is not None and payload(old, key) == payload(doc, key):
            print(f"{name}: không đổi")
            continue
        changed = True
        with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        print(f"{name}: đã cập nhật")

    if not changed and os.path.exists(MANIFEST):
        print("Dữ liệu không đổi, giữ nguyên manifest.")
        return
    write_manifest()


def write_manifest(version=None):
    prev = 0
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            prev = int(json.load(f).get("version", 0))
    files = {}
    for name in FILES:
        with open(os.path.join(DATA, name), "rb") as f:
            raw = f.read()
        files[name] = {"url": f"{BASE_URL}/{name}",
                       "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
    m = {"version": version or prev + 1, "date": TODAY, "files": files}
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"manifest version {m['version']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--manifest-only":
        write_manifest()
    else:
        main()
