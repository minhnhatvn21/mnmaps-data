"""Làm mới dữ liệu cảnh báo cho MNmaps từ OpenStreetMap (Overpass API).

Chạy:  python scripts/update_data.py
Tạo lại data/osm_road_hazards.json, data/osm_road_rules.json và manifest.json.
Chỉ tăng version trong manifest khi nội dung dữ liệu thực sự thay đổi.

Dữ liệu © OpenStreetMap contributors, giấy phép ODbL.
"""
import datetime
import hashlib
import json
import math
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
    "https://overpass.kumi.systems/api/interpreter",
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
    if 10.95 < lat < 11.6 and lng < 105.8:
        return False  # Campuchia (Phnom Penh, Takeo...), biên giới Tây Ninh ~105.8-106
    if 10.4 < lat <= 10.95 and lng < 104.45 + (lat - 10.4) * 1.55:
        return False  # Campuchia (Kampot...), biên giới An Giang/Kiên Giang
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


# ------------------------------------------------------------------ Bộ đệm (chạy lại không phải tải lại)
CACHE = os.environ.get("MNMAPS_CACHE")


def cached(key, fn):
    """Lưu kết quả Overpass theo khoá khi đặt MNMAPS_CACHE (tiện khi máy chủ chập chờn)."""
    if not CACHE:
        return fn()
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, key + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    data = fn()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def bands(step):
    s = 8.0
    while s < 23.5:
        yield round(s, 2), round(min(s + step, 23.5), 2)
        s += step


def fetch_split(query, s, n, w=102.0, e=110.0, depth=0):
    """Tải một dải; nếu máy chủ quá tải thì chia đôi theo kinh độ."""
    key = f"{query[1]}_{s}_{n}_{w}_{e}"
    mid = round((w + e) / 2, 3)
    if CACHE and not os.path.exists(os.path.join(CACHE, key + ".json")) and os.path.exists(
            os.path.join(CACHE, f"{query[1]}_{s}_{n}_{w}_{mid}.json")):
        # Lần trước dải này đã phải chia nhỏ: dùng luôn các phần đã lưu.
        return (fetch_split(query, s, n, w, mid, depth + 1)
                + fetch_split(query, s, n, mid, e, depth + 1))
    try:
        return cached(key, lambda: overpass(query[0].format(s=s, w=w, n=n, e=e))).get("elements", [])
    except Exception:
        if depth >= 3:
            raise
        mid = round((w + e) / 2, 3)
        print(f"  chia nhỏ {s}-{n} / {w}-{e}", flush=True)
        return (fetch_split(query, s, n, w, mid, depth + 1)
                + fetch_split(query, s, n, mid, e, depth + 1))


def dist_m(a_lat, a_lng, b_lat, b_lng):
    kx = 111320 * math.cos(math.radians((a_lat + b_lat) / 2))
    return math.hypot((a_lng - b_lng) * kx, (a_lat - b_lat) * 110540)


# ------------------------------------------------------------------ Điểm cảnh báo
NODE_Q = ("""[out:json][timeout:300];
(
  node["highway"="speed_camera"]({s},{w},{n},{e});
  node["railway"="level_crossing"]({s},{w},{n},{e});
  node["barrier"="toll_booth"]({s},{w},{n},{e});
);
out body;""", "nodes")

TUNNEL_Q = ("""[out:json][timeout:300];
way["highway"~"^(motorway|trunk|primary|secondary|tertiary|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|unclassified|residential)$"]["tunnel"="yes"]({s},{w},{n},{e});
out tags geom;""", "tunnels")

SIGNAL_Q = ("""[out:json][timeout:300];
node["highway"="traffic_signals"]({s},{w},{n},{e});
out skel;""", "signals")


def build_signals():
    """Đèn tín hiệu giao thông: danh sách phẳng [lat0, lng0, dlat, dlng, ...]
    theo đơn vị 1e-5 độ, sắp theo vĩ độ rồi cộng dồn để file nhỏ."""
    print("Tải đèn tín hiệu giao thông...", flush=True)
    pts = set()
    for s, n in bands(4):
        for el in fetch_split(SIGNAL_Q, s, n):
            if "lat" in el and in_vn(el["lat"], el["lon"]):
                pts.add((round(el["lat"] * 1e5), round(el["lon"] * 1e5)))
    out, py, px = [], 0, 0
    for y, x in sorted(pts):
        out += [y - py, x - px]
        py, px = y, x
    print(f"  {len(pts)} đèn tín hiệu", flush=True)
    return out


REST_Q = ("""[out:json][timeout:300];
nwr["highway"~"^(rest_area|services)$"]({s},{w},{n},{e});
out tags center;""", "rest")


def build_tunnels():
    """Cửa hầm: điểm đầu của đoạn hầm theo chiều xe chạy (đường 2 chiều lấy cả 2 đầu).
    Bỏ các điểm nối giữa hai đoạn hầm liền nhau (không phải cửa hầm thật)."""
    ways = {}
    for s, n in bands(4):
        for el in fetch_split(TUNNEL_Q, s, n):
            if el.get("type") == "way" and len(el.get("geometry") or []) >= 2:
                ways[el["id"]] = el
    ends = []  # (lat, lng, way_id)
    for el in ways.values():
        g = el["geometry"]
        ends.append((g[0]["lat"], g[0]["lon"], el["id"]))
        ends.append((g[-1]["lat"], g[-1]["lon"], el["id"]))
    grid = {}
    for p in ends:
        grid.setdefault((round(p[0] * 500), round(p[1] * 500)), []).append(p)

    def is_joint(lat, lng, wid):
        k = (round(lat * 500), round(lng * 500))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for q in grid.get((k[0] + dy, k[1] + dx), []):
                    if q[2] != wid and dist_m(lat, lng, q[0], q[1]) < 15:
                        return True
        return False

    rows = []
    for el in ways.values():
        g, t = el["geometry"], el.get("tags", {})
        length = sum(dist_m(g[i]["lat"], g[i]["lon"], g[i + 1]["lat"], g[i + 1]["lon"])
                     for i in range(len(g) - 1))
        if length < 50 or not in_vn(g[0]["lat"], g[0]["lon"]):
            continue
        oneway = t.get("oneway") in ("yes", "1", "-1") or t.get("highway", "").startswith("motorway")
        name = t.get("tunnel:name")
        if not name and "hầm" in (t.get("name") or "").lower():
            name = t.get("name")  # tên đường chỉ dùng khi chính nó là tên hầm
        cand = []
        if t.get("oneway") == "-1":
            cand.append(("a", g[-1]))
        else:
            cand.append(("a", g[0]))
            if not oneway:
                cand.append(("b", g[-1]))
        for suffix, p in cand:
            if is_joint(p["lat"], p["lon"], el["id"]):
                continue
            rows.append([f"osm_t{el['id']}#{suffix}", 3, round(p["lat"], 6), round(p["lon"], 6),
                         round(length), name])
    return rows


def build_rest():
    seen, rows = set(), []
    for s, n in bands(8):
        for el in fetch_split(REST_Q, s, n):
            c = el.get("center") or ({"lat": el.get("lat"), "lon": el.get("lon")} if "lat" in el else None)
            key = (el["type"], el["id"])
            if not c or key in seen or not in_vn(c["lat"], c["lon"]):
                continue
            seen.add(key)
            t = el.get("tags", {})
            rows.append([f"osm_r{el['type'][0]}{el['id']}", 4, round(c["lat"], 6), round(c["lon"], 6),
                         None, t.get("name")])
    return rows


def build_hazards():
    print("Tải điểm cảnh báo (camera, đường sắt, trạm thu phí)...", flush=True)
    rows, seen = [], set()
    for s, n in bands(4):
        for el in fetch_split(NODE_Q, s, n):
            if el["id"] in seen or not in_vn(el["lat"], el["lon"]):
                continue
            t = el.get("tags", {})
            if t.get("highway") == "speed_camera":
                typ = 0
            elif t.get("railway") == "level_crossing":
                typ = 1
            elif t.get("barrier") == "toll_booth":
                typ = 2
            else:
                continue
            seen.add(el["id"])
            ms = parse_speed(t.get("maxspeed")) or None
            rows.append([f"osm_{el['id']}", typ, round(el["lat"], 6), round(el["lon"], 6),
                         ms, t.get("name")])
    rows.sort(key=lambda r: int(r[0][4:]))
    print(f"  {len(rows)} điểm", flush=True)
    print("Tải hầm và trạm dừng nghỉ...", flush=True)
    extra = build_tunnels() + build_rest()
    print(f"  {sum(1 for r in extra if r[1] == 3)} cửa hầm, "
          f"{sum(1 for r in extra if r[1] == 4)} trạm dừng nghỉ", flush=True)
    return {
        "source": "OpenStreetMap contributors (ODbL)",
        "fetched": TODAY,
        "fields": "id,type(0=camera,1=rail,2=toll),lat,lng,maxspeed,name",
        "h": rows,
        # Loại mới để riêng: bản app cũ chỉ đọc "h" nên không bị lỗi.
        "fields2": "id,type(3=cua_ham,4=tram_dung_nghi),lat,lng,chieu_dai_ham_m,name",
        "h2": extra,
        # Đèn tín hiệu: chỉ để hiển thị, [lat0,lng0,dlat,dlng,...] đơn vị 1e-5 độ.
        "sig": build_signals(),
    }


# ------------------------------------------------------------------ Đoạn đường
WAY_Q = ("""[out:json][timeout:300];
(
  way["highway"]["maxspeed"]({s},{w},{n},{e});
  way["highway"]["overtaking"="no"]({s},{w},{n},{e});
);
out geom;""", "ways")

RES_Q = ("""[out:json][timeout:300];
(
  way["landuse"="residential"]({s},{w},{n},{e});
  relation["landuse"="residential"]({s},{w},{n},{e});
);
out bb;""", "residential")

RES_CELL = 0.005  # ~550 m

# Trung tâm phường/thị trấn: nhiều khu phố đông dân không vẽ vùng landuse=residential,
# nên đánh dấu thêm một vòng tròn quanh điểm địa danh (bán kính theo cấp).
PLACE_Q = ("""[out:json][timeout:300];
node["place"~"^(city|town|suburb|quarter|neighbourhood)$"]({s},{w},{n},{e});
out body;""", "places")
PLACE_RADIUS_M = {"city": 2500, "town": 1500, "suburb": 900, "quarter": 600, "neighbourhood": 350}
TIME_RE = re.compile(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})")


def speed_list(raw):
    if not raw:
        return None
    out = [parse_speed(x) for x in raw.split("|")]
    return out if any(out) else None


def conditional(raw):
    """'40 @ (05:00-07:00,16:00-20:00)' -> [[40,300,420],[40,960,1200]] (chỉ điều kiện giờ)."""
    out = []
    for part in (raw or "").split(";"):
        if "@" not in part:
            continue
        sp, cond = part.split("@", 1)
        v = parse_speed(sp.strip())
        if not v:
            continue
        for m in TIME_RE.finditer(cond):
            a = int(m.group(1)) * 60 + int(m.group(2))
            b = int(m.group(3)) * 60 + int(m.group(4))
            out.append([v, a, b])
    return out or None


def way_extras(tags):
    x = {}
    for key, name in (("minspeed", "mn"), ("maxspeed:motorcycle", "mc"), ("maxspeed:motorcar", "car")):
        v = parse_speed(tags.get(key))
        if v:
            x[name] = v
    for key, name in (("maxspeed:lanes", "ln"), ("minspeed:lanes", "mnl")):
        v = speed_list(tags.get(key))
        if v:
            x[name] = v
    cd = conditional(tags.get("maxspeed:conditional"))
    if cd:
        x["cd"] = cd
    return x


def build_residential():
    print("Tải khu dân cư...", flush=True)
    cells = set()
    for s, n in bands(0.5):
        for el in fetch_split(RES_Q, s, n):
            b = el.get("bounds")
            if not b:
                continue
            h, w = b["maxlat"] - b["minlat"], b["maxlon"] - b["minlon"]
            if h > 0.08 or w > 0.08:
                continue  # vùng quá lớn (cả xã/huyện) -> bỏ, tránh đánh dấu tràn lan
            clat, clng = (b["minlat"] + b["maxlat"]) / 2, (b["minlon"] + b["maxlon"]) / 2
            if not in_vn(clat, clng):
                continue
            y0, y1 = math.floor(b["minlat"] / RES_CELL), math.floor(b["maxlat"] / RES_CELL)
            x0, x1 = math.floor(b["minlon"] / RES_CELL), math.floor(b["maxlon"] / RES_CELL)
            cells.add((math.floor(clat / RES_CELL), math.floor(clng / RES_CELL)))
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    cy, cx = (y + 0.5) * RES_CELL, (x + 0.5) * RES_CELL
                    if b["minlat"] <= cy <= b["maxlat"] and b["minlon"] <= cx <= b["maxlon"]:
                        cells.add((y, x))
        time.sleep(2)
    for s, n in bands(4):
        for el in fetch_split(PLACE_Q, s, n):
            r = PLACE_RADIUS_M.get(el.get("tags", {}).get("place"))
            if not r or not in_vn(el["lat"], el["lon"]):
                continue
            dy = r / 110540
            dx = r / (111320 * math.cos(math.radians(el["lat"])))
            for y in range(math.floor((el["lat"] - dy) / RES_CELL), math.floor((el["lat"] + dy) / RES_CELL) + 1):
                for x in range(math.floor((el["lon"] - dx) / RES_CELL), math.floor((el["lon"] + dx) / RES_CELL) + 1):
                    cy, cx = (y + 0.5) * RES_CELL, (x + 0.5) * RES_CELL
                    if dist_m(el["lat"], el["lon"], cy, cx) <= r:
                        cells.add((y, x))
    keys = sorted(y * 100000 + x for y, x in cells)
    delta, prev = [], 0
    for k in keys:
        delta.append(k - prev)
        prev = k
    print(f"  {len(keys)} ô khu dân cư", flush=True)
    return delta


def build_rules():
    seen, ways, extras = set(), [], {}
    for s, n in bands(1):
        print(f"Tải đoạn đường vĩ độ {s}-{n}...", flush=True)
        for el in fetch_split(WAY_Q, s, n):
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
            x = way_extras(tags)
            if x:
                extras[str(len(ways))] = x
            ways.append(row)
        time.sleep(3)
    print(f"  {len(ways)} đoạn, {sum(1 for w in ways if w[1])} cấm vượt, "
          f"{len(extras)} đoạn có thêm thông tin làn/tối thiểu/theo giờ", flush=True)
    return {
        "source": "OpenStreetMap contributors (ODbL)",
        "fetched": TODAY,
        "fields": "maxspeed(0=khong ro), cam_vuot(0/1), lat0*1e5, lng0*1e5, dlat, dlng, ...",
        "w": ways,
        # Thêm (bản app cũ bỏ qua): theo chỉ số đoạn trong "w".
        # mn=tốc độ tối thiểu, ln/mnl=tối đa/tối thiểu theo làn, mc=xe máy, car=ô tô,
        # cd=[[tốc_độ, phút_bắt_đầu, phút_kết_thúc], ...]
        "x": extras,
        # Ô khu dân cư 0.005 độ: khoá = y*100000+x, sắp xếp tăng, lưu hiệu số.
        "r": build_residential(),
    }


# ------------------------------------------------------------------ Ghi & manifest
def payload(doc, key=None):
    """Nội dung để so sánh (bỏ ngày tải)."""
    return json.dumps({k: v for k, v in doc.items() if k != "fetched"},
                      ensure_ascii=False, separators=(",", ":"), sort_keys=True)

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
    prev, old = 0, {}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            old = json.load(f)
            prev = int(old.get("version", 0))
    files = {}
    for name in FILES:
        with open(os.path.join(DATA, name), "rb") as f:
            raw = f.read()
        files[name] = {"url": f"{BASE_URL}/{name}",
                       "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
    m = {"version": version or prev + 1, "date": TODAY, "files": files}
    if "models" in old:  # mô hình AI do training/publish_model.py quản lý, giữ nguyên
        m["models"] = old["models"]
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"manifest version {m['version']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--manifest-only":
        write_manifest()
    else:
        main()
