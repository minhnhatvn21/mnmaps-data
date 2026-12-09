import json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from signnet import SignNet, SIZE, STRIDE, GRID, NC

DATA = sys.argv[1]
OUT = sys.argv[2]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 80


def load(split):
    d = json.load(open(os.path.join(DATA, split, '_annotations.coco.json'), encoding='utf-8'))
    by = {im['id']: (os.path.join(DATA, split, im['file_name']), []) for im in d['images']}
    for a in d['annotations']:
        if a['category_id'] >= 1:
            by[a['image_id']][1].append((*a['bbox'], a['category_id'] - 1))
    return list(by.values())


class DS(Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        im = Image.open(path).convert('RGB')
        W, H = im.size
        b = np.array([[x, y, x + w, y + h, c] for x, y, w, h, c in boxes], np.float32).reshape(-1, 5)
        if self.train:
            s = random.uniform(0.55, 1.35)  # <1: phóng to vùng cắt, >1: thu nhỏ (biển xa)
            cw, ch = W * s, H * s * random.uniform(0.85, 1.15)
            x0 = random.uniform(min(0, W - cw), max(0, W - cw))
            y0 = random.uniform(min(0, H - ch), max(0, H - ch))
            im = im.transform((SIZE, SIZE), Image.EXTENT, (x0, y0, x0 + cw, y0 + ch),
                              Image.BILINEAR, fillcolor=(114, 114, 114))
            b[:, [0, 2]] = (b[:, [0, 2]] - x0) * SIZE / cw
            b[:, [1, 3]] = (b[:, [1, 3]] - y0) * SIZE / ch
            im = ImageEnhance.Brightness(im).enhance(random.uniform(0.5, 1.4))
            im = ImageEnhance.Contrast(im).enhance(random.uniform(0.6, 1.4))
            im = ImageEnhance.Color(im).enhance(random.uniform(0.6, 1.4))
            if random.random() < 0.25:
                im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
        else:
            im = im.resize((SIZE, SIZE), Image.BILINEAR)
            b[:, :4] *= SIZE / W
        x = torch.from_numpy(np.asarray(im, np.float32).copy()).permute(2, 0, 1)
        # clip và bỏ biển bị cắt mất phần lớn
        keep = []
        for x1, y1, x2, y2, c in b:
            a0 = (x2 - x1) * (y2 - y1)
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, SIZE), min(y2, SIZE)
            if cx2 - cx1 > 2 and cy2 - cy1 > 2 and (cx2 - cx1) * (cy2 - cy1) > 0.6 * a0:
                keep.append((cx1, cy1, cx2, cy2, c))
        return x, self.target(keep), torch.tensor(keep, dtype=torch.float32).reshape(-1, 5)

    @staticmethod
    def target(boxes):
        hm = np.zeros((NC, GRID, GRID), np.float32)
        reg = np.zeros((4, GRID, GRID), np.float32)
        mask = np.zeros((GRID, GRID), np.float32)
        ys, xs = np.mgrid[0:GRID, 0:GRID]
        for x1, y1, x2, y2, c in boxes:
            w, h = (x2 - x1) / STRIDE, (y2 - y1) / STRIDE
            cx, cy = (x1 + x2) / 2 / STRIDE, (y1 + y2) / 2 / STRIDE
            ix, iy = min(int(cx), GRID - 1), min(int(cy), GRID - 1)
            sig = max(0.6, min(w, h) / 3)
            g = np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sig * sig))
            hm[int(c)] = np.maximum(hm[int(c)], g)
            reg[:, iy, ix] = (math.log(max(w, 0.1)), math.log(max(h, 0.1)), cx - ix, cy - iy)
            mask[iy, ix] = 1
        return torch.from_numpy(hm), torch.from_numpy(reg), torch.from_numpy(mask)


def collate(batch):
    xs, ts, bs = zip(*batch)
    return (torch.stack(xs), tuple(torch.stack(t) for t in zip(*ts)), list(bs))


def focal(pred, gt):
    pred = pred.clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pl = torch.log(pred) * (1 - pred) ** 2 * pos
    nl = torch.log(1 - pred) * pred ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum()
    return -(pl.sum() + nl.sum()) / n.clamp(min=1)


def decode(out, thr=0.3, k=50):
    hm = out[:, :NC]
    peak = F.max_pool2d(hm, 3, 1, 1)
    hm = hm * (peak == hm).float()
    N = hm.shape[0]
    sc, idx = hm.view(N, -1).topk(k)
    res = []
    for n in range(N):
        r = []
        for s, i in zip(sc[n].tolist(), idx[n].tolist()):
            if s < thr:
                break
            c, p = divmod(i, GRID * GRID)
            iy, ix = divmod(p, GRID)
            lw, lh, ox, oy = out[n, NC:, iy, ix].tolist()
            cx, cy = (ix + ox) * STRIDE, (iy + oy) * STRIDE
            w, h = math.exp(lw) * STRIDE, math.exp(lh) * STRIDE
            r.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, c, s))
        res.append(r)
    return res


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def evaluate(model, dl, dev):
    model.eval()
    dets = [[] for _ in range(NC)]
    gts = [0] * NC
    gtl = []
    with torch.no_grad():
        for x, _, bs in dl:
            out = model(x.to(dev)).float().cpu()
            for r, b in zip(decode(out, thr=0.05), bs):
                g = [list(v) for v in b.tolist()]
                for v in g:
                    gts[int(v[4])] += 1
                used = [False] * len(g)
                for d in sorted(r, key=lambda d: -d[5]):
                    best, bj = 0.5, -1
                    for j, v in enumerate(g):
                        if not used[j] and int(v[4]) == d[4]:
                            o = iou(d, v)
                            if o >= best:
                                best, bj = o, j
                    if bj >= 0:
                        used[bj] = True
                    dets[d[4]].append((d[5], bj >= 0))
    aps = []
    for c in range(NC):
        if gts[c] == 0:
            continue
        ds = sorted(dets[c], key=lambda t: -t[0])
        tp = np.cumsum([t[1] for t in ds]) if ds else np.zeros(0)
        fp = np.cumsum([not t[1] for t in ds]) if ds else np.zeros(0)
        rec = tp / gts[c] if len(ds) else np.zeros(1)
        prec = tp / np.maximum(tp + fp, 1) if len(ds) else np.zeros(1)
        ap = 0
        for t in np.linspace(0, 1, 11):
            p = prec[rec >= t]
            ap += (p.max() if p.size else 0) / 11
        aps.append(ap)
    model.train()
    return float(np.mean(aps)), aps


def main():
    dev = 'cuda'
    torch.backends.cudnn.benchmark = True
    tr = DataLoader(DS(load('train'), True), 16, shuffle=True, num_workers=4,
                    collate_fn=collate, persistent_workers=True, drop_last=True)
    va = DataLoader(DS(load('valid'), False), 16, num_workers=0, collate_fn=collate)
    model = SignNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1.5e-3, weight_decay=1e-4)
    steps = EPOCHS * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    best = -1
    for ep in range(EPOCHS):
        t0, tot = time.time(), 0
        for x, (hm, reg, mask), _ in tr:
            x, hm, reg, mask = x.to(dev), hm.to(dev), reg.to(dev), mask.to(dev)
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(x)
            out = out.float()
            m = mask.unsqueeze(1)
            n = mask.sum().clamp(min=1)
            l_hm = focal(out[:, :NC], hm)
            l_wh = (F.l1_loss(out[:, NC:NC + 2], reg[:, :2], reduction='none') * m).sum() / n
            l_off = (F.l1_loss(out[:, NC + 2:], reg[:, 2:], reduction='none') * m).sum() / n
            loss = l_hm + 0.5 * l_wh + l_off
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        msg = f'ep {ep + 1}/{EPOCHS} loss {tot / len(tr):.3f} {time.time() - t0:.0f}s'
        if (ep + 1) % 5 == 0 or ep == 1 or ep + 1 == EPOCHS:
            mp, _ = evaluate(model, va, dev)
            msg += f' mAP50 {mp:.3f}'
            if mp > best:
                best = mp
                torch.save(model.state_dict(), OUT)
                msg += ' *'
        print(msg, flush=True)
    print('best', best)


if __name__ == '__main__':
    main()
