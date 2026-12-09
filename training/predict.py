import os, sys, numpy as np, torch
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from signnet import SignNet, SIZE, CLASSES
_a = sys.argv; sys.argv = ['x', '', '', '1']
from train import decode
sys.argv = _a

m = SignNet(pretrained=False)
m.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
m.eval()
im = Image.open(sys.argv[2]).convert('RGB')
W, H = im.size
x = np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), np.float32)
with torch.no_grad():
    out = m(torch.from_numpy(x).permute(2, 0, 1)[None])
dets = decode(out, thr=float(sys.argv[4]) if len(sys.argv) > 4 else 0.3)[0]
d = ImageDraw.Draw(im)
for x1, y1, x2, y2, c, s in dets:
    sx, sy = W / SIZE, H / SIZE
    print(CLASSES[c], round(s, 2), [round(v) for v in (x1 * sx, y1 * sy, x2 * sx, y2 * sy)])
    d.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=(255, 140, 0), width=3)
    d.text((x1 * sx, y1 * sy - 12), f'{CLASSES[c]} {s:.2f}', fill=(255, 140, 0))
im.save(sys.argv[3])
