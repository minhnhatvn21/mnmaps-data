import os, sys, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from signnet import SignNet

m = SignNet(pretrained=False)
m.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
m.eval()
x = np.asarray(Image.open(sys.argv[2]).convert('RGB').resize((512, 512), Image.BILINEAR), np.float32)
with torch.no_grad():
    y = m(torch.from_numpy(x).permute(2, 0, 1)[None]).numpy()
np.save(sys.argv[3], y)
print('saved', y.shape)
