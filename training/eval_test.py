import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ck, data = sys.argv[1], sys.argv[2]
sys.argv = ['x', data, '', '1']
import train
from torch.utils.data import DataLoader
from signnet import SignNet, CLASSES

if __name__ == '__main__':
    m = SignNet(pretrained=False)
    m.load_state_dict(torch.load(ck, map_location='cpu'))
    m = m.cuda()
    dl = DataLoader(train.DS(train.load('test'), False), 16, num_workers=0, collate_fn=train.collate)
    mp, aps = train.evaluate(m, dl, 'cuda')
    print('test mAP50', round(mp, 3))
    print(sorted(zip([round(a, 2) for a in aps], CLASSES))[:5])
