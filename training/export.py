import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from signnet import SignNet, SIZE

m = SignNet(pretrained=False)
m.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
m.eval()
torch.onnx.export(m, torch.zeros(1, 3, SIZE, SIZE), sys.argv[2], input_names=['image'],
                  output_names=['out'], opset_version=17, dynamo=False)
print('ok')
