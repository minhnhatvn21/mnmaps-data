import sys, numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

img, model, ref = sys.argv[1], sys.argv[2], sys.argv[3]
it = Interpreter(model_path=model)
it.allocate_tensors()
i = it.get_input_details()[0]
o = it.get_output_details()[0]
print('in', i['shape'], i['dtype'], 'out', o['shape'], o['dtype'])
x = np.asarray(Image.open(img).convert('RGB').resize((512, 512), Image.BILINEAR), np.float32)[None]
it.set_tensor(i['index'], x)
it.invoke()
y = it.get_tensor(o['index'])  # NHWC
r = np.load(ref)  # NCHW
r = r.transpose(0, 2, 3, 1)
print('max abs diff', np.abs(y - r).max(), 'hm max', y[..., :23].max(), r[..., :23].max())
