import time
from pathlib import Path
import torch
from mmengine import Config
from mmengine.runner import load_checkpoint
from mmengine.structures import InstanceData
from mmaction.registry import MODELS
from mmaction.structures import ActionDataSample
from mmaction.utils import register_all_modules
root=Path(__file__).resolve().parent
register_all_modules()
cfg=Config.fromfile(str(root/'mmaction2/configs/detection/slowfast/slowfast_kinetics400-pretrained-r50_8xb6-8x8x1-cosine-10e_ava22-rgb.py'))
cfg.model.init_cfg=None
cfg.model.backbone.pretrained=None
cfg.model.test_cfg=dict(rcnn=dict(action_thr=0))
model=MODELS.build(cfg.model)
load_checkpoint(model,str(root/'checkpoints/slowfast_r50_ava22.pth'),map_location='cpu')
model=model.cuda().eval()
x=torch.zeros((1,3,32,256,456),device='cuda')
sample=ActionDataSample()
sample.proposals=InstanceData(bboxes=torch.tensor([[20.,10.,430.,250.]],device='cuda'))
sample.set_metainfo(dict(img_shape=(256,456)))
times=[]
with torch.inference_mode():
    for i in range(4):
        torch.cuda.synchronize()
        start=time.perf_counter()
        result=model(x,[sample],mode='predict')
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        print('Inference',i,round(elapsed,3),'s',flush=True)
        if i: times.append(elapsed)
print('Scores shape:',tuple(result[0].pred_instances.scores.shape))
print('Mean action-only seconds:',round(sum(times)/len(times),3))
print('Peak allocated MiB:',round(torch.cuda.max_memory_allocated()/2**20,1))
print('Synthetic input only; excludes person detection, video decode and rendering.')
