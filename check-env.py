import torch, mmcv, mmengine, mmaction, mmdet
from mmcv.ops import roi_align
print('torch:', torch.__version__)
print('mmcv:', mmcv.__version__)
print('mmengine:', mmengine.__version__)
print('mmaction:', mmaction.__version__)
print('mmdet:', mmdet.__version__)
print('CUDA available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA is unavailable'
print('GPU:', torch.cuda.get_device_name(0))
x=torch.randn(1,3,16,16,device='cuda')
rois=torch.tensor([[0,1,1,12,12]],dtype=torch.float32,device='cuda')
y=roi_align(x,rois,(4,4),1.0)
torch.cuda.synchronize()
print('MMCV CUDA ROIAlign OK:',tuple(y.shape))
