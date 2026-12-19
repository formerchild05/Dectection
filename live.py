"""Bounded-buffer webcam action demo. No recording, uploads or face recognition."""
import argparse
from collections import deque
from pathlib import Path
import threading
import time
import traceback

import cv2
import mmcv
import numpy as np
import torch
from mmengine import Config
from mmengine.runner import load_checkpoint
from mmengine.structures import InstanceData
from mmaction.registry import MODELS
from mmaction.structures import ActionDataSample
from mmaction.utils import register_all_modules
from mmdet.apis import init_detector, inference_detector

ROOT = Path(__file__).resolve().parent

class Predictor:
    def __init__(self, threshold):
        register_all_modules()
        dc = Config.fromfile(str(ROOT / 'mmaction2/demo/demo_configs/faster-rcnn_r50_fpn_2x_coco_infer.py'))
        dc.test_pipeline[1]['scale'] = (640, 360)
        dc.test_dataloader.dataset.pipeline = dc.test_pipeline
        self.detector = init_detector(dc, str(ROOT / 'checkpoints/faster_rcnn_r50_fpn_coco.pth'), device='cuda:0')
        ac = Config.fromfile(str(ROOT / 'mmaction2/configs/detection/slowfast/slowfast_kinetics400-pretrained-r50_8xb6-8x8x1-cosine-10e_ava22-rgb.py'))
        ac.model.init_cfg = None
        ac.model.backbone.pretrained = None
        ac.model.test_cfg = dict(rcnn=dict(action_thr=0))
        self.action = MODELS.build(ac.model)
        load_checkpoint(self.action, str(ROOT / 'checkpoints/slowfast_r50_ava22.pth'), map_location='cpu')
        self.action.cuda().eval()
        self.mean = np.array(ac.model.data_preprocessor.mean, dtype=np.float32)
        self.std = np.array(ac.model.data_preprocessor.std, dtype=np.float32)
        self.threshold = threshold
        self.labels = {}
        for line in (ROOT / 'mmaction2/tools/data/ava/label_map.txt').read_text().splitlines():
            key, label = line.split(': ', 1)
            self.labels[int(key)] = label

    @torch.inference_mode()
    def detect(self, frame):
        p = inference_detector(self.detector, frame).pred_instances
        mask = (p.labels == 0) & (p.scores >= 0.7)
        boxes = p.bboxes[mask]
        if len(boxes) == 0:
            return None
        # One-person workstation: select the largest detected person.
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return boxes[area.argmax()].cpu().numpy()

    @torch.inference_mode()
    def classify(self, frames, box):
        h, w = frames[0].shape[:2]
        nw, nh = mmcv.rescale_size((w, h), (float('inf'), 256))
        # Match the official MMAction2 AVA webcam demo's BGR normalization.
        imgs = [(cv2.resize(f, (nw, nh)).astype(np.float32) - self.mean) / self.std for f in frames]
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs).transpose(3, 0, 1, 2)[None])).cuda()
        bbox = np.asarray(box, dtype=np.float32) * np.array([nw/w, nh/h, nw/w, nh/h], dtype=np.float32)
        sample = ActionDataSample()
        sample.proposals = InstanceData(bboxes=torch.from_numpy(bbox[None]).cuda())
        sample.set_metainfo(dict(img_shape=(nh, nw)))
        scores = self.action(x, [sample], mode='predict')[0].pred_instances.scores[0].cpu().numpy()
        labels = [(self.labels[i], float(v)) for i, v in enumerate(scores) if i in self.labels and v >= self.threshold]
        return sorted(labels, key=lambda pair: pair[1], reverse=True)[:5]


def sample_clip(history):
    # Fixed temporal spacing: 32 samples, 80 ms apart (~25 FPS source / interval 2).
    end = history[-1][0]
    targets = end - np.arange(31, -1, -1) * 0.08
    if history[0][0] > targets[0]:
        return None
    stamps = np.array([item[0] for item in history])
    right = np.searchsorted(stamps, targets).clip(1, len(history)-1)
    left = right - 1
    indices = np.where(abs(stamps[left]-targets) <= abs(stamps[right]-targets), left, right)
    if np.max(abs(stamps[indices]-targets)) > 0.16:
        return None  # Missing frames: do not pretend a broken sequence is continuous.
    return [history[i][1] for i in indices], float(stamps[indices[16]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--update-seconds', type=float, default=1.0)
    parser.add_argument('--threshold', type=float, default=0.3)
    parser.add_argument('--self-test', action='store_true', help='Test both models on synthetic images without opening a camera')
    args = parser.parse_args()
    if args.update_seconds <= 0 or not 0 <= args.threshold <= 1:
        parser.error('update-seconds must be positive; threshold must be in [0,1]')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run check-env.py first')
    print('Loading both models...', flush=True)
    predictor = Predictor(args.threshold)
    if args.self_test:
        black = np.zeros((360, 640, 3), dtype=np.uint8)
        assert sample_clip([(i/25, black) for i in range(80)]) is not None
        assert sample_clip([(0., black), (3., black)]) is None
        for i in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            box = predictor.detect(black)
            # Explicit test proposal allows the action network to be tested on a blank image.
            predictor.classify([black]*32, [20, 10, 620, 350])
            torch.cuda.synchronize()
            print(f'Synthetic detector+action run {i}: {time.perf_counter()-start:.3f}s; actual detection={box}', flush=True)
        print('SELF TEST OK. Synthetic input only, not a live-camera benchmark.', flush=True)
        return

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open camera {args.camera}. Close other camera apps or try --camera 1.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 25)
    history = deque(maxlen=240)
    lock = threading.Lock()
    stop = threading.Event()
    state = {'result': None, 'error': None}

    def inference_worker():
        try:
            while not stop.is_set():
                with lock:
                    snapshot = list(history)
                clip = sample_clip(snapshot) if len(snapshot) >= 2 else None
                if clip is None:
                    stop.wait(0.05)
                    continue
                started = time.perf_counter()
                frames, center_stamp = clip
                box = predictor.detect(frames[16])
                labels = predictor.classify(frames, box) if box is not None else []
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                with lock:
                    state['result'] = (box, labels, center_stamp, elapsed)
                # Take only the latest window next time; no inference-task queue.
                stop.wait(max(0, args.update_seconds - elapsed))
        except Exception:
            with lock:
                state['error'] = traceback.format_exc()
            stop.set()

    worker = threading.Thread(target=inference_worker, daemon=True)
    worker.start()
    print('Camera opened. Allow ~3 seconds for context. Q/Esc to quit. No video is saved.', flush=True)
    started = time.monotonic()
    count = 0
    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera stopped delivering frames')
            stamp = time.monotonic()
            h, w = frame.shape[:2]
            preview = cv2.resize(frame, (640, max(1, round(h*640/w))))
            with lock:
                history.append((stamp, preview))
                result = state['result']
            view = preview.copy()
            count += 1
            lines = [f'Capture: {count/max(stamp-started,0.001):.1f} FPS | Q/Esc: quit']
            if result is None:
                lines.append('Collecting context / waiting for first inference...')
            else:
                box, labels, center_stamp, seconds = result
                age = stamp-center_stamp
                lines.append(f'Inference: {seconds:.2f}s | label age: {age:.1f}s')
                if age > 5:
                    lines.append('STALE result - waiting for a fresh prediction')
                elif box is None:
                    lines.append('No person detected')
                else:
                    x1,y1,x2,y2 = map(int, box)
                    cv2.rectangle(view,(x1,y1),(x2,y2),(0,255,0),2)
                    lines.extend(f'{name}: {score:.2f}' for name,score in labels)
                    if not labels:
                        lines.append('No action above threshold')
            for i,line in enumerate(lines):
                y=22+i*23
                cv2.putText(view,line,(9,y),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,0,0),3)
                cv2.putText(view,line,(9,y),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,255,255),1)
            cv2.imshow('Live actions - SlowFast AVA',view)
            if cv2.waitKey(1)&0xff in (27,ord('q'),ord('Q')):
                break
            if cv2.getWindowProperty('Live actions - SlowFast AVA',cv2.WND_PROP_VISIBLE)<1:
                break
    finally:
        stop.set()
        cap.release()
        cv2.destroyAllWindows()
        worker.join(timeout=15)
    if state['error']:
        raise RuntimeError(state['error'])

if __name__=='__main__':
    main()
