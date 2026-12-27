"""Refine head-camera depth with agreement between independent stereo costs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from dense import StereoView
from extract import dataset, HEAD
from export import box, raster, viewpoint
from geometry import apply, read_image

# Boxes on the same calibrated rectified image for all algorithms. They cover
# the annotated hand/tool neighborhoods and a margin of the adjacent tabletop.
HAND_REGIONS = {
    7200: [(524, 433, 622, 549), (357, 526, 449, 628)],
    7500: [(514, 374, 617, 504), (345, 466, 452, 582)],
    7800: [(470, 342, 582, 482), (370, 493, 513, 596)],
    8097: [(468, 316, 600, 451), (366, 430, 501, 552)],
}


class HeadDepth:
    def __init__(self, cal, model_file=None, provider="cpu"):
        cv2.setNumThreads(1)
        self.view = StereoView(cal, (848, 640), 400, (0, 21), 224, pad=224)
        self.alt = []
        for block in (3, 7):
            stereo = cv2.StereoSGBM_create(numDisparities=224, blockSize=block,
                                          P1=8*3*block**2, P2=30*3*block**2,
                                          uniquenessRatio=8, speckleWindowSize=50,
                                          speckleRange=2, disp12MaxDiff=1,
                                          mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
            self.alt.append((stereo, cv2.ximgproc.createRightMatcher(stereo)))
        self.model = None
        if model_file:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            providers = ['CPUExecutionProvider']
            if provider == 'cuda':
                providers.insert(0, ('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC'}))
            self.model = ort.InferenceSession(str(model_file), sess_options=opts, providers=providers)
            if provider == 'cuda' and 'CUDAExecutionProvider' not in self.model.get_providers():
                raise RuntimeError('ONNX Runtime could not load the CUDA provider')
            self.model.disable_fallback()
            print(f'ONNX Runtime providers: {self.model.get_providers()}', flush=True)

    def valid_projection(self, disparity):
        view = self.view
        x_right = view.x-disparity
        x_safe = np.nan_to_num(x_right, nan=-1., neginf=-1., posinf=-1.)
        ix = np.rint(x_safe.clip(0, view.x.shape[1]-1)).astype(np.int32)
        valid = (disparity > 1.25) & (x_right > 0) & view.valid[0] & view.valid[1][view.yi, ix]
        return valid, x_safe.astype(np.float32), ix

    def color_disparity(self, left, right, stereo):
        view = self.view
        d = view.pad
        left, right = [cv2.copyMakeBorder(im, 0, 0, d, d, cv2.BORDER_REFLECT_101)
                       for im in (left, right)]
        a = stereo[0].compute(left, right)[:, d:-d].astype(np.float32)/16
        b = stereo[1].compute(right, left)[:, d:-d].astype(np.float32)/16
        valid, _, ix = self.valid_projection(a)
        valid &= np.abs(a+b[view.yi, ix]) <= 1.5
        return np.where(valid, a, 0)

    def neural_disparity(self, left, right):
        mean = np.array([.485, .456, .406], dtype=np.float32)
        std = np.array([.229, .224, .225], dtype=np.float32)
        # Both images use the same crop origin, so disparity remains in the
        # original rectified pixel coordinate system. Leave leftward room for
        # the right-image correspondence of near hands.
        region = np.s_[256:640, 144:816]
        shape = left.shape[:2]
        left, right = left[region], right[region]
        h, w = left.shape[:2]
        # Replicate the rightmost column to the next multiple of 32.
        def preprocess(image):
            rgb = cv2.copyMakeBorder(image[..., ::-1], 0, (-h) % 32, 0, (-w) % 32,
                                     cv2.BORDER_REPLICATE)
            return np.ascontiguousarray(((rgb.astype(np.float32)/255-mean)/std)
                                        .transpose(2, 0, 1)[None])

        def infer(a, b):
            return self.model.run(['disparity'], {
                'left_image': preprocess(a), 'right_image': preprocess(b),
            })[0][0, 0, :h, :w]

        disparity = np.zeros(shape, dtype=np.float32)
        reflected = np.zeros(shape, dtype=np.float32)
        disparity[region] = infer(left, right)
        reflected[region] = infer(right[:, ::-1], left[:, ::-1])[:, ::-1]
        valid, x_right, _ = self.valid_projection(disparity)
        right_at_match = cv2.remap(reflected, x_right, self.view.y, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        valid &= abs(right_at_match-disparity) <= np.maximum(1.5, .018*disparity)
        return np.where(valid, disparity, 0)

    def depth_maps(self, images):
        view = self.view
        left, baseline = view.stereo(images)
        right = cv2.remap(images[1], *view.maps[1], cv2.INTER_LINEAR)
        # Vary support size, keeping color in the matching cost. A new depth is
        # admitted only if both stereo costs and both matching directions agree.
        lab = [cv2.cvtColor(im, cv2.COLOR_BGR2Lab) for im in (left, right)]
        a, b = [self.color_disparity(*lab, pair) for pair in self.alt]
        pick = (a > 1.25) & (b > 1.25) & (np.abs(a-b) < np.maximum(1.25, .018*a))
        measure = np.where(pick, (a+b)/2, 0)
        scale = view.baseline * view.k[0, 0]
        alternative = np.divide(scale, measure, out=np.zeros_like(measure), where=measure > 0)
        hybrid = self.fill(baseline, alternative)
        result = {'baseline': baseline, 'color_consensus': hybrid}
        if self.model is not None:
            prediction = self.neural_disparity(left, right)
            z = np.divide(scale, prediction, out=np.zeros_like(prediction), where=prediction > 0)
            result['neural_consensus'] = self.fill(baseline, z)
            result['combined_consensus'] = self.fill(hybrid, z)
        return left, result

    def fill(self, baseline, alternative):
        return np.where((baseline == 0) & (alternative > .205) & (alternative < 1.4),
                        alternative, baseline)

    def points(self, image, z, sample=None):
        view = self.view
        keep = (z > .205) & (z < 1.40)
        if sample is not None:
            keep &= sample
        keep &= (view.xi % 2 == 0) & (view.yi % 2 == 0)
        return view.points(image, z, keep)


def coverage_stats(estimator, image, depth, baseline, roi, pose, fixed_tree):
    valid = (depth > .205) & (depth < 1.4)
    sampled = roi & valid
    new = sampled & (baseline == 0)
    xyz, _ = estimator.points(image, depth, roi)
    new_xyz, _ = estimator.points(image, depth, new)
    nn = fixed_tree.query(apply(pose, xyz))[0]
    new_nn = fixed_tree.query(apply(pose, new_xyz))[0]
    return dict(
        roi_coverage_pct=round(100*float(sampled.sum())/roi.sum(), 2),
        roi_samples=int(roi.sum()), valid=int(sampled.sum()), added=int(new.sum()),
        fixed_distance_mm=[round(float(x)*1000, 2) for x in np.percentile(nn, [50, 90])],
        added_distance_mm=([round(float(x)*1000, 2) for x in np.percentile(new_nn, [50, 90])]
                           if len(new_nn) else None),
        added_within_40mm_pct=round(float(np.mean(new_nn <= .04))*100, 2) if len(new_nn) else None,
    )


def audit(estimator, cache, publication, destination):
    frames = {f['frame_index']: f for f in json.loads((publication / 'poses.json').read_text())['frames']}
    report = {}
    for index, bounds in HAND_REGIONS.items():
        images = [read_image(cache, HEAD, i, index) for i in (0, 1)]
        image, estimates = estimator.depth_maps(images)
        scene = {s: np.array(t) for s, t in frames[index]['camera_to_room'].items()}
        with np.load(cache / 'dense_v2' / f'{index:06d}.npz') as original:
            fixed = np.concatenate([apply(t, original[f'{s}_xyz']) for s, t in scene.items()
                                    if s != HEAD])
        fixed = fixed[box(fixed, [-.91, -.84, .28], [.81, 1.48, 1.62])]
        tree = cKDTree(fixed)
        roi = np.zeros(image.shape[:2], dtype=bool)
        for x0, y0, x1, y1 in bounds:
            roi[y0:y1, x0:x1] = True
        report[index] = {}
        panels = []
        rendered_pose = viewpoint(np.array([-.025, -.02, -.07]), np.array([0., .24, .65]),
                                  np.array([0., 1., 0.]))
        for key, depth in estimates.items():
            stats = coverage_stats(estimator, image, depth, estimates['baseline'], roi, scene[HEAD], tree)
            report[index][key] = stats
            p, c = estimator.points(image, depth)
            keep = box(apply(scene[HEAD], p), [-.91, -.84, .28], [.81, 1.48, 1.62])
            img = raster(p[keep], c[keep], (500, 550), 405, np.array([-.025, -.02, -.07]),
                         rendered_pose, shift=(0., -22.), splat=1)
            cv2.putText(img, f'{index} | {key}', (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (228, 236, 240), 1, cv2.LINE_AA)
            cv2.putText(img, f'workspace support {stats["roi_coverage_pct"]:.1f}%', (10, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (183, 206, 218), 1, cv2.LINE_AA)
            panels.append(img)
        print(index, report[index], flush=True)
        cv2.imwrite(str(destination / f'{index:06d}.jpg'), np.hstack(panels))
    (destination / 'metrics.json').write_text(json.dumps(report, indent=2))
    return report


def init_worker(cal, cache, output, method, model, provider):
    global ESTIMATOR, CACHE, OUTPUT, METHOD
    ESTIMATOR = HeadDepth(cal, model, provider)
    CACHE, OUTPUT, METHOD = cache, output, method


def refine_frame(frame):
    target = OUTPUT / f'{frame:06d}.npz'
    if target.is_file():
        return frame
    image, estimates = ESTIMATOR.depth_maps([read_image(CACHE, HEAD, i, frame) for i in (0, 1)])
    pts, rgb = ESTIMATOR.points(image, estimates[METHOD])
    with np.load(CACHE / 'dense_v2' / f'{frame:06d}.npz') as old:
        contents = {k: old[k] for k in old.files if not k.startswith(HEAD)}
    contents.update({f'{HEAD}_xyz': pts, f'{HEAD}_rgb': rgb})
    temp = target.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez(f, **contents)
    temp.replace(target)
    return frame


def run(opts):
    cal = dataset(opts.dataset)[HEAD][1]
    opts.destination.mkdir(parents=True, exist_ok=True)
    if opts.mode == 'audit':
        audit(HeadDepth(cal, opts.model, opts.provider), opts.cache, opts.publication, opts.destination)
        return
    frames = json.loads((opts.publication / 'poses.json').read_text())['frames']
    if opts.method != 'color_consensus' and opts.model is None:
        raise ValueError('The selected refinement requires --model')
    output = opts.destination / 'dense_v2'
    output.mkdir(exist_ok=True)
    static_path = output / 'static.npz'
    if not static_path.exists():
        static_path.symlink_to((opts.cache / 'dense_v2' / 'static.npz').resolve(strict=True))
    args = (cal, opts.cache, output, opts.method, opts.model, opts.provider)
    indices = [f['frame_index'] for f in frames]
    if opts.jobs == 1:
        init_worker(*args)
        for i, frame in enumerate(indices, start=1):
            show_progress(refine_frame(frame), i, len(frames))
    else:
        with ProcessPoolExecutor(max_workers=opts.jobs, initializer=init_worker, initargs=args) as pool:
            for i, frame in enumerate(pool.map(refine_frame, indices), start=1):
                show_progress(frame, i, len(frames))


def show_progress(frame, current, total):
    if (current-1) % 30 == 0 or current == total:
        print(f'Refined stereo frame {frame}: {current}/{total}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['audit', 'refine'])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('publication', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--method', default='color_consensus',
                        choices=['color_consensus', 'neural_consensus', 'combined_consensus'])
    parser.add_argument('--provider', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--jobs', type=int, default=5)
    run(parser.parse_args())
