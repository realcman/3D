"""Generate metric point candidates from independently rectified stereo pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from extract import dataset, HEAD, START, STOP, STEP, STATIC
from geometry import read_image, rectification


class StereoView:
    def __init__(self, cal, size, focal, angles, disparities, pad=0):
        self.maps, self.k, self.r, self.baseline = rectification(cal, size, focal, angles)
        self.pad = pad
        self.x, self.y = np.meshgrid(np.arange(size[0], dtype=np.float32),
                                    np.arange(size[1], dtype=np.float32))
        self.xi, self.yi = self.x.astype(int), self.y.astype(int)
        block = 5
        self.left = cv2.StereoSGBM_create(numDisparities=disparities, blockSize=block,
                                         P1=8*block**2, P2=34*block**2, uniquenessRatio=7,
                                         speckleWindowSize=45, speckleRange=2, disp12MaxDiff=1,
                                         mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.right = cv2.ximgproc.createRightMatcher(self.left)
        self.wls = cv2.ximgproc.createDisparityWLSFilter(self.left)
        self.wls.setLambda(3500)
        self.wls.setSigmaColor(1.35)
        self.clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(10, 8))
        self.valid = [(m[0][..., 0] > 1) & (m[0][..., 1] > 1) &
                      (m[0][..., 0] < c['image_width']-2) &
                      (m[0][..., 1] < c['image_height']-2) for m, c in zip(self.maps, cal)]

    def stereo(self, images):
        left, right = [cv2.remap(img, *maps, cv2.INTER_LINEAR)
                       for img, maps in zip(images, self.maps)]
        gl, gr = [self.clahe.apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
                  for im in (left, right)]
        if self.pad:
            gl, gr, guide = [cv2.copyMakeBorder(im, 0, 0, self.pad, self.pad, cv2.BORDER_REFLECT_101)
                             for im in (gl, gr, left)]
            inner = slice(self.pad, -self.pad)
        else:
            guide = left
            inner = slice(None)
        dl = self.left.compute(gl, gr)
        dr = self.right.compute(gr, gl)
        filtered = self.wls.filter(dl, guide, None, dr)[:, inner].astype(np.float32) / 16.
        dl, dr = dl[:, inner], dr[:, inner]
        raw = dl.astype(np.float32) / 16.
        xright = np.rint(self.x - raw).astype(int)
        right_ok = self.valid[1][self.yi, xright.clip(0, self.x.shape[1]-1)]
        residual = np.abs(raw + dr[self.yi, xright.clip(0, self.x.shape[1]-1)] / 16.)
        confidence = self.wls.getConfidenceMap()[:, inner]
        valid = (raw > 1.25) & self.valid[0] & right_ok & (xright > 0) & (residual < 1.65)
        # Retain the original observation at depth boundaries.
        disparity = np.where((confidence > 100) & (np.abs(raw-filtered) < 1.25), filtered, raw)
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = self.k[0, 0] * self.baseline / disparity
        depth[~valid] = 0
        return left, depth.astype(np.float32)

    def points(self, image, depth, keep):
        z = depth[keep]
        f = self.k[0, 0]
        xyz = np.stack([(self.x[keep]-self.k[0, 2])*z/f,
                        (self.y[keep]-self.k[1, 2])*z/f, z], axis=1) @ self.r
        return xyz.astype(np.float32), image[keep, ::-1].copy()


class Worker:
    def __init__(self, calibrations, cache):
        cv2.setNumThreads(1)
        self.cache = cache
        self.cal = calibrations
        self.views = {}
        self.backgrounds = {}
        for serial, cal in calibrations.items():
            if serial == HEAD:
                self.views[serial] = StereoView(cal, (848, 640), 400, (0, 21), 224, pad=224)
            else:
                view = StereoView(cal, (672, 496), 285, (0, 3), 128)
                self.views[serial] = view
                self.backgrounds[serial] = self.background(serial, view)

    def images(self, serial, frame):
        return [read_image(self.cache, serial, eye, frame) for eye in (0, 1)]

    def background(self, serial, view):
        ims, zs = zip(*(view.stereo(self.images(serial, f)) for f in STATIC))
        image = np.median(ims, axis=0).astype(np.uint8)
        depths = np.asarray(zs)
        nonzero = depths > .22
        count = nonzero.sum(axis=0)
        sorted_depths = np.sort(np.where(nonzero, depths, np.inf), axis=0)
        median_index = np.maximum(count-1, 0)[None] // 2
        depth = np.take_along_axis(sorted_depths, median_index, axis=0)[0]
        depth[count == 0] = 0
        return image, depth

    def static(self, serial):
        views = [self.views[serial]]
        views.extend(StereoView(self.cal[serial], (740, 544), 325, angles, 128)
                     for angles in [(-42, 0), (42, 0), (0, -30), (0, 31)])
        arrays = []
        for view in views:
            image, depth = self.background(serial, view)
            keep = (depth > .40) & (depth < 4.8)
            keep &= (view.xi % 2 == 0) & (view.yi % 2 == 0)
            p, c = view.points(image, depth, keep)
            arrays.append((p, c))
        return np.concatenate([a[0] for a in arrays]), np.concatenate([a[1] for a in arrays])

    def dynamic(self, serial, frame):
        view = self.views[serial]
        image, z = view.stereo(self.images(serial, frame))
        if serial == HEAD:
            keep = (z > .205) & (z < 1.40)
            keep &= (view.xi % 2 == 0) & (view.yi % 2 == 0)
            return view.points(image, z, keep)
        bg, bg_z = self.backgrounds[serial]
        delta = np.abs(cv2.GaussianBlur(image, (5, 5), 0).astype(np.int16) -
                       cv2.GaussianBlur(bg, (5, 5), 0).astype(np.int16)).mean(axis=2)
        changed = (delta > 17).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        changed = cv2.dilate(changed, np.ones((11, 11), np.uint8)) > 0
        front = (bg_z > 0) & (bg_z - z > np.maximum(.09, .065 * z**2))
        keep = (z > .32) & (z < 3.10)
        keep &= (changed | front)
        # Also refresh the workspace in every frame to retain unmoved tabletop
        # tools, which are omitted from the stored room cloud.
        workspace = (view.x > 120) & (view.x < 550) & (view.y > 155)
        keep |= workspace & (z > .32) & (z < 2.8)
        keep &= (view.xi % 2 == 0) & (view.yi % 2 == 0)
        return view.points(image, z, keep)


def init_worker(calibrations, cache, out):
    global WORKER, OUTPUT
    WORKER = Worker(calibrations, cache)
    OUTPUT = out


def reconstruct_frame(frame):
    destination = OUTPUT / f'{frame:06d}.npz'
    if destination.exists():
        return frame
    arrays = {}
    for serial in WORKER.cal:
        points, colors = WORKER.dynamic(serial, frame)
        arrays.update({f'{serial}_xyz': points, f'{serial}_rgb': colors})
    temporary = destination.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez(f, **arrays)
    temporary.replace(destination)
    return frame


def run(root, cache, jobs):
    cal = {s: c for s, (_, c, _) in dataset(root).items()}
    out = cache / 'dense_v2'
    out.mkdir(parents=True, exist_ok=True)
    static = out / 'static.npz'
    if not static.exists():
        worker = Worker(cal, cache)
        arrays = {}
        for serial in sorted(set(cal)-{HEAD}):
            p, c = worker.static(serial)
            arrays.update({f'{serial}_xyz': p, f'{serial}_rgb': c})
            print(f'Empty room {serial}: {len(p):,} stereo points', flush=True)
        np.savez(static, **arrays)
    with ProcessPoolExecutor(max_workers=jobs, initializer=init_worker,
                             initargs=(cal, cache, out)) as pool:
        for i, frame in enumerate(pool.map(reconstruct_frame, range(START, STOP, STEP))):
            if i % 30 == 0 or frame == STOP-STEP:
                print(f'Dense frame {frame} ({i+1}/300)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    run(args.dataset, args.cache, args.jobs)
