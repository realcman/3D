"""Calibrated image detections for Task 2. Run as python -m tracking.detect."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from extract import HEAD, START, STOP, STEP, dataset
from geometry import camera_model, inverse, read_image, rectification, transform


class View:
    def __init__(self, serial, eye, maps, k, rig_to_rect):
        self.serial = serial
        self.eye = eye
        self.maps = maps
        self.k = k
        self.ki = np.linalg.inv(k)
        self.rig_to_rect = rig_to_rect

    def world_to_view(self, pose):
        return self.rig_to_rect @ inverse(pose)


def views_from_dataset(root):
    views = []
    for serial, (_, cal, _) in dataset(root).items():
        if serial == HEAD:
            size, focal, pitch = (848, 640), 400, 21
        else:
            size, focal, pitch = (896, 768), 315, 4
        maps, k, rotation, _ = rectification(cal, size, focal, (0, pitch))
        _, stereo = camera_model(cal)
        for eye in range(2):
            # Rectified axes are parallel but the optical centers differ.
            origin = inverse(stereo)[:3, 3] if eye else np.zeros(3)
            rig_to_rect = transform(rotation, -rotation @ origin)
            views.append(View(serial, eye, maps[eye], k, rig_to_rect))
    return views


def lower_views(views, root):
    calibrations = dataset(root)
    alternatives = {}
    for i, view in enumerate(views):
        if view.serial == HEAD:
            continue
        cal = calibrations[view.serial][1]
        size = (896, 832)
        maps, k, rotation, _ = rectification(cal, size, 250, (0, 21))
        mapping = view.k @ view.rig_to_rect[:3, :3] @ rotation.T @ np.linalg.inv(k)
        alternatives[i] = maps[view.eye], mapping
    return alternatives


def lower_body(image, baseline, maps, mapping):
    wide = cv2.remap(image, *maps, cv2.INTER_LINEAR)
    detected = pose_detect(wide)
    xy = detected[25:, :2]
    inside = ((xy > 10) & (xy < [wide.shape[1]-11, wide.shape[0]-11])).all(1)
    q = np.column_stack([xy, np.ones(len(xy))]) @ mapping.T
    good = inside & (q[:, 2] > .05) & (detected[25:, 2] >= .20)
    # Detections clipped by the original pinhole view often have low
    # confidence. Use the wider view only when it offers better evidence.
    good &= detected[25:, 2] >= np.nan_to_num(baseline[25:, 2], nan=0)*.88
    detected[25:, :2] = q[:, :2]/np.maximum(q[:, 2:], .01)
    baseline[25:][good] = detected[25:][good]


def image_for_model(bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def pose_detect(image):
    result = BODY.detect(image_for_model(image))
    out = np.full((33, 3), np.nan, dtype=np.float32)
    if result.pose_landmarks:
        h, w = image.shape[:2]
        for i, p in enumerate(result.pose_landmarks[0]):
            out[i] = p.x*w, p.y*h, min(p.visibility or 0, p.presence or 0)
    return out


def hand_window(image, pose, head):
    h, w = image.shape[:2]
    if head:
        return 110, 170, w-12, h
    keep = pose[[13, 14, 15, 16, 19, 20]]
    keep = keep[keep[:, 2] > .27]
    if not len(keep):
        return 0, 0, w, h
    minimum = np.min(keep[:, :2], axis=0)
    maximum = np.max(keep[:, :2], axis=0)
    middle = (minimum+maximum)/2
    radius = np.maximum((maximum-minimum)/2+80, [150, 132])
    x0, y0 = np.maximum(middle-radius, 0).astype(int)
    x1, y1 = np.minimum(middle+radius, [w, h]).astype(int)
    if x1-x0 < 100 or y1-y0 < 100:
        return 0, 0, w, h
    return x0, y0, x1, y1


def hand_detect(image, window):
    x0, y0, x1, y1 = window
    image = image[y0:y1, x0:x1]
    result = HAND.detect(image_for_model(image))
    entries = []
    for landmarks, coords, category in zip(
            result.hand_landmarks, result.hand_world_landmarks, result.handedness, strict=True):
        side = category[0]
        uv = np.array([[x0+p.x*(x1-x0), y0+p.y*(y1-y0)] for p in landmarks], dtype=np.float32)
        local = np.array([[p.x, p.y, p.z] for p in coords], dtype=np.float32)
        entries.append((uv, local, (side.category_name.lower() == 'right', side.score)))
    return entries


def init(root, images, models, output, base):
    global VIEWS, BODY, HAND, CACHE, OUT, ALTERNATIVES, BASE
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    VIEWS, CACHE, OUT = views_from_dataset(root), images, output
    ALTERNATIVES, BASE = lower_views(VIEWS, root), base
    vision = mp.tasks.vision
    BODY = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(models / 'pose.task')),
        num_poses=1, min_pose_detection_confidence=.42, min_pose_presence_confidence=.42))
    if BASE is None:
        HAND = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(models / 'hand.task')),
            num_hands=2, min_hand_detection_confidence=.33, min_hand_presence_confidence=.37))


def detect_frame(index):
    dst = OUT / f'{index:06d}.npz'
    if dst.exists():
        return index
    body = np.full((len(VIEWS), 33, 3), np.nan, dtype=np.float32)
    hand = np.full((len(VIEWS), 2, 21, 2), np.nan, dtype=np.float32)
    model = np.full((len(VIEWS), 2, 21, 3), np.nan, dtype=np.float32)
    handedness = np.full((len(VIEWS), 2, 2), np.nan, dtype=np.float32)
    if BASE is not None:
        with np.load(BASE / dst.name) as supplied:
            body, hand = supplied['body'].copy(), supplied['hand']
            model, handedness = supplied['local_hand'], supplied['handedness']
    for i, view in enumerate(VIEWS):
        head = view.serial == HEAD
        if head and BASE is not None:
            continue
        native = read_image(CACHE, view.serial, view.eye, index)
        if BASE is None:
            image = cv2.remap(native, *view.maps, cv2.INTER_LINEAR)
            if not head:
                body[i] = pose_detect(image)
            window = hand_window(image, body[i], head)
            entries = hand_detect(image, window)
            if head and len(entries) < 2:
                rotated = hand_detect(cv2.rotate(image, cv2.ROTATE_180),
                                      (0, 0, image.shape[1], image.shape[0]))
                for uv, local, side in rotated:
                    uv = np.array([image.shape[1]-1, image.shape[0]-1])-uv
                    if len(entries) < 2 and all(np.linalg.norm(e[0][0]-uv[0]) > 60 for e in entries):
                        local[:, :2] *= -1
                        entries.append((uv, local, side))
            for j, (uv, local, side) in enumerate(entries):
                hand[i, j] = uv
                model[i, j] = local
                handedness[i, j] = side
        if not head:
            lower_body(native, body[i], *ALTERNATIVES[i])
    temporary = dst.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez(f, body=body, hand=hand, local_hand=model, handedness=handedness)
    temporary.replace(dst)
    return index


def run(root, images, models, output, jobs, sample, base):
    output.mkdir(parents=True, exist_ok=True)
    frames = sample or list(range(START, STOP, STEP))
    with ProcessPoolExecutor(max_workers=jobs, initializer=init,
                             initargs=(root, images, models, output, base)) as pool:
        for i, frame in enumerate(pool.map(detect_frame, frames), 1):
            if i % 25 == 0 or i == len(frames):
                print(f'Image landmarks {i}/{len(frames)} · {frame}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'images', 'models', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--sample', type=int, nargs='+')
    p.add_argument('--base', type=Path, help='reuse existing upper-body and hand detections')
    run(**vars(p.parse_args()))
