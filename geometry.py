"""Calibrated metric stereo geometry and sparse camera registration."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from extract import image_path


def transform(rotation, translation):
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = np.asarray(translation).reshape(3)
    return t


def apply(t, points):
    return points @ t[:3, :3].T + t[:3, 3]


def inverse(t):
    rotation = t[:3, :3].T
    return transform(rotation, -rotation @ t[:3, 3])


def intrinsics(c):
    v = c['intrinsics']
    return np.array([[v['fx'], 0, v['cx']], [0, v['fy'], v['cy']], [0, 0, 1.]])


def distortion(c):
    return np.array([c['distortion'][f'k{i}'] for i in range(1, 5)])


def camera_model(cal):
    ext = cal[1]['extrinsics']
    eye = transform(ext['rotation'], np.array(ext['translation']) / 1000)
    return [(intrinsics(c), distortion(c)) for c in cal], eye


def unit_plane(uv, model):
    return cv2.fisheye.undistortPoints(uv.astype('float64').reshape(-1, 1, 2),
                                       *model).reshape(-1, 2)


def project(xyz, model):
    return cv2.fisheye.projectPoints(np.ascontiguousarray(xyz).reshape(-1, 1, 3),
                                     np.zeros(3), np.zeros(3), *model)[0].reshape(-1, 2)


def read_image(cache, serial, eye, index):
    path = image_path(cache, serial, eye, index)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


def sift_features(image, count=3000):
    h, w = image.shape[:2]
    scale = min(1, 1280 / w)
    gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=count, contrastThreshold=0.018)
    keys, desc = sift.detectAndCompute(gray, None)
    uv = np.asarray([k.pt for k in keys], dtype=np.float64).reshape(-1, 2) / scale
    return uv, desc


def match(desc, other, ratio):
    if desc is None or other is None or len(other) < 2 or not len(desc):
        return np.empty((0, 2), dtype=np.int32)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    matches = flann.knnMatch(desc, other, k=2)
    return np.asarray([(a.queryIdx, a.trainIdx) for a, b in matches
                       if a.distance < ratio * b.distance], dtype=np.int32).reshape(-1, 2)


@dataclass
class Features:
    uv: np.ndarray
    desc: np.ndarray
    norm: np.ndarray
    xyz: np.ndarray
    right_uv: np.ndarray


def stereo_features(cache, serial, frame, model, count=3000):
    eyes, right = model
    uv, desc = sift_features(read_image(cache, serial, 0, frame), count)
    ruv, rdesc = sift_features(read_image(cache, serial, 1, frame), count)
    a = unit_plane(uv, eyes[0])
    b = unit_plane(ruv, eyes[1])
    m = match(desc, rdesc, .88)
    left, rr = m.T
    depth = np.full((len(uv), 3), np.nan)
    paired = depth[:, :2].copy()
    if len(left):
        na, nb = a[left], b[rr]
        finite = (np.linalg.norm(na, axis=1) < 8) & (np.linalg.norm(nb, axis=1) < 8)
        left, rr, na, nb = left[finite], rr[finite], na[finite], nb[finite]
        if len(left):
            tr = cv2.triangulatePoints(np.eye(4)[:3], right[:3], na.T, nb.T).T
            xyz = tr[:, :3] / np.where(abs(tr[:, 3:]) > 1e-12, tr[:, 3:], np.nan)
            xr = apply(right, xyz)
            errors = np.maximum(np.linalg.norm(project(xyz, eyes[0]) - uv[left], axis=1),
                                np.linalg.norm(project(xr, eyes[1]) - ruv[rr], axis=1))
            ok = (xyz[:, 2] > .10) & (xr[:, 2] > .10) & (np.linalg.norm(xyz, axis=1) < 10) & (errors < 1.6)
            depth[left[ok]] = xyz[ok]
            paired[left[ok]] = ruv[rr[ok]]
    return Features(uv, desc, a, depth, paired)


def fit_pose(world, uv, norm, model, threshold=4., prediction=None):
    """Return camera-to-world, inlier indices and fisheye residuals."""
    keep = np.flatnonzero(np.isfinite(world).all(1) & (np.linalg.norm(norm, axis=1) < 5.5))
    if len(keep) < 8:
        return None
    world_use, norm_use = world[keep], norm[keep]
    # PnP uses normalized rays. Re-score in native fisheye pixels.
    if prediction is None:
        success, rvec, tvec, inlier = cv2.solvePnPRansac(
            world_use, norm_use, np.eye(3), None, iterationsCount=1800,
            reprojectionError=.014, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not success or len(inlier) < 7:
            return None
    else:
        p = inverse(prediction)
        rvec = cv2.Rodrigues(p[:3, :3])[0]
        tvec = p[:3, 3]
    for gate in [threshold * 1.4, threshold]:
        xyz = world_use @ cv2.Rodrigues(rvec)[0].T + tvec.reshape(3)
        err = np.linalg.norm(project(xyz, model) - uv[keep], axis=1)
        ok = (err < gate) & (xyz[:, 2] > .08)
        if ok.sum() < 7:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(world_use[ok], norm_use[ok], np.eye(3), None,
                                         rvec, tvec.reshape(3, 1))
    xyz = world_use @ cv2.Rodrigues(rvec)[0].T + tvec.reshape(3)
    err = np.linalg.norm(project(xyz, model) - uv[keep], axis=1)
    ok = (err < threshold) & (xyz[:, 2] > .08)
    if ok.sum() < 7:
        return None
    return inverse(transform(cv2.Rodrigues(rvec)[0], tvec)), keep[ok], err[ok]


def rectification(cal, size, f, angles=(0, 0)):
    """Parallel virtual pinholes with optional common yaw/pitch and horizontal baseline."""
    eyes, right = camera_model(cal)
    baseline = -right[:3, :3].T @ right[:3, 3]
    x = baseline / np.linalg.norm(baseline)
    yaw, pitch = np.deg2rad(angles)
    z = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch),
                  math.cos(yaw) * math.cos(pitch)])
    # A yawed stereo view would rotate the baseline. For dense stereo leave the
    # baseline horizontal by shifting its principal point instead.
    z = z - x * np.dot(x, z)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    width, height = size
    k = np.array([[f, 0., (width - 1)/2 - f * math.tan(yaw)],
                  [0., f, (height - 1)/2], [0., 0., 1.]])
    rotations = (r, r @ right[:3, :3].T)
    maps = [cv2.fisheye.initUndistortRectifyMap(eye[0], eye[1], rot, k, size, cv2.CV_16SC2)
            for eye, rot in zip(eyes, rotations)]
    return maps, k, r, np.linalg.norm(baseline)
