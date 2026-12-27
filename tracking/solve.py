"""Solve full body and articulated hands in the existing metric room frame."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

from extract import HEAD, START, STEP, STOP
from geometry import apply
from verify import read_ply, summarize
from tracking.detect import views_from_dataset

BODY_NAMES = (
    'nose', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip',
    'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
    'left_heel', 'right_heel', 'left_foot_index', 'right_foot_index',
    'neck', 'pelvis',
)
BODY_MP = np.array([0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32])
BODY_EDGES = [(0, 1), (0, 2), (1, 19), (2, 19), (19, 3), (19, 4), (19, 20),
              (3, 5), (5, 7), (4, 6), (6, 8), (20, 9), (20, 10),
              (9, 11), (11, 13), (10, 12), (12, 14), (13, 15), (13, 17),
              (15, 17), (14, 16), (14, 18), (16, 18)]
HAND_NAMES = ('wrist',) + tuple(f'{finger}_{joint}'
    for finger, joints in [('thumb', ('cmc', 'mcp', 'ip', 'tip'))] +
    [(n, ('mcp', 'pip', 'dip', 'tip')) for n in ('index', 'middle', 'ring', 'pinky')]
    for joint in joints)
HAND_EDGES = [(p, q) for j in range(1, 21, 4)
              for p, q in [(0, j), (j, j+1), (j+1, j+2), (j+2, j+3)]]
SIDES = ('left', 'right')
DIRECT, CLOUD, MODEL, TEMPORAL, DERIVED, FLOOR, KINEMATIC = range(1, 8)
SOURCE_NAMES = {DIRECT: 'multi_view', CLOUD: 'point_cloud_ray',
                MODEL: 'hand_shape', TEMPORAL: 'temporal_estimate', DERIVED: 'derived',
                FLOOR: 'floor_prior', KINEMATIC: 'kinematic_estimate'}


def decode_cloud(path, static_count):
    vertex = read_ply(path)[static_count:]
    xyz = np.column_stack([vertex[key] for key in ('x', 'y', 'z')])
    return cKDTree(xyz)


def project_many(xyz, w2v, intrinsics):
    viewed = np.einsum('vab,nb->nva', w2v[:, :3, :3], xyz) + w2v[None, :, :3, 3]
    q = np.einsum('vab,nvb->nva', intrinsics, viewed)
    uv = q[..., :2] / np.maximum(q[..., 2:3], 1e-8)
    return uv, viewed[..., 2]


def ray(uv, k_inverse, rotation):
    d = rotation.T @ (k_inverse @ np.r_[uv, 1.])
    return d/np.linalg.norm(d)


class FrameGeometry:
    def __init__(self, views, poses, cloud, floor=None):
        self.views = views
        self.cloud = cloud
        self.floor = floor
        self.w2v = np.stack([v.world_to_view(poses[v.serial]) for v in views])
        self.k = np.stack([v.k for v in views])
        self.ki = np.stack([v.ki for v in views])
        self.centers = -np.einsum('vba,vb->va', self.w2v[:, :3, :3], self.w2v[:, :3, 3])
        self.head = np.array([v.serial == HEAD for v in views])
        self.devices = np.array([v.serial for v in views])
        self.pairs = np.asarray(list(combinations(range(len(views)), 2)))

    def estimate(self, uv, scores, hand, prior=None, omit=None, leg=None):
        keep = np.isfinite(uv).all(1) & (scores > .13)
        if omit is not None:
            keep &= self.devices != omit
        if keep.sum() < 2:
            return None
        mask = keep[self.pairs].all(1)
        a, b = self.pairs[mask].T
        directions = np.zeros((len(self.views), 3))
        for i in np.flatnonzero(keep):
            directions[i] = ray(uv[i], self.ki[i], self.w2v[i, :3, :3])
        da, db = directions[a], directions[b]
        cos = np.einsum('ij,ij->i', da, db)
        delta = self.centers[b]-self.centers[a]
        ad = np.einsum('ij,ij->i', da, delta)
        bd = np.einsum('ij,ij->i', db, delta)
        divisor = np.maximum(1-cos*cos, 1e-8)
        ta = (ad-cos*bd)/divisor
        tb = (cos*ad-bd)/divisor
        candidates = (self.centers[a]+ta[:, None]*da+self.centers[b]+tb[:, None]*db)/2
        good = (divisor > .002) & (ta > .15) & (tb > .15)
        good &= ((candidates > [-.87, -.79, .24]) & (candidates < [.83, 1.45, 1.72])).all(1)
        if prior is not None and np.isfinite(prior).all():
            good &= np.linalg.norm(candidates-prior, axis=1) < (.24 if hand else .43)
        if leg is not None:
            good &= self.leg_gate(candidates, leg)
        candidates = candidates[good]
        if not len(candidates):
            return None
        reproj, depth = project_many(candidates, self.w2v, self.k)
        errors = np.linalg.norm(reproj-uv[None], axis=2)
        gate = np.where(self.head, 13., 17.) if hand else np.full(len(uv), 23.)
        support = (errors < gate) & (depth > .15) & keep[None]
        strength = scores*np.where(self.head & hand, 1.45, 1.)
        merit = np.sum(np.where(support, strength[None]*(1-.36*np.minimum(errors/gate, 1)), 0), axis=1)
        merit -= np.minimum(self.cloud.query(candidates)[0]/(.041 if hand else .075), 3)*.33
        if prior is not None and np.isfinite(prior).all():
            merit -= np.minimum(np.linalg.norm(candidates-prior, axis=1)/(.08 if hand else .14), 3)*.13
        merit[support.sum(1) < 2] = -np.inf
        best = np.argmax(merit)
        if not np.isfinite(merit[best]):
            return None
        x = candidates[best]
        mask = support[best]
        # Reweight projected rays and avoid letting very oblique outliers pull
        # the result away from the supported pair.
        eye_dist = np.linalg.norm(x-self.centers, axis=1)
        ortho = np.eye(3)[None]-directions[:, :, None]*directions[:, None, :]
        weight = strength[mask]/np.maximum(eye_dist[mask]**2, .13)
        weight /= 1+(errors[best, mask]/(7 if hand else 12))**2
        matrices = ortho[mask]*weight[:, None, None]
        fitted = np.linalg.solve(matrices.sum(0)+np.eye(3)*1e-9,
                                 np.einsum('ijk,ik->j', matrices, self.centers[mask]))
        u, z = project_many(fitted[None], self.w2v, self.k)
        res = np.linalg.norm(u[0]-uv, axis=1)
        final = (res < gate) & (z[0] > .15) & keep
        if (final.sum() < 2 or np.linalg.norm(x-fitted) > .08
                or (leg is not None and not self.leg_gate(fitted[None], leg)[0])):
            fitted, res, final = x, errors[best], mask
        return fitted, final, res[final]

    def cloud_ray(self, uv, weights, prior, hand, leg=None):
        if prior is None or not np.isfinite(prior).all():
            return None
        ids = self.cloud.query_ball_point(prior, .105 if hand else .175)
        if len(ids) < 5:
            return None
        p = self.cloud.data[ids]
        if leg is not None:
            p = p[self.leg_gate(p, leg)]
        if len(p) < 5:
            return None
        u, z = project_many(p, self.w2v, self.k)
        errors = np.linalg.norm(u-uv[None], axis=2)
        available = (weights > .24) & np.isfinite(uv).all(1)
        gate = np.where(self.head, 8., 10.) if hand else np.full(len(weights), 13.)
        using = (errors < gate) & available[None] & (z > .15)
        if not using.any():
            return None
        score = np.sum(np.where(using, weights[None]*(1-.45*np.minimum(errors/gate, 1)), 0), axis=1)
        score -= .30*np.linalg.norm(p-prior, axis=1)/(.045 if hand else .08)
        i = int(np.argmax(score))
        if score[i] < .05 or not using[i].any():
            return None
        # Adopt the supported surface depth while preserving the observed 2D
        # landmark ray. Depth blends with the prior because a joint can sit
        # inside the visible surface.
        idx = np.argmax(np.where(using[i], weights*np.where(self.head & hand, 1.3, 1.), 0))
        d = ray(uv[idx], self.ki[idx], self.w2v[idx, :3, :3])
        distance = (.72*p[i]+.28*prior-self.centers[idx]) @ d
        point = self.centers[idx]+distance*d
        return point if leg is None or self.leg_gate(point[None], leg)[0] else None

    def leg_gate(self, points, leg):
        joint, hip = leg
        normal, offset = self.floor
        height = offset-points @ normal
        height_range = {11: (.24, .76), 13: (.045, .24), 15: (-.07, .135), 17: (-.07, .14)}
        lower, upper = height_range[11+2*((joint-11)//2)]
        ok = (height >= lower) & (height <= upper)
        if np.isfinite(hip).all():
            delta = points-hip
            horizontal = delta-(delta @ normal)[:, None]*normal
            ok &= np.linalg.norm(horizontal, axis=1) < (.44 if joint < 13 else .58)
            if joint in (11, 12):
                length = np.linalg.norm(delta, axis=1)
                ok &= (length > .21) & (length < .66)
        return ok

    def floor_lift(self, uv, scores, leg, prior):
        joint, hip = leg
        normal, offset = self.floor
        height = .095 if joint < 15 else (.035 if joint < 17 else .022)
        keep = np.flatnonzero((scores > .25) & np.isfinite(uv).all(1))
        candidates = []
        for i in keep:
            direction = ray(uv[i], self.ki[i], self.w2v[i, :3, :3])
            slope = direction @ normal
            if slope > .09:
                length = (offset-height-self.centers[i] @ normal)/slope
                if length > .15:
                    candidates.append(self.centers[i]+length*direction)
        p = np.asarray(candidates).reshape(-1, 3)
        if not len(p):
            return None
        p = p[self.leg_gate(p, leg)]
        if not len(p):
            return None
        errors = np.linalg.norm(project_many(p, self.w2v, self.k)[0]-uv[None], axis=2)
        support = (errors < 20.) & (scores > .25)[None]
        merit = np.sum(np.where(support, scores[None]*(1-.35*errors/20.), 0), axis=1)
        merit -= np.minimum(self.cloud.query(p)[0], .20)*4.
        if prior is not None and np.isfinite(prior).all():
            distance = np.linalg.norm(p-prior, axis=1)
            merit -= np.minimum(distance, .45)*2.
        idx = np.argmax(merit)
        if merit[idx] <= .04:
            return None
        return p[idx], support[idx].sum()


def blank(n):
    return (np.full((n, 3), np.nan), np.zeros(n, dtype=np.uint8),
            np.zeros(n, dtype=np.uint8), np.full(n, np.nan))


def record(arrays, joint, p, source, cameras=0, residual=np.nan):
    points, method, support, error = arrays
    points[joint], method[joint], support[joint], error[joint] = p, source, cameras, residual


def body_frame(geo, detect, prev):
    arrays = blank(len(BODY_NAMES))
    obs = detect[:, BODY_MP, :2]
    confidence = np.nan_to_num(detect[:, BODY_MP, 2], nan=0)
    for j in range(len(BODY_MP)):
        w = np.where(confidence[:, j] >= .28, confidence[:, j], 0)
        prior = prev[j] if prev is not None else None

        leg = (j, arrays[0][9+(j-11)%2]) if j >= 11 and geo.floor is not None else None
        match = geo.estimate(obs[:, j], w, False, prior, leg=leg)
        if match is not None:
            point, inliers, error = match
            record(arrays, j, point, DIRECT, inliers.sum(), np.median(error))
        else:

            p = geo.cloud_ray(obs[:, j], w, prior, False, leg=leg)
            if p is not None:
                record(arrays, j, p, CLOUD, 1)
            elif leg is not None and j >= 13:
                lifted = geo.floor_lift(obs[:, j], w, leg, prior)
                if lifted is not None:
                    record(arrays, j, lifted[0], FLOOR, lifted[1])
    return arrays


def assign_hands(geo, body, det, previous):
    hand = det['hand']
    label = det['handedness']
    pose2d = det['body']
    output = np.full((len(geo.views), 2), -1, dtype=int)
    wrists = body[0][[7, 8]].copy()
    for s in range(2):
        if not np.isfinite(wrists[s]).all() and previous is not None:
            wrists[s] = previous[s, 0]
    projection, _ = project_many(wrists, geo.w2v, geo.k)
    for v in range(len(geo.views)):
        available = np.flatnonzero(np.isfinite(hand[v, :, 0]).all(1))
        if not len(available):
            continue
        estimates = projection[:, v].copy()
        for s, k in enumerate((15, 16)):
            if not geo.head[v] and pose2d[v, k, 2] > .38:
                z = pose2d[v, k, :2]
                estimates[s] = .65*estimates[s]+.35*z if np.isfinite(estimates[s]).all() else z
        threshold = (145 if geo.head[v] else 68)
        costs = np.full((2, len(available)), threshold*1.6)
        for j, d in enumerate(available):
            diffs = np.linalg.norm(estimates-hand[v, d, 0], axis=1)
            match_label = np.arange(2) == int(label[v, d, 0])
            costs[:, j] = np.where(np.isfinite(diffs), diffs, threshold*.6)
            costs[:, j] += (~match_label)*threshold*.13*label[v, d, 1]
            if previous is not None and np.isfinite(previous[:, 0]).all():
                next_uv, _ = project_many(previous[:, 0], geo.w2v[v:v+1], geo.k[v:v+1])
                costs[:, j] += .16*np.minimum(np.linalg.norm(next_uv[:, 0]-hand[v, d, 0], axis=1), threshold)
        if len(available) == 2:
            choices = [(costs[0, 0]+costs[1, 1], (0, 1)),
                       (costs[0, 1]+costs[1, 0], (1, 0))]
            for s, j in enumerate(min(choices)[1]):
                if costs[s, j] < threshold:
                    output[v, s] = available[j]
        else:
            s = np.argmin(costs[:, 0])
            if costs[s, 0] < threshold:
                output[v, s] = available[0]
    return output


def fitted_hand_shape(geo, uv, local, measured, wrist_prior):
    options = []
    valid = np.isfinite(uv[:, 0]).all(1)
    for v in np.flatnonzero(valid):
        ok, r, t = cv2.solvePnP(local[v].astype(float), uv[v].astype(float),
                                geo.k[v], None, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            continue
        rot, _ = cv2.Rodrigues(r)
        x = local[v] @ rot.T + t.ravel()
        if x[:, 2].min() <= .12:
            continue
        px = x[:, :2]/x[:, 2:3]*geo.k[v, 0, 0]+geo.k[v, :2, 2]
        loss = np.median(np.linalg.norm(px-uv[v], axis=1))
        if loss > 16:
            continue
        world = (x-geo.w2v[v, :3, 3]) @ geo.w2v[v, :3, :3]
        wrist = wrist_prior if np.isfinite(wrist_prior).all() else world[0]
        world = world-world[0]+wrist
        keep = np.isfinite(measured).all(1)
        if keep.sum() >= 4:
            source, dst = world[keep], measured[keep]
            ca, cb = source.mean(0), dst.mean(0)
            a, b = source-ca, dst-cb
            u, sv, vt = np.linalg.svd(a.T @ b)
            corr = np.eye(3)
            corr[-1, -1] = np.linalg.det(u @ vt)
            scale = np.clip((sv*np.diag(corr)).sum()/max((a*a).sum(), 1e-9), .72, 1.35)
            world = (world-ca) @ (u @ corr @ vt)*scale + cb
            loss += 180*np.median(np.linalg.norm(world[keep]-measured[keep], axis=1))
        if not np.isfinite(world).all() or np.linalg.norm(world[0]-wrist) > .10:
            continue
        options.append((float(loss)+(0 if geo.head[v] else 3.), world))
    return min(options, key=lambda x: x[0])[1] if options else None


def hand_frame(geo, det, assigned, wrist, previous):
    arrays = blank(21)
    ids = np.clip(assigned, 0, 1)
    uv = det['hand'][np.arange(len(ids)), ids].copy()
    local = det['local_hand'][np.arange(len(ids)), ids]
    uv[assigned < 0] = np.nan
    weights = np.where(assigned >= 0, .85, 0)
    for j in range(21):
        temporal = previous[j] if previous is not None else None
        prior = wrist if j == 0 and np.isfinite(wrist).all() else temporal
        item = geo.estimate(uv[:, j], weights, True, prior)
        if item is not None:
            p, inliers, error = item
            # Grossly wrong finger correspondences can still triangulate in
            # two views. A reachable wrist-centered volume rejects those.
            anchor = arrays[0][0] if np.isfinite(arrays[0][0]).all() else wrist
            if j and np.isfinite(anchor).all() and np.linalg.norm(p-anchor) > .26:
                continue
            record(arrays, j, p, DIRECT, inliers.sum(), np.median(error))
    root = arrays[0][0] if np.isfinite(arrays[0][0]).all() else wrist
    template = fitted_hand_shape(geo, uv, local, arrays[0], root)
    for j in np.flatnonzero(~np.isfinite(arrays[0]).all(1)):
        prior = template[j] if template is not None else (previous[j] if previous is not None else None)
        p = geo.cloud_ray(uv[:, j], weights, prior, True)
        if p is not None:
            record(arrays, j, p, CLOUD, 1)
        elif template is not None:
            record(arrays, j, template[j], MODEL, int((assigned >= 0).sum()))
    return arrays


def carry(current, previous):
    if previous is None:
        return current.copy()
    return np.where(np.isfinite(current), current, previous)


def smooth_tracks(points, sources, cameras, errors, hand=False):
    t = np.arange(len(points))
    for j in range(points.shape[1]):
        p = points[:, j]
        valid = np.isfinite(p).all(1)
        if not valid.any():
            raise ValueError(f'Joint {j} has no estimate in the whole sequence')
        idx = np.flatnonzero(valid)
        # Reject an isolated discontinuity unless two adjacent observations
        # also support it. This operates before filling temporal gaps.
        for k in range(1, len(idx)-1):
            a, b, c = idx[k-1:k+2]
            if c-a > 4:
                continue
            mid = p[a]+(p[c]-p[a])*(b-a)/(c-a)
            limit = (.055 if hand else .090)
            if np.linalg.norm(p[b]-mid) > limit and np.linalg.norm(p[c]-p[a]) < limit*.9:
                valid[b] = False
        idx = np.flatnonzero(valid)
        for axis in range(3):
            p[:, axis] = np.interp(t, idx, p[idx, axis])
        p[:] = gaussian_filter1d(p, .60 if hand else .72, axis=0, mode='nearest')
        sources[~valid, j] = TEMPORAL
        cameras[~valid, j] = 0
        errors[~valid, j] = np.nan


def enforce_hand_lengths(hand, methods):
    for a, b in HAND_EDGES:
        p, q = hand[:, a], hand[:, b]
        length = np.linalg.norm(q-p, axis=1)
        good = (methods[:, a] == DIRECT) & (methods[:, b] == DIRECT) & (length > .008) & (length < .095)
        if good.sum() < 12:
            continue
        typical = np.median(length[good])
        # Limit anatomically implausible stretches without forcing all bones
        # to match a fixed template. Wrist is never moved.
        limited = length.clip(typical*.64, typical*1.45)
        factor = np.divide(limited, length, out=np.ones_like(length), where=length > 1e-6)
        q[:] = p+(q-p)*factor[:, None]


def stabilize_legs(body, floor):
    points, source, cameras, error = body
    original = points[:, 11:19].copy()
    normal, _ = floor
    lower = points[:, 11:19]
    median = median_filter(lower, size=(5, 1, 1), mode='nearest')
    outlier = np.linalg.norm(lower-median, axis=2) > .069
    lower[outlier] = median[outlier]
    lower[:] = gaussian_filter1d(lower, 1., axis=0, mode='nearest')

    for side in range(2):
        hip, knee, ankle, heel, toe = (points[:, j+side] for j in (9, 11, 13, 15, 17))
        thigh_now = np.linalg.norm(knee-hip, axis=1)
        shank_now = np.linalg.norm(ankle-knee, axis=1)
        thigh_length = np.clip(np.median(thigh_now), .36, .52)
        shank_length = np.clip(np.median(shank_now), .36, .51)
        axis = ankle-hip
        d = np.linalg.norm(axis, axis=1)
        axis /= np.maximum(d[:, None], 1e-8)
        along = (d*d+thigh_length**2-shank_length**2)/np.maximum(2*d, 1e-8)
        along = along.clip(0, d)
        base = hip+along[:, None]*axis
        bend = knee-base
        bend -= np.sum(bend*axis, axis=1)[:, None]*axis
        radius = np.sqrt(np.maximum(thigh_length**2-along**2, 0))
        target = base+radius[:, None]*bend/np.maximum(np.linalg.norm(bend, axis=1)[:, None], 1e-8)
        inconsistent = (abs(thigh_now-thigh_length) > .085) | (abs(shank_now-shank_length) > .085)
        knee[inconsistent] += .78*(target[inconsistent]-knee[inconsistent])

        # A foot observed by only one camera can jump to the table leg or a
        # nearby surface. Cap heel/toe offsets from their own ankle using a
        # direction estimated from the visible shoe, with a temporal median.
        direction = toe-heel
        direction -= (direction @ normal)[:, None]*normal
        length = np.linalg.norm(direction, axis=1)
        candidate = (length > .13) & (length < .34)
        if candidate.any():
            t = np.arange(len(points))
            for j in range(3):
                direction[:, j] = np.interp(t, t[candidate],
                                             direction[candidate, j]/length[candidate])
            direction = gaussian_filter1d(direction, 1.4, axis=0, mode='nearest')
            direction /= np.maximum(np.linalg.norm(direction, axis=1)[:, None], 1e-8)
            heel_distance = np.linalg.norm(heel-ankle, axis=1)
            toe_distance = np.linalg.norm(toe-ankle, axis=1)
            rebuild = (length < .10) | (length > .34) | (heel_distance > .20) | (toe_distance > .29)
            heel_target = ankle-direction*.075+normal*.065
            toe_target = ankle+direction*.165+normal*.072
            heel[rebuild] = .18*heel[rebuild]+.82*heel_target[rebuild]
            toe[rebuild] = .18*toe[rebuild]+.82*toe_target[rebuild]
    changed = np.linalg.norm(lower-original, axis=2) > .045
    source[:, 11:19][changed] = KINEMATIC
    cameras[:, 11:19][changed] = 0
    error[:, 11:19][changed] = np.nan


def group(records):
    return [np.stack(parts) for parts in zip(*records)]


def packed(arrays, i):
    points, source, cameras, err = arrays
    return dict(xyz_m=points[i].round(6).tolist(),
                source=[SOURCE_NAMES[int(s)] for s in source[i]],
                supporting_images=cameras[i].tolist(),
                reprojection_px=[float(round(e, 3)) if np.isfinite(e) else None for e in err[i]])


def run(root, reconstructed, detections, output, sample):
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((reconstructed / 'poses.json').read_text())
    stats = json.loads((reconstructed / 'pointcloud_stats.json').read_text())
    static = stats['static_count']
    floor = np.asarray(stats['floor_fit']['normal']), stats['floor_fit']['offset_m']
    frames = metadata['frames']
    if sample:
        frames = [f for f in frames if f['frame_index'] in sample]
    elif [f['frame_index'] for f in frames] != list(range(START, STOP, STEP)):
        raise ValueError('Reconstruction has an unexpected time grid')
    views = views_from_dataset(root)
    body_history, hand_history = [], [[], []]
    counts = np.zeros((len(views), 2), int)
    last_body, last_hands = None, None
    for i, frame in enumerate(frames, 1):
        number = frame['frame_index']
        with np.load(detections / f'{number:06d}.npz') as data:
            det = dict(data)
        poses = {s: np.asarray(t) for s, t in frame['camera_to_room'].items()}
        geo = FrameGeometry(views, poses, decode_cloud(reconstructed/'pointclouds'/f'{number:06d}.ply', static), floor)
        body = body_frame(geo, det['body'], last_body)
        choice = assign_hands(geo, body, det, last_hands)
        counts += (choice >= 0)
        hands = [hand_frame(geo, det, choice[:, s], body[0][7+s],
                            last_hands[s] if last_hands is not None else None) for s in range(2)]
        body_history.append(body)
        for s, hand in enumerate(hands):
            hand_history[s].append(hand)
        last_body = carry(body[0], last_body)
        last_hands = carry(np.stack([h[0] for h in hands]), last_hands)
        if i % 25 == 0 or i == len(frames):
            print(f'Metric skeletons {i}/{len(frames)} · {number}', flush=True)

    body = group(body_history)
    hands = [group(h) for h in hand_history]
    for side, hand in enumerate(hands):
        w = 7+side
        # Both skeletons share the higher quality geometry at the seam.
        use_hand = (hand[1][:, 0] == DIRECT) | ~np.isfinite(body[0][:, w]).all(1)
        use_hand &= np.isfinite(hand[0][:, 0]).all(1)
        for bp, hp in zip(body, hand, strict=True):
            bp[use_hand, w] = hp[use_hand, 0]
        use_body = ~use_hand & np.isfinite(body[0][:, w]).all(1)
        delta = body[0][use_body, w]-hand[0][use_body, 0]
        delta = np.nan_to_num(delta)
        near = np.linalg.norm(delta, axis=1) <= .12
        hand[0][np.flatnonzero(use_body)[near], 1:] += delta[near, None]
        for bp, hp in zip(body, hand, strict=True):
            hp[use_body, 0] = bp[use_body, w]

    for h in hands:
        smooth_tracks(*h, hand=True)
        enforce_hand_lengths(h[0], h[1])
    for s in range(2):
        for b, h in zip(body, hands[s], strict=True):
            b[:, 7+s] = h[:, 0]
    for j, pair in [(19, (3, 4)), (20, (9, 10))]:
        body[0][:, j] = body[0][:, pair].mean(1)
        body[1][:, j] = DERIVED
    smooth_tracks(*body)
    stabilize_legs(body, floor)
    for side, hand in enumerate(hands):
        for b, h in zip(body, hand, strict=True):
            b[:, 7+side] = h[:, 0]
    body[0][:, 19] = body[0][:, [3, 4]].mean(1)
    body[0][:, 20] = body[0][:, [9, 10]].mean(1)
    records = [dict(frame_index=f['frame_index'], time_s=f['time_s'],
                    timestamp_ns=f['timestamp_ns'], body=packed(body, i),
                    left_hand=packed(hands[0], i), right_hand=packed(hands[1], i))
               for i, f in enumerate(frames)]
    out = dict(coordinate_system=metadata['frame'], units='m', nominal_rate_hz=10,
               body_joint_names=BODY_NAMES, hand_joint_names=HAND_NAMES,
               body_edges=BODY_EDGES, hand_edges=HAND_EDGES, frames=records)
    (output/'tracking.json').write_text(json.dumps(out, ensure_ascii=False, allow_nan=False))
    quality = dict(sample_count=len(frames),
                   hand_assignment_counts={f'{v.serial}/{v.eye}': count.tolist() for v, count in zip(views, counts)})
    for key, v in zip(('body', 'left_hand', 'right_hand'), [body]+hands):
        histogram = Counter(SOURCE_NAMES[int(s)] for s in v[1].ravel())
        errors = v[3][np.isfinite(v[3])]
        step = np.linalg.norm(np.diff(v[0], axis=0), axis=2)
        quality[key] = dict(method_counts=histogram,
                            reprojection_px=summarize(errors) if len(errors) else None,
                            step_m=summarize(step.ravel()) if step.size else None,
                            by_joint={name: dict(Counter(SOURCE_NAMES[int(s)] for s in v[1][:, j]))
                                      for j, name in enumerate(BODY_NAMES if key == 'body' else HAND_NAMES)})
    (output/'tracking_validation.json').write_text(json.dumps(quality, indent=2))
    print(json.dumps({k: v['method_counts'] for k, v in quality.items()
                      if isinstance(v, dict) and 'method_counts' in v}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'reconstructed', 'detections', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--sample', type=int, nargs='+')
    run(**vars(p.parse_args()))
