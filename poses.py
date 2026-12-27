"""Register fixed rigs to a common room and localize the head camera."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp

from extract import dataset, HEAD, START, STOP, STEP, STATIC, TOPICS
from geometry import (Features, apply, camera_model, fit_pose, inverse, match,
                      project, stereo_features, transform)

REFERENCE = 'AZEG9610014'


def get_features(args):
    cache, serial, index, model, count = args
    cv2.setNumThreads(1)
    cv2.setRNGSeed(index + 1)
    p = cache / 'features' / f'{serial}_{index}_{count}.npz'
    if p.exists():
        with np.load(p) as z:
            return Features(**z)
    features = stereo_features(cache, serial, index, model, count)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **vars(features))
    return features


def static_edges(fixed, features, models):
    all_pairs = {}
    edges = []
    for a, b in itertools.combinations(fixed, 2):
        fa, fb = features[a], features[b]
        m = match(fa.desc, fb.desc, .84)
        ma, mb = m.T
        ab = fit_pose(fa.xyz[ma], fb.uv[mb], fb.norm[mb], models[b][0][0], 5.)
        ba = fit_pose(fb.xyz[mb], fa.uv[ma], fa.norm[ma], models[a][0][0], 5.)
        counts = [len(h[1]) if h else 0 for h in (ab, ba)]
        print(f'{a} <-> {b}: {len(m)} descriptor matches, PnP inliers {counts}', flush=True)
        if max(counts) < 13:
            continue
        useful = np.unique(np.concatenate([j[1] for j in (ab, ba) if j]))
        all_pairs[a, b] = m[useful]
        rel = ab[0] if counts[0] >= counts[1] else inverse(ba[0])
        edges.append((max(counts), a, b, rel))
    state = {REFERENCE: np.eye(4)}
    while len(state) < len(fixed):
        for _, a, b, rel in sorted(edges, key=lambda x: x[0], reverse=True):
            if (a in state) ^ (b in state):
                if a in state:
                    state[b] = state[a] @ rel
                else:
                    state[a] = state[b] @ inverse(rel)
                break
        else:
            raise RuntimeError('Static feature registration graph is disconnected')
    return state, all_pairs


def fast_project(xyz, k, d):
    x, y, z = xyz.T
    rad = np.maximum(np.hypot(x, y), 1.e-10)
    theta = np.arctan2(rad, np.maximum(z, 1.e-5))
    t2 = theta**2
    r = theta * (1 + t2 * (d[0] + t2 * (d[1] + t2 * (d[2] + t2 * d[3])))) / rad
    return np.column_stack((k[0, 0] * x * r + k[0, 2], k[1, 1] * y * r + k[1, 2]))


def optimize_static(initial, pairs, features, models):
    moving = sorted(set(initial) - {REFERENCE})
    points = []
    obs = {s: [[], [], [], []] for s in initial}
    for (a, b), matches in pairs.items():
        fa, fb = features[a], features[b]
        for ia, ib in matches:
            xa = apply(initial[a], fa.xyz[ia])
            xb = apply(initial[b], fb.xyz[ib])
            x = xa if np.isfinite(xa).all() else xb
            if not np.isfinite(x).all():
                continue
            for s, j in [(a, ia), (b, ib)]:
                q = apply(inverse(initial[s]), x)
                if q[2] <= .1 or np.linalg.norm(project(q[None], models[s][0][0])[0] -
                                                  features[s].uv[j]) > 24:
                    break
            else:
                idx = len(points)
                points.append(x)
                for s, i in [(a, ia), (b, ib)]:
                    obs[s][0].append(idx)
                    obs[s][1].append(features[s].uv[i])
                    if np.isfinite(features[s].right_uv[i]).all():
                        obs[s][2].append(idx)
                        obs[s][3].append(features[s].right_uv[i])
    assert len(points) >= 40, 'Insufficient shared static landmarks'
    observations = {s: (np.array(o[0], int), np.array(o[1]).reshape(-1, 2),
                        np.array(o[2], int), np.array(o[3]).reshape(-1, 2)) for s, o in obs.items()}
    offset = 6 * len(moving)
    x0 = np.empty(offset + 3 * len(points))
    x0[offset:] = np.array(points).ravel()
    for n, s in enumerate(moving):
        w2c = inverse(initial[s])
        x0[n*6:n*6+6] = np.r_[Rotation.from_matrix(w2c[:3, :3]).as_rotvec(), w2c[:3, 3]]

    def unpack(params):
        state = {REFERENCE: np.eye(4)}
        for n, s in enumerate(moving):
            p = params[6*n:6*n+6]
            state[s] = transform(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:])
        return state, params[offset:].reshape(-1, 3)

    def residual(params):
        state, xyz = unpack(params)
        errors = []
        for s, (a, uv, b, right_uv) in observations.items():
            model, right = models[s]
            left = apply(state[s], xyz[a])
            right_xyz = apply(right @ state[s], xyz[b])
            errors.extend([(fast_project(left, *model[0]) - uv).ravel(),
                           (fast_project(right_xyz, *model[1]) - right_uv).ravel()])
        return np.concatenate(errors)

    pattern = lil_matrix((len(residual(x0)), len(x0)), dtype=np.int8)
    row = 0
    for s, (a, _, b, _) in observations.items():
        for j in np.r_[a, b]:
            pattern[row:row+2, offset+3*j:offset+3*j+3] = 1
            if s in moving:
                n = moving.index(s)
                pattern[row:row+2, 6*n:6*n+6] = 1
            row += 2
    solution = least_squares(residual, x0, jac_sparsity=pattern.tocsr(), loss='soft_l1',
                             f_scale=2., x_scale='jac', max_nfev=70, ftol=1e-5)
    error = np.linalg.norm(residual(solution.x).reshape(-1, 2), axis=1)
    state, xyz = unpack(solution.x)
    report = {'landmarks': len(points), 'observations': len(error),
              'median_pixel': float(np.median(error)), 'p90_pixel': float(np.percentile(error, 90))}
    print('Fixed camera bundle adjustment:', report, flush=True)
    # Add refined cross-rig landmarks back to the descriptor map; stereo-only
    # landmarks provide additional coverage elsewhere in the room.
    maps = {}
    for s, f in features.items():
        positions = apply(inverse(state[s]), f.xyz)
        idx, uv, _, _ = observations[s]
        if len(uv):
            from scipy.spatial import cKDTree
            distances, nearest = cKDTree(f.uv).query(uv)
            valid = (distances < .01) & (np.linalg.norm(fast_project(
                apply(state[s], xyz[idx]), *models[s][0][0]) - uv, axis=1) < 4)
            positions[nearest[valid]] = xyz[idx[valid]]
        maps[s] = positions
    return {s: inverse(t) for s, t in state.items()}, maps, report


def unique_correspondences(features, ref, world, ratio):
    pairs = match(features.desc, ref.desc, ratio)
    if not len(pairs):
        return np.empty(0, dtype=int), np.empty((0, 3))
    a, b = pairs.T
    ok = np.isfinite(world[b]).all(1)
    return a[ok], world[b[ok]]


def absolute_pose(feature, references, model, threshold=5.):
    best = None
    collections = []
    for ref, world in references:
        ids, xyz = unique_correspondences(feature, ref, world, .76)
        collections.append((ids, xyz))
    if not collections:
        return None
    # Pool independent views. A true pose must explain the maximum number of
    # distinct image features, not multiple matches of the same feature.
    all_ids = np.concatenate([v[0] for v in collections])
    all_xyz = np.concatenate([v[1] for v in collections])
    for ids, xyz in [(all_ids, all_xyz)]:
        if len(ids) < 12:
            continue
        result = fit_pose(xyz, feature.uv[ids], feature.norm[ids], model, threshold)
        if result:
            pose, inliers, err = result
            count = len(np.unique(ids[inliers]))
            if best is None or count > best[1]:
                best = pose, count, float(np.median(err))
    return best


def trajectory_refinement(frames, absolute, increments):
    """Fit metric inter-frame stereo motion and independent room pose anchors."""
    measured = sorted(absolute)
    if not measured:
        raise RuntimeError('No head poses could be registered against the room')
    initial = {}
    for frame in frames:
        i = int(np.searchsorted(measured, frame))
        a = measured[max(0, i-1)]
        b = measured[min(len(measured)-1, i)]
        ta, tb = absolute[a][0], absolute[b][0]
        if a == b:
            initial[frame] = ta
        else:
            u = (frame-a)/(b-a)
            rot = Slerp([0., 1.], Rotation.from_matrix([ta[:3, :3], tb[:3, :3]]))(
                [u]).as_matrix()[0]
            initial[frame] = transform(rot, (1-u)*ta[:3, 3]+u*tb[:3, 3])
    lookup = {s: i for i, s in enumerate(frames)}
    x0 = np.array([np.r_[initial[f][:3, 3],
                        Rotation.from_matrix(initial[f][:3, :3]).as_rotvec()] for f in frames])
    index_a = np.array([lookup[f] for f in measured])
    abs_t = np.array([absolute[f][0][:3, 3] for f in measured])
    abs_r = np.array([absolute[f][0][:3, :3] for f in measured])
    weight_a = np.array([min(2., max(.65, (absolute[f][1]/22)**.65)) for f in measured])[:, None]
    relative = list(increments)
    index_b = np.array([lookup[b] for a, b in relative])
    index_c = np.array([lookup[a] for a, b in relative])
    rel_t = np.array([increments[k][0][:3, 3] for k in relative])
    rel_r = np.array([increments[k][0][:3, :3] for k in relative])
    weight_r = np.array([min(6., max(2., increments[k][1]/32)) for k in relative])[:, None]
    pattern = lil_matrix((6*(len(measured)+len(relative)), x0.size), dtype=np.int8)
    for j, indexes in enumerate([(i,) for i in index_a] + list(zip(index_c, index_b))):
        for i in indexes:
            pattern[6*j:6*j+6, 6*i:6*i+6] = 1

    def residual(params):
        q = params.reshape(-1, 6)
        position, rotation = q[:, :3], Rotation.from_rotvec(q[:, 3:]).as_matrix()
        dt = position[index_a]-abs_t
        da = Rotation.from_matrix(abs_r.transpose(0, 2, 1) @ rotation[index_a]).as_rotvec()
        if not relative:
            return (np.c_[dt, .65*da]*weight_a).ravel()
        rc = rotation[index_c].transpose(0, 2, 1)
        local = np.einsum('nij,nj->ni', rc, position[index_b]-position[index_c])
        diff_rot = Rotation.from_matrix(rel_r.transpose(0, 2, 1) @ rc @
                                        rotation[index_b]).as_rotvec()
        return np.vstack([np.c_[dt, .65*da]*weight_a,
                          np.c_[local-rel_t, .8*diff_rot]*weight_r]).ravel()

    solved = least_squares(residual, x0.ravel(), jac_sparsity=pattern.tocsr(),
                           loss='soft_l1', f_scale=.035, max_nfev=65, ftol=1e-5)
    q = solved.x.reshape(-1, 6)
    results = {}
    for i, f in enumerate(frames):
        xyz = q[i, :3]
        pose = transform(Rotation.from_rotvec(q[i, 3:]).as_matrix(), xyz)
        stats = {'method': 'interpolated'}
        edge = (frames[i-1], f) if i else None
        if edge in increments:
            stats = dict(method='stereo_odometry', odometry_inliers=increments[edge][1],
                         odometry_median_pixel=increments[edge][2])
        if f in absolute:
            t, count, error = absolute[f]
            stats.update(method='room_landmark', room_inliers=count, room_median_pixel=error,
                         room_anchor_adjustment_m=float(np.linalg.norm(t[:3, 3]-xyz)))
        results[f] = pose, stats
    return results


def solve_head(cache, fixed_maps, calibration, jobs):
    frames = list(range(START, STOP, STEP))
    model = calibration[0][0]
    absolute = {}
    increments = {}
    last = None
    tasks = [(cache, HEAD, f, calibration, 2800) for f in frames]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for frame, feature in zip(frames, pool.map(get_features, tasks, chunksize=2)):
            result = absolute_pose(feature, fixed_maps, model)
            if result and result[1] >= 12 and np.linalg.norm(result[0][:3, 3]) < 3.5:
                absolute[frame] = result
            if last:
                last_frame, last_feature = last
                ids, xyz = unique_correspondences(feature, last_feature, last_feature.xyz, .78)
                if len(ids) >= 20:
                    local = (fit_pose(xyz, feature.uv[ids], feature.norm[ids], model, 3.2,
                                      prediction=np.eye(4)) or
                             fit_pose(xyz, feature.uv[ids], feature.norm[ids], model, 3.2))
                    if local:
                        pose, inliers, error = local
                        count = len(np.unique(ids[inliers]))
                        angle = Rotation.from_matrix(pose[:3, :3]).magnitude()
                        if count >= 18 and np.linalg.norm(pose[:3, 3]) < .25 and angle < .65:
                            increments[last_frame, frame] = pose, count, float(np.median(error))
            last = frame, feature
            if frame % 150 == 0:
                print(f'Head features {frame}: {len(absolute)} room anchors, '
                      f'{len(increments)} stereo increments', flush=True)
    return trajectory_refinement(frames, absolute, increments)


def validate_static(fixed, state, models, cache, jobs):
    tasks = [(cache, s, STATIC[1], models[s], 6500) for s in fixed]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        features = dict(zip(fixed, pool.map(get_features, tasks)))
    measurements = {}
    for a, b in itertools.permutations(fixed, 2):
        fa, fb = features[a], features[b]
        ia, ib = match(fa.desc, fb.desc, .75).T
        xb = apply(inverse(state[b]) @ state[a], fa.xyz[ia])
        errors = np.linalg.norm(project(xb, models[b][0][0]) - fb.uv[ib], axis=1)
        # Descriptor matches outside the broad geometric gate are mostly
        # unrelated features. Report the gate and all retained sample counts.
        use = np.isfinite(errors) & (xb[:, 2] > 0) & (errors < 12.)
        if use.sum() >= 5:
            measurements[f'{a} -> {b}'] = dict(
                count=int(use.sum()), median_px=float(np.median(errors[use])),
                p90_px=float(np.percentile(errors[use], 90)))
    return dict(frame=STATIC[1], inlier_gate_px=12., directed_pairs=measurements)


def run(root, cache, out, jobs, fixed_only):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(33)
    models = {s: camera_model(cal) for s, (_, cal, _) in dataset(root).items()}
    fixed = sorted(set(models) - {HEAD})
    tasks = [(cache, s, 0, models[s], 6500) for s in fixed]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        f = dict(zip(fixed, pool.map(get_features, tasks)))
    print('Sparse metric stereo landmarks:', {s: int(np.isfinite(x.xyz[:, 2]).sum())
                                                for s, x in f.items()}, flush=True)
    initial, pairs = static_edges(fixed, f, models)
    state, worlds, report = optimize_static(initial, pairs, f, models)
    print({s: t[:3, 3].round(3).tolist() for s, t in state.items()}, flush=True)
    holdout = validate_static(fixed, state, models, cache, jobs)
    print('Held-out static validation:', holdout, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'fixed_calibration.json').write_text(json.dumps(
        dict(reference_serial=REFERENCE, reference_camera='cam_0', validation=report, held_out=holdout,
             fixed={s: t.tolist() for s, t in state.items()}), indent=2))
    if fixed_only:
        return
    capture = json.loads((cache / 'capture.json').read_text())
    references = [(f[s], worlds[s]) for s in fixed]
    tracked = solve_head(cache, references, models[HEAD], jobs)
    frames = []
    for frame in sorted(tracked):
        head, stats = tracked[frame]
        cameras = dict(state, **{HEAD: head})
        frames.append(dict(frame_index=frame, time_s=frame / 30,
                           timestamp_ns=capture['capture_ns'][HEAD][TOPICS[0]][str(frame)],
                           capture_ns={s: {e: capture['capture_ns'][s][e][str(frame)] for e in TOPICS}
                                       for s in cameras},
                           camera_to_room={s: t.tolist() for s, t in cameras.items()},
                           head_tracking=stats))
    (out / 'poses.json').write_text(json.dumps(dict(
        frame='fixed camera AZEG9610014 cam_0 frame at capture start',
        convention='right-handed, x right, y down, z forward, metres, column vectors',
        reference_per_device={s: 'cam_0 /camera/left' for s in models},
        capture_summary={k: v for k, v in capture.items() if k != 'capture_ns'},
        frames=frames), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--fixed-only', action='store_true')
    args = parser.parse_args()
    run(args.dataset, args.cache, args.out, args.jobs, args.fixed_only)
