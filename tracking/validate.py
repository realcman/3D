"""Verify tracking serialization, wrist seams, video and sampled camera holdouts."""
import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np

from extract import HEAD, START, STOP, STEP
from tracking.detect import views_from_dataset
from tracking.solve import (BODY_MP, BODY_NAMES, HAND_NAMES, FrameGeometry, assign_hands, decode_cloud, project_many)
from verify import require, summarize

GROUPS = ('body', 'left_hand', 'right_hand')
FRONT = 'AZEG9610014'


def read_track(path, reference):
    data = json.loads(path.read_text())
    frames = data['frames']
    require(data['units'] == 'm' and data['coordinate_system'] == reference['frame'],
            'Tracking and point cloud coordinate systems differ')
    track = {}
    require([f['frame_index'] for f in frames] == list(range(START, STOP, STEP)),
            'Tracking sequence differs from the 300 frames of Task 1')
    require(data['nominal_rate_hz'] == 10, 'Invalid tracking sample rate')
    for f, pose in zip(frames, reference['frames'], strict=True):
        i = f['frame_index']
        require(i == pose['frame_index'] and f['time_s'] == pose['time_s']
                and f['timestamp_ns'] == pose['timestamp_ns'], f'Mismatched time at {i}')
        joints = []
        for group in GROUPS:
            values = f[group]
            x = np.asarray(values['xyz_m'])
            require(x.shape == (21, 3) and np.isfinite(x).all(), f'Malformed {group} in frame {i}')
            require(all(len(values[k]) == 21 for k in ('source', 'supporting_images', 'reprojection_px')),
                    f'Missing confidence information in {group}, frame {i}')
            joints.append(x)
        require(np.array_equal(joints[0][7], joints[1][0])
                and np.array_equal(joints[0][8], joints[2][0]), f'Wrist seam at frame {i}')
        track[i] = joints
    return frames, track


def evaluate_holdout(root, reconstructed, detections, reference, track, config):
    views = views_from_dataset(root)
    body_test = next(i for i, v in enumerate(views) if v.serial == FRONT and v.eye == 0)
    hand_test = next(i for i, v in enumerate(views) if v.serial == HEAD and v.eye == 1)
    all_results = {k: [] for k in GROUPS}
    cloud_distances = {k: [] for k in GROUPS}
    residuals_by_joint = {k: [[] for _ in range(21)] for k in GROUPS}
    attempted = dict.fromkeys(GROUPS, 0)
    floor = np.asarray(config['floor_fit']['normal']), config['floor_fit']['offset_m']
    for f in reference['frames'][::10]:
        frame = f['frame_index']
        path = reconstructed/'pointclouds'/f'{frame:06d}.ply'
        cloud = decode_cloud(path, config['static_count'])
        geo = FrameGeometry(views, {s: np.asarray(t) for s, t in f['camera_to_room'].items()}, cloud, floor)
        with np.load(detections/f'{frame:06d}.npz') as result:
            data = dict(result)
        body, left, right = track[frame]
        for k, p in zip(GROUPS, (body, left, right)):
            cloud_distances[k].extend(1000*cloud.query(p)[0])
        body_uv = data['body'][:, BODY_MP, :2]
        body_score = np.nan_to_num(data['body'][:, BODY_MP, 2])
        for j in range(len(BODY_MP)):
            if body_score[body_test, j] < .55:
                continue
            attempted['body'] += 1
            conf = np.where(body_score[:, j] >= .28, body_score[:, j], 0)
            x = geo.estimate(body_uv[:, j], conf, False, omit=FRONT,
                             leg=(j, np.full(3, np.nan)) if j >= 11 else None)
            if x is not None:
                u, d = project_many(x[0][None], geo.w2v, geo.k)
                if d[0, body_test] > .12:
                    score = np.linalg.norm(u[0, body_test]-body_uv[body_test, j])
                    all_results['body'].append(score)
                    residuals_by_joint['body'][j].append(score)
        assignment = assign_hands(geo, (body,), data, None)
        for s, k in enumerate(GROUPS[1:]):
            chosen = assignment[:, s]
            if chosen[hand_test] < 0:
                continue
            uv = data['hand'][np.arange(len(chosen)), chosen.clip(0, 1)].copy()
            uv[chosen < 0] = np.nan
            scores = np.where(chosen >= 0, .85, 0.)
            scores[hand_test] = 0
            for j in range(21):
                attempted[k] += 1
                x = geo.estimate(uv[:, j], scores, True)
                if x is not None:
                    u, d = project_many(x[0][None], geo.w2v, geo.k)
                    if d[0, hand_test] > .12:
                        score = np.linalg.norm(u[0, hand_test]-uv[hand_test, j])
                        all_results[k].append(score)
                        residuals_by_joint[k][j].append(score)
    report = {}
    for name, results in all_results.items():
        report[name] = dict(attempted=attempted[name], triangulated=len(results),
                            reprojection_px=summarize(results) if results else None,
                            nearest_foreground_mm=summarize(cloud_distances[name]),
                            by_joint={joint: dict(count=len(res), reprojection_px=summarize(res))
                                      for joint, res in zip(BODY_NAMES if name == 'body' else HAND_NAMES,
                                                            residuals_by_joint[name]) if res})
    return report


def run(root, reconstructed, detections, output):
    cv2.setNumThreads(1)
    reference = json.loads((reconstructed/'poses.json').read_text())
    config = json.loads((reconstructed/'pointcloud_stats.json').read_text())
    info = output/'tracking_validation.json'
    report = json.loads(info.read_text())
    frames, track = read_track(output/'tracking.json', reference)
    with av.open(str(output/'tracking.mp4')) as media:
        video = media.streams.video[0]
        times = [f.time for f in media.decode(video)]
        require(video.average_rate == 10 and len(times) == len(frames), 'MP4 rate or length differs')
        require(np.allclose(times, np.arange(300)/10), 'MP4 PTS does not match the pose timeline')
        require(len(media.streams.audio) == 0, 'Unexpected audio stream')
    report['checked'] = dict(frames=len(frames), video_seconds=30., fps=10, wrist_gap_m=0.,
                             body_joint_count=21, joint_count_per_hand=21)
    report['holdout'] = evaluate_holdout(root, reconstructed, detections, reference, track, config)
    info.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(checked=report['checked'],
                          holdout={k: v['reprojection_px'] for k, v in report['holdout'].items()}),
                     indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'reconstructed', 'detections', 'output'):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
