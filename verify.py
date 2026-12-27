"""Check all exported frames and report synchronization and geometry metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path

import av
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from export import VERTEX
from extract import dataset, HEAD, START, STOP, STEP
from geometry import apply


def summarize(values):
    return {k: float(v) for k, v in zip(('min', 'median', 'p90', 'max'),
                                       np.percentile(values, [0, 50, 90, 100]))}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_ply(path):
    with path.open('rb') as f:
        require(f.readline() == b'ply\n', f'Invalid signature in {path}')
        require(f.readline() == b'format binary_little_endian 1.0\n', f'Invalid encoding in {path}')
        header = []
        for _ in range(14):
            line = f.readline().strip()
            if line == b'end_header':
                break
            require(bool(line), f'Truncated header in {path}')
            if not line.startswith(b'comment '):
                header.append(line)
        else:
            raise ValueError(f'Missing end_header in {path}')
        fields = [b'property float x', b'property float y', b'property float z',
                  b'property uchar red', b'property uchar green', b'property uchar blue']
        require(header[1:] == fields, f'PLY vertex fields changed in {path}')
        count = int(header[0].split()[-1])
        require(f.tell()+count*VERTEX.itemsize == path.stat().st_size, f'PLY size mismatch in {path}')
        vertices = np.fromfile(f, dtype=VERTEX, count=count)
        require(len(vertices) == count and count > 0, f'Invalid vertex count in {path}')
        require(all(np.isfinite(vertices[k]).all() for k in 'xyz'), f'Nonfinite vertices in {path}')
    return vertices


def geometric_checks(cache, frames, floor):
    normal, offset = np.asarray(floor['normal']), floor['offset_m']
    fixed_floor = {}
    with np.load(cache / 'dense_v2' / 'static.npz') as z:
        for s, t in frames[0]['camera_to_room'].items():
            if s == HEAD:
                continue
            points = apply(np.array(t), z[f'{s}_xyz'])
            residual = points @ normal-offset
            usable = (abs(residual) < .06) & (points[:, 2] > -.5) & (points[:, 2] < 3.)
            fixed_floor[s] = dict(count=int(usable.sum()),
                                  median_signed_m=float(np.median(residual[usable])),
                                  median_absolute_m=float(np.median(abs(residual[usable]))))
    # Surface overlap proxy sampled around the desk. Nearest-point distance
    # includes differences in individual camera visibility and is not ground truth.
    neighbor_error = []
    for f in frames[::10]:
        transforms = {s: np.array(t) for s, t in f['camera_to_room'].items()}
        index = f['frame_index']
        with np.load(cache / 'dense_v2' / f'{index:06d}.npz') as z:
            h = z[f'{HEAD}_xyz']
            head = apply(transforms[HEAD], h)
            fixed = np.concatenate([apply(t, z[f'{s}_xyz']) for s, t in transforms.items() if s != HEAD])
            select = ((head > [-.42, -.05, .40]) & (head < [.38, .55, 1.20])).all(axis=1)
            select &= np.linalg.norm(h, axis=1) < 1.1
            if select.any():
                nn = cKDTree(fixed).query(head[select][::4])[0]
                neighbor_error.extend(nn)
    return dict(floor_alignment=fixed_floor, workspace_head_to_fixed_nn_m=summarize(neighbor_error),
                workspace_sample_count=len(neighbor_error))


def imu_window(path, first, last):
    with path.open('rb') as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        rows = []
        for _, _, _, msg in reader.iter_decoded_messages(
                topics=['/imu'], starting_at=first, ending_before=last):
            stamp = msg.timestamp.seconds*10**9 + msg.timestamp.nanos
            acc, gyro = msg.linear_acceleration, msg.angular_velocity
            rows.append((stamp-first, acc.x, acc.y, acc.z, gyro.x, gyro.y, gyro.z))
    return np.array(rows).reshape(-1, 7)


def imu_checks(root, frames, floor):
    devices = dataset(root)
    first = frames[0]['timestamp_ns']
    last = frames[-1]['timestamp_ns']
    floor_normal = np.asarray(floor['normal'])
    directions = {}
    for s, (path, _, meta) in devices.items():
        cal_file = path.parent.parent / meta['files']['calibration_imu']
        cam = yaml.safe_load(cal_file.read_text())['cam0']
        c_from_i = np.asarray(cam['T_cam_imu'])[:3, :3]
        if s == HEAD:
            ref = int(meta['streams']['color_left']['segments'][0]['start_timestamp_us'])*1000
            still = imu_window(path, ref, ref+2*10**9)
            bias = np.median(still[:, 4:], axis=0)
            origin = first-100_000_000
            observations = imu_window(path, origin, last+100_000_000)
            times = observations[:, 0]/1e9
            omega = (observations[:, 4:]-bias) @ c_from_i.T
            increments = (omega[1:]+omega[:-1]) * .5 * np.diff(times)[:, None]
            integral = np.vstack((np.zeros(3), np.cumsum(increments, axis=0)))
            t = np.array([frame['timestamp_ns']-origin for frame in frames])/1e9
            t += float(cam['timeshift_cam_imu'])
            sample = np.stack([np.interp(t, times, integral[:, a]) for a in range(3)], axis=1)
            camera = np.array([f['camera_to_room'][HEAD] for f in frames])[:, :3, :3]
            delta = Rotation.from_matrix(camera[:-1].transpose(0, 2, 1) @ camera[1:])
            imu = Rotation.from_rotvec(np.diff(sample, axis=0))
            angular = np.degrees((delta.inv()*imu).magnitude())
            continue
        fixed = imu_window(path, first, first+2*10**9)
        r = np.asarray(frames[0]['camera_to_room'][s])[:3, :3]
        acceleration = np.median(fixed[:, 1:4], axis=0)
        down = -r @ c_from_i @ acceleration
        angle = np.degrees(np.arccos(np.clip(floor_normal @ (down/np.linalg.norm(down)), -1, 1)))
        directions[s] = dict(imu_samples=len(fixed), static_accel_norm=float(np.linalg.norm(down)),
                             gravity_to_floor_normal_deg=float(angle))
    return dict(fixed_gravity_comparison=directions, head_rotation_delta_vs_gyro_deg=summarize(angular))


def verify(out, cache, root):
    data = json.loads((out / 'poses.json').read_text())
    statistics = json.loads((out / 'pointcloud_stats.json').read_text())
    frames = data['frames']
    expected = list(range(START, STOP, STEP))
    serials = set(data['reference_per_device'])
    require([f['frame_index'] for f in frames] == expected, 'Pose frame indices differ from target')
    require(len(serials) == 5 and HEAD in serials, 'Invalid reference camera list')
    require({p.stem for p in (out / 'pointclouds').glob('*.ply')} ==
            {f'{i:06d}' for i in expected}, 'PLY frame index files differ from target')
    count_stats = []
    skews = []
    for f, q, frame in zip(frames, statistics['frames'], expected, strict=True):
        require(set(f['camera_to_room']) == serials, f'Missing camera pose at {frame}')
        require(frame == q['frame_index'] and f['time_s'] == frame / 30, f'Invalid time at {frame}')
        for s, value in f['camera_to_room'].items():
            t = np.asarray(value)
            r = t[:3, :3]
            require(t.shape == (4, 4) and np.isfinite(t).all() and
                    np.allclose(t[3], [0, 0, 0, 1], atol=1e-8) and
                    np.allclose(r.T @ r, np.eye(3), atol=1e-6) and
                    abs(np.linalg.det(r) - 1) < 1e-6, f'Invalid SE(3) for {s} at {frame}')
            if s != HEAD:
                require(value == frames[0]['camera_to_room'][s], f'Fixed camera changed for {s}')
        stamps = [t for cameras in f['capture_ns'].values() for t in cameras.values()]
        require(len(stamps) == 10, f'Incomplete capture timestamps at {frame}')
        skews.append((max(stamps)-min(stamps))/1000)
        count = len(read_ply(out / 'pointclouds' / f'{frame:06d}.ply'))
        require(count == q['vertex_count'], f'Incorrect reported vertex count at {frame}')
        count_stats.append(count)
    timestamps = np.asarray([f['timestamp_ns'] for f in frames], dtype=np.int64)
    require(np.all(np.diff(timestamps) > 0), 'Frame timestamp went backwards')
    pose = np.array([f['camera_to_room'][HEAD] for f in frames])
    step_m = np.linalg.norm(np.diff(pose[:, :3, 3], axis=0), axis=1)
    step_deg = np.rad2deg(Rotation.from_matrix(
        pose[1:, :3, :3] @ pose[:-1, :3, :3].transpose(0, 2, 1)).magnitude())
    with av.open(str(out / 'reconstruction.mp4')) as video:
        stream = video.streams.video[0]
        require(stream.average_rate == 10, 'Render is not 10 fps')
        require(len(video.streams.audio) == 0, 'Unexpected audio stream')
        times = [f.time for f in video.decode(stream)]
        require(len(times) == len(frames) and np.allclose(times, np.arange(len(frames))/10),
                'Video decoded presentation timeline differs from the PLY time grid')
        dimensions = [stream.width, stream.height]
    report = dict(frames=len(frames), nominal_rate_hz=10, video_duration_s=len(times)/10,
                  video_dimensions_px=dimensions, vertex_count=summarize(count_stats),
                  dynamic_points=summarize([f['dynamic_count'] for f in statistics['frames']]),
                  head_close_up_points=summarize([f['close_up_count'] for f in statistics['frames']]),
                  capture_skew_us=summarize(skews),
                  frames_above_200_us=int(np.count_nonzero(np.array(skews) > 200)),
                  head_capture_interval_ms=summarize(np.diff(timestamps)/1e6),
                  head_pose_sources=Counter(f['head_tracking']['method'] for f in frames),
                  head_step_m=summarize(step_m), head_step_deg=summarize(step_deg))
    if cache is not None:
        report.update(geometric_checks(cache, frames, statistics['floor_fit']))
    if root is not None:
        report.update(imu_checks(root, frames, statistics['floor_fit']))
    (out / 'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--dataset', type=Path)
    args = parser.parse_args()
    verify(args.out, args.cache, args.dataset)
