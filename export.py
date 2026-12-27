"""Fuse room and synchronized dynamic stereo points, then export PLY and MP4."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.spatial import cKDTree

from extract import HEAD
from geometry import apply, inverse

VERTEX = np.dtype([(k, '<f4') for k in 'xyz'] +
                  [(k, 'u1') for k in ('red', 'green', 'blue')])


def voxelize(points, colors, edge):
    cells = np.floor(points / edge).astype(np.int64) + 2048
    keys = (cells[:, 0] << 24) | (cells[:, 1] << 12) | cells[:, 2]
    order = np.argsort(keys, kind='stable')
    boundaries = np.r_[0, np.flatnonzero(np.diff(keys[order]))+1]
    counts = np.diff(np.r_[boundaries, len(order)])[:, None]
    centroid = np.add.reduceat(points[order], boundaries, axis=0, dtype=np.float64) / counts
    color = np.add.reduceat(colors[order], boundaries, axis=0, dtype=np.int64) / counts
    return centroid.astype(np.float32), color.round().astype(np.uint8)


def box(points, lower, upper):
    return ((points >= lower) & (points <= upper)).all(axis=1)


def floor_fit(xyz):
    rng = np.random.default_rng(993)
    candidates = xyz[(xyz[:, 1] > .86) & (xyz[:, 1] < 1.52) &
                     (xyz[:, 2] > -.8) & (xyz[:, 2] < 3.1)]
    candidates = candidates[rng.choice(len(candidates), min(12000, len(candidates)), replace=False)]
    best = None
    for _ in range(170):
        a, b, c = candidates[rng.choice(len(candidates), 3, replace=False)]
        n = np.cross(b-a, c-a)
        if np.linalg.norm(n) < .00001:
            continue
        n = n / np.linalg.norm(n)
        if n[1] < 0:
            n = -n
        if n[1] < .92:
            continue
        select = abs((candidates-a) @ n) < .04
        if best is None or select.sum() > best.sum():
            best = select
    if best is None or best.sum() < 50:
        raise RuntimeError('Could not locate the room floor')
    p = candidates[best]
    center = p.mean(0)
    n = np.linalg.svd(p-center, full_matrices=False)[2][-1]
    n = n * np.sign(n[1])
    offset = float(n @ center)
    return n, offset, dict(sample_inliers=int(len(p)), offset_m=offset, normal=n.tolist(),
                           median_abs_m=float(np.median(np.abs(p @ n-offset))))


def static_cloud(cache, poses):
    points, colors = [], []
    with np.load(cache / 'dense_v2' / 'static.npz') as z:
        for s, pose in poses.items():
            if s != HEAD:
                points.append(apply(pose, z[f'{s}_xyz']))
                colors.append(z[f'{s}_rgb'])
    points, colors = np.concatenate(points), np.concatenate(colors)
    normal, offset, fit = floor_fit(points)
    distance = points @ normal - offset
    keep = box(points, [-2.75, -2.40, -1.10], [2.9, 1.65, 3.8])
    keep &= (distance < .14) & (distance > -3.35)
    # The tabletop and manipulation volume are refreshed with each timestamp.
    keep &= ~box(points, [-.46, -.47, .42], [.49, .54, 1.25])
    points, colors = voxelize(points[keep], colors[keep], .021)
    nearby = cKDTree(points).query(points, k=5)[0][:, -1] < .095
    return points[nearby], colors[nearby], (normal, offset), fit


def write_ply(path, points, rgb):
    vertices = np.empty(len(points), dtype=VERTEX)
    for i, name in enumerate('xyz'):
        vertices[name] = points[:, i]
    for i, name in enumerate(('red', 'green', 'blue')):
        vertices[name] = rgb[:, i]
    header = ('ply\nformat binary_little_endian 1.0\n'
              'comment coordinates in metres, fixed AZEG9610014 cam_0 axes\n'
              f'element vertex {len(vertices)}\nproperty float x\nproperty float y\n'
              'property float z\nproperty uchar red\nproperty uchar green\n'
              'property uchar blue\nend_header\n')
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        f.write(header.encode('ascii'))
        vertices.tofile(f)
    temp.replace(path)


def viewpoint(eye, target, down):
    z = target-eye
    z /= np.linalg.norm(z)
    x = np.cross(down, z)
    x /= np.linalg.norm(x)
    return np.stack((x, np.cross(z, x), z))


def raster(points, rgb, size, focal, center, rotation, shift=(0., 0.), splat=1):
    width, height = size
    xyz = (points-center) @ rotation.T
    z = xyz[:, 2]
    valid = z > .08
    x = np.round(focal * xyz[valid, 0]/z[valid] + width/2 + shift[0]).astype(int)
    y = np.round(focal * xyz[valid, 1]/z[valid] + height/2 + shift[1]).astype(int)
    valid_xy = (x >= splat) & (x < width-splat) & (y >= splat) & (y < height-splat)
    rows = y[valid_xy]
    cols = x[valid_xy]
    depth = z[valid][valid_xy]
    bgr = rgb[valid][valid_xy, ::-1]
    pixels = rows * width + cols
    # Retain the nearest point per pixel, then expand it with a depth test.
    order = np.lexsort((depth, pixels))
    sorted_pix = pixels[order]
    if len(order):
        contributors = order[np.r_[True, sorted_pix[1:] != sorted_pix[:-1]]]
    else:
        contributors = order
    pixel = pixels[contributors]
    dep = depth[contributors]
    color = bgr[contributors]
    out = np.full((height*width, 3), (29, 24, 21), dtype=np.uint8)
    out_depth = np.full(height*width, np.inf, dtype=np.float32)
    for dy in range(-splat, splat+1):
        for dx in range(-splat, splat+1):
            n = pixel + dy*width + dx
            augmented = dep + .014*(dx*dx+dy*dy)
            closer = augmented < out_depth[n]
            out[n[closer]] = color[closer]
            out_depth[n[closer]] = augmented[closer]
    return out.reshape(height, width, 3)


def render_frame(points, color, head_p, head_c, normal, frame):
    eye = np.array([.02, -.28, -.12])
    target = np.array([.02, .36, 1.45])
    rotation = viewpoint(eye, target, normal)
    room_render = raster(points, color, (746, 576), 396, eye, rotation, splat=1)
    # A virtual view originates near the head camera and tilts toward the table.
    # Close-up points keep their original stereo color and native 3D position.
    close_eye = np.array([-.025, -.02, -.07])
    close_rot = viewpoint(close_eye, np.array([.0, .24, .65]), np.array([0., 1., 0.]))
    close_render = raster(head_p, head_c, (518, 576), 405, close_eye, close_rot,
                          shift=(0., -22.), splat=2)
    canvas = np.full((668, 1280, 3), (27, 22, 18), dtype=np.uint8)
    canvas[66:642, 6:752] = room_render
    canvas[66:642, 756:1274] = close_render
    cv2.putText(canvas, 'Room / fused metric point cloud', (22, 42),
                cv2.FONT_HERSHEY_SIMPLEX, .72, (239, 233, 227), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'Hands / head-mounted stereo', (774, 42),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (239, 233, 227), 1, cv2.LINE_AA)
    cv2.putText(canvas, f'Capture {frame/30:05.1f} s   |   Frame {frame:04d}   |   {len(points):,} points',
                (22, 659), cv2.FONT_HERSHEY_SIMPLEX, .46, (193, 189, 181), 1, cv2.LINE_AA)
    return canvas


def init_worker(cache, out, room, rgb, floor):
    global CACHE, OUT, ROOM, ROOM_RGB, FLOOR
    cv2.setNumThreads(1)
    CACHE, OUT, ROOM, ROOM_RGB, FLOOR = cache, out, room, rgb, floor


def export_frame(entry):
    frame = entry['frame_index']
    poses = {s: np.array(pose) for s, pose in entry['camera_to_room'].items()}
    xyz, colors = [], []
    normal, offset = FLOOR
    with np.load(CACHE / 'dense_v2' / f'{frame:06d}.npz') as z:
        for s, pose in poses.items():
            p = z[f'{s}_xyz']
            c = z[f'{s}_rgb']
            w = apply(pose, p)
            use = box(w, [-.91, -.84, .28], [.81, 1.48, 1.62])
            use &= (w @ normal - offset) < .07
            if s == HEAD:
                # In egocentric coordinates this keeps the reach volume and
                # removes most floor and wall points from other parts of the room.
                use &= (np.linalg.norm(p, axis=1) < 1.27)
                close, close_rgb = p[use], c[use]
            xyz.append(w[use])
            colors.append(c[use])
    observed, observed_rgb = voxelize(np.concatenate(xyz), np.concatenate(colors), .009)
    near = cKDTree(observed).query(observed, k=4)[0][:, -1] < .050
    observed, observed_rgb = observed[near], observed_rgb[near]
    # Refresh the foreground without copying clouds from neighboring frames.
    cloud = np.concatenate([ROOM, observed])
    rgb = np.concatenate([ROOM_RGB, observed_rgb])
    write_ply(OUT / 'pointclouds' / f'{frame:06d}.ply', cloud, rgb)
    rendered = render_frame(cloud, rgb, close, close_rgb, normal, frame)
    return rendered, dict(frame_index=frame, vertex_count=len(cloud),
                          dynamic_count=len(observed), close_up_count=len(close))


def run(cache, out, jobs, sample=None):
    data = json.loads((out / 'poses.json').read_text())
    frames = data['frames']
    if sample is not None:
        frames = [e for e in frames if e['frame_index'] == sample]
        if len(frames) != 1:
            raise ValueError(sample)
    (out / 'pointclouds').mkdir(parents=True, exist_ok=True)
    first = {s: np.asarray(t) for s, t in frames[0]['camera_to_room'].items()}
    points, colors, floor, geom = static_cloud(cache, first)
    print(f'Room: {len(points):,} points, floor fit {geom}', flush=True)
    if sample is not None:
        init_worker(cache, out, points, colors, floor)
        preview, stats = export_frame(frames[0])
        cv2.imwrite(str(cache / f'preview_{sample}.jpg'), preview)
        print(stats)
        return
    path = out / 'reconstruction.mp4'
    temporary = out / 'reconstruction.tmp.mp4'
    counts = []
    with av.open(str(temporary), 'w', options={'movflags': '+faststart'}) as video:
        stream = video.add_stream('libx264', rate=10, options={'crf': '19', 'preset': 'fast'})
        stream.width, stream.height = 1280, 668
        stream.pix_fmt = 'yuv420p'
        with ProcessPoolExecutor(max_workers=jobs, initializer=init_worker,
                                 initargs=(cache, out, points, colors, floor)) as pool:
            for i, (img, stats) in enumerate(pool.map(export_frame, frames, chunksize=2)):
                for packet in stream.encode(av.VideoFrame.from_ndarray(img, format='bgr24')):
                    video.mux(packet)
                counts.append(stats)
                if i % 30 == 0 or i == len(frames)-1:
                    print(f'Exported {i+1}/{len(frames)} frames', flush=True)
        for packet in stream.encode():
            video.mux(packet)
    temporary.replace(path)
    (out / 'pointcloud_stats.json').write_text(json.dumps(
        dict(static_count=len(points), floor_fit=geom, frames=counts), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--sample', type=int)
    args = parser.parse_args()
    run(args.cache, args.out, args.jobs, args.sample)
