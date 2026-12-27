"""Render tracked joints on the synchronized Task 1 point clouds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from export import raster, viewpoint
from extract import HEAD
from verify import read_ply
from tracking.solve import BODY_EDGES, HAND_EDGES

WHITE = (243, 235, 225)
LEFT = (232, 207, 65)
RIGHT = (75, 163, 252)
MUTED = (182, 178, 170)
BODY = (144, 229, 176)
BACKGROUND = (29, 24, 21)


def project_points(points, size, focal, eye, rotation):
    local = (points-eye) @ rotation.T
    if not np.isfinite(local).all():
        raise ValueError('Cannot render nonfinite coordinates')
    coordinates = local[:, :2]/np.maximum(local[:, 2:3], .01)*focal+np.array(size)/2
    return coordinates.round().clip(-10000, 10000).astype(int), local[:, 2] > .08


def polyline(img, a, b, color, observed, width):
    if observed:
        cv2.line(img, a, b, (24, 20, 18), width+3, cv2.LINE_AA)
        cv2.line(img, a, b, color, width, cv2.LINE_AA)
    else:
        distance = np.linalg.norm(b-a)
        count = min(45, max(1, int(distance/8)))
        for i in range(0, count, 2):
            p = tuple(np.rint(a+(b-a)*i/count).astype(int))
            q = tuple(np.rint(a+(b-a)*(i+1)/count).astype(int))
            cv2.line(img, p, q, color, max(1, width-1), cv2.LINE_AA)


def skeleton(image, joints, edges, colors, focal, eye, rotation, width=2):
    points = np.asarray(joints['xyz_m'])
    size = image.shape[1], image.shape[0]
    projected, visible = project_points(points, size, focal, eye, rotation)
    support = [s in ('multi_view', 'derived') for s in joints['source']]
    edge_colors = colors if isinstance(colors, list) else [colors]*len(edges)
    for (a, b), color in zip(edges, edge_colors):
        if visible[a] and visible[b]:
            polyline(image, projected[a], projected[b], color, support[a] and support[b], width)
    for xy, v, solid in zip(projected, visible, support):
        if v and (xy > 0).all() and (xy < size).all():
            cv2.circle(image, xy, width+3, (20, 17, 16), -1, cv2.LINE_AA)
            cv2.circle(image, xy, width+1, WHITE, -1 if solid else 1, cv2.LINE_AA)


def label(canvas, content, location, size=.55, color=WHITE, weight=1):
    cv2.putText(canvas, content, location, cv2.FONT_HERSHEY_SIMPLEX,
                size, color, weight, cv2.LINE_AA)


def init(root, floor):
    global ROOT, NORMAL
    cv2.setNumThreads(1)
    ROOT, NORMAL = root, floor


def render_frame(args):
    frame, pose, close_target = args
    index = frame['frame_index']
    ply = read_ply(ROOT/'pointclouds'/f'{index:06d}.ply')
    points = np.column_stack([ply[axis] for axis in 'xyz'])
    colors = np.column_stack([ply[key] for key in ('red', 'green', 'blue')])
    body_eye, body_target = np.array([.54, -.27, -.67]), np.array([.08, .35, .97])
    body_rot = viewpoint(body_eye, body_target, NORMAL)
    f_body = 468
    left = raster(points, colors, (740, 622), f_body, body_eye, body_rot, splat=1)
    shading = [.82, .84, .85]
    left = np.multiply(left, shading, dtype=np.float32).astype(np.uint8)
    side = [BODY]*len(BODY_EDGES)
    for i, (a, b) in enumerate(BODY_EDGES):
        if b in (3, 5, 7, 9, 11, 13, 15, 17):
            side[i] = LEFT
        elif b in (4, 6, 8, 10, 12, 14, 16, 18):
            side[i] = RIGHT
    skeleton(left, frame['body'], BODY_EDGES, side, f_body, body_eye, body_rot, width=3)
    for name, color in [('left_hand', LEFT), ('right_hand', RIGHT)]:
        skeleton(left, frame[name], HAND_EDGES, color, f_body, body_eye, body_rot)

    # Use the head camera position and aim a virtual camera at both hands.
    # Its view and the landmarks share the same world-to-image projection.
    head_rot = pose[:3, :3]
    near_eye = pose[:3, 3]+head_rot @ np.array([-.018, -.02, -.10])
    near_rot = viewpoint(near_eye, close_target, head_rot[:, 1])
    near = np.linalg.norm(points-close_target, axis=1) < .61
    f_near = 568
    right = raster(points[near], colors[near], (596, 622), f_near, near_eye, near_rot, splat=2)
    for name, color in [('left_hand', LEFT), ('right_hand', RIGHT)]:
        skeleton(right, frame[name], HAND_EDGES, color, f_near, near_eye, near_rot)
    canvas = np.full((720, 1360, 3), BACKGROUND, dtype=np.uint8)
    canvas[62:684, 8:748] = left
    canvas[62:684, 756:1352] = right
    label(canvas, 'Full-body tracking', (18, 40), .85)
    label(canvas, 'Finger joints', (772, 40), .85)
    label(canvas, f'{frame["time_s"]:05.1f} s   |   Source frame {index}', (18, 707), .5, MUTED)
    label(canvas, 'Left', (772, 707), .5, LEFT)
    label(canvas, 'Right', (829, 707), .5, RIGHT)
    label(canvas, 'Dashed: fewer direct observations', (913, 707), .5, MUTED)
    return canvas


def run(root, output, jobs, sample):
    data = json.loads((output/'tracking.json').read_text())
    poses = json.loads((root/'poses.json').read_text())['frames']
    times = {f['frame_index']: np.array(f['camera_to_room'][HEAD]) for f in poses}
    floor = np.asarray(json.loads((root/'pointcloud_stats.json').read_text())['floor_fit']['normal'])
    frames = data['frames']
    targets = np.stack([(np.asarray(f['left_hand']['xyz_m'])[:17].mean(0)+
                         np.asarray(f['right_hand']['xyz_m'])[:17].mean(0))/2 for f in frames])
    targets = gaussian_filter1d(targets, 2.8, axis=0, mode='nearest')
    args = [(frame, times[frame['frame_index']], target) for frame, target in zip(frames, targets)]
    if sample is not None:
        init(root, floor)
        for argument in args:
            if argument[0]['frame_index'] == sample:
                preview = render_frame(argument)
                if not cv2.imwrite(str(output/f'sample_{sample}.jpg'), preview):
                    raise OSError('Could not write tracking preview')
                return
        raise ValueError(f'No frame {sample}')
    temp = output/'tracking.tmp.mp4'
    with av.open(str(temp), 'w', options={'movflags': '+faststart'}) as media:
        video = media.add_stream('libx264', rate=10, options={'crf': '18', 'preset': 'fast'})
        video.codec_context.width, video.codec_context.height = 1360, 720
        video.codec_context.pix_fmt = 'yuv420p'
        with ProcessPoolExecutor(max_workers=jobs, initializer=init, initargs=(root, floor)) as pool:
            for i, image in enumerate(pool.map(render_frame, args, chunksize=2), 1):
                for packet in video.encode(av.VideoFrame.from_ndarray(image, format='bgr24')):
                    media.mux(packet)
                if i % 50 == 0 or i == len(args):
                    print(f'Rendered tracking {i}/{len(args)}', flush=True)
        for packet in video.encode():
            media.mux(packet)
    temp.replace(output/'tracking.mp4')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--sample', type=int)
    run(**vars(p.parse_args()))
