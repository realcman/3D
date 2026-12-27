"""Pack the existing PLY sequence and camera poses into an interactive recording."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from extract import HEAD, image_path
from verify import read_ply

FRONT = 'AZEG9610014'
CAMERA_COLORS = {
    HEAD: [255, 190, 68],
    FRONT: [101, 203, 232],
    'AK7J86400TY': [137, 206, 127],
    'AK8M96100AS': [220, 138, 216],
    'AZEG961000T': [131, 154, 243],
}


def points(vertices, radius):
    xyz = np.column_stack([vertices[key] for key in ('x', 'y', 'z')])
    rgb = np.column_stack([vertices[key] for key in ('red', 'green', 'blue')])
    return rr.Points3D(xyz, colors=rgb, radii=radius)


def camera_pose(rec, serial, pose, static):
    rec.log(f'/room/cameras/{serial}', rr.Transform3D(
        translation=pose[:3, 3], mat3x3=pose[:3, :3],
        relation=rr.TransformRelation.ParentFromChild), static=static)


def image_preview(rec, cache, serial, frame):
    source = image_path(cache, serial, 0, frame)
    image = cv2.imread(str(source))
    if image is None:
        raise FileNotFoundError(source)
    height, width = image.shape[:2]
    preview = cv2.resize(image, (720, round(height * 720/width)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 89])
    if not ok:
        raise ValueError(f'Cannot encode {source}')
    rec.log(f'/images/{serial}', rr.EncodedImage(contents=jpeg.tobytes(), media_type='image/jpeg'))


def blueprint(cache):
    room = rrb.Spatial3DView(
        origin='/room', name='Room | metric point clouds', line_grid=False,
        eye_controls=rrb.EyeControls3D(position=[.02, -.34, -.14],
                                       look_target=[.02, .36, 1.4], eye_up=[0., -1., 0.]))
    time = rrb.TimePanel(timeline='capture_time_s', fps=10)
    if cache is None:
        return rrb.Blueprint(room, time)
    source_views = rrb.Vertical(
        rrb.Spatial2DView(origin=f'/images/{HEAD}', name='Head | left camera'),
        rrb.Spatial2DView(origin=f'/images/{FRONT}', name='Front | left camera'),
    )
    return rrb.Blueprint(rrb.Horizontal(room, source_views, column_shares=[2, 1]), time)


def export(out, destination, cache):
    cv2.setNumThreads(1)
    frame_data = json.loads((out / 'poses.json').read_text())['frames']
    stats = json.loads((out / 'pointcloud_stats.json').read_text())
    static_count = stats['static_count']
    room = None
    staging = destination.with_suffix('.tmp.rrd')
    rec = rr.RecordingStream('scene_manip_reconstruction')
    rec.save(staging, default_blueprint=blueprint(cache))
    rec.log('/room', rr.ViewCoordinates.RDF, static=True)
    for serial, value in frame_data[0]['camera_to_room'].items():
        color = CAMERA_COLORS[serial]
        rec.log(f'/room/cameras/{serial}/optical_axis', rr.Arrows3D(
            origins=[[0, 0, 0]], vectors=[[0, 0, .15]], colors=[color],
            radii=[.006], labels=[serial]), static=True)
        if serial != HEAD:
            camera_pose(rec, serial, np.asarray(value), static=True)
    head_track = [f['camera_to_room'][HEAD] for f in frame_data]
    centers = np.asarray(head_track)[:, :3, 3]
    rec.log('/room/head_path', rr.LineStrips3D(
        [centers], colors=[CAMERA_COLORS[HEAD]], radii=[.0025]), static=True)
    for i, (frame, counts) in enumerate(zip(frame_data, stats['frames'], strict=True)):
        number = frame['frame_index']
        ply = read_ply(out / 'pointclouds' / f'{number:06d}.ply')
        if len(ply) != counts['vertex_count'] or number != counts['frame_index']:
            raise ValueError(f'Point cloud statistics differ at {number}')
        if room is None:
            room = ply[:static_count].copy()
            rec.log('/room/background', points(room, .008), static=True)
        elif not np.array_equal(room, ply[:static_count]):
            raise ValueError(f'Static PLY data differs at {number}')
        rec.set_time('capture_time_s', duration=frame['time_s'])
        rec.set_time('source_frame', sequence=number)
        rec.set_time('capture_utc', timestamp=np.datetime64(frame['timestamp_ns'], 'ns'))
        rec.log('/room/foreground', points(ply[static_count:], .0045))
        camera_pose(rec, HEAD, np.asarray(head_track[i]), static=False)
        if cache is not None:
            for serial in (HEAD, FRONT):
                image_preview(rec, cache, serial, number)
        if i % 75 == 0 or i + 1 == len(frame_data):
            print(f'Logged {i+1}/{len(frame_data)} frames', flush=True)
    rec.flush()
    rec.disconnect()
    staging.replace(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='directory containing poses.json and pointclouds/')
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--cache', type=Path, help='optional extract.py work directory for camera previews')
    args = parser.parse_args()
    destination = args.destination or args.out / 'reconstruction.rrd'
    export(args.out, destination, args.cache)
