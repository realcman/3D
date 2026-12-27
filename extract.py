"""Extract calibrated input images using capture timestamps from MCAP."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import re

import av
import cv2
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
import numpy as np
import yaml

HEAD = 'AZEG961000G'
START, STOP, STEP = 7200, 8100, 3
STATIC = [0, 900, 2700, 4800]
TOPICS = ['/camera/left', '/camera/right']
START_CODE = re.compile(rb'\x00\x00(?:\x00)?\x01(.)', re.DOTALL)


def dataset(root):
    devices = {}
    for path in sorted(root.glob('*/*/meta_*.json')):
        meta = json.loads(path.read_text())
        serial = meta['device']['serial_number']
        files = meta['files']
        cal = yaml.safe_load((path.parent / files['calibration_camera']).read_text())
        devices[serial] = (path.parent / files['video_left'], cal['cameras'], meta)
    if len(devices) != 5 or HEAD not in devices:
        raise ValueError(f'Expected five devices including {HEAD}. Found {list(devices)}')
    return devices


def image_path(cache, serial, eye, index):
    return cache / serial / f'{eye}_{index:06d}.jpg'


def decode_device(args):
    cv2.setNumThreads(1)
    serial, mcap, cal, cache, reference, sets = args
    frames = set().union(*sets)
    intervals = [(min(s), max(s)) for s in sets]
    selected = {topic: {} for topic in TOPICS}
    last_time = {topic: -1 for topic in TOPICS}
    out = cache / serial
    out.mkdir(parents=True, exist_ok=True)
    with mcap.open('rb') as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for first, last in intervals:
            codecs = {}
            begin = None if first == 0 else reference + round((first / 30 - 6) * 1e9)
            end = reference + round((last / 30 + 1) * 1e9)
            for _, channel, _, decoded in reader.iter_decoded_messages(
                    topics=TOPICS, starting_at=begin, ending_before=end):
                topic = channel.topic
                stamp = decoded.timestamp.seconds * 10**9 + decoded.timestamp.nanos
                index = round((stamp - reference) * 30 / 1e9)
                if stamp <= last_time[topic]:
                    continue
                last_time[topic] = stamp
                if index in frames:
                    if index in selected[topic]:
                        raise ValueError(f'{serial} {topic} duplicate capture index {index}')
                    selected[topic][index] = stamp
                payload = decoded.data
                if topic not in codecs:
                    nal_types = {m[1][0] & 31 for m in START_CODE.finditer(payload)}
                    if not {5, 7, 8}.issubset(nal_types):
                        continue
                    codec = av.CodecContext.create('h264', 'r')
                    codec.thread_count = 2
                    codecs[topic] = codec
                packet = av.Packet(payload)
                packet.pts = index
                packet.time_base = Fraction(1, 30)
                eye = TOPICS.index(topic)
                for frame in codecs[topic].decode(packet):
                    save_frame(frame, cache, serial, eye, cal, frames)
            for topic, codec in codecs.items():
                for frame in codec.decode(None):
                    save_frame(frame, cache, serial, TOPICS.index(topic), cal, frames)
    for topic in TOPICS:
        eye = TOPICS.index(topic)
        missing = sorted(i for i in frames if i not in selected[topic]
                         or not image_path(cache, serial, eye, i).is_file())
        if missing:
            raise ValueError(f'{serial} {topic} missing {len(missing)} frames: {missing[:20]}')
    print(f'{serial}: decoded {len(frames)} synchronized stereo pairs', flush=True)
    return serial, selected


def save_frame(frame, cache, serial, eye, cal, frames):
    if frame.pts not in frames:
        return
    expect = cal[eye]['image_width'], cal[eye]['image_height']
    if (frame.width, frame.height) != expect:
        raise ValueError(f'{serial} {eye}: decoded {(frame.width, frame.height)} vs factory {expect}')
    # Keep full-resolution color for feature extraction and selectable virtual views.
    img = frame.to_ndarray(format='bgr24')
    path = image_path(cache, serial, eye, frame.pts)
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(path)


def extract(root, cache, jobs):
    devices = dataset(root)
    mcap, _, _ = devices[HEAD]
    with mcap.open('rb') as f:
        _, _, _, msg = next(make_reader(f, decoder_factories=[DecoderFactory()])
                            .iter_decoded_messages(topics=[TOPICS[0]]))
        reference = msg.timestamp.seconds * 10**9 + msg.timestamp.nanos
    args = [(serial, mcap, cal, cache, reference,
             [STATIC, list(range(START, STOP, STEP))])
            for serial, (mcap, cal, _) in devices.items()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        result = dict(pool.map(decode_device, args))
    stamps = np.array([[result[s][t][i] for s in sorted(result) for t in TOPICS]
                       for i in range(START, STOP, STEP)], dtype=np.int64)
    skew = np.ptp(stamps, axis=1) / 1000
    data = dict(reference_capture_ns=reference, capture_ns=result,
                skew_us=dict(p50=float(np.median(skew)), max=float(skew.max())),
                frame_step_ms=dict(min=float(np.diff(stamps[:, sorted(result).index(HEAD)*2]).min()/1e6),
                                   max=float(np.diff(stamps[:, sorted(result).index(HEAD)*2]).max()/1e6)))
    (cache / 'capture.json').write_text(json.dumps(data, indent=2))
    print(data['skew_us'], data['frame_step_ms'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--jobs', type=int, default=5)
    opts = parser.parse_args()
    extract(opts.dataset, opts.cache, opts.jobs)
