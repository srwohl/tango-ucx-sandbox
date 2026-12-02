import itertools
import json
import logging
import time

log = logging.getLogger('eigersim.acquisition')


def send_legacy_image(image, index, start_ns, stop_ns, *, series, channel, appendix):
    payload, description, checksum = image
    frame = dict(htype='dimage-1.0', series=series, frame=index, hash=checksum)
    timing = dict(htype='dconfig-1.0', start_time=start_ns, stop_time=stop_ns,
                  real_time=stop_ns - start_ns)
    parts = (json.dumps(frame).encode(), description, payload, json.dumps(timing).encode())
    if appendix:
        parts += (appendix.encode(),)
    channel.send(*parts)


def acquire(count_time, frame_time, nb_frames, series, dataset, send_image, cancel):
    log.info('[START] acquisition #%d', series)
    start = time.monotonic()
    for index, image in enumerate(itertools.islice(itertools.cycle(dataset), nb_frames)):
        offset = index * frame_time
        if cancel.wait(max(0, start + offset + count_time - time.monotonic())):
            break
        if send_image is not None:
            send_image(image, index, round(offset * 1e9), round((offset + count_time) * 1e9))
    log.info('[ END ] acquisition #%d', series)
