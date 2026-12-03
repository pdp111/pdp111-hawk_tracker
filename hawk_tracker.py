#!/usr/bin/env python3

import argparse
import hashlib
import math
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.request import urlopen

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml


PROJECT_DIR = Path(__file__).resolve().parent
YOLO_MODEL_PATH = PROJECT_DIR / "yolo11s.pt"
DASIAMRPN_MODEL_DIR = PROJECT_DIR / "models" / "dasiamrpn"
BIRD_CLASS_ID = 14
CONFIDENCE = 0.25
WINDOW_YOLO = "YOLO11s + ByteTrack"
WINDOW_SIAMRPN = "SiamRPN (auto-initialized from YOLO)"
WINDOW_COMPARISON = "YOLO + SiamRPN tracking comparison"
BOX_YOLO = (0, 0, 255)
BOX_SIAMRPN = (0, 0, 255)
DASIAMRPN_MODEL_REVISION = "fef72f8fa7c52eaf116d3df358d24e6e959ada0e"
DASIAMRPN_MODEL_BASE_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    + DASIAMRPN_MODEL_REVISION
    + "/models/object_tracking_dasiamrpn/"
)
DASIAMRPN_MODELS = {
    "model": (
        "dasiamrpn_model.onnx",
        "object_tracking_dasiamrpn_model_2021nov.onnx",
        91040894,
        "e88370b85cbad914a5eb414d9d9e0820f87fd0cd89b65205a766174206c35719",
    ),
    "kernel_cls1": (
        "dasiamrpn_kernel_cls1.onnx",
        "object_tracking_dasiamrpn_kernel_cls1_2021nov.onnx",
        23603598,
        "d85b03e2aeded6cc9be945dfdc3ed6b8f4151f101e485037b6c5d5b36a6c4204",
    ),
    "kernel_r1": (
        "dasiamrpn_kernel_r1.onnx",
        "object_tracking_dasiamrpn_kernel_r1_2021nov.onnx",
        47206788,
        "082c85d231b88b97a1b2a50e73b640a332c5d98d7c1d80b5da9ab534fa7a9e5b",
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare YOLO11s/ByteTrack with SiamRPN initialized from YOLO."
    )
    parser.add_argument("video", type=Path, help="Local input video file")
    return parser.parse_args()


def choose_device():
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise RuntimeError(
            "Apple Metal MPS is unavailable; this run requires device=mps"
        )
    return "mps"


def unique_output_path(output_dir, stem):
    output_path = output_dir / (stem + ".mp4")
    suffix = 1
    while output_path.exists():
        output_path = output_dir / ("%s_%d.mp4" % (stem, suffix))
        suffix += 1
    return output_path


def draw_box(frame, coordinates, color):
    x1, y1, x2, y2 = (int(round(value)) for value in coordinates)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


def create_tracker(tracker_name):
    tracker_config = IterableSimpleNamespace(
        **YAML.load(check_yaml("%s.yaml" % tracker_name))
    )
    tracker_config.track_high_thresh = CONFIDENCE
    tracker_config.track_low_thresh = min(0.1, CONFIDENCE)
    tracker_config.new_track_thresh = CONFIDENCE
    return TRACKER_MAP[tracker_name](args=tracker_config)


def advance_tracker_for_dropped_frames(tracker, previous_frame_index, frame_index, frame):
    if previous_frame_index is None:
        return
    empty_detections = Boxes(
        np.empty((0, 6), dtype=np.float32),
        frame.shape[:2],
    )
    for _ in range(max(0, frame_index - previous_frame_index - 1)):
        if not tracker.tracked_stracks and not tracker.lost_stracks:
            break
        tracker.update(empty_detections, frame)


def update_tracker(tracker, detections, frame, previous_frame_index, frame_index):
    advance_tracker_for_dropped_frames(
        tracker, previous_frame_index, frame_index, frame
    )
    if len(detections) == 0 and not tracker.tracked_stracks and not tracker.lost_stracks:
        return np.empty((0, 8), dtype=np.float32)
    return tracker.update(detections, frame)


class TargetInitialization:
    def __init__(self):
        self._lock = threading.Lock()
        self._value = None

    def set_once(self, frame_index, frame, box):
        with self._lock:
            if self._value is not None:
                return False
            self._value = (frame_index, frame.copy(), box)
            return True

    def get(self):
        with self._lock:
            return self._value


def create_yolo_processor(device, target_initialization):
    model_path = str(YOLO_MODEL_PATH if YOLO_MODEL_PATH.is_file() else "yolo11s.pt")
    model = YOLO(model_path)
    tracker = create_tracker("bytetrack")
    target_track_id = None
    previous_frame_index = None

    def process(frame, frame_index):
        nonlocal previous_frame_index, target_track_id
        results = model.predict(
            frame,
            classes=[BIRD_CLASS_ID],
            conf=CONFIDENCE,
            device=device,
            verbose=False,
        )
        detections = results[0].boxes.cpu().numpy()
        tracks = update_tracker(
            tracker, detections, frame, previous_frame_index, frame_index
        )
        previous_frame_index = frame_index

        if target_track_id is None and len(tracks):
            confidence_column = (
                tracks[:, 5] if tracks.shape[1] > 5 else np.ones(len(tracks))
            )
            target_index = int(np.argmax(confidence_column))
            target_track = tracks[target_index]
            target_track_id = int(target_track[4])
            initial_box = tuple(float(value) for value in target_track[:4])
            if target_initialization.set_once(frame_index, frame, initial_box):
                print(
                    "YOLO first bird detection at frame %d; initializing SiamRPN "
                    "from box %s"
                    % (frame_index + 1, initial_box),
                    flush=True,
                )

        if len(tracks):
            for track in tracks:
                if int(track[4]) == target_track_id:
                    return tuple(float(value) for value in track[:4])
        return None

    return process


def ensure_dasiamrpn_models():
    DASIAMRPN_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, (filename, upstream_filename, expected_size, expected_sha256) in (
        DASIAMRPN_MODELS.items()
    ):
        model_path = DASIAMRPN_MODEL_DIR / filename
        if model_path.is_file() and model_path.stat().st_size == expected_size:
            digest = hashlib.sha256()
            with model_path.open("rb") as model_file:
                for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() == expected_sha256:
                paths[key] = model_path
                continue

        download_url = DASIAMRPN_MODEL_BASE_URL + upstream_filename
        print("Downloading and verifying SiamRPN weight: %s" % filename, flush=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=DASIAMRPN_MODEL_DIR,
                prefix=".%s." % filename,
                suffix=".part",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

            digest = hashlib.sha256()
            downloaded_size = 0
            with urlopen(download_url, timeout=60) as response:
                with temporary_path.open("wb") as model_file:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        downloaded_size += len(chunk)
                        if downloaded_size > expected_size:
                            raise RuntimeError(
                                "SiamRPN weight is larger than expected: %s"
                                % filename
                            )
                        digest.update(chunk)
                        model_file.write(chunk)

            if downloaded_size != expected_size:
                raise RuntimeError(
                    "Incomplete SiamRPN weight download for %s: %d bytes"
                    % (filename, downloaded_size)
                )
            if digest.hexdigest() != expected_sha256:
                raise RuntimeError("SiamRPN weight checksum mismatch: %s" % filename)
            temporary_path.replace(model_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        paths[key] = model_path
    return paths


def create_siamrpn_processor(target_initialization, model_paths, dnn_target):
    tracker = None
    initial_frame_index = None
    initial_box = None

    def process(frame, frame_index):
        nonlocal tracker, initial_frame_index, initial_box
        if tracker is None:
            initialization = target_initialization.get()
            if initialization is None:
                return None
            initial_frame_index, template_frame, initial_box = initialization
            if frame_index < initial_frame_index:
                return None

            params = cv2.TrackerDaSiamRPN_Params()
            params.model = str(model_paths["model"])
            params.kernel_cls1 = str(model_paths["kernel_cls1"])
            params.kernel_r1 = str(model_paths["kernel_r1"])
            params.backend = cv2.dnn.DNN_BACKEND_OPENCV
            params.target = dnn_target
            tracker = cv2.TrackerDaSiamRPN_create(params)
            x1, y1, x2, y2 = initial_box
            initial_roi = (
                int(round(x1)),
                int(round(y1)),
                max(1, int(round(x2 - x1))),
                max(1, int(round(y2 - y1))),
            )
            tracker.init(template_frame, initial_roi)
            if frame_index == initial_frame_index:
                return initial_box

        if frame_index <= initial_frame_index:
            return initial_box

        found, box = tracker.update(frame)
        if not found or tracker.getTrackingScore() < 0.6:
            return None
        x, y, width, height = box
        return float(x), float(y), float(x + width), float(y + height)

    return process


class LatestFrameWorker:
    def __init__(self, name, processor_factory: Callable[[], Callable]):
        self.name = name
        self.processor_factory = processor_factory
        self.condition = threading.Condition()
        self.pending = None
        self.closed = False
        self.error = None
        self.ready_event = threading.Event()
        self.latest_result = None
        self.processed_frames = 0
        self.replaced_frames = 0
        self.discarded_frames = 0
        self.thread = threading.Thread(target=self._run, name=name, daemon=False)
        self.thread.start()

    def submit(self, frame_index, frame):
        with self.condition:
            self._raise_if_failed()
            if self.closed:
                raise RuntimeError("%s worker is already stopped" % self.name)
            if self.pending is not None:
                self.replaced_frames += 1
            self.pending = (frame_index, frame)
            self.condition.notify()

    def _run(self):
        try:
            process = self.processor_factory()
            self.ready_event.set()
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.pending is not None or self.closed)
                    if self.pending is None and self.closed:
                        return
                    item = self.pending
                    self.pending = None

                frame_index, frame = item
                result = process(frame, frame_index)

                with self.condition:
                    self.processed_frames += 1
                    if (
                        result is not None
                        or self.latest_result is None
                        or self.latest_result[1] is None
                    ):
                        self.latest_result = (frame_index, result)
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = error
                self.closed = True
                self.pending = None
                self.ready_event.set()
                self.condition.notify_all()

    def wait_until_ready(self):
        self.ready_event.wait()
        with self.condition:
            self._raise_if_failed()

    def _raise_if_failed(self):
        if self.error is not None:
            raise RuntimeError("%s processing failed" % self.name) from self.error

    def snapshot(self):
        with self.condition:
            self._raise_if_failed()
            return self.latest_result, self.processed_frames, self.replaced_frames + self.discarded_frames

    def stop(self, drain=True):
        with self.condition:
            if not drain and self.pending is not None:
                self.pending = None
                self.discarded_frames += 1
            self.closed = True
            self.condition.notify_all()
        self.thread.join()


class AsyncVideoWriter:
    def __init__(self, output_path, fps):
        self.output_path = output_path
        self.fps = fps
        self.frames = queue.Queue(maxsize=4)
        self.error = None
        self.frames_written = 0
        self.thread = threading.Thread(target=self._run, name=output_path.stem, daemon=False)
        self.thread.start()

    def submit(self, frame):
        while True:
            self.check_error()
            try:
                self.frames.put(frame, timeout=0.05)
                return
            except queue.Full:
                continue

    def _run(self):
        writer = None
        try:
            while True:
                frame = self.frames.get()
                if frame is None:
                    break
                if writer is None:
                    writer = open_writer(self.output_path, self.fps, frame)
                writer.write(frame)
                self.frames_written += 1
        except Exception as error:
            self.error = error
        finally:
            if writer is not None:
                writer.release()

    def stop(self):
        while self.thread.is_alive():
            try:
                self.frames.put(None, timeout=0.05)
                break
            except queue.Full:
                if self.error is not None:
                    break
        self.thread.join()

    def check_error(self):
        if self.error is not None:
            raise RuntimeError("Could not write output video: %s" % self.output_path) from self.error


def render_view(
    latest,
    source_frame,
    source_frame_index,
    title,
    color,
    max_box_age,
    worker,
    elapsed,
    status=None,
):
    frame = source_frame.copy()
    result_frame_index = -1
    target_box = None
    if latest is not None:
        result_frame_index, target_box = latest
    if target_box is not None and source_frame_index - result_frame_index <= max_box_age:
        draw_box(frame, target_box, color)
    _, processed_frames, queue_drops = worker.snapshot()
    cv2.putText(
        frame,
        title,
        (24, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Source %d | result %s | processed %d | dropped %d | %.2f model FPS"
        % (
            source_frame_index + 1,
            result_frame_index + 1 if result_frame_index >= 0 else "-",
            processed_frames,
            queue_drops,
            processed_frames / max(elapsed, 1e-6),
        ),
        (24, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if target_box is None and status is not None:
        cv2.putText(
            frame,
            status,
            (24, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return frame


def open_writer(output_path, fps, frame):
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        raise OSError("Could not create output video: %s" % output_path)
    return writer


def track_video(video_path):
    video_path = video_path.expanduser()
    if not video_path.is_file():
        raise FileNotFoundError("Video file does not exist: %s" % video_path)

    output_dir = PROJECT_DIR / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_output_path = unique_output_path(
        output_dir, video_path.stem + "_yolo11s_bytetrack_vs_siamrpn"
    )
    device = choose_device()
    available_dnn_targets = cv2.dnn.getAvailableTargets(
        cv2.dnn.DNN_BACKEND_OPENCV
    )
    siamrpn_dnn_target = (
        cv2.dnn.DNN_TARGET_CPU_FP16
        if cv2.dnn.DNN_TARGET_CPU_FP16 in available_dnn_targets
        else cv2.dnn.DNN_TARGET_CPU
    )
    siamrpn_target_name = (
        "CPU_FP16"
        if siamrpn_dnn_target == cv2.dnn.DNN_TARGET_CPU_FP16
        else "CPU"
    )
    model_paths = ensure_dasiamrpn_models()

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError("Could not open video: %s" % video_path)

    fps = capture.get(cv2.CAP_PROP_FPS)
    output_fps = fps if math.isfinite(fps) and fps > 0 else 30.0
    frame_interval = 1.0 / output_fps
    print(
        "YOLO inference device: %s; SiamRPN OpenCV DNN target: %s "
        "(OpenCV DNN has no MPS target)"
        % (device, siamrpn_target_name),
        flush=True,
    )
    workers = []
    target_initialization = TargetInitialization()
    writer = None
    frames_seen = 0
    user_quit = False
    next_frame_at = None
    playback_started = None
    playback_ended_at = None
    processing_ended_at = None
    max_box_age = max(1, int(output_fps * 0.5))
    views = [
        (WINDOW_YOLO, BOX_YOLO, None),
        (
            WINDOW_SIAMRPN,
            BOX_SIAMRPN,
            "Waiting for YOLO's first bird detection",
        ),
    ]

    try:
        success, initial_frame = capture.read()
        if not success:
            raise OSError("Video contains no readable frames: %s" % video_path)
        workers.append(
            LatestFrameWorker(
                "yolo11s-bytetrack",
                lambda: create_yolo_processor(device, target_initialization),
            )
        )
        workers.append(
            LatestFrameWorker(
                "siamrpn",
                lambda: create_siamrpn_processor(
                    target_initialization, model_paths, siamrpn_dnn_target
                ),
            )
        )
        for worker in workers:
            worker.wait_until_ready()
        writer = AsyncVideoWriter(comparison_output_path, output_fps)

        cv2.namedWindow(WINDOW_COMPARISON, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WINDOW_COMPARISON, 0, 0)
        next_frame_at = time.perf_counter()
        playback_started = next_frame_at
        frame = initial_frame

        while True:
            frame_index = frames_seen
            frames_seen += 1

            for worker in workers:
                worker.submit(frame_index, frame.copy())

            elapsed = max(time.perf_counter() - playback_started, frame_interval)
            rendered_views = []
            for worker, (title, color, status) in zip(workers, views):
                latest, _, _ = worker.snapshot()
                if worker.name == "siamrpn" and target_initialization.get() is not None:
                    status = None
                view = render_view(
                    latest,
                    frame,
                    frame_index,
                    title,
                    color,
                    max_box_age,
                    worker,
                    elapsed,
                    status=status,
                )
                rendered_views.append(view)
            comparison = np.concatenate(rendered_views, axis=1)
            writer.submit(comparison)
            cv2.imshow(WINDOW_COMPARISON, comparison)

            next_frame_at += frame_interval
            wait_ms = max(1, int((next_frame_at - time.perf_counter()) * 1000))
            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                user_quit = True
                break
            success, frame = capture.read()
            if not success:
                break
    finally:
        if playback_started is not None:
            playback_ended_at = time.perf_counter()
        capture.release()
        for worker in workers:
            worker.stop(drain=not user_quit)
        processing_ended_at = time.perf_counter()
        if writer is not None:
            writer.stop()
        cv2.destroyAllWindows()

    if writer is None:
        raise RuntimeError("Comparison video writer was not initialized")
    writer.check_error()
    if writer.frames_written != frames_seen:
        raise RuntimeError(
            "Output frame count mismatch for %s: expected %d, wrote %d"
            % (writer.output_path, frames_seen, writer.frames_written)
        )
    for worker in workers:
        _, processed_frames, dropped_frames = worker.snapshot()
        if processed_frames + dropped_frames != frames_seen:
            raise RuntimeError(
                "%s frame accounting mismatch: submitted %d, processed %d, dropped %d"
                % (worker.name, frames_seen, processed_frames, dropped_frames)
            )

    if frames_seen == 0:
        raise OSError("Video contains no readable frames: %s" % video_path)
    if target_initialization.get() is None:
        print(
            "YOLO did not detect any bird; SiamRPN was not initialized.",
            flush=True,
        )

    playback_elapsed = max(playback_ended_at - playback_started, frame_interval)
    processing_elapsed = max(
        processing_ended_at - playback_started, frame_interval
    )
    print(
        "Source frames: %d; playback FPS: %.2f"
        % (frames_seen, frames_seen / playback_elapsed)
    )
    for worker in workers:
        _, processed_frames, queue_drops = worker.snapshot()
        print(
            "%s: processed %d, dropped %d, processing FPS %.2f"
            % (
                worker.name,
                processed_frames,
                queue_drops,
                processed_frames / processing_elapsed,
            )
        )
    print(
        "%s: saved %d frames at %dx%d"
        % (
            comparison_output_path,
            writer.frames_written,
            comparison.shape[1],
            comparison.shape[0],
        )
    )
    return comparison_output_path


def main():
    args = parse_args()
    track_video(args.video)


if __name__ == "__main__":
    main()
