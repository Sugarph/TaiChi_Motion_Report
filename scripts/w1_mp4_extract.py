"""W1 local MP4 extraction, distinct from published ROS generations.

Usage: python -m scripts.w1_mp4_extract --recording 20231124_1334 --output OUTPUT
"""
import argparse
from collections import Counter
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

from taichi_motion.pose.mp4 import probe_video, iter_video_frames, sha256
from taichi_motion.pose.mediapipe_adapter import MediaPipePoseEstimator
from taichi_motion.pose.grouping import group_pose_hypotheses, AUDIT_ONLY_POLICY
from taichi_motion.pose.tracking import PrimaryPersonTracker, TrackingLineage
from taichi_motion.pose.extraction import project_pose_frame
from taichi_motion.pose.storage import PoseParquetSink
from taichi_motion.motion.conditioning import condition_pose_recording

MODEL = Path('data/external/models/pose_landmarker_full.task')
MODEL_SHA = '4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad'


def extract(source, output, recording_id, estimator, model_sha):
    output.mkdir(parents=True, exist_ok=False)
    source_hash = sha256(source)
    timing = probe_video(source)
    tracker = PrimaryPersonTracker()
    statuses = Counter()
    started = time.monotonic()
    with PoseParquetSink(output/'raw_pose.parquet') as sink:
        for frame in iter_video_frames(source, timing):
            index = frame.frame_index
            pose = estimator.estimate(frame, index)
            groups = group_pose_hypotheses(pose.people, evidence_policy=AUDIT_ONLY_POLICY)
            decision = tracker.select(groups, image_size=(frame.width, frame.height),
                lineage=TrackingLineage(recording_id, index, frame.bag_timestamp_ns))
            sink.append_frames(project_pose_frame(frame, pose, groups, decision,
                recording_id=recording_id, source_sha256=source_hash,
                model_sha256=model_sha, mediapipe_timestamp_ms=frame.bag_timestamp_ns//1000000))
            statuses[decision.status] += 1
            if index % 500 == 0:
                print(f'{recording_id}: {index+1}/{len(timing.pts)} frames ({time.monotonic()-started:.1f}s)', flush=True)
        table = sink.finish()
    if sha256(source) != source_hash:
        raise RuntimeError('source changed during extraction')
    result = dict(recording_id=recording_id, source_path=source.as_posix(),
        source_sha256=source_hash, model_sha256=model_sha,
        time_domain='mp4_presentation_time', legacy_timestamp_field='bag_timestamp_ns',
        header_time_available=False, timing=asdict(timing), frames=len(timing.pts),
        tracking_status_counts=dict(statuses), table=asdict(table),
        elapsed_seconds=time.monotonic()-started,
        versions={p: importlib.metadata.version(p) for p in ['mediapipe','numpy','pyarrow','imageio-ffmpeg']},
        git_head=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip())
    (output/'extraction.json').write_text(json.dumps(result, default=str, indent=2)+'\n')
    return result


def condition(output, result):
    manifest_path = output/'extraction.json'
    payload = dict(recording_id=result['recording_id'], table=result['table'],
        expected_source_sha256=result['source_sha256'], model_sha256=result['model_sha256'],
        extraction_generation_token=sha256(manifest_path))
    print(f"{result['recording_id']}: conditioning", flush=True)
    manifest = condition_pose_recording(payload, output/'raw_pose.parquet', output/'conditioning', allow_unpublished_recording=True)
    (output/'conditioning.json').write_text(json.dumps(asdict(manifest), default=str, indent=2)+'\n')
    print(f"{result['recording_id']}: conditioning complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recording', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--condition-only', action='store_true')
    args = parser.parse_args()
    if args.condition_only:
        result = json.loads((args.output/'extraction.json').read_text())
        if result['recording_id'] != args.recording:
            raise ValueError('recording ID mismatch')
    else:
        source = Path('data/external/professor_share_20261016')/args.recording/f'original_{args.recording}.mp4'
        with MediaPipePoseEstimator.create(MODEL, MODEL_SHA, recording_id=args.recording) as estimator:
            result = extract(source, args.output, args.recording, estimator, MODEL_SHA)
    condition(args.output, result)


if __name__ == '__main__':
    main()
