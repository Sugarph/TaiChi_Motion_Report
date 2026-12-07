"""MP4 timing must follow decoded presentation order, never nominal frame rate."""
from pathlib import Path
import subprocess
import numpy as np
import pytest


def test_pts_parser_preserves_variable_timing_and_rejects_duplicates():
    from taichi_motion.pose.mp4 import parse_showinfo
    log = '[Parsed_showinfo_0] config in time_base: 1/1000, frame_rate: 20/1\n'
    log += '\n'.join(f'[Parsed_showinfo_0] n: {i} pts: {pts} pts_time: 0 fmt:rgb24 s:16x12' for i, pts in enumerate([100, 150, 230]))
    timing = parse_showinfo(log)
    assert timing.pts == (100, 150, 230)
    assert timing.timestamps_ns == (100000000, 150000000, 230000000)
    assert (timing.width, timing.height) == (16, 12)
    with pytest.raises(ValueError, match='increasing'):
        parse_showinfo(log.replace('pts: 230', 'pts: 150'))
    with pytest.raises(ValueError):
        parse_showinfo(log.replace('n: 2', 'n: 3'))


def test_real_decode_matches_pts_and_preserves_source(tmp_path):
    import imageio_ffmpeg
    from taichi_motion.pose.mp4 import probe_video, iter_video_frames, sha256
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    path = tmp_path / 'tiny.mp4'
    subprocess.run([exe, '-v', 'error', '-f', 'lavfi', '-i',
                    'color=c=red:s=32x24:r=20:d=0.3', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', str(path)], check=True)
    before = sha256(path)
    timing = probe_video(path)
    frames = list(iter_video_frames(path, timing))
    assert len(frames) == 6
    assert [f.frame_index for f in frames] == list(range(6))
    assert [f.bag_timestamp_ns for f in frames] == [i*50000000 for i in range(6)]
    assert all(f.header_timestamp_ns is None for f in frames)
    assert all('mp4_presentation_time' in f.diagnostic_codes for f in frames)
    assert frames[0].values.shape == (24,32,3)
    assert frames[0].values[0,0,0] > 200
    assert sha256(path) == before


def test_extraction_keeps_missing_frames_and_records_time_domain(tmp_path):
    import imageio_ffmpeg
    from taichi_motion.pose.schema import PoseFrame
    from scripts.w1_mp4_extract import extract
    from taichi_motion.pose.storage import read_pose_table
    class EmptyEstimator:
        def estimate(self, frame, index):
            return PoseFrame(recording_id='tiny', bag_timestamp_ns=frame.bag_timestamp_ns,
                header_timestamp_ns=None, frame_index=index, image_width=32, image_height=24,
                people=(), diagnostic_codes=('mp4_presentation_time', 'no_pose_detected'))
    path = tmp_path / 'tiny.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-f', 'lavfi',
        '-i', 'color=c=red:s=32x24:r=20:d=0.3', '-c:v', 'libx264', str(path)], check=True)
    output = tmp_path / 'run'
    result = extract(path, output, 'tiny', EmptyEstimator(), 'a'*64)
    assert result['time_domain'] == 'mp4_presentation_time'
    assert result['frames'] == 6
    assert result['tracking_status_counts'] == {'missing': 6}
    table = read_pose_table(output / 'raw_pose.parquet').to_pydict()
    assert len(table['valid']) == 6*33
    assert not any(table['valid'])
    assert set(table['header_timestamp_ns']) == {None}
    assert sorted(set(table['bag_timestamp_ns'])) == [i*50000000 for i in range(6)]
    with pytest.raises(FileExistsError):
        extract(path, output, 'tiny', EmptyEstimator(), 'a'*64)


def test_real_variable_rate_video_is_not_resampled(tmp_path):
    import imageio_ffmpeg
    from dataclasses import replace
    from taichi_motion.pose.mp4 import probe_video, iter_video_frames
    path = tmp_path / 'variable.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-f', 'lavfi',
        '-i', 'testsrc=size=32x24:rate=20:duration=0.4',
        '-vf', r'select=not(eq(n\,3)+eq(n\,4))', '-vsync', '0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)], check=True)
    timing = probe_video(path)
    assert timing.timestamps_ns == (0,50000000,100000000,250000000,300000000,350000000)
    assert len(list(iter_video_frames(path,timing))) == 6
    with pytest.raises(ValueError,match='more frames'):
        list(iter_video_frames(path,replace(timing,timestamps_ns=timing.timestamps_ns[:-1])))
    with pytest.raises(ValueError,match='count mismatch'):
        list(iter_video_frames(path,replace(timing,timestamps_ns=timing.timestamps_ns+(400000000,))))


def test_local_conditioning_accepts_new_recording_without_old_authority(tmp_path):
    from tests.test_pose_conditioning import _synthetic_extraction_and_table
    from taichi_motion.motion.conditioning import condition_pose_recording
    from taichi_motion.pose.mp4 import sha256
    payload, raw_path = _synthetic_extraction_and_table(tmp_path, frames=12)
    payload['extraction_generation_token'] = 'c'*64
    result = condition_pose_recording(payload, raw_path, tmp_path/'conditioned',
                                      allow_unpublished_recording=True)
    assert result.recording_id == 'take_a'
    assert result.local_raw_sha256 == sha256(raw_path)
    assert result.extraction_generation_token == 'c'*64


def test_local_conditioning_cannot_override_authoritative_recording(tmp_path, monkeypatch):
    from tests.test_pose_conditioning import _synthetic_extraction_and_table
    from taichi_motion.motion.conditioning import condition_pose_recording
    from taichi_motion.motion import schema
    payload, raw = _synthetic_extraction_and_table(tmp_path, frames=12)
    monkeypatch.setattr(schema,'EXPECTED_RAW_TABLE_SHA256_BY_RECORDING',{'take_a':payload['table']['sha256']})
    with pytest.raises(ValueError,match='cannot override'):
        condition_pose_recording(payload,raw,tmp_path/'conditioned',allow_unpublished_recording=True)


def test_local_conditioning_requires_explicit_extraction_lineage(tmp_path):
    from tests.test_pose_conditioning import _synthetic_extraction_and_table
    from taichi_motion.motion.conditioning import condition_pose_recording
    payload, raw = _synthetic_extraction_and_table(tmp_path, frames=12)
    del payload['extraction_generation_token']
    with pytest.raises(ValueError,match='explicit extraction lineage'):
        condition_pose_recording(payload,raw,tmp_path/'conditioned',allow_unpublished_recording=True)


def test_default_masking_respects_active_extraction_authority(tmp_path,monkeypatch):
    from tests.test_pose_conditioning import _synthetic_extraction_and_table
    from taichi_motion.pose.storage import PoseTableSummary
    from taichi_motion.motion.storage import iter_verified_raw_frames
    from taichi_motion.motion import cleaning
    payload,raw = _synthetic_extraction_and_table(tmp_path,frames=2)
    fields=dict(payload['table']); fields.pop('relative_path')
    summary=PoseTableSummary(path=raw,**fields)
    frame=next(iter_verified_raw_frames(raw,summary))
    monkeypatch.setattr(cleaning,'EXPECTED_EXTRACTION_GENERATION_TOKEN','d'*64)
    assert {r.extraction_generation_token for r in cleaning.mask_frame(frame)} == {'d'*64}
