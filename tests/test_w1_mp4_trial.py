import numpy as np


def test_trial_retains_unavailable_baseline_and_short_tail_without_rewriting_it():
    from scripts.w1_mp4_trial import candidate_for
    t = np.arange(101)/10
    baseline = np.array([0, 30, 95, 100])
    result, decisions, status = candidate_for(t, baseline, np.zeros(101))
    np.testing.assert_array_equal(result, baseline)
    assert decisions == []
    assert status == 'unavailable_baseline_short_segment'
    result, decisions, status = candidate_for(t, np.array([], dtype=int), np.zeros(101))
    assert result.size == 0 and status == 'unavailable_baseline'


def test_trial_uses_frozen_candidate_and_preserves_inputs():
    from scripts.w1_mp4_trial import candidate_for
    t = np.arange(101)/10
    baseline = np.array([0, 30, 60, 100]); evidence = np.zeros(101); evidence[36] = 10
    result, _, status = candidate_for(t, baseline, evidence)
    np.testing.assert_array_equal(result, [0,36,60,100])
    np.testing.assert_array_equal(baseline, [0,30,60,100])
    assert status == 'available'


def test_conditioning_lineage_rejects_changed_table_or_extraction():
    import pytest
    from scripts.w1_mp4_trial import validate_conditioning
    extraction = dict(recording_id='x',source_sha256='source',frames=10,table={'sha256':'raw'})
    manifest = dict(recording_id='x',source_sha256='source',frame_count=10,
        extraction_generation_token='extraction',raw_before_sha256='raw',raw_after_sha256='raw',
        local_raw_sha256='raw',table=dict(sha256='conditioned',recording_id='x',
        source_sha256='source',frame_count=10,extraction_generation_token='extraction'))
    validate_conditioning(manifest,extraction,'conditioned','extraction')
    with pytest.raises(ValueError,match='conditioning'):
        validate_conditioning(manifest,extraction,'changed coordinates','extraction')
    with pytest.raises(ValueError,match='conditioning'):
        validate_conditioning(manifest,extraction,'conditioned','another extraction')


def test_full_unavailable_trial_still_exports_review_and_summary(tmp_path,monkeypatch):
    import json
    import subprocess
    import imageio_ffmpeg
    from scripts import w1_mp4_trial as trial
    from scripts.w1_mp4_extract import extract, condition
    from taichi_motion.pose.schema import PoseFrame
    source = tmp_path/'empty.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-f','lavfi','-i',
        'color=c=red:s=32x24:r=20:d=0.6','-c:v','libx264',str(source)],check=True)
    class Empty:
        def __init__(self,rid): self.rid=rid
        def estimate(self,frame,index):
            return PoseFrame(recording_id=self.rid,bag_timestamp_ns=frame.bag_timestamp_ns,
                header_timestamp_ns=None,frame_index=index,image_width=32,image_height=24,
                people=(),diagnostic_codes=('mp4_presentation_time','no_pose_detected'))
    for rid in ['empty_a','empty_b']:
        output=tmp_path/'inputs'/rid
        result=extract(source,output,rid,Empty(rid),'a'*64)
        condition(output,result)
    monkeypatch.setattr(trial,'RECORDINGS',('empty_a','empty_b'))
    trial.run(tmp_path/'inputs',tmp_path/'report')
    summary=json.loads((tmp_path/'report/summary.json').read_text())
    assert all(r['candidate_status']=='unavailable_baseline' for r in summary['recordings'])
    assert len((tmp_path/'report/boundaries.csv').read_text().splitlines()) == 1
    assert (tmp_path/'report/review.html').is_file()
