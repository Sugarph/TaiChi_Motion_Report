"""Actual production preprocessing locality check at audited source cuts."""
from collections import defaultdict
import json
import numpy as np
import pyarrow.parquet as pq
from scripts import source_validity as s
from taichi_motion.motion.storage import _conditioning_row_from_mapping
from taichi_motion.motion.cleaning import interpolate_internal_one_frame,smooth_candidates
from taichi_motion.motion.normalization import measure_normalization,normalize_frame


def process(frames):
    interpolated,_=interpolate_internal_one_frame(frames)
    smoothed=smooth_candidates(interpolated)[9]
    normalized=[normalize_frame(f,measure_normalization(f),'normalized_image_w9') for f in smoothed]
    def xy(groups):return np.array([[[r.x if r.available else np.nan,r.y if r.available else np.nan] for r in f] for f in groups],float)
    return xy(interpolated),xy(smoothed),xy(normalized)


def main():
    assert json.loads((s.OUT/'protocol.json').read_text())['source_hashes']==s.hashes()
    rows=[];recorded={}
    for cut in s.p.old.csvread(s.a.OUT/'reviewed_candidates.csv'):
        if cut['classification']!='confirmed':continue
        rid=cut['recording'];k=int(cut['frame']);path=s.p.old.INPUTS[rid]
        low=max(0,k-14);high=k+15
        table=pq.read_table(path,filters=[('variant','=','masked_image'),('source_frame_index','>=',low),('source_frame_index','<',high)])
        groups=defaultdict(list)
        for r in table.to_pylist():groups[int(r['source_frame_index'])].append(_conditioning_row_from_mapping(r))
        indices=sorted(groups);assert indices==list(range(low,high))
        frames=[tuple(sorted(groups[i],key=lambda r:r.landmark_index)) for i in indices]
        interp,smooth,norm=process(frames)
        raw=np.array([[r.available for r in f] for f in frames])
        lo,hi=s.native_bounds(raw,np.isfinite(interp).all(axis=2),np.isfinite(smooth).all(axis=2))
        boundary=k-low
        left=process(frames[:boundary])[2];right=process(frames[boundary:])[2];split=np.concatenate([left,right])
        hazard=(lo>=0)&(lo<boundary)&(hi>=boundary)
        interior=np.arange(len(frames));interior=(interior>=5)&(interior<len(frames)-5)
        available=np.isfinite(norm)
        clear=(~hazard & interior)[:,None,None]&available
        assert np.isfinite(split[clear]).all(),(rid,k,'lost clean support')
        error=float(np.max(np.abs(norm[clear]-split[clear]))) if clear.any() else 0.
        assert error<1e-10,(rid,k,error)
        if rid not in recorded:
            recorded[rid]=s.read_variant_frames(path,variant='normalized_image_w9')[2]
        baseline=recorded[rid][low:high]
        valid=interior[:,None,None]&available&np.isfinite(baseline)
        assert np.array_equal(available[interior],np.isfinite(baseline)[interior])
        baseline_error=float(np.max(np.abs(norm[valid]-baseline[valid]))) if valid.any() else 0.
        stored=norm.astype(np.float32).astype(float)
        stored_error=float(np.max(np.abs(stored[valid]-baseline[valid]))) if valid.any() else 0.
        assert stored_error==0.,(rid,k,stored_error,baseline_error)
        lost=available & ~np.isfinite(split)&interior[:,None,None]
        assert not np.any(lost&~hazard[:,None,None])
        rows.append(dict(recording=rid,cut_frame=k,cut_seconds=k/20,context_start_frame=low,context_end_frame=high-1,
            native_hazard_frames=int(hazard.sum()),normalized_coordinate_values_lost_on_split=int(lost.sum()),
            clean_coordinate_values_compared=int(clear.sum()),max_clean_split_difference=error,
            max_float64_vs_stored_difference=baseline_error,max_stored_precision_replay_difference=stored_error))
    s.p.old.csvout(s.OUT/'preprocessing_replay.csv',rows)
    s.p.save(s.OUT/'preprocessing_verification.json',dict(cuts=len(rows),actual_production_functions=True,
        clean_values_identical=True,saved_conditioned_replay_verified=True,source_files_unchanged=True,
        script_sha256=s.p.old.sha(__file__),note='Bounded preprocessing locality, not recovered missing motion or global alignment correctness'))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
