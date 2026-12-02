import av
import numpy as np
from fractions import Fraction

from data_clean.timing import align_video_timestamps


def test_long_shared_offset_matches_reader_clock_without_changing_packets(tmp_path):
    source=tmp_path/'source.mp4';shifted=tmp_path/'shifted.mp4';output=tmp_path/'aligned.mp4'
    with av.open(str(source),'w') as c:
        stream=c.add_stream('libx264',rate=30)
        stream.width,stream.height,stream.pix_fmt=32,24,'yuv420p'
        for i in range(4500):
            frame=av.VideoFrame.from_ndarray(np.full((24,32,3),i%100+40,np.uint8),format='rgb24')
            for packet in stream.encode(frame):c.mux(packet)
        for packet in stream.encode():c.mux(packet)
    with av.open(str(source)) as old,av.open(str(shifted),'w',options={'movie_timescale':'1000000'}) as new:
        a=old.streams.video[0];b=new.add_stream_from_template(a)
        tb=Fraction(1,48000);b.time_base=tb
        offset=2019.1004166666664
        for p in old.demux(a):
            if not p.size:continue
            p.pts=round((float(p.pts*p.time_base)+offset)/tb)
            p.dts=round((float(p.dts*p.time_base)+offset)/tb)
            p.duration=1600;p.time_base=tb;p.stream=b;new.mux(p)
    with av.open(str(shifted)) as c:
        original_times=np.array([f.time for f in c.decode(video=0)])
    start=original_times[0]
    query=np.float32(start+(np.arange(4500,dtype=np.float32)/np.float32(30)).astype(np.float64))
    assert np.max(np.abs(query-original_times.astype(np.float32)))>1e-4
    proof=align_video_timestamps(shifted,output,30,[(start,4500)],reader_float32_clock=True)
    with av.open(str(output)) as c:
        aligned=np.array([f.time for f in c.decode(video=0)])
    assert len(aligned)==4500
    assert np.max(np.abs(query-aligned.astype(np.float32)))<1e-5
    assert proof['retained_frames_verified']==proof['compressed_packets_verified']==4500
    assert proof['max_timestamp_rounding_correction_s']<.001
    assert proof['video_encode_calls']==0
