"""Time-sampled, causal or delayed LF-DVE pipeline."""
from __future__ import annotations

from collections import deque
import time
import numpy as np

from .modules.ground_seg import UGSeg, UGSegConfig
from .modules.dynamic_det import SGDMOS, SGDMOSConfig
from .modules.velocity_est import DegeneracyAwareVelocityEstimator, VelocityConfig


class LFDVE:
    """Consume chronological scans. Centered mode emits None until lookahead is available.

    The default offsets in seconds are -0.6, -0.3, 0. Centered mode also uses
    +0.3 and +0.6. Call flush() at the end of a centered sequence. Use mode
    'legacy' to replay the last window_size consecutive scans.
    """

    def __init__(self, ground_cfg: UGSegConfig | None = None,
                 dyn_cfg: SGDMOSConfig | None = None, vel_cfg: VelocityConfig | None = None,
                 window_size: int = 5, *, mode='causal', spacing=.3, retention=1.5):
        if mode not in ('causal', 'centered', 'legacy') or spacing <= 0 or window_size < 3:
            raise ValueError('Invalid sampling configuration')
        if retention < (4 if mode == 'centered' else 2)*spacing:
            raise ValueError('Retention too short for reference offsets')
        self.ground_seg = UGSeg(ground_cfg)
        self.dyn_det = SGDMOS(dyn_cfg)
        self.vel_est = DegeneracyAwareVelocityEstimator(vel_cfg)
        self.window_size, self.mode = window_size, mode
        self.spacing, self.retention = spacing, retention
        self._buf = deque(maxlen=window_size if mode == 'legacy' else None)
        self._pending = deque()

    def reset(self):
        self._buf.clear()
        self._pending.clear()
        self.vel_est.reset()

    def process_frame(self, frame):
        ts = float(frame['timestamp'])
        if not np.isfinite(ts) or (self._buf and ts <= self._buf[-1]['t']):
            raise ValueError('Timestamps must increase. Reset between sequences.')
        start = time.perf_counter()
        p = frame['points']
        mask, info = self.ground_seg.segment(p)
        split = time.perf_counter()
        ids = np.flatnonzero(~mask)
        cur = dict(t=ts, fid=frame['frame_id'], rays=p, ng=p[ids], ids=ids,
                   pose=frame['pose'], beams=frame.get('num_beams', 64),
                   ground=mask, info=info, gtime=split-start)
        self._buf.append(cur)
        cur['prep'] = time.perf_counter()-split
        if self.mode == 'centered':
            self._pending.append(cur)
            if ts-self._pending[0]['t'] < 2*self.spacing-1.e-6:
                return None
            cur = self._pending.popleft()
        return self._emit(cur)

    def flush(self):
        """Emit remaining delayed scans in order with available context."""
        return [self._emit(self._pending.popleft()) for _ in range(len(self._pending))]

    def _emit(self, cur):
        t0 = time.perf_counter()
        ts = cur['t']
        if self.mode == 'legacy':
            win = list(self._buf)
            mid = len(win)-1
        else:
            # Keep sufficient history even if an irregular stream delays emission.
            while self._buf and self._buf[0]['t'] < ts-self.retention:
                self._buf.popleft()
            win = []
            for k in range(-2, 3 if self.mode == 'centered' else 1):
                target = ts+k*self.spacing
                item = min(self._buf, key=lambda x: abs(x['t']-target))
                if abs(item['t']-target) < .5*self.spacing:
                    if not k:
                        mid = len(win)
                    win.append(item)
            while (self._buf and self._buf[0]['t'] < self._buf[-1]['t']-self.retention
                   and (not self._pending or self._buf[0]['t'] < self._pending[0]['t']-2.5*self.spacing)):
                self._buf.popleft()
        n = len(cur['rays'])
        dyn, prob, state = np.zeros(n, bool), np.zeros(n, np.float32), np.zeros(n, np.int32)
        pts = cur['ng'][:0]
        if len(win) >= 3:
            out = self.dyn_det.detect([i['ng'] for i in win], [i['pose'] for i in win],
                                      mid, cur['beams'], ray_scans=[i['rays'] for i in win])
            ids = cur['ids']
            dyn[ids], prob[ids], state[ids] = out
            pts = cur['ng'][out[0]]
        t1 = time.perf_counter()
        objects = self.vel_est.step(pts, cur['pose'], ts)
        t2 = time.perf_counter()
        times = dict(ground_seg=1000*cur['gtime'], dynamic_det=1000*(cur['prep']+t1-t0),
                     velocity_est=1000*(t2-t1))
        times['total'] = sum(times.values())
        return dict(frame_id=cur['fid'], timestamp=ts, ground_mask=cur['ground'],
                    ground_info=cur['info'], dynamic_mask=dyn, dynamic_prob=prob,
                    motion_state=state, objects=objects, timing_ms=times,
                    reference_offsets=[i['t']-ts for i in win])


