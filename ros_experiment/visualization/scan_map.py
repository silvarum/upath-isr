"""Occupancy evidence from lidar rays only; no world or reference-map input."""
import numpy as np


class ScanMap:
    def __init__(self, width=200, height=200, resolution=.05, origin=(-5., -5.)):
        self.width, self.height, self.resolution = width, height, resolution
        self.origin = origin
        self.log_odds = np.zeros(width*height, dtype=np.float32)
        self.seen = np.zeros(width*height, dtype=bool)
        self.data = np.full(width*height, -1, dtype=np.int8)
        self.revision = self.scans = 0

    def integrate(self, ranges, angle_min, angle_increment, range_min, range_max, pose):
        ranges = np.asarray(ranges, dtype=np.float64)
        x, y, yaw = pose
        valid = (ranges >= range_min) & ~np.isnan(ranges)
        distances = np.minimum(ranges[valid], range_max)
        angles = yaw + angle_min + np.flatnonzero(valid)*angle_increment
        if not distances.size:
            return 0
        steps = np.arange(0., min(float(np.max(distances)),
                                  np.hypot(self.width, self.height)*self.resolution),
                          self.resolution/2)
        xx = np.floor((x + np.cos(angles)[:, None]*steps-self.origin[0])/self.resolution).astype(int)
        yy = np.floor((y + np.sin(angles)[:, None]*steps-self.origin[1])/self.resolution).astype(int)
        mask = ((steps[None, :] < distances[:, None]-self.resolution) &
                (xx >= 0) & (xx < self.width) & (yy >= 0) & (yy < self.height))
        free = np.unique((yy*self.width+xx)[mask])
        hits = np.isfinite(distances) & (distances < range_max-self.resolution)
        hx = np.floor((x+np.cos(angles[hits])*distances[hits]-self.origin[0])/self.resolution).astype(int)
        hy = np.floor((y+np.sin(angles[hits])*distances[hits]-self.origin[1])/self.resolution).astype(int)
        inside = (hx >= 0) & (hx < self.width) & (hy >= 0) & (hy < self.height)
        occupied = np.unique(hy[inside]*self.width+hx[inside])
        # A cell hit by any beam this scan takes precedence over another beam
        # crossing the same discretized cell, avoiding holes in thin walls.
        free = np.setdiff1d(free, occupied, assume_unique=True)
        self.seen[free] = self.seen[occupied] = True
        self.log_odds[free] -= .45
        self.log_odds[occupied] += .85
        np.clip(self.log_odds, -4., 4., out=self.log_odds)
        updated = np.where(self.seen, np.where(self.log_odds > 0, 100, 0), -1).astype(np.int8)
        changed = int(np.count_nonzero(updated != self.data))
        self.data = updated
        self.revision += int(changed > 0)
        self.scans += 1
        return changed
