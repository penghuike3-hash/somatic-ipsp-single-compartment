"""Reconstructions, responses to current steps and background noise from the Allen Cell Types Database.

Reads ../inputs/cell_list.csv (specimen and file numbers) and ../inputs/current_steps.csv (sweep, onset and amplitude of the steps).
These are all sweeps of the 206 cells with the stimulus "Long Square", a duration above 0.8 s and an amplitude below -1 pA.
Usage: python3 recordings.py swc|traces OUTPUT_FOLDER [FOLDER_WITH_NWB_FILES]
swc     swc/<cell>.swc, checked against the SHA-256 sums in cell_list.csv
traces  steps.npz   one array per cell, one row per sweep: sweep number, baseline (mV), amplitude (pA, hyperpolarizing positive),
                    response in 1000 bins of 1 ms from the onset (mV below the baseline). Baseline: mean of the 100 ms before the onset.
        noise.npz   one array per cell, segments x 200 bins of 0.5 ms (mV): the 100 ms from 1.6 s after the onset of the step (it lasts
                    1 s), relative to the mean of the 2 ms before them, hyperpolarization positive. The mean over the m segments is
                    subtracted and the rest multiplied by sqrt(m / (m - 1)).
Without a folder of NWB files, named <cell>.nwb, only the needed parts of each file are downloaded.
"""

import hashlib, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import h5py, numpy as np, pandas as pd

URL = "https://api.brain-map.org/api/v2/well_known_file_download/"
INPUTS = Path(__file__).resolve().parent.parent / "inputs"


def get(url, headers={}):
    for k in range(4):
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as r:
                return r.read(), r.headers
        except OSError:
            if k == 3:
                raise
            time.sleep(2 * (k + 1))


class Remote:
    """A file on the server that h5py can read. Blocks of at least 640 kB are fetched when needed."""

    def __init__(self, number):
        self.url, self.pos, self.size, self.blocks = URL + str(number), 0, None, []
        self.fetch(0, 196608)

    def fetch(self, start, n):
        stop = start + n - 1 if self.size is None else min(self.size, start + n) - 1
        b, h = get(self.url, {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"})
        span, size = h["Content-Range"].split("/")
        assert span.startswith(f"bytes {start}-") and len(b) == min(stop + 1, int(size)) - start
        self.size = int(size)
        self.blocks.append((start, b))

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        a = self.pos
        n = max(0, self.size - a) if n < 0 else max(0, min(n, self.size - a))
        if not n:
            return b""
        for retry in (0, 1):
            for start, b in reversed(self.blocks):
                if start <= a and a + n <= start + len(b):
                    self.pos += n
                    return b[a - start : a - start + n]
            self.fetch(max(0, a - 8192), max(640 * 1024, n + 16384))


def one_cell(cell, number, sweeps, folder):
    """Arrays of steps.npz and noise.npz for one cell."""
    steps, back = [], []
    with h5py.File(Path(folder) / f"{cell}.nwb" if folder else Remote(number), "r") as f:
        for s in sweeps.itertuples():
            g = f[f"acquisition/timeseries/Sweep_{s.sweep}"]
            i = f[f"stimulus/presentation/Sweep_{s.sweep}/data"]
            rate = float(g["starting_time"].attrs["rate"])
            on = round(s.onset_s * rate)
            v = lambda a, n: np.asarray(g["data"][a : a + n], float) * 1000  # the files hold volts
            base = v(on - round(0.1 * rate), round(0.1 * rate)).mean()
            x = v(on, round(rate))
            steps.append(np.r_[s.sweep, base, -s.current_pA, base - x.reshape(1000, -1).mean(1)])
            a, n = round((s.onset_s + 1.4) * rate), round(0.3 * rate)
            y, command = v(a, n).reshape(600, -1).mean(1), np.asarray(i[a : a + n], float)
            assert abs(command).max() < 1e-18  # no current
            assert -120 < y.min() and y.max() < -20
            back.append(y[396:400].mean() - y[400:])
    back = np.array(back)
    return np.array(steps), (back - back.mean(0)) * np.sqrt(len(back) / (len(back) - 1))


if __name__ == "__main__":
    what, out = sys.argv[1], Path(sys.argv[2])
    folder = sys.argv[3] if len(sys.argv) > 3 else None
    cells = pd.read_csv(INPUTS / "cell_list.csv")
    out.mkdir(parents=True, exist_ok=True)
    if what == "swc":
        (out / "swc").mkdir(exist_ok=True)
        for c in cells.itertuples():
            b = get(URL + str(c.swc_file_id))[0]
            assert hashlib.sha256(b).hexdigest() == c.swc_sha256, c.cell
            (out / "swc" / f"{c.cell}.swc").write_bytes(b)
    else:
        sweeps = dict(
            list(pd.read_csv(INPUTS / "current_steps.csv", float_precision="round_trip").groupby("cell"))
        )
        with ThreadPoolExecutor(1 if folder else 6) as ex:
            res = list(
                ex.map(lambda c: one_cell(c.cell, c.nwb_file_id, sweeps[c.cell], folder), cells.itertuples())
            )
        for name, k in (("steps", 0), ("noise", 1)):
            np.savez_compressed(out / f"{name}.npz", **{str(c): r[k] for c, r in zip(cells.cell, res)})
