"""Hawkes fits are the slow part (seconds per day of data), so each one is kept under data/fits and reused."""
import numpy as np
from .data import ROOT
from .evaluate import DAY
from .model import betas_for, fit, fit_windows

class Fitter:
    """Give this to evaluate.walk as `each`. It fits the models while the day's events are in memory.

    daily:  {name: half-lives}                    one fit per day, used the next day (H1, H2)
    hourly: {name: (half-lives, window in hours)} 24 fits per day, each on the hours just before it (H3)
    tag:    set it when the events were changed first, so those fits are stored apart"""
    def __init__(self, symbol, daily=None, hourly=None, tag=""):
        self.symbol, self.daily, self.hourly, self.tag, self.yesterday = symbol, daily or {}, hourly or {}, tag, None

    def __call__(self, day, t, side):
        pick = lambda powers: [day.powers.index(p) for p in powers]
        cold = lambda s0: "" if s0.any() else "-cold"          # the first day of a walk starts with empty memories: keep it apart
        for name, powers in self.daily.items():
            run = lambda: [fit(t, side, DAY, betas_for(powers), day.s0[:, pick(powers)])]
            day.fits[name] = self._cached(day.date, "day" + cold(day.s0), powers, run)[0]
        for name, (powers, hours) in self.hourly.items():
            if self.yesterday is None: continue                # the window reaches back over midnight
            t0, side0, s0 = self.yesterday
            run = lambda: fit_windows(np.r_[t0, t + DAY], np.r_[side0, side], betas_for(powers), s0[:, pick(powers)],
                                      DAY + 3600.0 * np.arange(24), 3600.0 * hours)
            day.fits[name] = self._cached(day.date, f"{hours}h" + cold(s0), powers, run)
        self.yesterday = (t, side, day.s0)

    def _cached(self, date, kind, powers, run):
        path = ROOT / "data/fits" / self.symbol / f"{date}_{kind}{self.tag}_{'-'.join(map(str, powers))}.npz"
        if not path.exists():
            fits = run(); path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, mu=[p["mu"] for p in fits], A=[p["A"] for p in fits], ll=[p.get("ll", np.nan) for p in fits])
        z = np.load(path)
        return [dict(mu=m, A=A, ll=ll, betas=betas_for(powers)) for m, A, ll in zip(z["mu"], z["A"], z["ll"])]
