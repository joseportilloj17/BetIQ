"""NFL schedule source fix.

nfl_data_py.import_schedules() reads http://www.habitatring.com/games.csv, which started
returning 404 (seen 2026-12-24) — that silently removed the game model from every
Games & Edges card ("Model: n/a").  The canonical file lives in nflverse/nfldata.

`patch()` replaces nfl_data_py.import_schedules process-wide (called at server start and
by modules that use schedules), so every existing call site picks up the working source.
"""
import logging
import time

import pandas as pd

logger = logging.getLogger(__name__)

SOURCES = (
    "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
    "http://www.habitatring.com/games.csv",
)
_TTL = 1800
_cache = {"t": 0.0, "df": None}


def _load() -> pd.DataFrame:
    if _cache["df"] is not None and time.time() - _cache["t"] < _TTL:
        return _cache["df"]
    errs = []
    for url in SOURCES:
        try:
            df = pd.read_csv(url, low_memory=False)
            if url != SOURCES[0]:
                logger.warning("[nfl_sched] primary schedule source failed (%s); using %s", errs, url)
            _cache.update(t=time.time(), df=df)
            return df
        except Exception as exc:
            errs.append(f"{url}: {exc}")
    if _cache["df"] is not None:
        logger.warning("[nfl_sched] all schedule sources failed, serving stale cache: %s", errs)
        return _cache["df"]
    raise RuntimeError("NFL schedule download failed: " + " | ".join(errs))


def import_schedules(years) -> pd.DataFrame:
    if not isinstance(years, (list, range, tuple)):
        raise ValueError("Input must be list or range.")
    df = _load()
    return df[df["season"].isin(list(years))].copy()


def patch():
    import nfl_data_py
    if getattr(nfl_data_py.import_schedules, "_betiq_patched", False):
        return
    import_schedules._betiq_patched = True
    nfl_data_py.import_schedules = import_schedules
    logger.info("[nfl_sched] nfl_data_py.import_schedules -> nflverse/nfldata")


patch()
