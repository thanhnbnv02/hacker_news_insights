"""Time-related preprocessing and feature engineering (Issue #14).

Build 29 temporal predictors from Hacker News submissions and export labeled
chronological ML splits. Only strictly earlier submissions contribute to history.
Run from the repository root or import the functions; no notebook is required.

Usage: python time_features_ml.py --help
"""
from pathlib import Path
import argparse
import os
import json
import numpy as np
import pandas as pd

DATA_PATH = Path(os.getenv("HN_DATA_PATH", "data/hacker_news_data.json"))
OUT = Path(os.getenv("HN_TIME_ML_OUTPUT_DIR", "data/processed/time_ml"))
TRAIN_END = pd.Timestamp("2026-07-01", tz="UTC")
VAL_END = pd.Timestamp("2026-09-01", tz="UTC")
VIRAL_POINT = 100
DAY = 86400
SPLITS = ("train", "validation", "test")
KEYS = ["id", "datetime_utc", "y"]

CAL_CAT = ["hour", "weekday", "month", "day_of_month", "hour_of_week"]
CAL_NUM = ["is_weekend", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "month_sin", "month_cos"]
BASE_TIME = ["hour", "weekday"]

def calendar_features(frame):
    x = frame.copy()
    t = x["datetime_utc"].dt
    h, w, m = t.hour, t.dayofweek, t.month
    x["hour"], x["weekday"], x["month"] = h.astype(str), w.astype(str), m.astype(str)
    x["day_of_month"] = t.day.astype(str)
    x["hour_of_week"] = (w * 24 + h).astype(str)
    x["is_weekend"] = w.ge(5).astype("int8")
    x["date"] = t.strftime("%Y-%m-%d")
    x["year_month"] = t.strftime("%Y-%m")
    x["quarter"] = t.quarter
    for name, value, period in [("hour", h, 24), ("weekday", w, 7), ("month", m-1, 12)]:
        x[f"{name}_sin"] = np.sin(2*np.pi*value/period)
        x[f"{name}_cos"] = np.cos(2*np.pi*value/period)
    return x

AUTHOR_WINDOWS = {"1h": 3600, "24h": DAY, "7d": 7*DAY, "30d": 30*DAY, "90d": 90*DAY}
GLOBAL_WINDOWS = {"1h": 3600, "24h": DAY, "7d": 7*DAY}
AUTHOR_FEATURES = [f"author_posts_{k}" for k in AUTHOR_WINDOWS] + [
    "author_prior_posts", "author_posts_today", "author_hours_since_previous",
    "author_observed_age_days", "author_posts_per_day_7d", "author_posts_per_day_30d",
    "author_unknown", "author_no_prior_observed"]
GLOBAL_FEATURES = [f"platform_posts_{k}" for k in GLOBAL_WINDOWS] + ["platform_posts_today"]
ACTIVITY = AUTHOR_FEATURES + GLOBAL_FEATURES

def history_features(frame):
    x = calendar_features(frame).sort_values(["datetime_utc", "id"], kind="stable").reset_index(drop=True)
    # Timestamp unit is explicit, even on pandas versions with non-nanosecond datetime storage.
    t = x["datetime_utc"].to_numpy(dtype="datetime64[s]").astype("int64")
    left = np.searchsorted(t, t, side="left")
    for key, width in GLOBAL_WINDOWS.items():
        x[f"platform_posts_{key}"] = left - np.searchsorted(t, t-width, side="left")
    x["platform_posts_today"] = left - np.searchsorted(t, t//DAY*DAY, side="left")
    arrays = {c: np.full(len(x), np.nan) for c in AUTHOR_FEATURES if c != "author_unknown"}
    # Positions are already chronological within each author.
    for positions in x.groupby("author", sort=False, dropna=True).indices.values():
        at = t[positions]
        aleft = np.searchsorted(at, at, side="left")
        for key, width in AUTHOR_WINDOWS.items():
            arrays[f"author_posts_{key}"][positions] = aleft - np.searchsorted(at, at-width, side="left")
        arrays["author_prior_posts"][positions] = aleft
        arrays["author_posts_today"][positions] = aleft - np.searchsorted(at, at//DAY*DAY, side="left")
        arrays["author_no_prior_observed"][positions] = (aleft == 0).astype(float)
        has_prior = aleft > 0
        arrays["author_hours_since_previous"][positions[has_prior]] = (at[has_prior]-at[aleft[has_prior]-1])/3600
        arrays["author_observed_age_days"][positions[has_prior]] = (at[has_prior]-at[0])/DAY
    arrays["author_posts_per_day_7d"] = arrays["author_posts_7d"]/7
    arrays["author_posts_per_day_30d"] = arrays["author_posts_30d"]/30
    for c, values in arrays.items():
        x[c] = values
    x["author_unknown"] = x["author"].isna().astype("int8")
    x["history_90d_available"] = (t-t.min() >= 90*DAY)
    return x

MODEL_INPUTS = CAL_CAT + CAL_NUM + ACTIVITY
assert len(MODEL_INPUTS) == len(set(MODEL_INPUTS)) == 29
READ_TYPES = {"id": "string", **{c: str for c in CAL_CAT}}


def load_history(data_path=DATA_PATH):
    """Validate raw input and retain genuine reposts for historical counts."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing {data_path}. Obtain the full dataset or set HN_data_path.")
    raw = pd.read_json(data_path, dtype=False)
    required = {"id", "author", "created_at_i", "points", "url"}
    if missing := required - set(raw.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if raw.empty:
        raise ValueError("Empty source")
    work = raw.copy()
    work["id"] = work["id"].astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    work["id"] = work["id"].where(work["id"].str.fullmatch(r"[1-9][0-9]*", na=False))
    work["author"] = work["author"].astype("string").str.strip().replace("", pd.NA)
    seconds = pd.to_numeric(work["created_at_i"], errors="coerce")
    seconds = seconds.where(np.isfinite(seconds) & seconds.mod(1).eq(0) & seconds.gt(0))
    work["datetime_utc"] = pd.to_datetime(seconds, unit="s", utc=True, errors="coerce")
    p = pd.to_numeric(work["points"], errors="coerce")
    work["points"] = p.where(np.isfinite(p) & p.ge(0) & p.mod(1).eq(0))
    valid = work["id"].notna() & work["datetime_utc"].notna()
    history = work.loc[valid].drop_duplicates("id", keep="first").copy()
    if history.empty:
        raise ValueError("No valid story IDs and timestamps")
    print(f"Raw: {len(raw):,} | Invalid ID/time: {(~valid).sum():,} | Duplicate IDs: {valid.sum()-len(history):,}")
    print(f"Unique stories: {len(history):,} | Missing author: {history.author.isna().sum():,} | Unknown points: {history.points.isna().sum():,}")
    print("Observed coverage:", history.datetime_utc.min(), "to", history.datetime_utc.max())
    return history


def run_checks():
    """Check historical windows, missing authors, and absence of future leakage."""
    fixture = pd.DataFrame({"id": ["1","2","3","4","5","6"], "author": ["a","a","a","b",None,"a"],
                            "datetime_utc": pd.to_datetime(["2026-01-01 00:00","2026-01-02 00:00","2026-01-02 00:00","2026-01-02 00:00","2026-01-02 00:00","2026-01-09 00:00"], utc=True)})
    f = history_features(fixture).set_index("id")
    assert f.loc["1", "author_prior_posts"] == 0
    assert pd.isna(f.loc["1", "author_hours_since_previous"])
    assert f.loc["2", "author_posts_24h"] == f.loc["3", "author_posts_24h"] == 1
    assert f.loc["3", "author_prior_posts"] == 1
    assert f.loc["4", "author_prior_posts"] == 0
    assert pd.isna(f.loc["5", "author_posts_7d"])
    assert f.loc["6", "author_posts_7d"] == 2
    assert f.loc["2", "platform_posts_24h"] == 1
    pd.testing.assert_frame_equal(history_features(fixture.iloc[:5]).set_index("id")[ACTIVITY], f.loc[fixture.id.iloc[:5], ACTIVITY])
    print("Temporal feature checks passed.")


def build_splits(history, *, train_end=TRAIN_END, val_end=VAL_END,
                 dedup_urls=True, require_90d_history=True):
    """Build labeled splits with the original URL policy and optional warm-up."""
    train_end = pd.to_datetime(train_end, utc=True)
    val_end = pd.to_datetime(val_end, utc=True)
    if pd.isna(train_end) or pd.isna(val_end) or train_end >= val_end:
        raise ValueError("Training cutoff must be earlier than validation cutoff.")
    eligible = history["points"].notna()
    if dedup_urls:
        eligible &= ~(history["url"].notna() & history["url"].duplicated(keep="first"))
    features = history_features(history)
    features["y"] = (features["points"] > VIRAL_POINT).where(features["points"].notna()).astype("Int8")
    features["model_eligible"] = features["id"].isin(history.loc[eligible, "id"])
    t = features["datetime_utc"]
    features["split"] = np.select([t < train_end, t < val_end], ["train", "validation"], default="test")
    assert len(MODEL_INPUTS) == len(set(MODEL_INPUTS)) == 29
    assert not set(MODEL_INPUTS) & {"points", "num_comments", "id", "author", "datetime_utc", "split", "y", "history_90d_available", "model_eligible"}
    assert features.id.is_unique
    mask = features.model_eligible.copy()
    if require_90d_history:
        mask &= features.history_90d_available
    cohort = features.loc[mask].copy()
    if cohort.empty:
        raise ValueError("No eligible labeled rows. Check dataset coverage and warm-up setting.")
    # Keep categories explicitly as strings, including after CSV reload.
    cohort[CAL_CAT] = cohort[CAL_CAT].astype(str)
    # Scores are not exported as inputs; label is a separate column.
    parts = {name: cohort.loc[cohort.split.eq(name), KEYS + MODEL_INPUTS].reset_index(drop=True) for name in SPLITS}
    if parts["train"].empty or parts["validation"].empty:
        raise ValueError("Training or validation is empty. Check date coverage and warm-up setting.")
    assert parts["train"].datetime_utc.max() < train_end
    assert parts["validation"].datetime_utc.min() >= train_end
    assert parts["validation"].datetime_utc.max() < val_end
    if not parts["test"].empty:
        assert parts["test"].datetime_utc.min() >= val_end
    assert cohort.y.notna().all()
    assert (features.loc[features.author_unknown.eq(1), "author_posts_7d"].isna()).all()
    assert sum(len(p) for p in parts.values()) == len(cohort)
    print(f"History events: {len(features):,}; ML rows: {len(cohort):,}")
    print("Excluded labeled rows due to warm-up:", int((features.model_eligible & ~features.history_90d_available).sum()) if require_90d_history else 0)
    # Test outcomes are deliberately not summarized here.
    summary = pd.DataFrame([{"split":name,"rows":len(p),"first_utc":str(p.datetime_utc.min()),"last_utc":str(p.datetime_utc.max()),"viral_rate":float(p.y.mean()) if name != "test" and len(p) else None} for name,p in parts.items()])
    print(summary.to_string(index=False))
    return parts, summary


def export_splits(parts, summary, *, output_dir=OUT, data_path=DATA_PATH,
                  train_end=TRAIN_END, val_end=VAL_END, dedup_urls=True,
                  require_90d_history=True):
    """Save compressed split tables and the feature schema."""
    output_dir = Path(output_dir)
    train_end = pd.to_datetime(train_end, utc=True)
    val_end = pd.to_datetime(val_end, utc=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(output_dir / f"{name}.csv.gz", index=False)
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    manifest = {
        "source": str(data_path), "timezone": "UTC", "target": "y", "viral_definition": "points > 100",
        "key_columns": ["id", "datetime_utc"], "model_input_columns": MODEL_INPUTS,
        "categorical_columns": CAL_CAT, "numeric_columns": CAL_NUM + ACTIVITY,
        "baseline_time_columns": BASE_TIME,
        "calendar_columns": CAL_CAT + CAL_NUM, "author_columns": AUTHOR_FEATURES, "platform_columns": GLOBAL_FEATURES,
        "train_end_exclusive": str(train_end), "validation_end_exclusive": str(val_end),
        "dedup_urls_for_model": dedup_urls, "require_90d_history": require_90d_history,
        "history_policy": "unique IDs; strictly earlier timestamps; includes reposts and unknown scores",
        "rows": {name: len(part) for name,part in parts.items()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved:", output_dir.resolve())
    return manifest


def load_split(name, output_dir=OUT):
    """Return X, y for one exported split; no identifiers or outcomes in X."""
    if name not in SPLITS:
        raise ValueError(f"Unknown split: {name}")
    output_dir = Path(output_dir)
    schema = json.loads((output_dir / "manifest.json").read_text())
    frame = pd.read_csv(output_dir / f"{name}.csv.gz", dtype=READ_TYPES,
                        parse_dates=["datetime_utc"])
    return frame[schema["model_input_columns"]], frame["y"].astype(int)


def attach_time_features(original, split, output_dir=OUT):
    """Join exported features by ID, checking overlapping columns."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    right = pd.read_csv(Path(output_dir) / f"{split}.csv.gz", dtype=READ_TYPES)
    left = original.copy()
    left["id"] = left["id"].astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    if left.id.isna().any() or not left.id.is_unique:
        raise ValueError("Original modeling dataframe must have unique nonmissing IDs")
    common = [c for c in MODEL_INPUTS + ["y"] if c in left.columns]
    merged = left.merge(right[["id", "y"] + MODEL_INPUTS], on="id", how="inner", validate="one_to_one", suffixes=("", "__time"))
    for c in common:
        a, b = merged[c], merged[c + "__time"]
        if c in CAL_CAT:
            ok = a.astype(str).eq(b.astype(str)).all()
        else:
            ok = np.allclose(pd.to_numeric(a, errors="raise").to_numpy(dtype=float), pd.to_numeric(b, errors="raise").to_numpy(dtype=float), equal_nan=True)
        if not ok:
            raise ValueError(f"Original and temporal values disagree: {c}")
        merged = merged.drop(columns=c + "__time")
    print(f"Matched {len(merged):,}/{len(left):,} original rows in {split}")
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Raw Hacker News JSON")
    parser.add_argument("--output", type=Path, default=OUT, help="Export directory")
    parser.add_argument("--train-end", default=str(TRAIN_END), help="Exclusive train cutoff (UTC)")
    parser.add_argument("--val-end", default=str(VAL_END), help="Exclusive validation cutoff (UTC)")
    parser.add_argument("--keep-reposts", action="store_true", help="Keep repeated URLs in ML cohort")
    parser.add_argument("--no-warmup", action="store_true", help="Include initial 90 days in ML cohort")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic checks and exit")
    args = parser.parse_args(argv)
    if args.self_test:
        run_checks()
        return
    history = load_history(args.data)
    options = dict(train_end=args.train_end, val_end=args.val_end,
                   dedup_urls=not args.keep_reposts, require_90d_history=not args.no_warmup)
    parts, summary = build_splits(history, **options)
    export_splits(parts, summary, output_dir=args.output, data_path=args.data, **options)
    for name in SPLITS:
        X, y = load_split(name, args.output)
        assert X.shape[1] == 29
        print(f"{name}: X={X.shape}, y={y.shape}")


if __name__ == "__main__":
    main()
