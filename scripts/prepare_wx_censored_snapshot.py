"""Build a strictly filtered, minimal-column Jun-Sep 2026 weather snapshot for private Colab CPU.

Reads MetaculusBot weather parquets strictly via PyArrow predicate pushdown
(2026-06-01 <= local_date <= 2026-09-30) and minimal column projection.
Never reads or transfers October+ dates, raw pages, tokens, accounts, trades, or secrets.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
BOT_ROOT = Path(r"C:\Users\child\PROJECTS\MetaculusBot\data\weather_edge")
CAT_SRC = BOT_ROOT / "markets" / "catalogue.parquet"
FEAT_SRC = BOT_ROOT / "forecast" / "dev_features.parquet"

OUT_ROOT = REPO_ROOT / "outputs" / "wx_censored_20261230"
SNAP_DIR = OUT_ROOT / "snapshot"
BUNDLE_ZIP = OUT_ROOT / "wx_censored_20261230_bundle.zip"
MANIFEST_JSON = OUT_ROOT / "snapshot_manifest.json"

START = dt.date(2026, 6, 1)
END = dt.date(2026, 9, 30)
KEY = ["city", "kind", "local_date"]

ALLOWED_CAT_COLS = [
    "city",
    "kind",
    "local_date",
    "site",
    "unit",
    "lo",
    "hi",
    "rule_family",
    "winner",
    "close_utc",
    "available",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_snapshot() -> dict:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    date_filter = [("local_date", ">=", START), ("local_date", "<=", END)]

    # 1. Inspect feature schema only to select minimal metadata + numeric m_* forecast columns.
    feat_schema_cols = pq.ParquetFile(FEAT_SRC).schema_arrow.names
    m_cols = sorted(c for c in feat_schema_cols if c.startswith("m_"))
    feat_keep = ["city", "kind", "local_date", "site", "slot", "as_of_utc", *m_cols]

    feat = pd.read_parquet(FEAT_SRC, columns=feat_keep, filters=date_filter)
    feat = feat.sort_values(KEY + ["slot"]).reset_index(drop=True)

    # 2. Read catalogue strictly with PyArrow date predicate pushdown and minimal column allowlist.
    cat_read_cols = [
        "city",
        "kind",
        "local_date",
        "station",
        "unit",
        "lo",
        "hi",
        "rule_family",
        "winner",
        "close_utc",
    ]
    cat = pd.read_parquet(CAT_SRC, columns=cat_read_cols, filters=date_filter)

    # Match labels.py station resolution: Hong Kong has null station in catalogue -> HKO.
    feat_site_map = (
        feat.drop_duplicates(["city"])
        .set_index("city")["site"]
        .to_dict()
    )
    cat["site"] = cat["station"].fillna(cat["city"].map(feat_site_map)).fillna("HKO")
    cat["available"] = cat.groupby(KEY)["close_utc"].transform("max") + pd.Timedelta(days=1)
    cat = cat[ALLOWED_CAT_COLS].sort_values(KEY + ["lo"], na_position="first").reset_index(drop=True)

    # 3. Strict pre-transfer seal & integrity checks.
    for name, df in [("features_jun_sep", feat), ("catalogue_bins_jun_sep", cat)]:
        ld = pd.to_datetime(df["local_date"]).dt.date
        assert len(df) > 0, f"{name} is empty"
        assert ld.min() >= START, f"{name} min date {ld.min()} < {START}"
        assert ld.max() <= END, f"{name} max date {ld.max()} > {END}"
        assert int((ld > END).sum()) == 0, f"{name} contains post-September rows"
        assert df["site"].isna().sum() == 0, f"{name} contains null site"

    assert list(cat.columns) == ALLOWED_CAT_COLS
    assert list(feat.columns) == feat_keep

    win_counts = cat.groupby(KEY)["winner"].sum()
    assert bool((win_counts == 1).all()), "Every catalogue event must have exactly 1 winning bin"
    assert not cat.duplicated(KEY + ["lo", "hi"]).any(), "Duplicate bins in catalogue"
    assert not feat.duplicated(KEY + ["slot"]).any(), "Duplicate (city, kind, local_date, slot) in features"

    # Verify station bindings highlighted in Dot 2 review.
    denver_sites = sorted(cat.loc[cat["city"] == "denver", "site"].unique().tolist())
    hk_sites = sorted(cat.loc[cat["city"] == "hong-kong", "site"].unique().tolist())
    assert denver_sites == ["KBKF"], f"Unexpected Denver sites: {denver_sites}"
    assert hk_sites == ["HKO"], f"Unexpected Hong Kong sites: {hk_sites}"

    # Verify matched site agreement between catalogue and features.
    cat_ev = cat[cat["winner"]].copy()
    cat_ev["is_open_tail"] = cat_ev["lo"].isna() | cat_ev["hi"].isna()
    feat_ev = feat.drop_duplicates(KEY)[KEY + ["site"]]
    chk = cat_ev.merge(feat_ev, on=KEY, how="inner", suffixes=("_cat", "_feat"))
    assert int((chk["site_cat"] != chk["site_feat"]).sum()) == 0, "Station mismatch between catalogue and features"

    # 4. Write filtered, projected snapshot parquets locally.
    feat_out = SNAP_DIR / "features_jun_sep.parquet"
    cat_out = SNAP_DIR / "catalogue_bins_jun_sep.parquet"
    feat.to_parquet(feat_out, index=False)
    cat.to_parquet(cat_out, index=False)

    # 5. Pack minimal private upload bundle (snapshot parquets + experiment & test scripts).
    exp_script = REPO_ROOT / "scripts" / "wx_censored_experiment.py"
    test_script = REPO_ROOT / "scripts" / "test_wx_censored.py"
    assert exp_script.is_file(), f"Missing {exp_script}"
    assert test_script.is_file(), f"Missing {test_script}"

    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(feat_out, "snapshot/features_jun_sep.parquet")
        zf.write(cat_out, "snapshot/catalogue_bins_jun_sep.parquet")
        zf.write(exp_script, "wx_censored_experiment.py")
        zf.write(test_script, "test_wx_censored.py")

    missing_cities = sorted(set(cat_ev["city"]) - set(feat_ev["city"]))
    manifest = {
        "job_id": "wx-censored-20261230",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_window": {"min_allowed": str(START), "max_allowed": str(END)},
        "features": {
            "path": str(feat_out),
            "size_bytes": feat_out.stat().st_size,
            "sha256": sha256_file(feat_out),
            "rows": int(len(feat)),
            "unique_events": int(len(feat_ev)),
            "cities": int(feat_ev["city"].nunique()),
            "date_min": str(pd.to_datetime(feat["local_date"]).dt.date.min()),
            "date_max": str(pd.to_datetime(feat["local_date"]).dt.date.max()),
            "m_model_cols_count": len(m_cols),
            "columns": feat_keep,
        },
        "catalogue_bins": {
            "path": str(cat_out),
            "size_bytes": cat_out.stat().st_size,
            "sha256": sha256_file(cat_out),
            "rows": int(len(cat)),
            "unique_events": int(len(cat_ev)),
            "cities": int(cat_ev["city"].nunique()),
            "open_tail_winners_total": int(cat_ev["is_open_tail"].sum()),
            "date_min": str(pd.to_datetime(cat["local_date"]).dt.date.min()),
            "date_max": str(pd.to_datetime(cat["local_date"]).dt.date.max()),
            "columns": ALLOWED_CAT_COLS,
        },
        "coverage_preview": {
            "matched_events": int(len(chk)),
            "unmatched_events": int(len(cat_ev) - len(chk)),
            "missing_cities": missing_cities,
            "denver_sites": denver_sites,
            "hong_kong_sites": hk_sites,
        },
        "bundle_zip": {
            "path": str(BUNDLE_ZIP),
            "size_bytes": BUNDLE_ZIP.stat().st_size,
            "sha256": sha256_file(BUNDLE_ZIP),
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_snapshot()
    print(json.dumps(m, indent=2))
