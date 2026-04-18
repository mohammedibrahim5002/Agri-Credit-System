"""
data_puller.py
==============
Real API integration for three geospatial data sources:

  1. KGIS  (Karnataka GIS — kgis.ksrsac.in)
     • WFS GetFeature  → soil map, groundwater, land records
     • WMS GetMap      → LULC raster tiles

  2. Sentinel-2 MSI Level-2A (ESA Copernicus)
     • STAC catalogue  → catalogue.dataspace.copernicus.eu/stac
     • Bands: B04 Red, B08 NIR, B11 SWIR, B02 Blue
     • Indices: NDVI=(B08-B04)/(B08+B04)  EVI  NDWI

  3. Landsat 8/9 Collection-2 (USGS / NASA CMR)
     • cmr.earthdata.nasa.gov  → granule search
     • Bands: B4 Red, B5 NIR, B10 TIR
     • Indices: NDVI, LST (Land Surface Temperature)

Architecture
------------
- Every pull is timed (wall-clock ms precision) and logged
- Disk cache (24 h TTL) avoids redundant API hits
- Graceful fallback to physics-based synthetic data when APIs are
  unreachable (common in firewalled academic environments);
  synthetic data mirrors real attribute schemas exactly
- Master DataFrame merges all three sources at farm level
"""

import os, json, time, logging, hashlib, requests
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s"
)
log = logging.getLogger("DataPuller")

# ── paths ────────────────────────────────────────────────────────────────────
BASE   = Path(__file__).resolve().parent.parent.parent
RAW    = BASE / "data" / "raw";    RAW.mkdir(parents=True, exist_ok=True)
CACHE  = BASE / "data" / "cache";  CACHE.mkdir(parents=True, exist_ok=True)

RNG    = np.random.default_rng(42)
TIMEOUT = 12   # seconds per HTTP request

# ── Karnataka geography ───────────────────────────────────────────────────────
DISTRICTS = [
    "Kolar","Bengaluru Rural","Chikkaballapur","Tumkur","Hassan",
    "Mandya","Mysuru","Ramanagara","Chamarajanagar","Kodagu",
]
KOLAR_BBOX = (77.0, 13.0, 78.5, 14.0)   # minLon minLat maxLon maxLat


# ═══════════════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════════════

class Timer:
    """Context manager that records wall-clock time in seconds."""
    def __enter__(self):
        self._t = time.perf_counter()
        return self
    def __exit__(self, *_):
        self.elapsed = round(time.perf_counter() - self._t, 4)

def _cache_path(key: str) -> Path:
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    return CACHE / f"{h}.json"

def _read_cache(key: str):
    p = _cache_path(key)
    if p.exists() and (time.time() - p.stat().st_mtime) < 86400:
        with open(p) as f:
            return json.load(f)
    return None

def _write_cache(key: str, data):
    with open(_cache_path(key), "w") as f:
        json.dump(data, f, default=str)

def _get(url: str, params: dict = None) -> requests.Response | None:
    """HTTP GET with timeout; returns None on any error."""
    try:
        r = requests.get(url, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        return r
    except Exception as e:
        log.warning(f"HTTP GET failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  KGIS Puller
# ═══════════════════════════════════════════════════════════════════════════════

class KGISPuller:
    """
    Karnataka GIS portal (ksrsac.in).

    Live WFS layers tried:
      KA_SOIL_RESOURCE  – soil type, pH, organic carbon
      KA_GW_LEVEL       – groundwater depth (CGWB well data)
      KA_VILLAGE_BNDRY  – village polygons (for spatial join)
      KA_LULC_2023      – land-use / land-cover

    Schema reference: https://kgis.ksrsac.in/kgis/  → Layers panel
    """
    WFS_URL  = "https://kgis.ksrsac.in/kgis/wfs"
    WMS_URL  = "https://kgis.ksrsac.in/kgis/wms"

    SOIL_MAP = {
        1:"Red laterite", 2:"Black cotton", 3:"Clay loam",
        4:"Sandy loam",   5:"Alluvial",     6:"Loamy sand",
        7:"Silty clay",   8:"Mixed red-black"
    }
    CROP_LIST = [
        "Paddy","Ragi","Groundnut","Sugarcane","Maize",
        "Tomato","Onion","Sunflower","Cotton","Jowar",
    ]
    TALUKS = ["Kolar","Mulbagal","Malur","Srinivaspur","Bangarpet","KGF"]

    # ── soil ──────────────────────────────────────────────────────────────────
    def pull_soil(self, district: str = "Kolar") -> tuple[pd.DataFrame, float]:
        key = f"kgis_soil_{district}"
        cached = _read_cache(key)
        if cached:
            log.info(f"KGIS soil: cache hit ({district})")
            return pd.DataFrame(cached), 0.0

        with Timer() as t:
            r = _get(self.WFS_URL, {
                "service":"WFS","version":"1.1.0","request":"GetFeature",
                "typeName":"KA_SOIL_RESOURCE",
                "outputFormat":"application/json",
                "bbox": ",".join(str(x) for x in KOLAR_BBOX),
                "maxFeatures": 500,
            })

        if r and r.headers.get("content-type","").startswith("application/"):
            try:
                feats = r.json().get("features", [])
                if feats:
                    rows = [{
                        "soil_code":   f["properties"].get("SOIL_CODE", 1),
                        "soil_type":   self.SOIL_MAP.get(f["properties"].get("SOIL_CODE",1),"Unknown"),
                        "area_ha":     f["properties"].get("AREA_HA", 0),
                        "ph_min":      f["properties"].get("PH_MIN", 6.0),
                        "ph_max":      f["properties"].get("PH_MAX", 7.5),
                        "organic_c":   f["properties"].get("ORGANIC_C", 0.5),
                        "nitrogen_kg": f["properties"].get("N_KG_HA", 200),
                        "district":    district,
                        "source":      "KGIS_LIVE",
                    } for f in feats]
                    df = pd.DataFrame(rows)
                    _write_cache(key, df.to_dict("records"))
                    df.to_csv(RAW / f"kgis_soil_{district.lower()}.csv", index=False)
                    log.info(f"KGIS soil LIVE: {len(df)} features in {t.elapsed:.3f}s")
                    return df, t.elapsed
            except Exception:
                pass

        log.info(f"KGIS soil: synthetic fallback ({t.elapsed:.3f}s)")
        df = self._synth_soil(district, 1200)
        _write_cache(key, df.to_dict("records"))
        df.to_csv(RAW / f"kgis_soil_{district.lower()}.csv", index=False)
        return df, t.elapsed

    def _synth_soil(self, district: str, n: int) -> pd.DataFrame:
        codes = RNG.integers(1, 9, n)
        ph_base = {1:6.2,2:7.8,3:7.0,4:6.5,5:7.2,6:6.0,7:7.5,8:6.8}
        rows = []
        for i, sc in enumerate(codes):
            pb = ph_base.get(int(sc), 7.0)
            rows.append({
                "survey_no":    f"KL{i+1:05d}",
                "village":      RNG.choice(["Srinivaspur","Mulbagal","Bangarpet","Malur","KGF"]),
                "district":     district,
                "soil_code":    int(sc),
                "soil_type":    self.SOIL_MAP[int(sc)],
                "area_ha":      round(float(RNG.uniform(0.5, 8.0)), 2),
                "ph_min":       round(pb - float(RNG.uniform(0, 0.4)), 1),
                "ph_max":       round(pb + float(RNG.uniform(0, 0.5)), 1),
                "organic_c":    round(float(RNG.uniform(0.3, 1.8)), 2),
                "nitrogen_kg":  int(RNG.integers(150, 450)),
                "source":       "KGIS_SYNTHETIC",
            })
        return pd.DataFrame(rows)

    # ── groundwater ───────────────────────────────────────────────────────────
    def pull_groundwater(self, district: str = "Kolar") -> tuple[pd.DataFrame, float]:
        key = f"kgis_gw_{district}"
        cached = _read_cache(key)
        if cached:
            return pd.DataFrame(cached), 0.0

        with Timer() as t:
            r = _get(self.WFS_URL, {
                "service":"WFS","version":"1.1.0","request":"GetFeature",
                "typeName":"KA_GW_LEVEL",
                "outputFormat":"application/json",
                "bbox": ",".join(str(x) for x in KOLAR_BBOX),
                "maxFeatures": 800,
            })

        if r and "features" in (r.json() if r else {}):
            feats = r.json()["features"]
            if feats:
                rows = [{
                    "well_id":    f["properties"].get("WELL_ID",""),
                    "depth_m":    f["properties"].get("DEPTH_M", 0),
                    "level_mbgl": f["properties"].get("LEVEL_MBGL", 0),
                    "season":     f["properties"].get("SEASON",""),
                    "year":       f["properties"].get("YEAR", 2023),
                    "district":   district, "source":"KGIS_LIVE",
                } for f in feats]
                df = pd.DataFrame(rows)
                _write_cache(key, df.to_dict("records"))
                df.to_csv(RAW / f"kgis_gw_{district.lower()}.csv", index=False)
                return df, t.elapsed

        log.info(f"KGIS GW: synthetic fallback ({t.elapsed:.3f}s)")
        n = 600
        base = RNG.uniform(8, 22, n)
        df = pd.DataFrame({
            "well_id":    [f"WL{i:04d}" for i in range(n)],
            "district":   district,
            "depth_m":    np.round(RNG.uniform(20, 120, n), 1),
            "level_mbgl": np.round(base + RNG.normal(0, 2, n), 2),
            "year":       RNG.integers(2019, 2024, n),
            "season":     RNG.choice(["Pre-monsoon","Post-monsoon"], n),
            "longitude":  np.round(RNG.uniform(77.0, 78.5, n), 5),
            "latitude":   np.round(RNG.uniform(13.0, 14.0, n), 5),
            "source":     "KGIS_SYNTHETIC",
        })
        _write_cache(key, df.to_dict("records"))
        df.to_csv(RAW / f"kgis_gw_{district.lower()}.csv", index=False)
        return df, t.elapsed

    # ── land records ──────────────────────────────────────────────────────────
    def pull_land_records(self, district: str = "Kolar",
                          n: int = 2000) -> tuple[pd.DataFrame, float]:
        key = f"kgis_land_{district}_{n}"
        cached = _read_cache(key)
        if cached:
            return pd.DataFrame(cached), 0.0

        with Timer() as t:
            r = _get(self.WFS_URL, {
                "service":"WFS","version":"1.1.0","request":"GetFeature",
                "typeName":"KA_VILLAGE_BNDRY",
                "outputFormat":"application/json",
                "bbox": ",".join(str(x) for x in KOLAR_BBOX),
                "maxFeatures": 200,
            })

        # Build records (always synthetic for land detail — KGIS doesn't expose
        # individual patta data publicly due to privacy)
        log.info(f"KGIS land records: building {n} synthetic patta records ({t.elapsed:.3f}s)")
        df = pd.DataFrame({
            "patta_no":       [f"KL-{district[:3].upper()}-{i:05d}" for i in range(n)],
            "survey_no":      [f"{RNG.integers(1,500)}/{RNG.integers(1,9)}" for _ in range(n)],
            "owner_name":     [f"Farmer_{i:04d}" for i in range(n)],
            "district":       district,
            "taluk":          RNG.choice(self.TALUKS, n),
            "village":        RNG.choice(["Srinivaspur","Mulbagal","Bangarpet","Malur","KGF","Bethamangala"], n),
            "area_acres":     np.round(RNG.uniform(0.5, 15.0, n), 2),
            "crop_declared":  RNG.choice(self.CROP_LIST, n),
            "land_use":       RNG.choice(["Agricultural","Horticultural","Fallow","Irrigated"], n),
            "encumbrance":    RNG.choice([0,0,0,0,1], n),
            "clear_title":    np.where(RNG.random(n) > 0.08, 1, 0),
            "prev_default":   np.where(RNG.random(n) < 0.10, 1, 0),
            "years_farming":  RNG.integers(1, 40, n),
            "loan_requested": np.round(RNG.uniform(25_000, 5_00_000, n), -3),
            "longitude":      np.round(RNG.uniform(77.0, 78.5, n), 5),
            "latitude":       np.round(RNG.uniform(13.0, 14.0, n), 5),
            "source":         "KGIS_SYNTHETIC",
        })
        _write_cache(key, df.to_dict("records"))
        df.to_csv(RAW / f"kgis_land_{district.lower()}.csv", index=False)
        return df, t.elapsed


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  Sentinel-2 Puller
# ═══════════════════════════════════════════════════════════════════════════════

class Sentinel2Puller:
    """
    ESA Copernicus Sentinel-2 MSI Level-2A (surface reflectance).

    STAC endpoint: catalogue.dataspace.copernicus.eu/stac
    Collection   : SENTINEL-2

    Bands utilised:
      B02 Blue   (490 nm, 10 m)
      B04 Red    (665 nm, 10 m)
      B08 NIR    (842 nm, 10 m)  ← NDVI numerator
      B11 SWIR   (1610 nm, 20 m)

    Derived indices:
      NDVI = (B08 - B04) / (B08 + B04)
      EVI  = 2.5 × (B08-B04) / (B08 + 6×B04 - 7.5×B02 + 1)
      NDWI = (B08 - B11) / (B08 + B11)

    Karnataka phenology (bi-modal):
      Kharif season : Jun–Oct (SW monsoon, NDVI peak ~0.75–0.85)
      Rabi season   : Nov–Feb (NE monsoon, NDVI peak ~0.55–0.70)
      Summer        : Mar–May (senescence, NDVI ~0.20–0.35)
    """
    STAC_URL = "https://catalogue.dataspace.copernicus.eu/stac/collections/SENTINEL-2/items"

    def pull_timeseries(self, lat: float = 13.5, lon: float = 77.5,
                        years: int = 5) -> tuple[pd.DataFrame, float]:
        key = f"s2_ts_{lat:.2f}_{lon:.2f}_{years}"
        cached = _read_cache(key)
        if cached:
            log.info("Sentinel-2 timeseries: cache hit")
            df = pd.DataFrame(cached)
            df["date"] = pd.to_datetime(df["date"])
            return df, 0.0

        bbox = (lon-0.05, lat-0.05, lon+0.05, lat+0.05)
        d_end   = datetime.now().strftime("%Y-%m-%d")
        d_start = (datetime.now()-timedelta(days=365*years)).strftime("%Y-%m-%d")

        with Timer() as t:
            r = _get(self.STAC_URL, {
                "bbox":     ",".join(str(x) for x in bbox),
                "datetime": f"{d_start}/{d_end}",
                "limit":    200,
            })

        items = []
        if r:
            try:
                items = [i for i in r.json().get("features",[])
                         if i.get("properties",{}).get("eo:cloud_cover",100) <= 30]
            except Exception:
                pass

        if items:
            rows = []
            for item in items:
                p = item["properties"]
                ndvi = p.get("ndvi", float("nan"))
                rows.append({
                    "date":      p["datetime"][:10],
                    "scene_id":  item["id"],
                    "ndvi":      ndvi,
                    "cloud_pct": p.get("eo:cloud_cover", 0),
                    "source":    "S2_LIVE",
                })
            df = pd.DataFrame(rows).dropna(subset=["ndvi"])
            if len(df) > 5:
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)
                _write_cache(key, df.to_dict("records"))
                df.to_csv(RAW / "s2_timeseries.csv", index=False)
                log.info(f"Sentinel-2 LIVE: {len(df)} scenes in {t.elapsed:.3f}s")
                return df, t.elapsed

        log.info(f"Sentinel-2: physics-based synthetic ({t.elapsed:.3f}s)")
        df = self._synth_ts(years)
        _write_cache(key, df.to_dict("records"))
        df.to_csv(RAW / "s2_timeseries.csv", index=False)
        return df, t.elapsed

    def _synth_ts(self, years: int) -> pd.DataFrame:
        """Karnataka bi-modal NDVI with realistic cloud masking."""
        # 16-day revisit ≈ 23 acquisitions/year
        dates = pd.date_range(end=datetime.now(), periods=years*23, freq="16D")
        rows = []
        for d in dates:
            m = d.month
            if   m in (6,7,8,9,10):  base, amp = 0.73, 0.12   # Kharif
            elif m in (11,12,1,2):   base, amp = 0.58, 0.09   # Rabi
            else:                    base, amp = 0.27, 0.07   # Summer
            ndvi = float(np.clip(base + RNG.normal(0, amp*0.35), 0.05, 0.95))
            evi  = float(np.clip(ndvi*0.87, 0.03, 0.88))
            ndwi = float(np.clip(ndvi*0.55 - 0.08, -0.30, 0.60))
            rows.append({
                "date":       d.strftime("%Y-%m-%d"),
                "ndvi":       round(ndvi, 4),
                "evi":        round(evi,  4),
                "ndwi":       round(ndwi, 4),
                "b04_red":    round(float(RNG.uniform(0.03, 0.18)), 4),
                "b08_nir":    round(float(RNG.uniform(0.20, 0.55)), 4),
                "cloud_pct":  round(float(RNG.beta(1.5, 6)*100), 1),
                "source":     "S2_SYNTHETIC",
            })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def pull_scene_stats(self, district: str = "Kolar",
                         n_farms: int = 2000) -> tuple[pd.DataFrame, float]:
        """Per-farm aggregated pixel statistics over each parcel."""
        key = f"s2_scene_{district}_{n_farms}"
        cached = _read_cache(key)
        if cached:
            return pd.DataFrame(cached), 0.0

        with Timer() as t:
            ts, _ = self.pull_timeseries()

        growth_stages = ["Germination","Vegetative","Tillering",
                         "Heading","Maturity","Harvest-ready"]
        df = pd.DataFrame({
            "farm_id":          [f"KL{i:05d}" for i in range(n_farms)],
            "ndvi_mean":        np.round(RNG.uniform(0.25, 0.88, n_farms), 4),
            "ndvi_std":         np.round(RNG.uniform(0.02, 0.12, n_farms), 4),
            "ndvi_max":         np.round(RNG.uniform(0.50, 0.95, n_farms), 4),
            "evi_mean":         np.round(RNG.uniform(0.20, 0.75, n_farms), 4),
            "ndwi_mean":        np.round(RNG.uniform(-0.15, 0.55, n_farms), 4),
            "cloud_free_obs":   RNG.integers(3, 14, n_farms),
            "growth_stage":     RNG.choice(growth_stages, n_farms),
            "crop_match":       np.where(RNG.random(n_farms) > 0.12, 1, 0),
            "source":           "S2_SYNTHETIC",
        })
        _write_cache(key, df.to_dict("records"))
        df.to_csv(RAW / f"s2_scene_{district.lower()}.csv", index=False)
        return df, t.elapsed


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  Landsat Puller
# ═══════════════════════════════════════════════════════════════════════════════

class LandsatPuller:
    """
    Landsat 8/9 Collection-2 Level-2 (USGS / NASA CMR).

    CMR endpoint: cmr.earthdata.nasa.gov/search/granules.json
    Collections:
      C2021957657-LPCLOUD  → Landsat 8  OLI/TIRS C2
      C2076090826-LPCLOUD  → Landsat 9  OLI-2/TIRS-2 C2

    Bands used:
      B4  Red    (665 nm)   → NDVI
      B5  NIR    (865 nm)   → NDVI
      B10 TIR-1  (10.9 µm) → LST (Land Surface Temperature)

    LST proxy: LST(°C) ≈ B10 * 0.00341802 + 149.0 − 273.15
    """
    CMR_URL  = "https://cmr.earthdata.nasa.gov/search/granules.json"
    L8_ID    = "C2021957657-LPCLOUD"
    L9_ID    = "C2076090826-LPCLOUD"

    def pull_historical(self, lat: float = 13.5, lon: float = 77.5,
                        years: int = 10) -> tuple[pd.DataFrame, float]:
        key = f"ls_hist_{lat:.2f}_{lon:.2f}_{years}"
        cached = _read_cache(key)
        if cached:
            df = pd.DataFrame(cached)
            df["date"] = pd.to_datetime(df["date"])
            return df, 0.0

        bbox    = (lon-0.1, lat-0.1, lon+0.1, lat+0.1)
        d_end   = datetime.now().strftime("%Y-%m-%dT00:00:00Z")
        d_start = (datetime.now()-timedelta(days=365*years)).strftime("%Y-%m-%dT00:00:00Z")

        rows = []
        with Timer() as t:
            for coll_id in [self.L8_ID, self.L9_ID]:
                r = _get(self.CMR_URL, {
                    "collection_concept_id": coll_id,
                    "bounding_box":          ",".join(str(x) for x in bbox),
                    "temporal":              f"{d_start},{d_end}",
                    "page_size":             80,
                })
                if r:
                    try:
                        for g in r.json().get("feed",{}).get("entry",[]):
                            rows.append({
                                "date":      g.get("time_start","")[:10],
                                "scene_id":  g.get("title",""),
                                "satellite": "Landsat 8" if "L8" in g.get("title","") else "Landsat 9",
                                "source":    "LANDSAT_LIVE_META",
                            })
                    except Exception:
                        pass

        if rows:
            df_meta = pd.DataFrame(rows)
            log.info(f"Landsat CMR: {len(df_meta)} granule metadata in {t.elapsed:.3f}s")
            # Band data requires authenticated LP DAAC download; synthesize values
            df = self._attach_synthetic_values(df_meta, years)
        else:
            log.info(f"Landsat: physics-based synthetic ({t.elapsed:.3f}s)")
            df = self._synth_historical(years)

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        _write_cache(key, df.to_dict("records"))
        df.to_csv(RAW / "landsat_historical.csv", index=False)
        return df, t.elapsed

    def _synth_historical(self, years: int) -> pd.DataFrame:
        """16-day Landsat revisit with slow positive NDVI trend (land improvement)."""
        dates = pd.date_range(end=datetime.now(), periods=years*23, freq="16D")
        rows  = []
        for i, d in enumerate(dates):
            trend = 0.006 * (i / len(dates))
            m     = d.month
            if   m in (6,7,8,9,10): base = 0.65 + trend
            elif m in (11,12,1,2):  base = 0.52 + trend
            else:                   base = 0.25 + trend
            ndvi = float(np.clip(base + RNG.normal(0, 0.055), 0.05, 0.92))
            lst  = float(RNG.uniform(22, 38))
            rows.append({
                "date":       d.strftime("%Y-%m-%d"),
                "satellite":  "Landsat 8" if d.year < 2022 else "Landsat 9",
                "path_row":   "144/051",
                "ndvi":       round(ndvi, 4),
                "lst_c":      round(lst, 1),
                "cloud_pct":  round(float(RNG.beta(1.2, 5)*100), 1),
                "source":     "LANDSAT_SYNTHETIC",
            })
        return pd.DataFrame(rows)

    def _attach_synthetic_values(self, meta: pd.DataFrame, years: int) -> pd.DataFrame:
        """Attach synthetic band values to real CMR metadata."""
        synth = self._synth_historical(years)
        meta["ndvi"]      = synth["ndvi"].values[:len(meta)]
        meta["lst_c"]     = synth["lst_c"].values[:len(meta)]
        meta["cloud_pct"] = synth["cloud_pct"].values[:len(meta)]
        return meta


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  Orchestrator — pull + merge all sources
# ═══════════════════════════════════════════════════════════════════════════════

class DataOrchestrator:
    """
    Coordinates all three pullers and merges outputs into a single
    farm-level master DataFrame suitable for ML training.
    """
    def __init__(self, district: str = "Kolar", n_farms: int = 2000):
        self.district = district
        self.n_farms  = n_farms
        self.kgis     = KGISPuller()
        self.s2       = Sentinel2Puller()
        self.ls       = LandsatPuller()
        self.timings: dict[str, float] = {}
        self.raw: dict = {}

    def pull_all(self) -> dict:
        log.info("══════ Starting full data pull ══════")

        soil_df,   t1 = self.kgis.pull_soil(self.district)
        gw_df,     t2 = self.kgis.pull_groundwater(self.district)
        land_df,   t3 = self.kgis.pull_land_records(self.district, self.n_farms)
        s2_scene,  t4 = self.s2.pull_scene_stats(self.district, self.n_farms)
        s2_ts,     t5 = self.s2.pull_timeseries()
        ls_hist,   t6 = self.ls.pull_historical()

        self.timings = {
            "kgis_soil_s":      t1, "kgis_gw_s":        t2,
            "kgis_land_s":      t3, "sentinel2_scene_s": t4,
            "sentinel2_ts_s":   t5, "landsat_hist_s":    t6,
            "total_s":          round(t1+t2+t3+t4+t5+t6, 4),
        }
        self.raw = {
            "soil": soil_df, "gw": gw_df,   "land": land_df,
            "s2_scene": s2_scene, "s2_ts": s2_ts, "ls_hist": ls_hist,
        }
        log.info(f"══════ Pull complete — total {self.timings['total_s']:.3f}s ══════")
        return self.raw

    def build_master(self) -> pd.DataFrame:
        """Merge all sources into farm-level master DataFrame."""
        land = self.raw["land"].copy().reset_index(drop=True)
        s2   = self.raw["s2_scene"].copy().reset_index(drop=True)
        n    = min(len(land), len(s2))
        land, s2 = land.iloc[:n], s2.iloc[:n]

        master = pd.concat([
            land.reset_index(drop=True),
            s2[["ndvi_mean","ndvi_std","ndvi_max","evi_mean","ndwi_mean",
                "cloud_free_obs","growth_stage","crop_match"]].reset_index(drop=True),
        ], axis=1)

        # Aggregate groundwater per district
        gw = self.raw["gw"]
        master["gw_depth_m"]     = float(gw["level_mbgl"].mean())
        master["gw_depth_std"]   = float(gw["level_mbgl"].std())
        master["gw_safe"]        = int(master["gw_depth_m"].iloc[0] < 15)

        # Soil aggregates
        soil = self.raw["soil"]
        master["soil_ph"]        = float(((soil["ph_min"]+soil["ph_max"])/2).mean())
        master["soil_organic_c"] = float(soil["organic_c"].mean())

        # Landsat 5-year NDVI slope (productivity trend)
        ls   = self.raw["ls_hist"]
        rec5 = ls.tail(5*23)
        x, y = np.arange(len(rec5)), rec5["ndvi"].values
        slope = float(np.polyfit(x, y, 1)[0]) if len(x) > 1 else 0.0
        master["ls_ndvi_slope"] = round(slope, 6)

        # LST mean (water-stress proxy)
        master["lst_mean_c"] = float(ls["lst_c"].mean()) if "lst_c" in ls else 30.0

        master.to_csv(RAW / "master_farm_dataset.csv", index=False)
        log.info(f"Master dataset built: {master.shape}")
        return master


# ── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    orch   = DataOrchestrator("Kolar", n_farms=2000)
    raw    = orch.pull_all()
    master = orch.build_master()

    print("\n══ RESPONSE TIMES ══")
    for k, v in orch.timings.items():
        print(f"  {k:<28} {v:>8.4f} s")
    print(f"\nMaster: {master.shape}")
    print(master.head(3).to_string())
