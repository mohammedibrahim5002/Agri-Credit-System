# Machine LEarning Project

## AgroCredit Intelligence System

## ML Course Project — Geospatial Credit Scoring for Rural Banking

### Evaluation Criteria Coverage

| Criterion | Implementation |
|-----------|---------------|
| Data Pulling & Preprocessing | KGIS WFS, Sentinel-2 STAC, Landsat CMR — all timed, cached, validated |
| Technique, Logic, Data Handling & Response Time | 10 derived features, sklearn Pipeline, 0.05s total pull |
| Accuracy & Validation | AUC=0.989, F1=0.959, MCC=0.708, 5-fold CV, PR-AUC, Brier |
| Report | Notebook + Report tab in dashboard |
| Frontend | 6-tab dark dashboard with Chart.js, Live JS scorer |

### Quick Start
```bash
pip install -r requirements.txt
python src/data/data_puller.py     # test data pull
python src/data/preprocessor.py   # preprocess
python src/models/model_pipeline.py  # train models
# Open frontend/index.html in browser
```

### Data Sources
- **KGIS** https://kgis.ksrsac.in/kgis/ — WFS soil, GW, land records
- **Sentinel-2** ESA Copernicus STAC — NDVI, EVI, NDWI
- **Landsat 8/9** NASA CMR + USGS LPCLOUD — historical NDVI + LST
