# Bunawan NGP Commodity Suitability Dashboard

Run:  `pip install -r requirements.txt`  then  `streamlit run app.py`

| To change...                                             | Edit this file            |
|----------------------------------------------------------|---------------------------|
| Tree names/spellings, commodity keywords, colors, features, barangay coordinates | `config.py` |
| How the data is read and cleaned, how the specific tree is found | `core/data.py` |
| Algorithms, training, metrics, baseline                  | `core/modeling.py`        |
| Predictions, "recommended tree", new-site prediction     | `core/prediction.py`      |
| The heat map                                             | `ui/charts.py`            |
| One dashboard page                                       | `sections/<page>.py`      |
| Look and colors (CSS)                                    | `ui/styles.py`            |
| Order/names of pages                                     | `sections/__init__.py`    |

`app.py` only connects these pieces. `core/cached.py` holds the Streamlit caching.
