# src/weather_utils.py
import json
import urllib.request
from pathlib import Path
import pandas as pd

# Coordenadas de São Paulo
LAT, LON = "-23.5505", "-46.6333"
CITY = "São Paulo (BR)"
KT = "America/Sao_Paulo"

BASE = Path(__file__).resolve().parent.parent # Volta para a raiz do projeto
RAW = BASE / "data" / "weather_raw_openmeteo.json"
HOUR_CSV = BASE / "data" / "weather_hourly.csv"
START, END = "2024-03-01", "2025-03-23" # Período do seu index_1.csv

# Variáveis que queremos baixar
HOURLY_VARS = ("temperature_2m,relative_humidity_2m,precipitation,rain,cloudcover,"
               "windspeed_10m,weathercode")

URL = ("https://archive-api.open-meteo.com/v1/archive"
       f"?latitude={LAT}&longitude={LON}&start_date={START}&end_date={END}"
       f"&hourly={HOURLY_VARS}"
       f"&timezone={KT.replace('/', '%2F')}&timeformat=iso8601")

def fetch_raw() -> bytes:
    req = urllib.request.Request(URL, headers={"User-Agent": "coffeeops-case/1.0"})
    return urllib.request.urlopen(req, timeout=120).read()

def _build_dfs():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        RAW.write_bytes(fetch_raw())
    j = json.loads(RAW.read_text(encoding="utf-8"))
    h = pd.DataFrame(j["hourly"])
    h = h.rename(columns={"time": "datetime"}).copy()
    
    for c in ["temperature_2m", "relative_humidity_2m", "precipitation", "rain", "cloudcover", "windspeed_10m", "weathercode"]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
        
    h["datetime"] = pd.to_datetime(h["datetime"])
    h.to_csv(HOUR_CSV, index=False)
    return h

def ensure_weather():
    if not HOUR_CSV.exists():
        _build_dfs()

def load_hourly() -> pd.DataFrame:
    ensure_weather()
    return pd.read_csv(HOUR_CSV, parse_dates=["datetime"])

def _derivar_horarias(h: pd.DataFrame) -> pd.DataFrame:
    h = h.copy()
    h["is_chuva"] = (h["rain"] > 0) | (h["precipitation"] > 0)
    h["is_calor"] = h["temperature_2m"] >= 25.0
    h["is_frio"] = h["temperature_2m"] <= 15.0
    return h

def merge_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Junta o clima horário ao dataframe de vendas.
    Assume que o df de vendas tem uma coluna 'datetime'.
    """
    h = _derivar_horarias(load_hourly())
    merge = df.copy()
    
    # Arredonda a hora para o início da hora
    merge["_h"] = merge["datetime"].dt.floor("1h")
    h["_h"] = h["datetime"].dt.floor("1h")
    
    # Faz o merge e remove a coluna auxiliar
    out = merge.merge(h[["_h", "temperature_2m", "precipitation", "is_chuva", "is_calor", "is_frio"]], on="_h", how="left")
    return out.drop(columns=["_h"])