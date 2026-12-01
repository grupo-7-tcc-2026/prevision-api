from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO
import joblib
import numpy as np
import pandas as pd
import requests
import io
import logging
import sys
import threading
import time
from pathlib import Path
import os
import unicodedata
from zoneinfo import ZoneInfo
from datetime import date, timedelta, datetime
from service.meteo_service import MeteoService
from fastapi.middleware.cors import CORSMiddleware
from accounts import database, router as accounts_router
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
logger = logging.getLogger(__name__)

app = FastAPI()
app.include_router(accounts_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.environ.get(
        "CORS_ORIGINS", "http://localhost:4200,http://54.197.82.240:4200"
    ).split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health/ready")
def ready():
    with database() as connection:
        cursor = connection.cursor()
        try:
            for table in ("app_users", "app_sessions", "app_reports"):
                cursor.execute(f"SELECT 1 FROM {table} LIMIT 1")
                cursor.fetchall()
        finally:
            cursor.close()
    return {"status": "ok"}

try:
    modelo = joblib.load('modelo.pkl')
    print("Modelo carregado com sucesso!")
except Exception as e:
    print(f"Erro fatal ao carregar o modelo: {e}")
    sys.exit(1) # Fecha o programa se o modelo não carregar

def _carregar_modelo_escoamento(caminho: str = 'modelo_capacidade_escoamento.pkl'):
    try:
        return joblib.load(caminho)
    except ModuleNotFoundError as e:
        # O pickle foi salvo referenciando o modulo '_loss' de forma direta
        # (HistGradientBoosting/GradientBoosting do scikit-learn). Aponta para o
        # modulo interno equivalente e tenta de novo.
        if e.name != '_loss':
            raise
        import sklearn._loss._loss as _loss_mod
        sys.modules['_loss'] = _loss_mod
        return joblib.load(caminho)

try:
    _bundle_escoamento = _carregar_modelo_escoamento()
    modelo_escoamento = _bundle_escoamento['modelo']
    VARIAVEIS_ESCOAMENTO = _bundle_escoamento['variaveis']  # ['precipitacao_mm', 'capacidade_escoamento_m3_s']
    print("Modelo de capacidade de escoamento carregado com sucesso!")
except Exception as e:
    print(f"Erro fatal ao carregar o modelo de escoamento: {e}")
    sys.exit(1)

# CSV de bueiros fica no S3. Configuracao (.env):
#   S3_BUCKET, S3_KEY, ARQUIVO_SAIDA     (S3_BUCKET e S3_KEY obrigatorios;
#                                         ARQUIVO_SAIDA = onde salvar o CSV baixado)
BUEIROS_CACHE_TTL_S = 3600  # segundos que o CSV fica em memoria antes de baixar de novo
RAIO_BUSCA_M = 350
# Modelo de imagem (YOLO, deteccao). Configuracao opcional no .env:
#   MODELO_IMAGEM_PATH (padrao best.pt ao lado de main.py; caminhos configurados
#   relativos ao diretorio de execucao), IMAGEM_CONF (confianca minima, padrao 0.25)
#   IMAGEM_CLASSES_ALAGAMENTO: nomes das classes que significam alagamento, separados
#     por virgula (ver YOLO("best.pt").names). Se vazio, vale qualquer classe cujo nome
#     contenha alag/flood/agua/water/enchente/inunda.
#   IMAGEM_LIMIAR_ALAGAMENTO: probabilidade minima para "alagamento": true (padrao 0.5)
MAX_IMAGEM_BYTES = 5 * 1024 * 1024
IMAGEM_MAX_DETECCOES = 50
CAPACIDADE_MAX_VALIDA = 1000.0  # m3/s - acima disso o valor do CSV e considerado erro de digitacao/unidade


def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return " ".join(texto.lower().split())


class BueirosIndisponivelError(Exception):
    """Nao foi possivel obter o CSV de bueiros (config ausente ou falha no S3)."""



def _ler_csv_s3() -> pd.DataFrame:
    """Baixa o CSV do S3 para ARQUIVO_SAIDA (download_file) e le o arquivo salvo."""
    bucket = os.environ.get("S3_BUCKET")
    key = os.environ.get("S3_KEY")
    saida = Path(os.environ.get("ARQUIVO_SAIDA") or "bueiros_georreferenciados.csv")
    if not bucket or not key:
        logger.error("S3_BUCKET / S3_KEY nao configurados no .env")
        raise BueirosIndisponivelError("S3 nao configurado")
    try:
        # Relê o .env a cada download (sobrescrevendo o que ja estava em memoria), assim
        # S3_BUCKET/S3_KEY/ARQUIVO_SAIDA e qualquer credencial nova valem SEM reiniciar a API.
        load_dotenv(Path(__file__).with_name(".env"), override=True)
        import boto3  # import tardio: so exigido quando o endpoint e usado
        s3 = boto3.client("s3")
        saida.parent.mkdir(parents=True, exist_ok=True)
        tmp = saida.with_name(saida.name + ".tmp")   # evita deixar arquivo pela metade
        s3.download_file(bucket, key, str(tmp))
        os.replace(tmp, saida)
    except Exception as e:
        codigo = getattr(e, "response", {}).get("Error", {}).get("Code", type(e).__name__)
        logger.error("Falha ao baixar s3://%s/%s [%s]", bucket, key, codigo, exc_info=True)
        if not saida.exists():
            raise BueirosIndisponivelError(codigo) from e
        logger.warning("Usando copia local anterior: %s", saida)
    try:
        return pd.read_csv(saida, encoding="utf-8-sig")
    except Exception as e:
        logger.exception("Falha ao ler %s", saida)
        raise BueirosIndisponivelError(type(e).__name__) from e


def _tratar_bueiros(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={
        "Latitude-montante": "lat_montante", "Longitude-montante": "lon_montante",
        "Latitude-jusante": "lat_jusante", "Longitude-jusante": "lon_jusante",
    })
    # O CSV tem coordenadas e capacidades invalidas (ex.: lat 24.8, -22628830, NaN):
    # descarta o que nao serve para a busca / para o modelo.
    lat_ok = df["lat_montante"].between(-35, 6)      # limites aproximados do Brasil
    lon_ok = df["lon_montante"].between(-75, -30)
    cap_ok = df["capacidade_escoamento_m3_s"].between(0, CAPACIDADE_MAX_VALIDA, inclusive="neither")
    df = df[lat_ok & lon_ok & cap_ok].copy()
    # Jusante invalida -> usa apenas o ponto de montante
    jus_ok = df["lat_jusante"].between(-35, 6) & df["lon_jusante"].between(-75, -30)
    df.loc[~jus_ok, ["lat_jusante", "lon_jusante"]] = np.nan
    df["via_norm"] = df["via_bueiro"].fillna("").map(_normalizar)
    return df.reset_index(drop=True)


_bueiros_cache = {"df": None, "ts": 0.0}
_bueiros_lock = threading.Lock()


def _carregar_bueiros() -> pd.DataFrame:
    """Le o CSV do S3 e guarda em memoria por BUEIROS_CACHE_TTL_S segundos.
    Se a releitura falhar e houver cache antigo, continua servindo o antigo."""
    with _bueiros_lock:
        df = _bueiros_cache["df"]
        if df is not None and time.monotonic() - _bueiros_cache["ts"] < BUEIROS_CACHE_TTL_S:
            return df
        try:
            novo = _tratar_bueiros(_ler_csv_s3())
        except BueirosIndisponivelError:
            if df is not None:
                logger.warning("Releitura do S3 falhou; usando cache anterior")
                return df
            raise
        _bueiros_cache.update(df=novo, ts=time.monotonic())
        return novo


def _haversine_m(lat1, lon1, lat2, lon2):
    """Distancia em metros (vetorizada)."""
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _buscar_bueiros_por_coordenada(lat: float, lon: float, raio_m: float = RAIO_BUSCA_M) -> pd.DataFrame:
    df = _carregar_bueiros()
    d_mont = _haversine_m(lat, lon, df["lat_montante"].to_numpy(), df["lon_montante"].to_numpy())
    d_jus = _haversine_m(lat, lon, df["lat_jusante"].to_numpy(), df["lon_jusante"].to_numpy())
    dist = np.fmin(d_mont, d_jus)  # fmin ignora NaN (jusante ausente)
    achados = df[dist <= raio_m].copy()
    achados["distancia_m"] = dist[dist <= raio_m]
    return achados.sort_values("distancia_m")


def _buscar_bueiros_por_rua(rua: str) -> pd.DataFrame:
    df = _carregar_bueiros()
    alvo = _normalizar(rua)
    if not alvo:
        return df.iloc[0:0]
    exato = df[df["via_norm"] == alvo]
    return exato if not exato.empty else df[df["via_norm"].str.contains(alvo, regex=False)]


def _chuva_ultimas_3h(lat: float, lon: float) -> float:
    """Soma (mm) da precipitacao das ultimas 3 horas no Open-Meteo."""
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat, "longitude": lon,
            "hourly": "precipitation",
            "past_days": 1, "forecast_days": 1,
            "timezone": "America/Sao_Paulo",
        },
        timeout=15,
    )
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    agora = datetime.now(ZoneInfo("America/Sao_Paulo")).strftime("%Y-%m-%dT%H:00")
    i = hourly["time"].index(agora)
    janela = hourly["precipitation"][max(0, i - 2): i + 1]  # hora atual + 2 anteriores
    return float(sum(v or 0.0 for v in janela))


def _com_s3(fn, *args):
    try:
        return fn(*args)
    except BueirosIndisponivelError:
        raise HTTPException(503, "Base de bueiros indisponivel no momento.")


def _calcular_status(lat: float | None, long: float | None, rua: str | None) -> dict:
    """
    Informe OU (lat e long) OU rua.
      - lat/long: considera os bueiros a ate 350 m do ponto.
      - rua: considera todos os bueiros cadastrados naquela via.
    """
    por_coord = lat is not None or long is not None
    if por_coord and rua:
        raise HTTPException(400, "Informe lat/long OU rua, nao os dois.")
    if por_coord:
        if lat is None or long is None:
            raise HTTPException(400, "Informe lat e long juntos.")
        if not (-90 <= lat <= 90 and -180 <= long <= 180):
            raise HTTPException(400, "Coordenadas invalidas.")
        bueiros = _com_s3(_buscar_bueiros_por_coordenada, lat, long)
        lat_ref, lon_ref = lat, long
        criterio = {"tipo": "coordenada", "lat": lat, "long": long, "raio_m": RAIO_BUSCA_M}
    elif rua:
        bueiros = _com_s3(_buscar_bueiros_por_rua, rua)
        criterio = {"tipo": "rua", "rua": rua}
        if not bueiros.empty:
            # ponto de referencia para a chuva: mediana dos bueiros da via
            lat_ref = float(bueiros["lat_montante"].median())
            lon_ref = float(bueiros["lon_montante"].median())
    else:
        raise HTTPException(400, "Informe lat e long OU rua.")

    if bueiros.empty:
        raise HTTPException(404, "Nenhum bueiro encontrado para o criterio informado.")

    try:
        chuva_3h = _chuva_ultimas_3h(lat_ref, lon_ref)
    except Exception as e:
        raise HTTPException(502, f"Falha ao consultar o Open-Meteo: {e}")

    # Predicao por bueiro (precipitacao x capacidade de escoamento)
    X = pd.DataFrame({
        VARIAVEIS_ESCOAMENTO[0]: chuva_3h,
        VARIAVEIS_ESCOAMENTO[1]: bueiros["capacidade_escoamento_m3_s"].to_numpy(),
    })[VARIAVEIS_ESCOAMENTO]
    probs = modelo_escoamento.predict_proba(X)
    classes = [str(c) for c in modelo_escoamento.classes_]

    # Media das probabilidades de todos os bueiros considerados
    prob_media = dict(zip(classes, probs.mean(axis=0)))

    # "Pos-alagamento" (se existir no modelo) e tratado como Alagamento
    pos = [c for c in prob_media if _normalizar(c).replace("-", " ").startswith("pos")]
    for c in pos:
        prob_media["Alagamento"] = prob_media.get("Alagamento", 0.0) + prob_media.pop(c)

    status = max(prob_media, key=prob_media.get)
    cap = bueiros["capacidade_escoamento_m3_s"]

    return {
        "data_hora_consulta": datetime.now(ZoneInfo("America/Sao_Paulo")),
        "criterio_busca": criterio,
        "chuva_ultimas_3h_mm": chuva_3h,
        "qtd_bueiros": int(len(bueiros)),
        "capacidade_escoamento_m3_s": {
            "min": float(cap.min()), "media": float(cap.mean()), "max": float(cap.max()),
        },
        "status": status,
        "alagamento": status == "Alagamento",
        "probabilidades": {k: float(v) for k, v in prob_media.items()},
        # Confianca do modelo na classe escolhida
        "assertividade": float(prob_media[status]),
        # So existe se foi salva no .pkl (chave 'acuracia'); hoje o arquivo nao traz essa metrica
        "acuracia_modelo": _bundle_escoamento.get("acuracia"),
        "bueiros": [
            {
                "id_bueiro": int(r.id_bueiro),
                "via": r.via_bueiro if isinstance(r.via_bueiro, str) else None,
                "capacidade_escoamento_m3_s": float(r.capacidade_escoamento_m3_s),
                **({"distancia_m": round(float(r.distancia_m), 1)} if "distancia_m" in bueiros else {}),
            }
            for r in bueiros.head(100).itertuples()
        ],
    }


class ModeloImagemIndisponivelError(Exception):
    """best.pt ou ultralytics nao puderam ser carregados."""


_modelo_imagem = {"m": None}
_lock_imagem = threading.Lock()


def _obter_modelo_imagem():
    """Carrega o YOLO sob demanda (a API sobe mesmo sem best.pt/ultralytics)."""
    with _lock_imagem:
        if _modelo_imagem["m"] is None:
            caminho = os.environ.get("MODELO_IMAGEM_PATH") or str(Path(__file__).resolve().with_name("best.pt"))
            try:
                _modelo_imagem["m"] = YOLO(caminho)
            except Exception as e:
                logger.exception("Falha ao carregar o modelo de imagem (%s)", caminho)
                raise ModeloImagemIndisponivelError(type(e).__name__) from e
        return _modelo_imagem["m"]


def _ler_imagem_upload(arquivo: UploadFile) -> Image.Image:
    """Valida (tamanho, formato, integridade) e devolve a imagem em RGB."""
    msg = "Envie uma imagem JPEG, PNG ou WebP valida de ate 5 MB."
    dados = arquivo.file.read(MAX_IMAGEM_BYTES + 1)
    if not dados or len(dados) > MAX_IMAGEM_BYTES:
        raise HTTPException(422, msg)
    try:
        with Image.open(io.BytesIO(dados)) as im:
            formato = im.format
            im.verify()
        if formato not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("formato nao suportado")
        with Image.open(io.BytesIO(dados)) as im:   # verify() invalida o objeto: reabre
            return im.convert("RGB")
    except (ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(422, msg)


_TERMOS_ALAGAMENTO = ("alag", "flood", "agua", "water", "enchente", "inunda")


def _eh_classe_alagamento(nome: str) -> bool:
    n = _normalizar(nome)
    configuradas = {_normalizar(c) for c in os.environ.get("IMAGEM_CLASSES_ALAGAMENTO", "").split(",") if c.strip()}
    if configuradas:
        return n in configuradas
    return any(t in n for t in _TERMOS_ALAGAMENTO)


def _metricas_modelo_imagem(modelo):
    """Precisao/recall/mAP de validacao gravados no best.pt pelo treino (se existirem)."""
    try:
        tm = (getattr(modelo, "ckpt", None) or {}).get("train_metrics") or {}
        mapa = {"precisao": "metrics/precision(B)", "recall": "metrics/recall(B)",
                "mAP50": "metrics/mAP50(B)", "mAP50_95": "metrics/mAP50-95(B)"}
        out = {k: round(float(tm[v]), 4) for k, v in mapa.items() if v in tm}
        return out or None
    except Exception:
        return None


def _analisar_imagem(img: Image.Image) -> dict:
    """Roda o YOLO (deteccao) e devolve um resumo serializavel."""
    try:
        modelo = _obter_modelo_imagem()
        conf_min = float(os.environ.get("IMAGEM_CONF") or 0.25)
        with _lock_imagem:  # inferencia do ultralytics nao e garantidamente thread-safe
            resultado = modelo.predict(img, conf=conf_min, verbose=False)[0]
    except ModeloImagemIndisponivelError:
        return {"disponivel": False, "erro": "Modelo de imagem indisponivel."}
    except Exception:
        logger.exception("Falha na inferencia do modelo de imagem")
        return {"disponivel": False, "erro": "Falha ao analisar a imagem."}

    nomes = resultado.names
    caixas = resultado.boxes
    deteccoes = []
    if caixas is not None and len(caixas):
        for c, p, xyxy in zip(caixas.cls.tolist(), caixas.conf.tolist(), caixas.xyxy.tolist()):
            deteccoes.append({
                "classe": str(nomes[int(c)]),
                "confianca": round(float(p), 4),
                "alagamento": _eh_classe_alagamento(str(nomes[int(c)])),
                "caixa": dict(zip(("x1", "y1", "x2", "y2"), (round(float(v), 1) for v in xyxy))),
            })
    deteccoes.sort(key=lambda d: d["confianca"], reverse=True)
    contagem: dict = {}
    for d in deteccoes:
        contagem[d["classe"]] = contagem.get(d["classe"], 0) + 1
    confs_alag = [d["confianca"] for d in deteccoes if d["alagamento"]]
    prob = max(confs_alag) if confs_alag else 0.0
    limiar = float(os.environ.get("IMAGEM_LIMIAR_ALAGAMENTO") or 0.5)
    return {
        "disponivel": True,
        # maior confianca entre as deteccoes de alagamento (0.0 se nao detectou nenhuma)
        "probabilidade_alagamento": prob,
        "alagamento": prob >= limiar,
        # taxa de acerto: media da confianca das deteccoes de alagamento (None se nao houve)
        "assertividade": round(sum(confs_alag) / len(confs_alag), 4) if confs_alag else None,
        # precisao/recall/mAP do treino, se o best.pt trouxer essas metricas
        "metricas_modelo": _metricas_modelo_imagem(modelo),
        "confianca_minima": conf_min,
        "imagem": {"largura": img.width, "altura": img.height},
        "total_deteccoes": len(deteccoes),
        "contagem_por_classe": contagem,
        "deteccoes": deteccoes[:IMAGEM_MAX_DETECCOES],
    }


@app.get("/status-alagamento")
def status_alagamento(
    lat: float | None = None,
    long: float | None = None,
    rua: str | None = None,
):
    """Sem imagem: informe OU (lat e long) OU rua."""
    return _calcular_status(lat, long, rua)


@app.post("/status-alagamento")
def status_alagamento_com_imagem(
    lat: float | None = Form(default=None),
    long: float | None = Form(default=None),
    rua: str | None = Form(default=None),
    imagem: UploadFile | None = File(default=None),
):
    """Igual ao GET (multipart/form-data) + imagem opcional analisada pelo best.pt.
    A analise da imagem vem em 'analise_imagem' e NAO altera o status da chuva."""
    img = _ler_imagem_upload(imagem) if imagem is not None and imagem.filename else None
    resultado = _calcular_status(lat, long, rua)
    if img is not None:
        resultado["analise_imagem"] = _analisar_imagem(img)
    return resultado


@app.get("/distritos")
def get_distritos():
    df = pd.read_csv("data/trusted_district.csv", delimiter="|")
    return df.to_dict(orient="records")

@app.get("/prever-distrito/{distrito}")
def prever_distrito(distrito: str):
    df = pd.read_csv("data/trusted_district.csv", delimiter="|")
    df_drenagem = pd.read_csv(
        "data/trusted_drainage.csv", delimiter=";")
    linha = df[df['nome'] == distrito].iloc[0]
    lat = linha['lat']
    long = linha['long']
    data_atual = date.today()
    response = MeteoService(lat,long, data_atual, data_atual).get()
    clima_atual = MeteoService(lat,long, data_atual, data_atual).get_current()
    df_final = pd.DataFrame()
    df_resp = pd.DataFrame(response)
    df_resp['date'] = pd.to_datetime(df_resp['date'])
    df_final['mes'] = df_resp['date'].dt.month
    df_final['hora'] = df_resp['date'].dt.hour
    df_final['mm_chuva'] = df_resp['precipitation']
    df_final['lat'] = lat
    df_final['long'] = long
    qt_trechos = (
        df_drenagem.loc[
            df_drenagem['nome_distrito'] == distrito,
            'qt_trechos_drenagem'
        ].iloc[0]
    )
    df_final['qt_trechos_drenagem'] = qt_trechos
    colunas_modelo = [
        'qt_trechos_drenagem',
        'mm_chuva',
        'mes',
        'hora'
    ]
    df_final = df_final[colunas_modelo]
    probs = modelo.predict_proba(df_final)[:, 1]

    df_final['prob_alagamento'] = probs
    risco_dia = 0.7 * probs.max() + 0.3 * probs.mean()
    horarios = df_final[['hora', 'prob_alagamento']].to_dict(orient='records')

    return {
    "data": data_atual,
    "data_hora_captura": datetime.now(ZoneInfo("America/Sao_Paulo")),
    "clima_atual": clima_atual,
    "probabilidade_dia": float(risco_dia),
    "nivel_risco": "Sem risco de Alagamento" if risco_dia < 0.49 else ("Baixo" if risco_dia < 0.5 else ("Médio" if risco_dia < 0.7 else "Alto")),
    "horarios": horarios
    # "horarios": df_final['hora'],
    # "probs": df_final['prob_alagamento']
}

@app.post("/prever")
def prever_risco(dados: dict):
    df = pd.DataFrame([dados])
    df['data_hora'] = pd.to_datetime(df['data_hora'])
    df['mes'] = df['data_hora'].dt.month
    df['hora'] = df['data_hora'].dt.hour
    df_matriz = df.drop(['distrito', 'regiao', 'data_hora'], axis=1)
    prob = modelo.predict_proba(df_matriz)[0][1]

    # Lógica de risco que discutimos
    risco = "Sem risco de Alagamento" if prob < 0.49 else ("Baixo" if prob < 0.5 else ("Médio" if prob < 0.7 else "Alto"))
    return {"probabilidade": float(prob), "nivel_risco": risco}

    