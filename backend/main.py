import os
import re
import uuid
import difflib
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from azure.storage.blob import BlobServiceClient
from azure.cosmos import CosmosClient
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential

load_dotenv()

app = FastAPI(title="Whisky Searcher API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Azure 클라이언트 초기화
blob_service = BlobServiceClient.from_connection_string(os.getenv("STORAGE_CONNECTION_STRING"))
blob_container = blob_service.get_container_client(os.getenv("STORAGE_CONTAINER_NAME"))
if not blob_container.exists():
    blob_container.create_container()

cosmos_client = CosmosClient(os.getenv("COSMOS_URI"), credential=os.getenv("COSMOS_KEY"))
whisky_container = cosmos_client.get_database_client(os.getenv("COSMOS_DATABASE_NAME")).get_container_client(
    os.getenv("COSMOS_CONTAINER_NAME")
)

vision_client = ImageAnalysisClient(
    endpoint=os.getenv("VISION_ENDPOINT"),
    credential=AzureKeyCredential(os.getenv("VISION_KEY")),
)

CURRENCY_MAP = {"$": "USD", "¥": "JPY", "￥": "JPY", "円": "JPY", "€": "EUR", "£": "GBP"}
STOPWORDS = {
    "the", "and", "for", "with", "from", "two", "one", "old", "new",
    "single", "malt", "scotch", "whisky", "whiskey", "bourbon", "blended",
    "aged", "years", "year", "vol", "alc", "distillery", "distilled",
    "matured", "cask", "casks", "oak", "sherry", "reserve",
    "est", "distinct", "cart", "in", "of", "at", "to"
}

def convert_to_krw(ocr_text: str):
    # 앞 기호($85, ¥7,680, ¥ 12, 800) 또는 뒤 단위(7,000円) 탐색 (천 단위 뒤 공백 허용)
    match = re.search(r"([$¥￥€£])\s*([0-9][0-9,\.\s]*[0-9]|[0-9])|([0-9][0-9,\.\s]*[0-9]|[0-9])\s*(円)", ocr_text)
    if not match:
        return None

    if match.group(1):
        symbol, raw_num = match.group(1), match.group(2)
    else:
        raw_num, symbol = match.group(3), match.group(4)

    currency = CURRENCY_MAP.get(symbol, "USD")
    compact = re.sub(r"\s+", "", raw_num)  # 숫자 내부 공백 제거 ("12, 800" -> "12,800")

    if currency == "JPY":
        # 엔화는 소수점이 없으므로 쉼표·점 모두 제거
        cleaned = compact.replace(",", "").replace(".", "")
    else:
        # 3자리 앞의 쉼표/점(천 단위 구분자) 제거 후, 끝에 남은 쉼표(유럽식 소수점)는 점으로 변환
        cleaned = re.sub(r"[\.,](?=\d{3}(?:\D|$))", "", compact).replace(",", ".")

    try:
        amount = float(cleaned)
    except ValueError:
        return None

    try:
        res = requests.get(f"https://open.er-api.com/v6/latest/{currency}", timeout=5).json()
        rate = res["rates"]["KRW"]
        krw_price = int(round(amount * rate, -2))
    except Exception:
        fallback_rates = {"USD": 1450, "JPY": 9.5, "EUR": 1550, "GBP": 1850}
        krw_price = int(round(amount * fallback_rates[currency], -2))

    return {
        "original": f"{symbol}{int(amount):,}" if currency == "JPY" else f"{symbol}{cleaned}",
        "currency": currency,
        "krw": krw_price,
    }

def translate_to_ko(text: str) -> str:
    try:
        url = os.getenv("TRANSLATOR_ENDPOINT").rstrip("/") + "/translate"
        headers = {
            "Ocp-Apim-Subscription-Key": os.getenv("TRANSLATOR_KEY"),
            "Ocp-Apim-Subscription-Region": os.getenv("TRANSLATOR_REGION"),
            "Content-Type": "application/json",
        }
        res = requests.post(
            url,
            params={"api-version": "3.0", "from": "en", "to": "ko"},
            headers=headers,
            json=[{"text": text}],
            timeout=5,
        ).json()
        return res[0]["translations"][0]["text"]
    except Exception:
        return text


def search_whisky_in_db(ocr_lines: list[str]):
    # 1. OCR에서 의미 있는 영문 핵심 단어만 추출
    tokens = []
    for line in ocr_lines:
        for w in re.findall(r"[a-zA-Z]{3,}", line.lower()):
            if w not in STOPWORDS:
                tokens.append(w)

    if not tokens:
        return None

    # 2. 정확 일치 후보 수집 + 오타 보정(앞 4글자 유사 검색)
    candidates = {}
    for token in tokens[:6]:
        query = "SELECT TOP 15 * FROM c WHERE ARRAY_CONTAINS(c.keywords, @kw)"
        items = list(
            whisky_container.query_items(
                query=query,
                parameters=[{"name": "@kw", "value": token}],
                enable_cross_partition_query=True,
            )
        )
        # 정확히 안 나오면 앞 4글자로 시작하는 키워드까지 확장 탐색 (예: balvente -> balvenie)
        if not items and len(token) >= 5:
            prefix_query = (
                "SELECT TOP 15 * FROM c WHERE EXISTS("
                "SELECT VALUE k FROM k IN c.keywords WHERE STARTSWITH(k, @prefix))"
            )
            items = list(
                whisky_container.query_items(
                    query=prefix_query,
                    parameters=[{"name": "@prefix", "value": token[:4]}],
                    enable_cross_partition_query=True,
                )
            )
        for item in items:
            candidates[item["id"]] = item

    if not candidates:
        return None

    # 3. 후보 중 OCR 텍스트와 유사도 + 숫자(숙성연수 12 등)가 가장 잘 맞는 위스키 선택
    ocr_joined = " ".join(ocr_lines).lower()
    ocr_nums = set(re.findall(r"\b\d{1,2}\b", ocr_joined))

    best_item = None
    best_score = -1.0
    for item in candidates.values():
        name_lower = item["name_en"].lower()
        score = difflib.SequenceMatcher(None, name_lower, ocr_joined).ratio()
        for t in tokens:
            for kw in item.get("keywords", []):
                sim = difflib.SequenceMatcher(None, t, kw).ratio()
                if sim >= 0.8:
                    # 7글자 이상 고유 단어(doublewood, balvenie 등) 일치 시 가산점
                    score += sim * (2.0 if len(kw) >= 7 else 1.0)
        # 숙성 연수(12, 15, 18 등) 일치 시 가산점
        for n in re.findall(r"\b\d{1,2}\b", name_lower):
            if n in ocr_nums:
                score += 2.5
        if score > best_score:
            best_score = score
            best_item = item

    return best_item


@app.get("/")
def health_check():
    return {"status": "ok", "service": "Whisky Searcher Backend"}


@app.post("/analyze")
async def analyze_whisky(file: UploadFile = File(...)):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="빈 파일입니다.")

    # 1. Blob Storage 업로드
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    blob_name = f"{uuid.uuid4()}{ext}"
    blob_client = blob_container.get_blob_client(blob_name)
    blob_client.upload_blob(image_bytes, overwrite=True)

    # 2. Azure AI Vision OCR
    ocr_result = vision_client.analyze(
        image_data=image_bytes,
        visual_features=[VisualFeatures.READ],
    )
    lines = []
    if ocr_result.read and ocr_result.read.blocks:
        for block in ocr_result.read.blocks:
            for line in block.lines:
                lines.append(line.text)
    full_text = "\n".join(lines)

    # 3. 가격 파싱 및 환율 환산
    price_info = convert_to_krw(full_text)

    # 4. Cosmos DB 위스키 매칭 및 카테고리 번역
    matched = search_whisky_in_db(lines)
    if matched:
        category_ko = translate_to_ko(matched["category"])
        return {
            "found": True,
            "image_url": blob_client.url,
            "ocr_text": full_text,
            "detected_price": price_info,
            "whisky": {
                "name_en": matched["name_en"],
                "category": matched["category"],
                "category_ko": category_ko,
                "rating": matched["rating"],
                "kr_avg_price": matched["kr_avg_price"],
                "tasting": matched["tasting"],
            },
        }

    return {
        "found": False,
        "image_url": blob_client.url,
        "ocr_text": full_text,
        "detected_price": price_info,
        "message": "DB에서 일치하는 위스키를 찾지 못했습니다.",
    }



import time

@app.get("/stress")
def stress_cpu(seconds: int = 3):
    end_time = time.time() + seconds
    x = 0
    while time.time() < end_time:
        x += 1
    return {"status": "done", "iterations": x}