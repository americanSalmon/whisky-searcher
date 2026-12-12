import os
import re
import uuid
import time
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

# 위스키 라벨에 공통으로 등장하는 상투어/노이즈 불용어 대폭 확충
STOPWORDS = {
    "the", "and", "for", "with", "from", "two", "one", "old", "new",
    "single", "malt", "scotch", "whisky", "whiskey", "bourbon", "blended",
    "grain", "rye", "irish", "japanese", "american", "canadian", "tennessee",
    "aged", "years", "year", "yrs", "vol", "alc", "abv", "proof",
    "distillery", "distilled", "bottled", "matured", "finished", "selected",
    "cask", "casks", "oak", "sherry", "port", "reserve", "special", "edition",
    "limited", "original", "finest", "rare", "small", "batch", "handcrafted",
    "est", "established", "since", "product", "imported", "import",
    "scotland", "kentucky", "speyside", "highland", "highlands", "islay", "lowland",
    "distinct", "cart", "in", "of", "at", "to", "by", "on", "no", "number"
}


def convert_to_krw(ocr_text: str):
    match = re.search(r"([$¥￥€£])\s*([0-9][0-9,\.\s]*[0-9]|[0-9])|([0-9][0-9,\.\s]*[0-9]|[0-9])\s*(円)", ocr_text)
    if not match:
        return None

    if match.group(1):
        symbol, raw_num = match.group(1), match.group(2)
    else:
        raw_num, symbol = match.group(3), match.group(4)

    currency = CURRENCY_MAP.get(symbol, "USD")
    compact = re.sub(r"\s+", "", raw_num)

    if currency == "JPY":
        cleaned = compact.replace(",", "").replace(".", "")
    else:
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


def normalize_text(text: str) -> str:
    # 소유격('s) 및 특수문자 정리 (예: Jack Daniel's -> jack daniels)
    t = text.lower()
    t = re.sub(r"['’]s\b", "s", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def generate_ocr_variants(token: str) -> list[str]:
    """장식체/필기체 위스키 라벨에서 자주 발생하는 OCR 문자 오인식 보정 변형 생성"""
    variants = [token]
    # l <-> i, rn <-> m 보정
    if "i" in token:
        variants.append(token.replace("i", "l"))
    if "l" in token:
        variants.append(token.replace("l", "i"))
    if "rn" in token:
        variants.append(token.replace("rn", "m"))
    # 중복 제거 유지
    seen = set()
    return [v for v in variants if not (v in seen or seen.add(v))]


def extract_age_numbers(text: str) -> set[str]:
    """숙성 연수(12, 15, 18, 21) 및 대표 넘버링(101, 1792 등) 추출 (용량 700/750/1000ml 및 도수 제외)"""
    cleaned = re.sub(r"\b(700|750|1000|500|375|50)\s*m?l\b", " ", text)
    cleaned = re.sub(r"\b\d{2}(\.\d+)?\s*%", " ", cleaned)
    # '12yo', '12yr', '12years' 형태도 숫자만 추출
    cleaned = re.sub(r"\b(\d{1,4})\s*(yo|yr|yrs|years|year)\b", r" \1 ", cleaned)
    return set(re.findall(r"\b\d{1,4}\b", cleaned))


def search_whisky_in_db(weighted_lines: list[tuple[str, float]]):
    """
    weighted_lines: [(텍스트, 바운딩박스_높이_가중치), ...]
    큰 글씨(브랜드/증류소명)에 높은 가중치를 부여해 후보 탐색 및 정밀 매칭 수행
    """
    if not weighted_lines:
        return None

    # 1. 글자 크기(높이)가 큰 줄부터 내림차순 정렬하여 핵심 토큰 추출
    sorted_lines = sorted(weighted_lines, key=lambda x: x[1], reverse=True)
    max_height = sorted_lines[0][1] if sorted_lines[0][1] > 0 else 1.0

    token_weights: dict[str, float] = {}
    ordered_tokens: list[str] = []

    for line_text, height in sorted_lines:
        norm = normalize_text(line_text)
        # 가장 큰 글씨 대비 상대 크기 (1.0 ~ 2.5배 가중치)
        size_weight = 1.0 + 1.5 * (height / max_height)
        for w in re.findall(r"[a-z]{3,}", norm):
            if w in STOPWORDS:
                continue
            if w not in token_weights:
                ordered_tokens.append(w)
                token_weights[w] = size_weight
            else:
                token_weights[w] = max(token_weights[w], size_weight)

    if not ordered_tokens:
        return None

    # 2. 큰 글씨 우선 상위 10개 핵심 토큰(오인식 보정 포함)으로 Cosmos DB 후보 조회
    candidates = {}
    search_tokens = []
    for t in ordered_tokens[:10]:
        for v in generate_ocr_variants(t):
            if v not in search_tokens:
                search_tokens.append(v)

    for token in search_tokens[:12]:
        # (A) 키워드 배열 정확 일치
        query = "SELECT TOP 20 * FROM c WHERE ARRAY_CONTAINS(c.keywords, @kw)"
        items = list(
            whisky_container.query_items(
                query=query,
                parameters=[{"name": "@kw", "value": token}],
                enable_cross_partition_query=True,
            )
        )
        # (B) 실패 시 앞 4글자 또는 뒤 4글자 유사 검색 (첫 글자 깨짐 대비)
        if not items and len(token) >= 5:
            fuzzy_query = (
                "SELECT TOP 20 * FROM c WHERE EXISTS("
                "SELECT VALUE k FROM k IN c.keywords "
                "WHERE STARTSWITH(k, @prefix) OR ENDSWITH(k, @suffix))"
            )
            items = list(
                whisky_container.query_items(
                    query=fuzzy_query,
                    parameters=[
                        {"name": "@prefix", "value": token[:4]},
                        {"name": "@suffix", "value": token[-4:]},
                    ],
                    enable_cross_partition_query=True,
                )
            )
        for item in items:
            candidates[item["id"]] = item

    if not candidates:
        return None

    # 3. 후보별 정밀 유사도 + 글자 크기 가중치 + 숙성연수 일치 점수 산출
    ocr_joined_norm = " ".join(normalize_text(line) for line, _ in sorted_lines)
    ocr_nums = extract_age_numbers(ocr_joined_norm)

    best_item = None
    best_score = -1.0

    for item in candidates.values():
        name_norm = normalize_text(item["name_en"])
        name_words = [w for w in re.findall(r"[a-z]{3,}", name_norm) if w not in STOPWORDS]
        db_keywords = set(item.get("keywords", [])) | set(name_words)

        score = 0.0
        matched_name_words = 0

        # DB 제품명의 핵심 단어들이 OCR에서 얼마나 정확히, 큰 글씨로 잡혔는지 계산
        for nw in name_words:
            best_word_sim = 0.0
            best_word_weight = 1.0
            for ocr_tok, w_weight in token_weights.items():
                for variant in generate_ocr_variants(ocr_tok):
                    sim = difflib.SequenceMatcher(None, nw, variant).ratio()
                    if sim > best_word_sim:
                        best_word_sim = sim
                        best_word_weight = w_weight
            if best_word_sim >= 0.78:
                matched_name_words += 1
                length_bonus = 2.0 if len(nw) >= 7 else 1.2
                score += best_word_sim * length_bonus * best_word_weight

        # 제품명 전체 단어 매칭 비율(Coverage) 보너스 (예: 'glenlivet' + 'double' + 'oak' 모두 일치 시 가산)
        if name_words:
            coverage = matched_name_words / len(name_words)
            score += coverage * 3.0

        # 추가 DB 키워드 일치 보너스
        for ocr_tok, w_weight in token_weights.items():
            for kw in db_keywords:
                if kw in name_words:
                    continue
                sim = difflib.SequenceMatcher(None, ocr_tok, kw).ratio()
                if sim >= 0.85:
                    score += sim * 0.8 * w_weight

        # 숙성 연수(12, 15, 18 등) 일치 가산점 / 불일치 감점
        db_nums = extract_age_numbers(name_norm)
        if db_nums:
            matched_nums = db_nums & ocr_nums
            if matched_nums:
                score += 4.0 * len(matched_nums)
            elif ocr_nums:
                # OCR에 다른 연수(예: 18년)가 찍혔는데 DB 제품은 12년인 경우 감점
                score -= 1.5

        if score > best_score:
            best_score = score
            best_item = item

    # 최소 신뢰도 기준 미달 시 오매칭 방지
    if best_score < 1.8:
        return None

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

    # 2. Azure AI Vision OCR (텍스트 + 바운딩 박스 높이 추출)
    ocr_result = vision_client.analyze(
        image_data=image_bytes,
        visual_features=[VisualFeatures.READ],
    )
    lines = []
    weighted_lines = []
    if ocr_result.read and ocr_result.read.blocks:
        for block in ocr_result.read.blocks:
            for line in block.lines:
                lines.append(line.text)
                height = 1.0
                if getattr(line, "bounding_polygon", None):
                    ys = [pt.y for pt in line.bounding_polygon]
                    if ys:
                        height = max(1.0, float(max(ys) - min(ys)))
                weighted_lines.append((line.text, height))
    full_text = "\n".join(lines)

    # 3. 가격 파싱 및 환율 환산
    price_info = convert_to_krw(full_text)

    # 4. Cosmos DB 위스키 매칭 및 카테고리 번역
    matched = search_whisky_in_db(weighted_lines)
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


@app.get("/stress")
def stress_cpu(seconds: int = 3):
    end_time = time.time() + seconds
    x = 0
    while time.time() < end_time:
        x += 1
    return {"status": "done", "iterations": x}