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

CURRENCY_MAP = {
    "$": "USD",
    "NT$": "TWD",
    "NTD": "TWD",
    "¥": "JPY",
    "￥": "JPY",
    "円": "JPY",
    "€": "EUR",
    "£": "GBP",
}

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

CURRENCY_MAP = {
    "$": "USD",
    "NT$": "TWD",
    "NTD": "TWD",
    "¥": "JPY",
    "￥": "JPY",
    "円": "JPY",
    "€": "EUR",
    "£": "GBP",
}

# 상품명에 흔해서 단독으로는 위스키를 특정할 수 없는 단어
GENERIC_NAME_WORDS = {
    "collection", "warehouse", "release", "series", "vintage", "signature", "select",
    "master", "house", "label", "gold", "black", "red", "blue", "green",
    "double", "triple", "wood", "cellar", "design", "suite", "studio",
}


def detect_currency_from_language(ocr_text: str) -> tuple[str, str]:
    """OCR 텍스트의 문자 체계(한글/일본어 가나/번체 한자)를 분석해 기본 통화를 추론"""
    if re.search(r"[가-힣]", ocr_text):
        return "KRW", ""
    if re.search(r"[ぁ-んァ-ヶ]", ocr_text):
        return "JPY", "¥"
    if re.search(r"[一-龥]", ocr_text):
        return "TWD", "NT$"
    return "USD", "$"


def clean_non_price_numbers(text: str) -> str:
    """단위당 가격(100ml당 3,426원), 용량, 도수, 바코드 등 오인식 유발 숫자 제거"""
    t = re.sub(r"\d+\s*m?l당\s*[0-9,\.]+\s*원?", " ", text, flags=re.IGNORECASE)
    t = re.sub(r"\b(700|750|1000|500|375|350|200|50)\s*m?l\b", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\b\d{1,2}(\.\d+)?\s*%", " ", t)
    t = re.sub(r"\b\d{8,14}\b", " ", t)  # 바코드 번호 제거
    return t

def convert_to_krw(ocr_text: str, weighted_lines: list[tuple[str, float]] | None = None):
    # 콤마 뒤 공백(2, 880)과 천 단위 점 오인식(2.880)까지 허용하되 줄바꿈은 차단
    num_pat = r"(?:[0-9]{1,3}(?:[,.\s][ \t]*[0-9]{3})+(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)"
    price_pattern = re.compile(
        rf"(N[ \t]*T[ \t]*\$|N[ \t]*T[ \t]*D|[$¥￥€£]|(?<![A-Za-z])Y(?=[ \t]*[0-9]))[ \t]*({num_pat})"
        rf"|({num_pat})[ \t]*(円|元)",
        flags=re.IGNORECASE,
    )

    lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
    match = None

    # 1-A단계: 한 줄 안에 통화 기호 + 숫자가 같이 있는 경우
    for line in lines:
        m = price_pattern.search(line)
        if m:
            match = m
            break

    # 1-B단계: 통화 기호만 단독으로 찍히고 바로 다음 줄에 숫자가 온 경우 (예: "¥" 다음 줄 "2,880")
    if not match:
        for i in range(len(lines) - 1):
            if re.fullmatch(r"(?:N\s*T\s*\$|N\s*T\s*D|[$¥￥€£])", lines[i], flags=re.IGNORECASE):
                m = price_pattern.search(f"{lines[i]} {lines[i + 1]}")
                if m:
                    match = m
                    break

    if match:
        if match.group(1):
            raw_symbol, raw_num = match.group(1), match.group(2)
        else:
            raw_num, raw_symbol = match.group(3), match.group(4)

        norm_symbol = re.sub(r"\s+", "", raw_symbol).upper()
        lang_currency, _ = detect_currency_from_language(ocr_text)

        if norm_symbol in ("NT$", "NTD"):
            currency, display_symbol = "TWD", "NT$"
        elif norm_symbol == "Y":
            currency, display_symbol = "JPY", "¥"
        elif norm_symbol == "元":
            currency = "TWD" if lang_currency == "TWD" else "CNY"
            display_symbol = "NT$" if currency == "TWD" else "元"
        elif norm_symbol == "$" and lang_currency == "TWD":
            currency, display_symbol = "TWD", "NT$"
        else:
            currency = CURRENCY_MAP.get(norm_symbol, "USD")
            display_symbol = norm_symbol

        compact = re.sub(r"\s+", "", raw_num)
        if currency in ("JPY", "TWD"):
            cleaned = compact.replace(",", "").replace(".", "")
        else:
            cleaned = re.sub(r"[\.,](?=\d{3}(?:\D|$))", "", compact).replace(",", ".")

        try:
            amount = float(cleaned)
        except ValueError:
            return None

    else:
        # 2단계: 통화 기호가 아예 없는 경우 -> 언어 + 글자 크기(바운딩 박스)로 판별
        currency, display_symbol = detect_currency_from_language(ocr_text)
        candidates: list[tuple[float, float]] = []

        source_lines = weighted_lines if weighted_lines else [(line, 1.0) for line in lines]
        for line_text, height in source_lines:
            cleaned_line = clean_non_price_numbers(line_text)
            for num_match in re.finditer(
                r"(?<!\d)([1-9][0-9]{0,2}(?:[,.][ \t]*[0-9]{3})+|[1-9][0-9]{2,6})(?:\s*원)?(?!\d)",
                cleaned_line,
            ):
                val = float(re.sub(r"[,.\s]", "", num_match.group(1)))
                if currency == "KRW" and 5000 <= val <= 50000000:
                    candidates.append((height, val))
                elif currency == "JPY" and 500 <= val <= 1000000:
                    candidates.append((height, val))
                elif currency == "TWD" and 100 <= val <= 200000:
                    candidates.append((height, val))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        amount = candidates[0][1]

    if currency == "KRW":
        krw_val = int(round(amount))
        return {"original": f"{krw_val:,}원", "currency": "KRW", "krw": krw_val}

    try:
        res = requests.get(f"https://open.er-api.com/v6/latest/{currency}", timeout=5).json()
        rate = res["rates"]["KRW"]
        krw_price = int(round(amount * rate, -2))
    except Exception:
        fallback_rates = {"USD": 1450, "JPY": 9.5, "EUR": 1550, "GBP": 1850, "TWD": 44.0, "CNY": 200.0}
        krw_price = int(round(amount * fallback_rates.get(currency, 1450), -2))

    return {
        "original": f"{display_symbol}{int(amount):,}" if currency in ("JPY", "TWD") else f"{display_symbol}{amount}",
        "currency": currency,
        "krw": krw_price,
    }

def translate_ko_to_en(text: str) -> str:
    try:
        url = os.getenv("TRANSLATOR_ENDPOINT").rstrip("/") + "/translate"
        headers = {
            "Ocp-Apim-Subscription-Key": os.getenv("TRANSLATOR_KEY"),
            "Ocp-Apim-Subscription-Region": os.getenv("TRANSLATOR_REGION"),
            "Content-Type": "application/json",
        }
        res = requests.post(
            url,
            params={"api-version": "3.0", "from": "ko", "to": "en"},
            headers=headers,
            json=[{"text": text}],
            timeout=5,
        ).json()
        return res[0]["translations"][0]["text"]
    except Exception:
        return ""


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


def run_vision_ocr(image_bytes: bytes) -> tuple[list[str], list[tuple[str, float]]]:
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
    return lines, weighted_lines


def normalize_text(text: str) -> str:
    t = text.lower()
    t = re.sub(r"['’]s\b", "s", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def generate_ocr_variants(token: str) -> list[str]:
    variants = [token]
    if "i" in token:
        variants.append(token.replace("i", "l"))
    if "l" in token:
        variants.append(token.replace("l", "i"))
    if "rn" in token:
        variants.append(token.replace("rn", "m"))
    seen = set()
    return [v for v in variants if not (v in seen or seen.add(v))]


def extract_age_numbers(text: str) -> set[str]:
    cleaned = re.sub(r"\b(700|750|1000|500|375|50)\s*m?l\b", " ", text)
    cleaned = re.sub(r"\b\d{2}(\.\d+)?\s*%", " ", cleaned)
    cleaned = re.sub(r"\b(\d{1,4})\s*(yo|yr|yrs|years|year)\b", r" \1 ", cleaned)
    return set(re.findall(r"\b\d{1,4}\b", cleaned))


def search_whisky_candidates(weighted_lines: list[tuple[str, float]], top_k: int = 3) -> list[dict]:
    if not weighted_lines:
        return []

    # 한국어 텍스트가 포함된 줄은 영어로 번역해 가중치 리스트에 추가
    expanded_lines = list(weighted_lines)
    ko_lines = [(txt, h) for txt, h in weighted_lines if re.search(r"[가-힣]", txt)]
    if ko_lines:
        ko_joined = "\n".join(txt for txt, _ in ko_lines[:6])
        en_translated = translate_ko_to_en(ko_joined)
        if en_translated:
            max_ko_h = max(h for _, h in ko_lines)
            for t_line in en_translated.splitlines():
                if t_line.strip():
                    expanded_lines.append((t_line.strip(), max_ko_h))

    sorted_lines = sorted(expanded_lines, key=lambda x: x[1], reverse=True)
    max_height = sorted_lines[0][1] if sorted_lines[0][1] > 0 else 1.0

    token_weights: dict[str, float] = {}
    ordered_tokens: list[str] = []

    for line_text, height in sorted_lines:
        norm = normalize_text(line_text)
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
        return []

    candidates = {}
    search_tokens = []
    for t in ordered_tokens[:10]:
        for v in generate_ocr_variants(t):
            if v not in search_tokens:
                search_tokens.append(v)

    for token in search_tokens[:12]:
        query = "SELECT TOP 20 * FROM c WHERE ARRAY_CONTAINS(c.keywords, @kw)"
        items = list(
            whisky_container.query_items(
                query=query,
                parameters=[{"name": "@kw", "value": token}],
                enable_cross_partition_query=True,
            )
        )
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
                        {"name": "@prefix", "value": token[:3]},
                        {"name": "@suffix", "value": token[-3:]},
                    ],
                    enable_cross_partition_query=True,
                )
            )
        for item in items:
            candidates[item["id"]] = item

    if not candidates:
        return []

    # 숫자는 원문에서 추출 (정규화 후에는 "14.6"이 "14", "6"으로 쪼개지고 %도 사라짐)
    raw_joined = "\n".join(line for line, _ in sorted_lines).lower()
    raw_joined = re.sub(r"\d+[.,]\d+\s*%?", " ", raw_joined)  # 버전, 소수 제거
    raw_joined = re.sub(r"\d+\s*%", " ", raw_joined)  # 도수 제거
    raw_joined = re.sub(r"[가-힣ぁ-んァ-ヶ一-龥]", " ", raw_joined)  # "12년" -> "12"
    ocr_nums = extract_age_numbers(raw_joined)

    scored_items: list[tuple[float, dict]] = []

    for item in candidates.values():
        name_norm = normalize_text(item["name_en"])
        name_words = [w for w in re.findall(r"[a-z]{3,}", name_norm) if w not in STOPWORDS]
        db_keywords = set(item.get("keywords", [])) | set(name_words)

        score = 0.0
        matched_name_words = 0
        name_hits: dict[str, float] = {}  # 고유 단어별 일치 유사도 (숫자, 흔한 단어 제외)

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
                # 3글자 단어는 우연히 겹치기 쉬우므로 완전 일치만 인정
                if nw not in GENERIC_NAME_WORDS and (len(nw) > 3 or best_word_sim == 1.0):
                    name_hits[nw] = best_word_sim
                length_bonus = 2.0 if len(nw) >= 7 else 1.2
                score += best_word_sim * length_bonus * best_word_weight

        # 2단어 붙여서 복합어(예: DOUBLE WOOD -> doublewood) 매칭 보정
        joined_pairs = set()
        tok_list = list(token_weights.keys())
        for idx in range(len(tok_list) - 1):
            joined_pairs.add(tok_list[idx] + tok_list[idx + 1])
        for nw in name_words:
            if len(nw) >= 7 and any(difflib.SequenceMatcher(None, nw, jp).ratio() >= 0.85 for jp in joined_pairs):
                matched_name_words += 1  # [추가] 복합어 매칭도 카운트
                if nw not in GENERIC_NAME_WORDS:
                    name_hits[nw] = max(name_hits.get(nw, 0.0), 0.95)
                score += 3.5

        if name_words:
            coverage = matched_name_words / len(name_words)
            score += coverage * 3.0
            if len(name_words) == 1:
                score -= 2.0

        for ocr_tok, w_weight in token_weights.items():
            for kw in db_keywords:
                if kw in name_words:
                    continue
                sim = difflib.SequenceMatcher(None, ocr_tok, kw).ratio()
                if sim >= 0.85:
                    score += sim * 0.8 * w_weight

        db_nums = extract_age_numbers(name_norm)
        matched_nums = set()
        if db_nums:
            matched_nums = db_nums & ocr_nums
            if matched_nums:
                score += 6.0 * len(matched_nums)
            elif ocr_nums:
                score -= 3.0
        elif ocr_nums:
            score -= 2.5

        # 비정상 입력 차단: 점수와 별개로 상품명 자체의 근거가 있어야 통과
        # (숫자 일치는 순위를 올리는 용도일 뿐, 통과 근거가 아님)
        has_age = any(10 <= int(n) <= 60 for n in matched_nums)
        strong_hit = any(
            sim >= 0.9 or (has_age and sim >= 0.85 and len(nw) >= 6)
            for nw, sim in name_hits.items()
        )
        # 상품명의 연속 두 단어가 OCR 한 줄에 그대로 있으면 인정 (예: "Blue Label")
        phrase_hit = any(
            f" {w1} {w2} " in f" {normalize_text(line)} "
            for w1, w2 in zip(name_words, name_words[1:])
            for line, _ in sorted_lines
        )
        if not strong_hit and not phrase_hit and len(name_hits) < 2:
            continue

        # [수정] 최소 통과 점수를 1.8 -> 5.0으로 상향
        if score >= 5.0:
            scored_items.append((score, item))

    scored_items.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored_items[:top_k]]


@app.get("/")
def health_check():
    return {"status": "ok", "service": "Whisky Searcher Backend"}


@app.post("/analyze")
async def analyze_whisky(file: UploadFile = File(...)):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="빈 파일입니다.")

    # 1. 이미지 Blob Storage 업로드
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    blob_name = f"{uuid.uuid4()}{ext}"
    blob_client = blob_container.get_blob_client(blob_name)
    blob_client.upload_blob(image_bytes, overwrite=True)

    # 2. Azure AI Vision OCR 및 상위 3개 후보 매칭
    lines, weighted_lines = run_vision_ocr(image_bytes)
    top_matches = search_whisky_candidates(weighted_lines, top_k=3)

    full_text = "\n".join(lines)
    price_info = convert_to_krw(full_text)

    if top_matches:
        category_cache: dict[str, str] = {}
        formatted_candidates = []
        for item in top_matches:
            cat = item["category"]
            if cat not in category_cache:
                category_cache[cat] = translate_to_ko(cat)
            formatted_candidates.append({
                "name_en": item["name_en"],
                "category": cat,
                "category_ko": category_cache[cat],
                "rating": item["rating"],
                "kr_avg_price": item["kr_avg_price"],
                "tasting": item["tasting"],
            })

        return {
            "found": True,
            "image_url": blob_client.url,
            "ocr_text": full_text,
            "detected_price": price_info,
            "whisky": formatted_candidates[0],
            "candidates": formatted_candidates,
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