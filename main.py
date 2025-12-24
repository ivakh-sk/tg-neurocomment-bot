# main.py
import os
import re
import time
import json
import asyncio
import random
import traceback
from collections import deque
from difflib import SequenceMatcher

from dotenv import load_dotenv, find_dotenv
from pyrogram import Client, filters, idle
from pyrogram.types import Message
from ollama import Client as OllamaClient

# ── .env ───────────────────────────────────────────────────────────────────────
load_dotenv(dotenv_path=find_dotenv(), override=True)

API_ID = int(os.getenv("API_ID"))
API_HASH = os.getenv("API_HASH")
CHANNEL_USERNAME = os.getenv("CHANNEL_USERNAME")
DISCUSSION_USERNAME = os.getenv("DISCUSSION_USERNAME")

DISABLE_SKIP   = os.getenv("DISABLE_SKIP", "0") == "1"
THREAD_FALLBACK = os.getenv("THREAD_FALLBACK", "1") == "1"  # ← оптимистичный фолбэк

# Ollama
OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
FALLBACK_MODELS = ["qwen2.5:0.5b-instruct", "smollm:135m"]

GEN_OPTIONS = {
    "num_gpu": 0,
    "num_ctx": 256,
    "num_predict": 64,
    "temperature": 0.7,
    "repeat_penalty": 1.15,
    "top_p": 0.9,
    "top_k": 40,
}
MAX_CHARS = 60

# ── состояние ─────────────────────────────────────────────────────────────────
CHANNEL_ID = None
DISCUSSION_ID = None

PROCESSED_POST_IDS: set[int] = set()
PROCESSED_GROUP_IDS: set[int] = set()
RECENT_COMMENTS = deque(maxlen=12)

STATE_FILE = "state.json"
START_TIME = time.time()
LAST_HANDLED_ID = 0

def load_state():
    global LAST_HANDLED_ID
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        PROCESSED_POST_IDS.update(data.get("post_ids", []))
        PROCESSED_GROUP_IDS.update(data.get("group_ids", []))
        RECENT_COMMENTS.extend(data.get("recent_comments", []))
        LAST_HANDLED_ID = int(data.get("last_id", 0))
    except Exception:
        pass

def save_state():
    try:
        data = {
            "post_ids": list(PROCESSED_POST_IDS)[-500:],
            "group_ids": list(PROCESSED_GROUP_IDS)[-500:],
            "recent_comments": list(RECENT_COMMENTS),
            "last_id": LAST_HANDLED_ID,
        }
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

# удобная пометка «сообщение обработано»
def _mark_processed(msg: Message):
    global LAST_HANDLED_ID
    if msg.media_group_id:
        PROCESSED_GROUP_IDS.add(int(msg.media_group_id))
    else:
        PROCESSED_POST_IDS.add(msg.id)
        LAST_HANDLED_ID = max(LAST_HANDLED_ID, msg.id)
    save_state()

# ── клиенты ──────────────────────────────────────────────────────────────────
app = Client("my_session", api_id=API_ID, api_hash=API_HASH)
ollama_client = OllamaClient(host=OLLAMA_HOST)

# ── текст-хелперы ────────────────────────────────────────────────────────────
def _has_cyrillic(s: str) -> bool:
    return any('\u0400' <= ch <= '\u04FF' for ch in (s or ""))

def _clean(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"[\r\n]+", " ", s)
    s = re.sub(r"`+.*?`+", "", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s

def _too_similar(a: str, b: str, thresh: float = 0.6) -> bool:
    a, b = (a or "").lower(), (b or "").lower()
    return SequenceMatcher(None, a, b).ratio() >= thresh

def _sanitize_out(out: str, source: str) -> str:
    bad_tokens = {"комментарий", "comment", "ответ", "response", "Комментарий"}
    t = _clean(out)
    if not t or t.lower() in bad_tokens or any(bt in t.lower() for bt in bad_tokens):
        return ""
    t = t[:MAX_CHARS]
    if not _has_cyrillic(t):
        return ""
    if _too_similar(t, source):
        return ""
    return t

def choose_diverse(candidates: list[str]) -> str:
    pool = [c for c in candidates if c not in RECENT_COMMENTS]
    if not pool:
        pool = candidates[:]
    choice = random.choice(pool)
    RECENT_COMMENTS.append(choice)
    save_state()
    return choice

# ── «молчим?» ────────────────────────────────────────────────────────────────
SAD_STRONG = [
    r"уш[её]л\s+из\s+жизни", r"\bскончал(ся|ась|ись)\b", r"\bумер(ла|ли)?\b", r"\bпогиб(ла|ли)?\b",
    r"\bсветл(ая|ой)\s+памят[ьи]\b", r"\bцарстви[ея]\s+небесн(ое|ого)\b", r"\bтраур\b",
    r"\bскорб(им|ь)\b", r"\bсоболезн", r"\bпохорон", r"\bкатастроф", r"\bтрагед(ия|ии)\b",
    r"\bR\.?I\.?P\.?\b", r"\brest\s+in\s+peace\b"
]
SAD_WORDS = [
    r"\bгрустн", r"\bтяжел(о|ый)\b", r"\bустал(а|и)?\b", r"\bплохо\b",
    r"\bдепресс", r"\bразочаров", r"\bнастроени[ея]\s*на\s*нуле\b",
    r"\bбольниц", r"\bболезн", r"\bзабол", r"\bтемператур", r"\bтошнот", r"\bрвот",
    r"\bкапельниц", r"\bдиагноз", r"\bоперац", r"\bтравм", r"\bлекарств",
    r"\bслабост", r"\bболь\b", r"\bболит\b", r"\bмутит\b", r"\bтошнит\b", r"\bаппетит(а)?\s*нет\b"
]
SAD_EMOJIS = {"😢", "😭", "😞", "😔", "😟", "🤒", "🤕", "🤢", "🤮", "🖤", "🕯️", "⚰️", "⚱️", "✝️", "☦️"}

ASK_AUDIENCE = [
    r"\bкак\s+вам\??", r"\bчто\s+думаете\??", r"\bнравит(ся|е)\s*ли\b",
    r"\bкакой\s+выбрать\??", r"\bваше\s+мнение\??", r"\bчто\s+скажете\??", r"\?\s*$"
]

def _match_any(patterns, text: str) -> str | None:
    for p in patterns:
        if re.search(p, text, flags=re.I):
            return p
    return None

def _has_any_emoji(text: str, emojis: set[str]) -> bool:
    return any(ch in (text or "") for ch in emojis)

def _is_sad_post(text: str) -> tuple[bool, str]:
    t = (text or "").lower().strip()
    if not t:
        return False, ""
    p = _match_any(SAD_STRONG, t)
    if p:
        return True, f"sad_strong:{p}"
    if _has_any_emoji(t, SAD_EMOJIS):
        return True, "sad_emoji"
    p = _match_any(SAD_WORDS, t)
    if p:
        return True, f"sad_match:{p}"
    return False, ""

def _should_skip(text: str) -> tuple[bool, str]:
    sad, reason = _is_sad_post(text)
    if sad:
        return True, reason
    t = (text or "").lower().strip()
    p = _match_any(ASK_AUDIENCE, t)
    if p:
        return True, f"ask_match:{p}"
    return False, ""

# ── rule-based категории ─────────────────────────────────────────────────────
OUTFIT_KEYS = [
    r"\bлук\b", r"\bобраз\b", r"\bаутфит\b", r"\bнаряд\b", r"\bстиль\b",
    r"\bтоп\b",  # «топ» теперь одежда
    r"\bплать(е|иц[аы])\b", r"\bпиджак\b", r"\bджинс", r"\bкроссовк", r"\bботинк", r"\bюбк"
]
BEAUTY_KEYS = [
    r"\bбьюти\b", r"\bмакияж\b", r"\bпомад", r"\bтуш\b", r"\bкрем\b", r"\bсыворот",
    r"\bуход\b", r"\bкосметик", r"\bпроцедур", r"\bманикюр\b", r"\b(парфюм|аромат)\b"
]
SELECTION_KEYS = [
    r"\bподборк", r"\bтренд", r"\bсовет(ы)?\b", r"\bидеи\b", r"\bлучшие\b",
    r"\bгде\s+купить\b", r"\bбренд(ы)?\b", r"\bмагазин(ы)?\b", r"\bссылк(а|и)\b",
    r"\bлучшие\s+магазины\b",
    r"\bтоп-?\d+\b",                      # топ-10, топ20
    r"\bтоп\s+(?:лучших|идей|вещей)\b"   # топ лучших …
]

OUTFIT_REPLIES  = [
    "Классный лук 😍", "Очень стильно ✨", "Образ - супер 🔥", "Красота 💫",
    "Нравится! 💖", "Топово 🔥", "Какой стиль! ✨"
]
BEAUTY_REPLIES  = [
    "Хочу! 💄", "Красота 💋", "Вау 😍", "Супер ✨",
    "Офигенно 💫", "Нереально 💎", "Кайфую 💖"
]
SELECT_REPLIES  = [
    "Классная подборка 💅", "Обожаю такие посты 💖", "Супер 💫",
    "Топ подборка 🔥", "Очень полезно ✨"
]
DEFAULT_REPLIES = [
    "Красота 😍", "Вау ✨", "Супер 🔥", "Класс 💖", "Обожаю 💫",
    "Очень красиво ✨", "Идеально 💎", "Нравится! 💖", "Топово 🔥",
    "Офигенно 💫", "Кайфую 💖", "Нереально 🔥",
    "ваааау, какая красота! ✨", "Вау вау вау! 😍",
    "Какая красота 💖", "Какое всё красивое ✨", "Какой уют 🧸"
]

LINK_RE   = re.compile(r"https?://|t\.me/|[a-z0-9-]+\.(ru|com|shop|store)\b", re.I)
BULLET_RE = re.compile(r"^\s*(?:•|-|\*)\s+", re.M)

SINGULAR_HINTS = re.compile(
    r"\bпополняет(ся)\b|\bпополнил(ся|ась|ось)\b|\bодн(ой|а)\s+моделью\b|\bэта?\s+модель\b",
    re.I
)

def _looks_like_selection(text: str) -> bool:
    t = text or ""
    bullets = len(BULLET_RE.findall(t))
    links   = len(LINK_RE.findall(t))
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    short_items = sum(1 for ln in lines if len(ln) <= 40 and (" - " in ln or "—" in ln or ":" in ln))

    if bullets >= 2 or links >= 2 or short_items >= 3:
        return True
    if re.search(r"\bсписок\b", t, re.I) and SINGULAR_HINTS.search(t):
        return False
    return False

def _rule_based_reply(text: str) -> str | None:
    t = (text or "").lower()
    if _match_any(SELECTION_KEYS, t) or _looks_like_selection(text):
        return choose_diverse(SELECT_REPLIES)
    if _match_any(OUTFIT_KEYS, t):
        return choose_diverse(OUTFIT_REPLIES)
    if _match_any(BEAUTY_KEYS, t):
        return choose_diverse(BEAUTY_REPLIES)
    return None

# ── LLM промпт ───────────────────────────────────────────────────────────────
FASHION_PROMPT = """
Ты — бот-комментатор для Telegram (мода/стиль/бьюти).
1) Если негатив/трагедия/смерть/болезнь/плачущие или траурные эмодзи — НИЧЕГО не пиши (верни пустую строку).
2) Если в посте вопрос к аудитории — тоже ничего не пиши (верни пустую строку).
3) Для лука/одежды — короткая похвала из набора. Для бьюти — короткая похвала из набора. Для подборок — короткая похвала из набора.
4) Иначе — короткий позитивный комментарий (1–5 слов) с эмодзи.
Используй только короткие тире (-). Верни ТОЛЬКО комментарий без пояснений. Пустая строка = молчим.
"""

# ── генерация ────────────────────────────────────────────────────────────────
def generate_comment(post_text: str) -> str:
    text = _clean(post_text or "")
    if not text:
        return ""
    if not DISABLE_SKIP:
        skip, reason = _should_skip(text)
        if skip:
            print(f"[SKIP] {reason} | {text[:80]}...")
            return ""

    rb = _rule_based_reply(text)
    if rb:
        return rb[:MAX_CHARS]

    base_temp = 0.7 if len(text) < 80 else 0.6
    models = [OLLAMA_MODEL] + [m for m in FALLBACK_MODELS if m != OLLAMA_MODEL]

    selection_hint = "\n(Похоже на подборку: используй варианты для подборок.)" if _looks_like_selection(text) else ""
    prompt = FASHION_PROMPT.strip() + selection_hint + "\n\nПост:\n" + text[:1000] + "\n\nОтвет:"

    for m in models:
        try:
            r = ollama_client.generate(model=m, prompt=prompt, options={**GEN_OPTIONS, "temperature": base_temp})
            raw = r.get("response") or ""
            out = _sanitize_out(raw, text)
            if out:
                return out[:MAX_CHARS]
        except Exception as e:
            print(f"[OLLAMA ERROR:{m}] {repr(e)}")
            traceback.print_exc()
            time.sleep(0.2)

    return choose_diverse(DEFAULT_REPLIES)

# ── получение корня треда с фолбэком ─────────────────────────────────────────
async def get_thread_root_id(client: Client, channel_id: int, post_id: int) -> int | None:
    delay = 0.4
    for _ in range(6):
        await asyncio.sleep(delay)
        try:
            msg = await client.get_discussion_message(chat_id=channel_id, message_id=post_id)
            return msg.id
        except Exception as e:
            print(f"[THREAD RESOLVE WARN] {repr(e)}")
            delay = min(delay * 1.5, 3.0)
    # оптимистичный фолбэк: часто корень треда == ID поста
    return post_id if THREAD_FALLBACK else None

# ── хэндлер ──────────────────────────────────────────────────────────────────
@app.on_message(filters.channel)
async def on_new_post(client: Client, msg: Message):
    global LAST_HANDLED_ID
    try:
        if CHANNEL_ID is None or DISCUSSION_ID is None:
            return
        if msg.chat.id != CHANNEL_ID:
            return
        if getattr(msg, "edit_date", None):
            return

        # НЕ комментируем голосовые/видео/кружочки
        if getattr(msg, "voice", None) or getattr(msg, "video", None) or getattr(msg, "video_note", None):
            _mark_processed(msg)
            return

        # игнор старых апдейтов
        if getattr(msg, "date", None) and msg.date.timestamp() < START_TIME - 1.0:
            return
        if LAST_HANDLED_ID and msg.id <= LAST_HANDLED_ID:
            return

        post_text = msg.text or msg.caption or ""

        try:
            comment = await asyncio.wait_for(asyncio.to_thread(generate_comment, post_text), timeout=10)
        except asyncio.TimeoutError:
            comment = ""  # лучше молчать

        if not comment.strip():
            _mark_processed(msg)
            return

        root_id = await get_thread_root_id(client, CHANNEL_ID, msg.id)
        if root_id is None:
            _mark_processed(msg)
            return

        try:
            await client.send_message(chat_id=DISCUSSION_ID, text=comment, reply_to_message_id=root_id)
        except Exception as e:
            print(f"[SEND WARN] {repr(e)} — skip")
            _mark_processed(msg)
            return

        _mark_processed(msg)

    except Exception as e:
        print("[HANDLER ERROR]", repr(e))
        traceback.print_exc()

# ── старт ────────────────────────────────────────────────────────────────────
async def main():
    global CHANNEL_ID, DISCUSSION_ID
    load_state()
    async with app:
        ch = await app.get_chat(CHANNEL_USERNAME)
        disc = await app.get_chat(DISCUSSION_USERNAME)
        CHANNEL_ID, DISCUSSION_ID = ch.id, disc.id
        print("Resolved IDs:", CHANNEL_ID, DISCUSSION_ID)
        await idle()

app.run(main())
