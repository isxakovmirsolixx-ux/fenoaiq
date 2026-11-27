import os
import ast
import operator
import json
import logging
import asyncio
import base64
import re
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import requests
import imageio_ffmpeg
from PIL import Image
from dotenv import load_dotenv
from groq import Groq
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("feno_ai")

CLOUDFLARE_ACCOUNT_ID = os.getenv("cd5ec60877faa871867a14a12c442f30", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("cfut_ui4RsNcu0DDijwDT8YlmOFVjdpUHN0tpQH1QT9Cdc175a1e5 ", "").strip()
IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"

# Image generation uses a separate provider/key from Groq.
POLLINATIONS_API_KEY = os.getenv("POLLINATIONS_API_KEY", "").strip()
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "black-forest-labs/flux.1-schnell").strip()

MAX_UPLOAD_BYTES = 18 * 1024 * 1024
ALLOWED_IDS = {
    int(value.strip())
    for value in os.getenv("ALLOWED_USER_IDS", "").split(",")
    if value.strip().isdigit()
}

WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

SYSTEM = """You are FenoAI, a helpful Telegram AI agent.
Respond in the user's language. Be clear, practical, and honest.
You can use the calculator and workspace file tools when helpful.
You may create or edit files only inside the workspace folder.
Never claim a tool action succeeded unless you received its result.
Do not request, reveal, or store passwords, API keys, or tokens.
Do not execute shell commands or arbitrary code.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a basic arithmetic expression safely.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": "List files in the agent workspace.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Read a text file from workspace using a relative path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_workspace_file",
            "description": "Create or overwrite a text file inside workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
]

OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def eval_math(node):
    if isinstance(node, ast.Expression):
        return eval_math(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = eval_math(node.left), eval_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 8:
            raise ValueError("Exponent too large.")
        result = OPS[type(node.op)](left, right)
        if isinstance(result, (int, float)) and abs(result) > 10**100:
            raise ValueError("Result too large.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](eval_math(node.operand))
    raise ValueError("Only basic arithmetic is allowed.")


def calculator(expression):
    if len(expression) > 200:
        return "Expression too long."
    try:
        return str(eval_math(ast.parse(expression, mode="eval")))
    except Exception as exc:
        return f"Calculation error: {exc}"


def safe_path(relative):
    root = WORKSPACE.resolve()
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise ValueError("Path is outside workspace.")
    return path


def list_files():
    files = [str(p.relative_to(WORKSPACE)) for p in WORKSPACE.rglob("*") if p.is_file()]
    return "\n".join(files) if files else "(workspace is empty)"


def read_file(relative_path):
    path = safe_path(relative_path)
    if not path.exists() or not path.is_file():
        return "File not found."
    if path.stat().st_size > 300_000:
        return "File is too large to read."
    return path.read_text(encoding="utf-8", errors="replace")


def write_file(relative_path, content):
    path = safe_path(relative_path)
    if len(content.encode("utf-8")) > 500_000:
        return "File content too large."
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Saved {relative_path} ({len(content)} characters)."


def execute_tool(name, args):
    try:
        if name == "calculator":
            return calculator(args["expression"])
        if name == "list_workspace_files":
            return list_files()
        if name == "read_workspace_file":
            return read_file(args["path"])
        if name == "write_workspace_file":
            return write_file(args["path"], args["content"])
        return "Tool not recognized."
    except Exception as exc:
        return f"Tool error: {exc}"


history = {}


def agent_reply(chat_id, user_text):
    if client is None:
        return "Groq API не настроен. Проверь GROQ_API_KEY в файле .env."
    conversation = history.setdefault(chat_id, [{"role": "system", "content": SYSTEM}])
    conversation.append({"role": "user", "content": user_text})
    conversation[:] = [conversation[0]] + conversation[-24:]

    for _ in range(5):
        response = client.chat.completions.create(
            model=MODEL, messages=conversation, tools=TOOLS, tool_choice="auto"
        )
        message = response.choices[0].message
        conversation.append(message.model_dump(exclude_none=True))
        if not message.tool_calls:
            answer = message.content or "Не удалось сформировать текстовый ответ."
            conversation[:] = [conversation[0]] + conversation[-24:]
            return answer
        for call in message.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
                result = execute_tool(call.function.name, args)
            except Exception as exc:
                result = f"Tool call failed: {exc}"
            conversation.append({
                "role": "tool", "tool_call_id": call.id, "content": str(result)
            })

    response = client.chat.completions.create(model=MODEL, messages=conversation)
    answer = response.choices[0].message.content or "Не удалось сформировать ответ."
    conversation.append({"role": "assistant", "content": answer})
    conversation[:] = [conversation[0]] + conversation[-24:]
    return answer


def image_to_jpeg(data: bytes) -> bytes:
    """Normalize and compress an uploaded image before sending it to Groq."""
    with Image.open(BytesIO(data)) as image:
        image = image.convert("RGB")
        image.thumbnail((1600, 1600))
        output = BytesIO()
        image.save(output, format="JPEG", quality=85, optimize=True)
        return output.getvalue()


def analyze_images(chat_id: int, prompt: str, images: list[bytes]) -> str:
    if client is None:
        return "Groq API не настроен. Проверь GROQ_API_KEY в .env."
    content = [{"type": "text", "text": prompt or "Подробно опиши изображение и ответь на вопрос пользователя."}]
    for raw in images[:3]:
        jpeg = image_to_jpeg(raw)
        encoded = base64.b64encode(jpeg).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
        })

    # Send only the image-derived text to history, not the large base64 payload.
    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM + "\nYou can understand images. Be accurate; say when something is unclear."},
            {"role": "user", "content": content},
        ],
        max_completion_tokens=1400,
    )
    answer = response.choices[0].message.content or "Не удалось проанализировать изображение."
    conversation = history.setdefault(chat_id, [{"role": "system", "content": SYSTEM}])
    conversation.append({"role": "user", "content": "[Пользователь отправил изображение] " + (prompt or "")})
    conversation.append({"role": "assistant", "content": answer})
    conversation[:] = [conversation[0]] + conversation[-24:]
    return answer


def extract_video_frames(video_bytes: bytes) -> list[bytes]:
    """Extract up to three representative frames from a video with FFmpeg."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="fenoai_video_") as temp:
        source = Path(temp) / "input_video"
        source.write_bytes(video_bytes)

        probe = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(source)],
            capture_output=True, text=True, timeout=30
        )
        info = probe.stderr or ""
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
        if match:
            hours, minutes, seconds = match.groups()
            duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        else:
            duration = 10.0

        # Sample the beginning, middle and near the end (up to 3 images).
        timestamps = sorted(set([0.0, max(0.0, duration / 2), max(0.0, duration - 0.5)]))
        frames = []
        for index, stamp in enumerate(timestamps):
            target = Path(temp) / f"frame_{index}.jpg"
            subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", str(stamp), "-i", str(source), "-frames:v", "1",
                    "-vf", "scale=1280:-2", "-q:v", "4", str(target),
                ],
                capture_output=True, timeout=45, check=True
            )
            if target.exists() and target.stat().st_size:
                frames.append(target.read_bytes())
        if not frames:
            raise ValueError("Не удалось извлечь кадры из видео.")
        return frames



def generate_image(prompt: str) -> bytes:
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise RuntimeError(
            "Не настроены CLOUDFLARE_ACCOUNT_ID или CLOUDFLARE_API_TOKEN в .env"
        )

    if not prompt.strip():
        raise ValueError("Описание изображения пустое.")

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{IMAGE_MODEL}"
    )

    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
            "Content-Type": "application/json",
        },
        json={"prompt": prompt.strip()},
        timeout=180,
    )

    response.raise_for_status()
    result = response.json()

    if not result.get("success"):
        errors = result.get("errors", [])
        raise RuntimeError(f"Cloudflare AI error: {errors}")

    image_data = result.get("result", {}).get("image")

    if not image_data:
        raise RuntimeError("Cloudflare не вернул изображение.")

    if image_data.startswith("data:") and "," in image_data:
        image_data = image_data.split(",", 1)[1]

    return base64.b64decode(image_data)

    if not response.ok:
        detail = response.text[:500] if response.text else response.reason
        raise RuntimeError(f"Сервис генерации изображений ответил {response.status_code}: {detail}")
    if not response.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError("Сервис генерации не вернул файл изображения.")
    return response.content


def authorized(update):
    if not ALLOWED_IDS:
        return True
    return bool(update.effective_user and update.effective_user.id in ALLOWED_IDS)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Доступ не разрешён для вашего аккаунта.")
        return
    await update.message.reply_text(
        "🤖 Привет! Я FenoAI — мультимодальный ИИ-агент.\n\n"
        "Я умею общаться, считать, работать с файлами, читать фотографии, "
        "анализировать видео и создавать изображения.\n\n"
        "Команды: /image описание, /reset, /help."
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "FenoAI умеет:\n"
        "• отвечать на текстовые сообщения;\n"
        "• анализировать фотографии и текст на них;\n"
        "• анализировать видео по ключевым кадрам;\n"
        "• создавать изображения по описанию через /image;\n"
        "• считать и работать с файлами в workspace.\n\n"
        "Команды:\n"
        "/image описание — создать картинку\n"
        "/reset — очистить контекст\n"
        "/help — помощь"
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    history.pop(update.effective_chat.id, None)
    await update.message.reply_text("🧹 Контекст этого чата очищен.")


async def send_generated_image(update: Update, prompt: str):
    await update.message.chat.send_action(ChatAction.UPLOAD_PHOTO)
    status = await update.message.reply_text("🎨 Создаю изображение. Это может занять некоторое время…")
    try:
        data = await asyncio.to_thread(generate_image, prompt)
        await update.message.reply_photo(photo=BytesIO(data), caption=f"🎨 {prompt[:900]}")
        await status.delete()
    except Exception as exc:
        log.exception("Image generation failed")
        await status.edit_text(f"Не удалось создать изображение: {exc}")


async def image_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Доступ закрыт.")
        return
    prompt = " ".join(context.args).strip()
    if not prompt:
        await update.message.reply_text("Напиши описание после команды, например:\n/image футуристический город ночью, кинематографичный стиль")
        return
    await send_generated_image(update, prompt)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Доступ закрыт.")
        return
    photo = update.message.photo[-1]
    if photo.file_size and photo.file_size > MAX_UPLOAD_BYTES:
        await update.message.reply_text("Файл слишком большой. Отправь изображение размером до 18 МБ.")
        return
    await update.message.chat.send_action(ChatAction.TYPING)
    status = await update.message.reply_text("👀 Рассматриваю изображение…")
    try:
        tg_file = await context.bot.get_file(photo.file_id)
        buffer = BytesIO()
        await tg_file.download_to_memory(out=buffer)
        answer = await asyncio.to_thread(
            analyze_images, update.effective_chat.id,
            update.message.caption or "Опиши изображение и ответь на вопрос пользователя.",
            [buffer.getvalue()]
        )
        await status.delete()
        await update.message.reply_text(answer[:4000])
    except Exception as exc:
        log.exception("Photo analysis failed")
        await status.edit_text(f"Не удалось прочитать фотографию: {exc}")


async def on_document_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Доступ закрыт.")
        return
    document = update.message.document
    if document.file_size and document.file_size > MAX_UPLOAD_BYTES:
        await update.message.reply_text("Файл слишком большой. Отправь изображение размером до 18 МБ.")
        return
    await update.message.chat.send_action(ChatAction.TYPING)
    status = await update.message.reply_text("👀 Рассматриваю изображение…")
    try:
        tg_file = await context.bot.get_file(document.file_id)
        buffer = BytesIO()
        await tg_file.download_to_memory(out=buffer)
        answer = await asyncio.to_thread(
            analyze_images, update.effective_chat.id,
            update.message.caption or "Опиши изображение и ответь на вопрос пользователя.",
            [buffer.getvalue()]
        )
        await status.delete()
        await update.message.reply_text(answer[:4000])
    except Exception as exc:
        log.exception("Document image analysis failed")
        await status.edit_text(f"Не удалось прочитать изображение: {exc}")


async def on_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Доступ закрыт.")
        return
    message = update.message
    media = message.video or message.document
    if not media:
        return
    if media.file_size and media.file_size > MAX_UPLOAD_BYTES:
        await message.reply_text("Видео слишком большое. Отправь файл размером до 18 МБ.")
        return
    await message.chat.send_action(ChatAction.TYPING)
    status = await message.reply_text("🎬 Изучаю видео: извлекаю ключевые кадры…")
    try:
        tg_file = await context.bot.get_file(media.file_id)
        buffer = BytesIO()
        await tg_file.download_to_memory(out=buffer)
        frames = await asyncio.to_thread(extract_video_frames, buffer.getvalue())
        question = message.caption or "Опиши, что происходит в этом видео, по порядку. Укажи важные детали и действия."
        answer = await asyncio.to_thread(
            analyze_images, update.effective_chat.id,
            "Это ключевые кадры одного видео, показанные по порядку. "
            + question + " Не выдумывай события между кадрами.",
            frames
        )
        await status.delete()
        await message.reply_text("🎬 Анализ видео:\n\n" + answer[:3900])
    except Exception as exc:
        log.exception("Video analysis failed")
        await status.edit_text(f"Не удалось проанализировать видео: {exc}")


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Доступ закрыт. Добавьте свой Telegram ID в ALLOWED_USER_IDS в .env.")
        return
    user_text = update.message.text or ""
    if not user_text.strip():
        return

    # Natural-language image-generation shortcuts, as well as /image.
    lower = user_text.lower().strip()
    triggers = ("нарисуй ", "создай картинку ", "создай изображение ",
                "сгенерируй картинку ", "сгенерируй изображение ",
                "draw ", "generate an image ")
    for trigger in triggers:
        if lower.startswith(trigger):
            prompt = user_text[len(trigger):].strip()
            if not prompt:
                await update.message.reply_text("Напиши, какую картинку нужно создать.")
            else:
                await send_generated_image(update, prompt)
            return

    if client is None:
        await update.message.reply_text("Groq API не настроен. Добавь GROQ_API_KEY в .env.")
        return
    await update.message.chat.send_action(ChatAction.TYPING)
    try:
        answer = await asyncio.to_thread(agent_reply, update.effective_chat.id, user_text)
        for start_index in range(0, len(answer), 4000):
            await update.message.reply_text(answer[start_index:start_index + 4000])
    except Exception as exc:
        log.exception("Agent error")
        await update.message.reply_text(f"Ошибка агента: {exc}\nПроверь ключ Groq, модель и лимиты.")


def main():
    if not TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing in .env")
    if not GROQ_API_KEY:
        log.warning("GROQ_API_KEY is missing. Text and vision replies will not work.")

    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("image", image_command))
    app.add_handler(CommandHandler("draw", image_command))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(
        filters.VIDEO | filters.Document.IMAGE | filters.Document.VIDEO,
        on_video
    ))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))

    print("FenoAI multimodal is running. Stop with Ctrl+C.")
    app.run_polling()


if __name__ == "__main__":
    main()
