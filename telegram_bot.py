"""
Телеграм-бот: умный персональный помощник на базе Haystack-агента.
Память диалога — Pinecone (интеграция Haystack), контекст по косинусному сходству.
Инструменты: факт о собаках, картинка собаки с описанием породы через OpenAI Vision.
"""

import logging
import os
from typing import Any

import telebot
from dotenv import load_dotenv

from context_memory import ContextMemory
from haystack_agent import create_agent, run_agent

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not BOT_TOKEN:
    raise ValueError("Задайте TELEGRAM_BOT_TOKEN в .env")

bot = telebot.TeleBot(BOT_TOKEN)
memory = ContextMemory(top_k=8)
agent = create_agent()


@bot.message_handler(commands=["start"])
def cmd_start(message: telebot.types.Message) -> None:
    bot.reply_to(
        message,
        "Привет! Я умный персональный помощник с памятью диалога. "
        "Можешь спросить что угодно; могу подсказать факт о собаках или показать картинку собаки с описанием породы. "
        "Пиши — буду учитывать контекст и продолжать разговор.",
    )


@bot.message_handler(func=lambda m: True, content_types=["text"])
def on_text(message: telebot.types.Message) -> None:
    user_text = (message.text or "").strip()
    if not user_text:
        return

    chat_id = message.chat.id

    context = memory.get_context(chat_id, user_text)
    try:
        result = run_agent(agent, user_text, context_from_memory=context)
    except Exception as e:
        logger.exception("Ошибка агента")
        bot.reply_to(message, f"Ошибка при формировании ответа: {e}")
        return

    last = result.get("last_message")
    reply_text = (getattr(last, "content", None) or getattr(last, "text", None) if last else "") or "Не удалось сформировать ответ."

    image_url = result.get("image_url") or ""
    if image_url:
        try:
            bot.send_photo(chat_id, image_url, caption=reply_text)
        except Exception:
            bot.reply_to(message, f"{reply_text}\n\nСсылка на картинку: {image_url}")
    else:
        bot.reply_to(message, reply_text)

    memory.add_turn(chat_id, "user", user_text)
    memory.add_turn(chat_id, "assistant", reply_text)


def main() -> None:
    agent.warm_up()
    logger.info("Бот запущен (Haystack Agent + Pinecone память)")
    bot.infinity_polling(timeout=60, long_polling_timeout=60)


if __name__ == "__main__":
    main()
