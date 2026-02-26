"""
Haystack-агент: умный персональный помощник с инструментами (факты о собаках, картинка + описание).
Контекст диалога подставляется извне (context_memory) в системный промпт перед вызовом.
"""

import os
from typing import Optional

from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.tools import ComponentTool

from haystack_tools import DogFactComponent, DogImageDescribeComponent


SYSTEM_PROMPT = """Ты умный персональный помощник в Telegram. Общайся на русском языке.
Ты учитываешь контекст предыдущих сообщений пользователя и продолжаешь диалог как реальный помощник.
Используй инструменты по запросу: факт о собаках, случайная картинка собаки с описанием породы.
Отвечай кратко и по делу. Если пользователь просит факт о собаках — используй инструмент dog_fact.
Если просит картинку собаки или описание породы по фото — используй инструмент dog_image_describe."""


def _build_tools() -> list:
    dog_fact = ComponentTool(
        component=DogFactComponent(),
        name="dog_fact",
        description="Получить случайный интересный факт о собаках. Используй, когда пользователь просит факт о собаках.",
        outputs_to_string={"source": "result"},
    )
    dog_image = ComponentTool(
        component=DogImageDescribeComponent(model=os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")),
        name="dog_image_describe",
        description="Получить случайную картинку собаки и описание породы (название, краткая история). Используй по запросу картинки или описания породы.",
        outputs_to_string={"source": "result"},
        outputs_to_state={"image_url": {"source": "image_url"}},
    )
    return [dog_fact, dog_image]


def create_agent(
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Agent:
    model = model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    api_base_url = os.getenv("OPENAI_BASE_URL")

    generator_kwargs = {"model": model}
    if api_base_url:
        generator_kwargs["api_base_url"] = api_base_url

    agent = Agent(
        chat_generator=OpenAIChatGenerator(**generator_kwargs),
        system_prompt=system_prompt or SYSTEM_PROMPT,
        tools=_build_tools(),
        exit_conditions=["text"],
        max_agent_steps=10,
        state_schema={
            "image_url": {"type": str},
        },
    )
    return agent


def run_agent(
    agent: Agent,
    user_message: str,
    context_from_memory: str = "",
) -> dict:
    """
    Запуск агента. Если передан context_from_memory, он добавляется к запросу пользователя для учёта контекста.
    Возвращает dict с ключами: last_message (ChatMessage), messages, image_url (если инструмент вернул URL).
    """
    if context_from_memory:
        user_message = f"[Контекст из памяти диалога — учитывай при ответе:\n{context_from_memory}]\n\nВопрос пользователя: {user_message}"

    result = agent.run(messages=[ChatMessage.from_user(user_message)])

    out = {
        "last_message": result.get("last_message"),
        "messages": result.get("messages", []),
        "image_url": result.get("image_url") or "",
    }
    return out
