"""
Кастомные инструменты для Haystack-агента: внешние API (факты о собаках, картинка + описание через OpenAI Vision).
"""

import os
from typing import Optional

import requests
from haystack import component
from openai import OpenAI


DOG_FACTS_URL = "https://dog-api.kinduff.com/api/facts?number=1"
DOG_IMAGE_URL = "https://dog.ceo/api/breeds/image/random"


@component
class DogFactComponent:
    """Получение случайного факта о собаках с бесплатного API (dog-api.kinduff.com)."""

    @component.output_types(result=str)
    def run(self, query: Optional[str] = None) -> dict:
        query = (query or "").strip()
        try:
            r = requests.get(DOG_FACTS_URL, timeout=10)
            r.raise_for_status()
            data = r.json()
            facts = data.get("facts") or []
            if facts:
                return {"result": facts[0]}
            return {"result": "Не удалось получить факт о собаках."}
        except Exception as e:
            return {"result": f"Ошибка при запросе факта о собаках: {e}"}


@component
class DogImageDescribeComponent:
    """
    Получение случайной картинки собаки (dog.ceo), описание породы и краткая история через OpenAI Vision.
    Возвращает URL картинки и текст описания для агента и для отправки фото в Telegram.
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self._client: Optional[OpenAI] = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            base_url = os.getenv("OPENAI_BASE_URL")
            kwargs = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self._client = OpenAI(**kwargs)
        return self._client

    @component.output_types(result=str, image_url=str)
    def run(self, query: Optional[str] = None) -> dict:
        query = (query or "").strip()
        try:
            r = requests.get(DOG_IMAGE_URL, timeout=10)
            r.raise_for_status()
            data = r.json()
            image_url = (data.get("message") or "").strip()
            if not image_url:
                return {"result": "Не удалось получить ссылку на картинку собаки.", "image_url": ""}

            client = self._get_client()
            prompt = (
                "Опиши эту собаку на фото: укажи породу (или предположение), краткую предысторию породы "
                "и как она получилась. Ответ дай на русском языке, кратко и по делу."
            )
            resp = client.chat.completions.create(
                model=self.model,
                max_tokens=500,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            result = f"URL картинки: {image_url}\n\nОписание: {text}"
            return {"result": result, "image_url": image_url}
        except Exception as e:
            return {"result": f"Ошибка при получении/описании картинки: {e}", "image_url": ""}
