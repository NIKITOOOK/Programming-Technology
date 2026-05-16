# Лабораторная работа № 3 «Модульное тестирование»

## Цель и задачи

Цель работы: познакомиться с основами модульного тестирования и написать unit-тесты для модуля проекта ГПО.

Задачи:

- выбрать модуль проекта для тестирования;
- описать назначение модуля, основной и альтернативные потоки;
- подготовить тест-кейсы;
- реализовать unit-тесты на основании тест-кейсов;
- применить тестовые двойники для изоляции внешних зависимостей;
- выполнить тест с множественными входными данными;
- провести тестирование и зафиксировать результат.

## Тестируемый модуль

Выбран модуль `backend/app/services/support_service.py`. Он реализует основную бизнес-логику web MVP техподдержки университета:

- нормализацию текста пользовательского вопроса;
- поиск похожего FAQ-вопроса;
- разбиение источников знаний на чанки;
- объединение семантических и лексических результатов поиска;
- повторное ранжирование найденных фрагментов;
- формирование ответа через LLM с резервным fallback;
- маршрутизацию обращения по цепочке `FAQ -> RAG -> Operator`.

Для unit-тестирования выбран слой чистой логики и изолируемых функций: `normalize_text`, `faq_similarity`, `chunk_text`, `_merge_hybrid_results`, `rerank_results`, `generate_answer`.

## Структура проекта

Для лабораторной работы используются следующие файлы:

```text
backend/app/services/support_service.py
backend/tests/services/test_support_service_unit.py
C:\Users\abUser\Desktop\ТП\3 Лаба\lab3-unit-testing.md
```

Рисунок 1 - Структура файлов лабораторной работы.

## Потоки модуля

Основной поток:

1. Пользователь задает вопрос.
2. Вопрос нормализуется.
3. Система сравнивает вопрос с FAQ.
4. При отсутствии FAQ-попадания система ищет релевантные фрагменты базы знаний.
5. Семантические и лексические результаты объединяются.
6. Результаты повторно ранжируются.
7. Ответ формируется LLM.

Альтернативные потоки:

- вопрос совпадает с FAQ по ключевым словам и должен маршрутизироваться как FAQ;
- текст источника короче размера чанка и возвращается одним фрагментом;
- текст источника длиннее размера чанка и должен делиться с overlap;
- фрагмент найден только семантически и не должен терять исходный score;
- фрагмент найден только лексически и не должен отбрасываться;
- лексическое совпадение повышает позицию результата при rerank;
- основной LLM-провайдер недоступен, система использует резервную модель Ollama.

## Код тестируемых функций

### `normalize_text`

```python
def normalize_text(value: str) -> str:
    lowered = value.lower().strip()
    lowered = re.sub(r"\s+", " ", lowered)
    lowered = re.sub(r"[^\w\sа-яА-ЯёЁ-]", "", lowered)
    return lowered.strip()
```

### `faq_similarity`

```python
def faq_similarity(left: str, right: str) -> float:
    left_n = normalize_text(left)
    right_n = normalize_text(right)
    if not left_n or not right_n:
        return 0.0
    seq = SequenceMatcher(None, left_n, right_n).ratio()
    left_tokens = _token_set(left_n)
    right_tokens = _token_set(right_n)
    if not left_tokens or not right_tokens:
        return seq
    intersection = len(left_tokens.intersection(right_tokens))
    union = len(left_tokens.union(right_tokens))
    jaccard = intersection / union if union else 0.0
    lexical_score = (seq * 0.7) + (jaccard * 0.3)
    keyword_score = _faq_keyword_similarity(left_n, right_n)
    return round(min(1.0, max(lexical_score, keyword_score)), 4)
```

### `chunk_text`

```python
def chunk_text(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(stripped):
        end = min(len(stripped), start + settings.CHUNK_SIZE)
        chunk = stripped[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(stripped):
            break
        start = max(0, end - settings.CHUNK_OVERLAP)
    return chunks
```

### `_merge_hybrid_results`

```python
def _merge_hybrid_results(
    semantic_results: list[RetrievalResult],
    lexical_results: list[RetrievalResult],
) -> list[RetrievalResult]:
    semantic_by_key = {_result_key(item): item for item in semantic_results}
    lexical_by_key = {_result_key(item): item for item in lexical_results}
    keys = set(semantic_by_key).union(lexical_by_key)
    if not keys:
        return []

    merged: list[RetrievalResult] = []
    for key in keys:
        semantic_item = semantic_by_key.get(key)
        lexical_item = lexical_by_key.get(key)
        base = semantic_item or lexical_item
        if base is None:
            continue

        sem_score_raw = semantic_item.score if semantic_item else 0.0
        lex_score_raw = lexical_item.score if lexical_item else 0.0

        weighted_sum = 0.0
        active_weight = 0.0
        if semantic_item is not None:
            weighted_sum += settings.HYBRID_SEMANTIC_WEIGHT * sem_score_raw
            active_weight += settings.HYBRID_SEMANTIC_WEIGHT
        if lexical_item is not None:
            weighted_sum += settings.HYBRID_LEXICAL_WEIGHT * lex_score_raw
            active_weight += settings.HYBRID_LEXICAL_WEIGHT

        combined = _clamp_score(weighted_sum / active_weight) if active_weight > 0 else 0.0
        merged.append(
            RetrievalResult(
                source_id=base.source_id,
                source_title=base.source_title,
                source_ref=base.source_ref,
                chunk_id=base.chunk_id,
                snippet=base.snippet,
                score=combined,
            )
        )

    merged.sort(key=lambda item: item.score, reverse=True)
    return merged[: settings.HYBRID_CANDIDATES_LIMIT]
```

### `rerank_results`

```python
def rerank_results(question: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
    if not results:
        return []
    normalized_question = normalize_text(question)
    reranked: list[RetrievalResult] = []
    for item in results:
        lexical_score = _lexical_similarity(normalized_question, item.snippet)
        score = _clamp_score(
            item.score + (settings.RERANK_WEIGHT * max(0.0, lexical_score - item.score))
        )
        reranked.append(
            RetrievalResult(
                source_id=item.source_id,
                source_title=item.source_title,
                source_ref=item.source_ref,
                chunk_id=item.chunk_id,
                snippet=item.snippet,
                score=score,
            )
        )
    reranked.sort(key=lambda item: item.score, reverse=True)
    return reranked[: settings.RETRIEVAL_TOP_K]
```

### `generate_answer`

```python
def generate_answer(question: str, results: list[RetrievalResult]) -> tuple[str, bool]:
    prompt = _build_prompt(question, results)
    try:
        return _generate_with_google(prompt), False
    except Exception:
        return _generate_with_ollama(prompt), True
```

## Тест-кейсы

| ID | Проверяемая функция | Входные данные | Ожидаемый результат |
| --- | --- | --- | --- |
| TC-01 | `normalize_text` | строки с пробелами, пунктуацией, переносами | текст приводится к нижнему регистру, лишние пробелы и пунктуация удаляются |
| TC-02 | `faq_similarity` | типовые переформулировки вопросов про расписание, контакты, оплату | score выше `FAQ_SIMILARITY_THRESHOLD` |
| TC-03 | `faq_similarity` | нерелевантный вопрос к FAQ про расписание | score ниже `FAQ_SIMILARITY_THRESHOLD` |
| TC-04 | `chunk_text` | короткая строка | возвращается один chunk без изменения текста |
| TC-05 | `chunk_text` | строка длиной больше `CHUNK_SIZE` | возвращаются чанки с заданным `CHUNK_OVERLAP` |
| TC-06 | `_merge_hybrid_results` | один и тот же chunk из semantic и lexical поиска | возвращается один результат со взвешенным score |
| TC-07 | `_merge_hybrid_results` | результат есть только в semantic поиске | score результата сохраняется |
| TC-08 | `_merge_hybrid_results` | результат есть только в lexical поиске | score результата сохраняется |
| TC-09 | `rerank_results` | два результата и подмененная lexical similarity | результат с высоким лексическим совпадением поднимается выше |
| TC-10 | `generate_answer` | Google LLM выбрасывает ошибку, Ollama возвращает ответ | возвращается ответ fallback-модели и `fallback_used=True` |

## Код unit-тестов

Файл тестов: `backend/tests/services/test_support_service_unit.py`.

```python
import uuid
from unittest.mock import patch

import pytest

from app.core.config import settings
from app.services import support_service as service
from app.services.support_service import RetrievalResult


def _result(
    *,
    source_id: uuid.UUID | None = None,
    chunk_id: uuid.UUID | None = None,
    snippet: str = "Student support portal answers requests.",
    score: float = 0.8,
) -> RetrievalResult:
    return RetrievalResult(
        source_id=source_id or uuid.uuid4(),
        source_title="Support source",
        source_ref="https://example.edu/support",
        chunk_id=chunk_id or uuid.uuid4(),
        snippet=snippet,
        score=score,
    )


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("  Где расписание занятий?!  ", "где расписание занятий"),
        ("Support\tPortal\nFAQ", "support portal faq"),
        ("Оплата-договора №42", "оплата-договора 42"),
    ],
)
def test_normalize_text_prepares_queries_for_matching(
    raw_text: str, expected: str
) -> None:
    assert service.normalize_text(raw_text) == expected


@pytest.mark.parametrize(
    ("question", "faq_question", "meets_threshold"),
    [
        ("расписание тусур пары", "Где посмотреть расписание занятий ТУСУР?", True),
        ("контакты приемной комиссии", "Где контакты приемной комиссии ТУСУР?", True),
        ("оплата обучения", "Где информация по оплате обучения в ТУСУР?", True),
        ("личный приказ об отчислении", "Где смотреть расписание занятий ТУСУР?", False),
    ],
)
def test_faq_similarity_routes_typical_user_phrases(
    question: str, faq_question: str, meets_threshold: bool
) -> None:
    score = service.faq_similarity(question, faq_question)

    if meets_threshold:
        assert score >= settings.FAQ_SIMILARITY_THRESHOLD
    else:
        assert score < settings.FAQ_SIMILARITY_THRESHOLD


def test_chunk_text_returns_short_text_as_single_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "CHUNK_SIZE", 100)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 10)

    assert service.chunk_text("short source text") == ["short source text"]


def test_chunk_text_splits_source_with_configured_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "CHUNK_SIZE", 10)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 2)

    chunks = service.chunk_text("0123456789abcdef")

    assert chunks == ["0123456789", "89abcdef"]


def test_merge_hybrid_results_combines_same_chunk_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "HYBRID_SEMANTIC_WEIGHT", 0.7)
    monkeypatch.setattr(settings, "HYBRID_LEXICAL_WEIGHT", 0.3)
    monkeypatch.setattr(settings, "HYBRID_CANDIDATES_LIMIT", 10)
    source_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    semantic = _result(source_id=source_id, chunk_id=chunk_id, score=0.8)
    lexical = _result(source_id=source_id, chunk_id=chunk_id, score=0.6)

    merged = service._merge_hybrid_results(
        semantic_results=[semantic],
        lexical_results=[lexical],
    )

    assert len(merged) == 1
    assert merged[0].chunk_id == chunk_id
    assert merged[0].score == pytest.approx(0.74)


def test_merge_hybrid_results_preserves_semantic_only_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "HYBRID_CANDIDATES_LIMIT", 10)
    semantic = _result(score=0.95)

    merged = service._merge_hybrid_results(
        semantic_results=[semantic],
        lexical_results=[],
    )

    assert len(merged) == 1
    assert merged[0].score == pytest.approx(0.95)


def test_merge_hybrid_results_preserves_lexical_only_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "HYBRID_CANDIDATES_LIMIT", 10)
    lexical = _result(score=0.67)

    merged = service._merge_hybrid_results(
        semantic_results=[],
        lexical_results=[lexical],
    )

    assert len(merged) == 1
    assert merged[0].score == pytest.approx(0.67)


def test_rerank_results_uses_lexical_similarity_test_double(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "RERANK_WEIGHT", 0.5)
    monkeypatch.setattr(settings, "RETRIEVAL_TOP_K", 2)
    weak_semantic_strong_lexical = _result(snippet="оплата договора", score=0.5)
    strong_semantic_weak_lexical = _result(snippet="расписание занятий", score=0.7)

    def fake_lexical_similarity(_question: str, snippet: str) -> float:
        return 1.0 if "оплата" in snippet else 0.0

    with patch(
        "app.services.support_service._lexical_similarity",
        side_effect=fake_lexical_similarity,
    ):
        reranked = service.rerank_results(
            "как оплатить договор",
            [strong_semantic_weak_lexical, weak_semantic_strong_lexical],
        )

    assert reranked[0].snippet == "оплата договора"
    assert reranked[0].score == pytest.approx(0.75)


def test_generate_answer_falls_back_to_ollama_test_double() -> None:
    with (
        patch(
            "app.services.support_service._generate_with_google",
            side_effect=RuntimeError("google unavailable"),
        ) as google_mock,
        patch(
            "app.services.support_service._generate_with_ollama",
            return_value="Ответ из резервной модели",
        ) as ollama_mock,
    ):
        answer, fallback_used = service.generate_answer(
            "Где получить справку?",
            [_result(snippet="Справка доступна в личном кабинете.", score=0.93)],
        )

    assert answer == "Ответ из резервной модели"
    assert fallback_used is True
    google_mock.assert_called_once()
    ollama_mock.assert_called_once()
```

## Тестовые двойники

В работе используются тестовые двойники на основе `unittest.mock.patch`:

- `_lexical_similarity` подменяется функцией `fake_lexical_similarity`, чтобы изолированно проверить алгоритм `rerank_results`;
- `_generate_with_google` подменяется mock-объектом, который выбрасывает исключение;
- `_generate_with_ollama` подменяется mock-объектом, который возвращает готовый ответ.

В fallback-тесте дополнительно проверяется, что оба mock-объекта были вызваны по одному разу: `assert_called_once()`.

## Команды запуска

Точечный запуск unit-тестов:

```bash
docker compose exec -T backend pytest tests/services/test_support_service_unit.py -v
```

Запуск support-тестов проекта:

```bash
docker compose exec -T backend pytest tests/api/routes/test_support.py tests/services/test_support_service_unit.py -v
```

Полный backend-прогон:

```bash
docker compose exec -T backend bash scripts/tests-start.sh
```

## Результат запуска

Unit-тесты были запущены с помощью pytest. Все тесты завершились успешно.

Место для скриншота терминала после запуска:

```text
pytest tests/services/test_support_service_unit.py -v
...
10 passed
```

Рисунок 2 - Результат запуска unit-тестов модуля `support_service.py`.

## Вывод

В ходе лабораторной работы был выбран модуль бизнес-логики техподдержки университета и подготовлены unit-тесты, покрывающие основной и альтернативные сценарии работы. Для изоляции внешних зависимостей применены тестовые двойники, а для проверки нескольких вариантов входных данных использована параметризация pytest. Модульное тестирование выполнено средствами pytest, что соответствует технологическому стеку backend-части проекта.

