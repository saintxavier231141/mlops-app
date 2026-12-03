# mlops-app

Учебное асинхронное веб-приложение курса MLOps: FastAPI + PostgreSQL, тесты,
Docker, pre-commit, CI/CD с публикацией образа в GitHub Container Registry.

## Ручки

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/healthz` | Liveness: процесс жив. Внешние системы не трогает, отвечает мгновенно |
| GET | `/api/v1/version` | Имя, версия приложения и git-коммит, из которого собран образ |
| GET | `/api/v1/health` | End-to-end проверка: версия PostgreSQL и время её ответа. 200 — всё ок, 503 — компонент недоступен |

Swagger: http://localhost:8000/docs

## Структура

```
src/app/
  main.py            сборка FastAPI, lifespan (движок БД), middleware логов
  config.py          настройки из переменных окружения (APP_*)
  version.py         версия из метаданных пакета (источник — pyproject.toml)
  db.py              асинхронный движок SQLAlchemy + asyncpg
  health.py          параллельный опрос компонентов с таймаутом и замером времени
  logging_config.py  JSON-логи в stdout
  schemas.py         pydantic-схемы ответов
  api/routes.py      ручки
tests/               pytest + httpx, успешные и аварийные сценарии
```

## Локальный запуск

Нужны [uv](https://docs.astral.sh/uv/) и Docker.

```bash
uv sync                          # зависимости групп web + dev (по uv.lock)
uv run pre-commit install        # хуки перед каждым коммитом
cp .env.example .env             # задать пароль БД
docker compose up -d --build     # приложение + PostgreSQL
curl localhost:8000/api/v1/health
docker compose logs -f app       # JSON-логи
docker compose down              # остановить (данные БД останутся в volume)
```

Проверки как в CI:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest                    # с покрытием, порог 80%
```

## CI/CD

- **CI** (`.github/workflows/ci.yml`) — на каждый push и pull request: ruff (lint и format),
  все pre-commit хуки, тесты с покрытием (ниже 80% пайплайн падает), пробная сборка Docker-образа.
- **CD** (`.github/workflows/cd.yml`) — сначала прогоняет CI, и только если он зелёный:
  собирает образ, проверяет, что контейнер стартует и отдаёт ту же версию, что в `pyproject.toml`,
  и публикует его в `ghcr.io/<владелец>/<репозиторий>`.

| Событие | Теги образа |
|---|---|
| push в `main` | `main`, `sha-<коммит>` |
| git-тег `v0.2.0` | `0.2.0`, `0.2`, `latest`, `sha-<коммит>` |

Выпуск новой версии:

```bash
# 1. поменять version в pyproject.toml, например на 0.2.0
uv lock
git commit -am "release 0.2.0"
git tag v0.2.0
git push && git push --tags
```

## Версия приложения

Версия задаётся в одном месте — `pyproject.toml`. Приложение читает её из метаданных
установленного пакета (`importlib.metadata`), CD берёт её оттуда же для тега образа и
падает, если git-тег не совпадает с версией. Поэтому образ `0.2.0` гарантированно
отвечает `"version": "0.2.0"`. Коммит, из которого собран образ, передаётся через
`--build-arg GIT_SHA` и виден в поле `git_sha`.
