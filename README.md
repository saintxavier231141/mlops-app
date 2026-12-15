# Прогноз продаж на 28 дней

Сервис прогнозирует объём продаж одного товара в магазине. В ответе указаны прогноз в штуках, версия модели и идентификатор запуска MLflow.

```text
Файл → app.source ─┐
                   ├→ RabbitMQ → FastStream → PostgreSQL
POST /api/v1/tasks ┘      ↓          ↑             ↑
                         DLQ       MLflow    GET /api/v1/tasks/{id}
```

## Запуск

Требуются Docker Compose, Python 3.13 и uv. Создайте `.env` из `.env.example` и задайте `POSTGRES_PASSWORD`. Для [RabbitMQ](http://127.0.0.1:15672/#/queues) по умолчанию используются логин `forecast` и тот же пароль. Отдельный пароль задаётся в `RABBIT_PASSWORD` до первого запуска.

Реестр и артефакты [MLflow](http://127.0.0.1:5004) хранятся в `data/hw4`. Для использования реестра [ДЗ 3](https://github.com/saintxavier231141/mlops-app/tree/hw3) предварительно остановите прежний сервер и укажите `MLFLOW_DIR=./data` в `.env`.

```bash
docker compose build app
docker compose up -d --wait db rabbit mlflow
```

Если в реестре нет `walmart-demand@champion`, поместите файлы `sales_train_evaluation.csv`, `calendar.csv` и `sell_prices.csv` из [M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) в `data/raw` и обучите модель.

```bash
uv run --locked --group train python -m training.train --uri http://127.0.0.1:5004
```

Запустите API и воркер. Вторая команда отправляет две задачи из [examples/tasks.jsonl](examples/tasks.jsonl) и выводит их UUID.

```bash
docker compose up -d --wait app worker
docker compose run --rm -T --no-deps source
```

## Запрос прогноза

Отправьте запрос через [Swagger UI](http://127.0.0.1:8004/docs) или PowerShell.

```powershell
$api = 'http://127.0.0.1:8004/api/v1/tasks'
$body = Get-Content examples/tasks.jsonl -TotalCount 1
$task = Invoke-RestMethod $api -Method Post -ContentType application/json -Body $body
$task
Invoke-RestMethod "$api/$($task.id)"
```

`POST /api/v1/tasks` возвращает `202` и адрес результата в `Location`. Повторяйте `GET /api/v1/tasks/{id}`, пока статус равен `PENDING` или `RETRY`. При `DONE` прогноз доступен в `result.predicted_sales`. Статус `FAILED` означает, что попытки исчерпаны.

## Управление нагрузкой

При запуске воркер один раз загружает модель по `APP_MODEL_NAME` и `APP_MODEL_ALIAS`. После смены псевдонима требуется перезапуск воркера. Для экспериментов к расчёту добавляется асинхронная задержка `APP_INFERENCE_MS` (по умолчанию 250 мс).

Воркер выполняет `predict` в пуле потоков, чтобы не блокировать цикл событий. По умолчанию `APP_CONCURRENCY=2` задаёт размер пула, лимит семафора и `prefetch_count`. Меньшее значение prefetch оставляет поток без работы, большее удерживает задачи у занятого воркера. Для отдельной настройки служит `APP_PREFETCH`.

RabbitMQ ограничивает очередь 30 ожидающими сообщениями (`Ready`). Выданные воркерам сообщения учитываются отдельно (`Unacked`). При переполнении `x-overflow=reject-publish` возвращает издателю отрицательное подтверждение. Опрос Management API даёт лишь снимок очереди, а фиксированная частота требует перенастройки при масштабировании.

- **Файл (противодавление).** Источник читает следующую строку только после подтверждения публикации. При отказе он повторяет текущую строку с тем же UUID, удваивая паузу с 10 мс до предела в 250 мс. Так скорость чтения зависит от свободных мест в очереди. UUID определяется значением `--batch` и номером строки.
- **HTTP.** При переполнении API сразу возвращает `503` без записи `PENDING`. Это сброс нагрузки, поскольку решение о повторе принимает клиент. `Retry-After` равен задержке обработки в секундах с округлением вверх, минимум 1 с.

## Надёжность

Очереди объявлены с `durable=True`, сообщения публикуются с `persist=True`. `AckPolicy.MANUAL` позволяет подтвердить сообщение после фиксации результата в PostgreSQL или явно назначить повтор. При раннем подтверждении сбой до записи привёл бы к потере задачи. Первичный ключ UUID и условный `ON CONFLICT` предотвращают перезапись результата при повторной доставке.

После трёх ошибок данных или модели (`APP_ATTEMPTS`) RabbitMQ направляет сообщение в `forecasts.30.dlq`. При недоступности БД воркер возвращает задачу в очередь после паузы. При `SIGTERM` FastStream ожидает завершения активных задач до 60 с. Compose отводит на остановку 80 с.

## Нагрузочные испытания

Четыре серии по 200 строк, LightGBM версии 4, два потока на воркер, задержка 150 мс. Все 800 задач завершились со статусом `DONE`.

| Режим и данные | Пик Ready | Пик RSS источника / воркеров, МиБ | Последняя публикация, с | Весь файл, с | Среднее / p95 задачи, с |
|---|---:|---:|---:|---:|---:|
| [Без лимита и prefetch](experiments/unlimited.json) | 0 | 56,9 / 337,7 | 2,24 | 18,64 | 8,39 / 15,54 |
| [Только prefetch 2](experiments/prefetch.json) | 192 | 56,8 / 332,6 | 1,95 | 19,36 | 8,69 / 16,37 |
| [Лимит 30, prefetch 2](experiments/bounded.json) | 30 | 57,4 / 333,8 | 15,78 | 18,68 | 2,61 / 3,00 |
| [То же с двумя воркерами](experiments/double.json) | 30 | 57,5 / 668,3 | 8,95 | 10,42 | 1,42 / 1,68 |

![Глубина очереди, задержка, скорость и потребление памяти](experiments/load.png)

Интервал измерений составляет около 250 мс. Скорость рассчитана за четыре интервала. На графике публикаций шкала выше 30 задач/с логарифмическая. Время задачи измеряется от чтения строки до записи результата, среднее на графике накопительное. RSS указан без учёта брокера и БД.

Без ограничения prefetch воркер получил сообщения до замера, поэтому `Ready` оставался нулевым. При prefetch 2 очередь выросла до 192 задач. Лимит 30 снизил среднее время задачи с 8,69 до 2,61 с при сопоставимом времени обработки файла.

Скорость в установившемся режиме измерялась по замерам в диапазоне от 50 до 175 подтверждённых публикаций.

| Воркеры | Интервал, с | Источник, задач/с | Результаты, задач/с |
|---:|---:|---:|---:|
| 1 | 2,824–13,489 | 11,44 | 11,44 |
| 2 | 2,316–7,574 | 21,68 | 21,87 |

Второй воркер увеличил скорость публикации в 1,9 раза. Суммарный RSS воркеров удвоился, RSS источника остался ниже 58 МиБ.

[Проверка сбоев](experiments/checks.json) проводилась с лимитом в 2 сообщения и задержкой 1500 мс.

| Условие | Результат |
|---|---|
| Очередь заполнена | `503` за 7,1 мс, `Retry-After: 2` |
| `SIGTERM` под нагрузкой | `/healthz` вернул `active=2`, обе задачи завершены |
| `SIGKILL` и перезапуск | Новая задача завершена, прежний результат сохранён без перезаписи |
| Некорректное сообщение | Перенос в DLQ после третьей попытки |

Для повторения испытаний запустите PostgreSQL, RabbitMQ и MLflow. Сценарий использует отдельные очереди и обновляет файлы в `experiments`.

```bash
docker compose run --rm -T --no-deps bench
uv run --locked --group train python experiments/plot.py
```

## Ручная проверка

Запустите пакет из 600 строк в PowerShell. В RabbitMQ откройте `forecasts.30` и отслеживайте `Ready`, `Unacked` и скорость подтверждений.

```powershell
$rows = Get-Content examples/tasks.jsonl
($rows * 300) | Set-Content -Encoding ascii examples/load.jsonl
docker compose run --rm -T --no-deps source python -m app.source /input/load.jsonl --batch (New-Guid)
```

Во втором терминале проверьте занятость воркера и добавьте второй экземпляр.

```bash
docker compose exec worker python -c "import requests; print(requests.get('http://127.0.0.1:8000/healthz',timeout=2).json())"
docker compose up -d --no-deps --scale worker=2 worker
```

- **Перегрузка.** Выполните `docker compose stop worker`, дождитесь заполнения очереди и отправьте POST. Возобновите обработку командой `docker compose start worker`.
- **Повторная доставка.** Во время обработки выполните `docker compose kill -s SIGKILL worker`, затем `docker compose start worker`.
- **DLQ.** Через Publish message отправьте `{"invalid":true}` в основную очередь. Проверьте `forecasts.30.dlq` и `docker compose logs worker`.
- **Смена лимита.** После завершения пакета и обнуления `Ready` и `Unacked` задайте в `.env` значения `APP_QUEUE_LIMIT=10` и `APP_PREFETCH=1`. Команда `docker compose up -d --wait --scale worker=1 app worker` переключит сервисы на очередь `forecasts.10`.

## Тесты

Обработчик проверяется через `TestRabbitBroker`. Для теста переполнения Testcontainers запускает отдельный RabbitMQ в Docker.

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Для остановки сервисов с сохранением данных выполните `docker compose down`.
