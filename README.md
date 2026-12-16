# Прогноз продаж на 28 дней

Сервис прогнозирует объём продаж одного товара в магазине. В ответе указаны прогноз в штуках, версия модели и идентификатор запуска MLflow.

```text
Файл → app.source ─┐
                   ├→ RabbitMQ → FastStream → PostgreSQL
POST /api/v1/tasks ┘      ↓          ↑             ↑
                         DLQ       MLflow    GET /api/v1/tasks/{id}
```

## Подготовка

Требуются Docker Compose, Python 3.13 и uv. Создайте `.env` из `.env.example` и задайте `POSTGRES_PASSWORD` и `GRAFANA_PASSWORD`. Для [RabbitMQ](http://127.0.0.1:15675/#/queues) по умолчанию используются логин `forecast` и пароль `POSTGRES_PASSWORD`. Отдельный пароль задаётся в `RABBIT_PASSWORD` до первого запуска.

Реестр и артефакты [MLflow](http://127.0.0.1:5005) хранятся в `data/hw5`. Для использования реестра [ДЗ 3](https://github.com/saintxavier231141/mlops-app/tree/hw3) предварительно остановите прежний сервер и укажите `MLFLOW_DIR=./data` в `.env`.

```bash
docker compose build app
docker compose up -d --wait db rabbit mlflow
```

Если в реестре нет `walmart-demand@champion`, поместите файлы `sales_train_evaluation.csv`, `calendar.csv` и `sell_prices.csv` из [M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) в `data/raw` и обучите модель.

```bash
uv run --locked --group train python -m training.train --uri http://127.0.0.1:5005
```

## Запуск

Обычный запуск — `docker compose up -d --wait`. API, воркер, PostgreSQL, RabbitMQ и MLflow работают независимо от мониторинга. Для пакетной обработки источник запускается отдельно. Профили подключают дополнительные сервисы.

| Профиль | Сервисы |
|---|---|
| `logs` | Vector и Loki |
| `traces` | OpenTelemetry Collector и Tempo |
| `metrics` | OpenTelemetry Collector и Prometheus |
| `observability` | Все компоненты и Grafana |

Полный стенд с [дашбордом «Конвейер»](http://127.0.0.1:3005/d/pipeline) и [Swagger](http://127.0.0.1:8005/docs)

```bash
docker compose --profile observability up -d --wait
docker compose --profile observability ps
```

В Grafana используется логин `admin`. Если `GRAFANA_PASSWORD` не задан, при первом запуске используется `POSTGRES_PASSWORD`. [Источники данных, панели и алерты](observability/grafana) загружаются из репозитория.

Для обычной остановки выполните `docker compose --profile observability down`. При проверке с нуля ключ `-v` удаляет тома проекта, включая результаты в PostgreSQL, очередь и телеметрию. Реестр MLflow остаётся на диске.

```bash
docker compose --profile observability down -v
docker compose --profile observability up -d --wait
```

## Проверка одной задачи

Пример для PowerShell

```powershell
$api = 'http://127.0.0.1:8005/api/v1/tasks'
$body = Get-Content examples/tasks.jsonl -TotalCount 1
$r = Invoke-WebRequest $api -Method Post -ContentType application/json -Body $body
$id = ($r.Content | ConvertFrom-Json).id
$id
$r.Headers['X-Trace-ID']
Invoke-RestMethod "$api/$id"
```

После `202` повторяйте GET до `DONE` или `FAILED`. Прогноз хранится в `result.predicted_sales`. Для выборочной проверки результатов из PostgreSQL

```bash
docker compose exec db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "select id,status,failures from forecast_tasks order by random() limit 5"'
```

В Grafana Explore выберите Loki и интервал 15 минут. В первом запросе замените `UUID` на идентификатор задачи.

```logql
{service=~"api|worker|source"} |= "UUID"
{service=~".+",level=~"ERROR|CRITICAL"}
{service="worker"} |~ "sent to DLQ|shutdown started|shutdown complete"
```

Раскройте запись и выберите **Trace**. В Tempo откройте спан `process`. Атрибут `queue.wait_ms` показывает время от отправки до начала обработки, включая передачу через брокер. Длительность `inference` включает задержку `APP_INFERENCE_MS` и расчёт прогноза. У спана есть переход к логам сервиса по `trace_id`. На графиках задержки доступны примеры запросов (exemplars).

## Нагрузочный сценарий

В первом терминале запустите 900 повторов [двух строк JSONL](examples/tasks.jsonl). Каждая строка получает отдельный UUID и трейс. Новый `--batch` нужен для каждого независимого прогона.

```powershell
docker compose run --rm -T --no-deps source python -m app.source /input/tasks.jsonl --repeat 900 --batch (New-Guid)
```

Во втором терминале наблюдайте за очередью и скоростью обработки. После срабатывания алерта добавьте второй воркер. Переменная «Воркер» позволяет выбрать экземпляр по идентификатору контейнера.

```bash
docker compose up -d --wait --no-deps --scale worker=2 worker
docker stats --no-stream
```

Для сравнения скоростей в Prometheus через Explore используются следующие запросы.

```promql
sum(rate(source_published_total[30s]))
sum(rate(worker_tasks_total{outcome="ok"}[30s]))
sum by (instance) (rate(worker_tasks_total{outcome="ok"}[30s]))
histogram_quantile(0.95, sum by (le) (rate(worker_inference_seconds_bucket[30s])))
```

### Результаты

На стенде использовалась модель LightGBM версии 4, задержка 250 мс, два потока и prefetch 2 на воркер. Лимит очереди — 30 сообщений. Все 1800 UUID пакета найдены в БД со статусом `DONE`.

| Воркеры | Публикация, задач/с | Обработка, задач/с | Ready в момент замера |
|---:|---:|---:|---:|
| 1 | 7,33 | 7,33 | 28 |
| 2 | 14,97 | 14,41 | 28 |

За 30-секундные интервалы скорость обработки выросла в 1,97 раза. Вклад двух воркеров составил 7,48 и 6,93 задачи/с. При заполнении очереди источник повторял публикацию с паузой от 10 до 250 мс. Максимум Ready составил 30. Небольшая разница скоростей в одном окне связана с изменением числа задач в очереди и дискретностью замеров.

### Проверка сбоев

| Действие | Наблюдаемый результат |
|---|---|
| Отправить POST при полной очереди | `503`, `Retry-After: 1`. Спаны запроса и публикации имеют статус ERROR. Запись PENDING не создаётся. |
| Выполнить `docker compose stop worker` под нагрузкой, затем `docker compose start worker` | При SIGTERM у каждого воркера было две активные задачи. В конце остановки у обоих осталось ноль. |
| Остановить Collector командой `docker compose --profile observability stop collector`, повторить POST и GET, затем запустить Collector через `start collector` | Получен прогноз 26,38. Во время сбоя часть телеметрии теряется. Обработка и сбор логов продолжаются. |

Для проверки DLQ после обработки пакета отправьте сообщение без обязательных полей.

```powershell
docker compose run --rm -T --no-deps source python -m app.source /input/tasks.jsonl --invalid --batch (New-Guid)
```

В одном трейсе видны три спана `process` с атрибутами `attempt` от 1 до 3, исключениями и событием `dead_letter` на последней попытке. В БД сохранена одна строка со статусом `FAILED` и тремя ошибками.

В [Alerting](http://127.0.0.1:3005/alerting/list) оба правила переходили в Firing. Проверка выполняется каждые 10 с. Заполнение выше 90% в течение минуты отделяет устойчивую нагрузку от короткого заполнения очереди. Для DLQ достаточно одного сообщения в течение 10 с, поскольку попытки обработки уже исчерпаны. Внешние уведомления для локального стенда отключены.

## Сбор данных

**Логи.** Стандартный `logging` формирует JSON в stdout для сервисов и библиотек. Уровень задаёт `LOG_LEVEL`. Идентификатор задачи передаётся в заголовке RabbitMQ и `correlation_id`, затем добавляется через `ContextVar`. Форматтер получает `trace_id` и `span_id` из текущего спана. Vector читает через Docker только контейнеры проекта. Loki индексирует ограниченный набор меток `service`, `level`, `env`. UUID и идентификаторы трейсов остаются в JSON, иначе каждый запрос создавал бы отдельный поток.

**Трейсы.** OpenTelemetry SDK передаёт W3C `traceparent` через RabbitMQ. В пул потоков контекст передаётся через `copy_context()`. Для HTTP цепочка имеет вид `POST → publish → process → inference / db.write`. У пакетного источника корневой спан — `source.row`, отказы и ожидание видны в `publish` и `source.wait`. Tempo позволяет открыть трейс из Loki в той же Grafana. Для стенда задан `OTEL_TRACES_SAMPLER=always_on`. Под постоянной нагрузкой для сохранения ошибок и медленных задач целесообразен tail sampling в Collector с выборкой части успешных запросов.

**Метрики.** SDK передаёт метрики по OTLP каждые 2 с и при завершении процесса. Это позволяет учитывать короткие пакеты, которые могут завершиться между опросами Prometheus. Collector ограничивает память до пакетной обработки, группирует данные и предоставляет метрики для опроса. Prometheus каждые 3 с читает их и `rabbit:15692/metrics/per-object`. Глубина очередей и Unacked поступают от RabbitMQ. RSS измеряется через psutil. Границы гистограммы прогноза масштабируются относительно `APP_INFERENCE_MS`, с дополнительными границами на 105%, 110% и 125% ожидаемой задержки.

Оценка числа рядов без системных метрик при двух воркерах и одной рабочей очереди с DLQ

| Компонент | Расчёт | Рядов |
|---|---|---:|
| API | 3 маршрута × 5 кодов × (1 счётчик + 12 бакетов + сумма и количество) + RSS и лимит | 227 |
| Воркеры | 2 × (3 исхода + 2 гистограммы по 14 рядов + активные задачи + повторы + RSS) | 68 |
| Источник | 3 счётчика + RSS | 4 |
| RabbitMQ | 2 очереди × 2 показателя | 4 |

Итого около 303 рядов при указанных сочетаниях. Если добавить `task_id` к счётчику результата, один пакет из 6000 уникальных задач создаст до 6000 рядов для успешных задач вместо двух.

**Ресурсы.** Срок хранения логов, метрик и трейсов — 48 часов. Адрес Collector задаётся в `OTEL_EXPORTER_OTLP_ENDPOINT`. Экспорт выполняется в фоне и пропускается, если имя Collector недоступно. Для полного отключения SDK установите `OTEL_SDK_DISABLED=true` до запуска.

Вывод `docker stats --no-stream` во время обработки пакета, МиБ

| Сервис | 1 воркер | 2 воркера | Лимит |
|---|---:|---:|---:|
| Grafana | 111,40 | 110,70 | 320 |
| Loki | 64,27 | 96,20 | 320 |
| Tempo | 58,76 | 103,80 | 320 |
| Prometheus | 34,76 | 35,61 | 192 |
| Collector | 56,43 | 69,39 | 192 |
| Vector | 20,74 | 21,63 | 96 |
| **Всего** | **346,36** | **437,33** | **1440** |

Значения отражают два замера под нагрузкой. Суммарный лимит относится только к сервисам наблюдаемости.

## Тесты

Интеграционные тесты запускают RabbitMQ и PostgreSQL через Testcontainers. Требуется работающий Docker.

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
```
