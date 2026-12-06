# Онлайн-школа: приём работ и анализ сдач

| Студент                | Группа | Дисциплина |
| ---------------------- | ------ | ---------- |
| Дударь Юрий Мохсенович | М8О-105СВ-26       | Python, магистратура, 1 семестр |

> Система принимает сдачи лабораторных, строго их валидирует, хранит как неизменяемые версии, прогоняет через заменяемые анализаторы и ищет похожие работы одного задания. Анализатор только фиксирует наблюдения; решение о нарушении принимает преподаватель.

Траектория: **AI и MLOps**. Один репозиторий на все четыре лабораторные: каждая следующая работа расширяет предыдущую.

---

## Оглавление

- [Лабораторные](#лабораторные)
- [Быстрый старт](#быстрый-старт)
- [ЛР 1 — Приём работ и расширяемые анализаторы](#лр-1--приём-работ-и-расширяемые-анализаторы)
- [ЛР 2 — Анализ сходства и оценка качества](#лр-2--анализ-сходства-и-оценка-качества)
- [ЛР 3 — Конкурентная обработка и состояние системы](#лр-3--конкурентная-обработка-и-состояние-системы)
- [ЛР 4 — Надёжность интеллектуального сервиса и релиз](#лр-4--надёжность-интеллектуального-сервиса-и-релиз)
- [Проверки качества](#проверки-качества)
- [Структура проекта](#структура-проекта)
- [Технологический стек](#технологический-стек)

---

## Лабораторные

| ЛР | Тема | Статус | Тег | Отчёт |
|---|---|---|---|---|
| 1 | Приём работ и расширяемые анализаторы | готово (основной + углублённый уровень) | `lab-1-stage-a`, `lab-1` | [reports/lab1.md](reports/lab1.md) |
| 2 | Анализ сходства и оценка качества | готово (основной + углублённый уровень) | `lab-2-stage-a`, `lab-2` | [reports/lab2.md](reports/lab2.md) |
| 3 | Конкурентная обработка и состояние системы | готово (основной + углублённый уровень) | `lab-3-stage-a`, `lab-3` | [reports/lab3.md](reports/lab3.md) |
| 4 | Надёжность интеллектуального сервиса и релиз | Основной + углублённый | `lab-4-stage-a`, `lab-4`, `release-1.0` | [reports/lab4.md](reports/lab4.md) |

---

## Быстрый старт

### Требования

- Python **≥ 3.12** (проверено на 3.12 и 3.14)
- Git

### Установка

Windows (PowerShell):

```powershell
git clone <repo-url>
cd lrPython
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

`-e` — editable-установка для разработки, `[dev]` добавляет pytest, mypy и ruff. После установки доступна команда `school-lab` (то же самое: `python -m school_lab.cli`).

Для эксперимента ЛР 2 и HTTP-сервиса ЛР 3 нужен extra `mlops`:

```powershell
python -m pip install -e ".[dev,mlops]"
```

> Если PowerShell не даёт активировать окружение: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Проверка, что всё работает

```powershell
python -m pytest
school-lab import data\submissions.jsonl
```

С extra `mlops` ожидается `291 passed`, без него тест записи эксперимента пропускается. Команда импорта возвращает JSON с 12 принятыми сдачами.

---

## ЛР 1 — Приём работ и расширяемые анализаторы

### Что делает

```
JSONL ──► JSONLSource ──► decode_json ──► parse_submission ──► SubmissionService ──► Repository
          (файл закрывается    (синтаксис)     (схема,             (accepted /
           при любом выходе)                   Pydantic strict)     duplicate / conflict)
                                                                         │
AnalysisReport ◄── validate_report ◄── analyzer.analyze ◄── AnalyzerRegistry ◄── AnalysisService
                   (хеши, config_hash,   (submission +         (выбор по имени,
                    границы evidence)     AnalysisContext)      без if/elif)
```

- **Сдача неизменяема.** Тот же `submission_id` и то же содержимое → `duplicate`; другое содержимое → `conflict`, оригинал не перезаписывается. Новая версия работы — новый `submission_id`.
- **Частичный успех импорта.** Ошибочная строка попадает в отчёт с номером строки и файлом, остальные обрабатываются.
- **Отчёт привязан к версиям:** `submission_hash` (SHA-256 канонического JSON), `analyzer_id`, `analyzer_version`, `config_hash`.

### Команды

**Импорт** одного или нескольких JSONL-файлов в общий in-memory репозиторий:

```powershell
school-lab import data\submissions.jsonl
school-lab import data\submissions.jsonl data\invalid_submissions.jsonl
school-lab import data\submissions.jsonl --manifest out\manifest.json
```

| Аргумент | Описание |
|---|---|
| `paths` | Один или несколько JSONL-файлов |
| `--manifest PATH` | Сохранить manifest корпуса: id, хеши, версия обработки |

**Анализ** — импорт и запуск анализаторов по принятым сдачам:

```powershell
school-lab analyze data\submissions.jsonl --assignments data\assignments.json --config configs\llm.toml
school-lab analyze data\submissions.jsonl --assignments data\assignments.json --config configs\ml.toml --analyzer length --analyzer template --submission sub-007
```

| Аргумент | Описание |
|---|---|
| `paths` | JSONL-файлы сдач |
| `--assignments` | JSON-справочник заданий (обязательный) |
| `--config` | TOML-конфигурация режима `llm` / `ml` (обязательный) |
| `--analyzer NAME` | Можно повторять; по умолчанию запускаются все |
| `--submission ID` | Можно повторять; по умолчанию все принятые сдачи |

Результат — один JSON в stdout, диагностика фатальных ошибок — в stderr.

| Код выхода | Значение |
|---|---|
| `0` | Без ошибок |
| `1` | Есть ошибки отдельных записей или отказы анализа; корректные записи обработаны |
| `2` | Работа невозможна: нет файла, неверная конфигурация, неизвестный анализатор |

### Данные

| Файл | Содержимое |
|---|---|
| `data/submissions.jsonl` | 12 корректных сдач (учебный корпус из лекции) |
| `data/invalid_submissions.jsonl` | 19 строк: дубликат, конфликт, битый JSON, пустая строка, повтор ключа, NaN, ошибки схемы |
| `data/assignments.json` | Задания: разрешённый шаблон кода и требования R1–R3 |

Контракт сдачи (`schema_version = 1`): непустые `submission_id`, `student_id`, `assignment_id`; `submitted_at` в ISO 8601 с часовым поясом; хотя бы одно из `text`/`code` непустое; `ai_declaration` с полями `used`, `tool`, `purpose`, `verified_by_student` (при `used=true` обязательны `tool` и `purpose`). Неизвестные поля и приведение типов запрещены.

| Код ошибки | Когда |
|---|---|
| `invalid_json` | Строка не разбирается: битый JSON, пустая строка, повтор ключа, NaN/Infinity |
| `schema_error` | JSON корректен, но нарушает контракт |
| `unsupported_version` | `schema_version` ≠ 1 |
| `conflict` | `submission_id` уже занят другим содержимым |

### Анализаторы

| Имя | Что делает | `kind` |
|---|---|---|
| `length` | Считает непустые строки text и code; evidence на каждую строку | `rubric_feedback` |
| `template` | Ищет точные блоки разрешённого шаблона; совпадение помечается как разрешённое | `similarity` |
| `declaration` | Проверяет заполненность AI-декларации при `used=true` | `rubric_feedback` |
| `requirements` | Локальный baseline: ищет подстроку каждого требования в коде | `rubric_feedback` |
| `model-stub` | Stub модели: вход готовится по режиму (LLM/ML), ответ проходит валидацию | `rubric_feedback` |

Во всех анализаторах `score = null`: обоснованной числовой метрики в ЛР 1 нет. Новый анализатор подключается одной строкой `registry.register(...)` в `src/school_lab/app.py`; `AnalysisService` при этом не меняется.

### AI-траектория

| Требование | Реализация |
|---|---|
| Корпус и manifest с id, хешами, версией обработки | `manifest.py`, `import --manifest` |
| Исходные text/code отделены от признаков | `preparation.py` строит payload, `Submission` frozen |
| `ai_declaration` не используется как метка | Не передаётся ни в prompt, ни в признаки |
| Режим ML или LLM | `configs/ml.toml` (`feature_schema_version`), `configs/llm.toml` (`prompt_template_version`) |
| Интерфейсы подготовки входа и feedback | `InputPreparer`, `FeedbackGenerator`, `ModelAdapter` |
| Baseline и stub с одним контрактом результата | `RequirementsBaseline`, `LocalModelStub` → `ModelFeedback` v1 |
| `config_hash` | SHA-256 от задания и конфигурации режима |

**Углублённый уровень:** одни и те же контрактные тесты для `requirements` и `model-stub` в обоих режимах; ответ модели проверяется до создания отчёта (схема, лишние поля, набор критериев, ссылки evidence); `schema_version = 2` и неполный ответ отклоняются.

### Конфигурация

```toml
# configs/llm.toml
mode = "llm"
prompt_template_version = "prompt-v1"

# configs/ml.toml
mode = "ml"
feature_schema_version = "features-v1"
```

Неизвестная версия шаблона или схемы признаков отклоняется при сборке приложения, до обработки первой сдачи (exit 2).

### Ограничения

- Хранилище in-memory: данные живут до конца процесса (SQLite — ЛР 3).
- Проверка `get` → `add` в репозитории не атомарна между потоками (ЛР 3).
- `template` и `requirements` ищут точные совпадения: другое форматирование или имя переменной не распознаётся (сходство — ЛР 2).
- Stub не оценивает решение и проверяет только программную связку; реальной модели нет.
- Плагины-анализаторы выполняются с правами процесса; проверяется результат, а не код плагина.
- Размер строки JSONL не ограничивается.

---

## ЛР 2 — Анализ сходства и оценка качества

### Что делает

```
JSONL ──► read_submissions ──► extract_features ──► SimilarityService ──► top-k / пара
          (validate, conflict)   (tokenize, шаблон     (индекс по заданиям,    (score, evidence,
          лениво, по строке)      отдельно, n-граммы)   token_jaccard /         шаблон отдельно,
                                                        tfidf_cosine)           review_required)

data/lab2 ──► проверка разбиения ──► порог на tune ──► метрики на eval ──► MLflow + reports/lab2_experiment.json
              (семейства не          (max F1)          (матрица ошибок,
               пересекаются)                            P/R/F1, CI, CV)
```

- **Признаки через `tokenize`.** Комментарии, отступы и переводы строк не учитываются; имена переменных заменяются на `ID`, строки — на `STR`; ключевые слова, встроенные имена и имена в строках `import` сохраняются.
- **Шаблон учитывается отдельно.** Строки разрешённого шаблона определяются по нормализованным токенам, исключаются из score и показываются в `template_evidence`.
- **Сравнение только внутри задания и между разными студентами.** Self-match запрещён, повторные версии одного студента выводятся отдельно (`own_versions`) и сигнала не получают.
- **Score — наблюдение, а не вердикт.** `review_required` означает только необходимость ручного разбора. Если сравнивать нечего (пустые признаки, только шаблон), `score = null` и `status = insufficient_data`; если код не токенизируется — `invalid_code`.

### Команды

**Top-k похожих сдач** того же задания:

```powershell
school-lab similarity data\lab2\eval.jsonl --assignments data\assignments.json --config configs\similarity.toml --submission sub-301 --top-k 3
school-lab similarity data\lab2\eval.jsonl --assignments data\assignments.json --config configs\similarity.toml --method tfidf_cosine --fit data\lab2\tune.jsonl
```

| Аргумент | Описание |
|---|---|
| `paths` | JSONL-файлы сдач, по которым строится индекс |
| `--assignments` | JSON-справочник заданий (шаблоны) |
| `--config` | TOML-конфигурация сходства |
| `--method` | `token_jaccard` (по умолчанию) или `tfidf_cosine` |
| `--fit PATH` | JSONL набора настройки для обучения TF-IDF; для `tfidf_cosine` обязателен |
| `--submission ID` | Можно повторять; по умолчанию все сдачи |
| `--top-k` | Размер выдачи, по умолчанию 5 |

Коды выхода те же, что в ЛР 1. Каждый результат пары содержит `score`, `status`, `evidence` (общие фрагменты в обеих сдачах), `template_evidence`, `config_hash` и объяснение.

**Эксперимент** (порог, метрики, классификатор, grouped CV, абляция):

```powershell
python scripts/experiment_lab2.py --out reports/lab2_experiment.json
python scripts/experiment_lab2.py --tracking-uri sqlite:///mlflow.db   # по умолчанию
python scripts/experiment_lab2.py --no-mlflow                          # только JSON
mlflow ui --backend-store-uri sqlite:///mlflow.db                      # просмотр runs
```

**Замеры** (100, 1000, 5000 записей, по 3 повтора):

```powershell
python scripts/bench_lab2.py --out reports/lab2_bench.json
```

### Данные

| Файл | Содержимое |
|---|---|
| `data/lab2/tune.jsonl` | Набор настройки: 21 сдача (12 учебных из лекции + 9 синтетических) |
| `data/lab2/eval.jsonl` | Набор оценки: 14 синтетических сдач |
| `data/lab2/provenance.json` | `corpus_version`, семейства с разбиением tune/eval, происхождение каждой сдачи: `assignment_id`, `family_id`, источник, вариант |
| `data/lab2/pairs.jsonl` | 168 размеченных пар: `derivation_relation`, `template_only` |

Семейство — исходное решение и все его производные; оно целиком лежит в одном наборе. Разметка хранится отдельно от сдач и в признаки не попадает. `derivation_relation` и `template_only` описывают происхождение учебного примера, а не вердикт о плагиате.

### Методы

| Метод | Как считается | Порог (`similarity-v2`) |
|---|---|---|
| `token_jaccard` | \|A ∩ B\| / \|A ∪ B\| по множествам токенных 3-грамм | 0.6218 |
| `tfidf_cosine` | Косинус TF-IDF векторов 3-грамм; fit только на наборе настройки | 0.732 |
| `logreg` (эксперимент) | Логистическая регрессия на признаках пары `pair-features-v1` | 0.5 (вероятность) |

### Конфигурация

```toml
# configs/similarity.toml
version = "similarity-v2"
ngram_size = 3
normalize_names = true

[thresholds]
token_jaccard = 0.6218
tfidf_cosine = 0.732
```

`config_hash` результата пары включает эту конфигурацию, шаблон задания и метод вместе с отпечатком корпуса fit. Изменение шаблона или порога даёт другой `config_hash`, и прежний результат к новой конфигурации не относится.

### AI-траектория

| Требование | Реализация |
|---|---|
| Token baseline | `TokenJaccard`: Jaccard по токенным 3-граммам |
| Второй метод TF-IDF + косинус | `TfidfCosine`: fit на `tune.jsonl`, оценочные сдачи только `transform` |
| ML: признаки пары | `pair_vector`: jaccard, cosine, containment, size_ratio, syntax_issue |
| Классификатор против порогового baseline | `ReviewClassifier` (логистическая регрессия) против порога на score |
| MLflow: параметры, метрики, артефакты разбиения | `log_to_mlflow`: run на метод + run grouped CV, `split.json`, `predictions.json`, `errors.json` |
| Невалидный выход модели | `validate_probabilities` до использования, код `invalid_model_output` |
| Воспроизводимость | Детерминированный результат при том же корпусе, конфигурации и seed; тест сверяет метрики в MLflow |

**Углублённый уровень:** grouped cross-validation по семействам (5 фолдов, пары между фолдами отбрасываются, TF-IDF и порог пересчитываются на обучающей части) и бутстреп-интервалы 95% для precision, recall и F1.

### Результаты на наборе оценки

| Метод | Precision | Recall | F1 | F1, 95% CI | F1 в grouped CV |
|---|---|---|---|---|---|
| token_jaccard | 0.75 | 0.60 | 0.67 | 0.33–0.89 | 0.54 ± 0.32 |
| tfidf_cosine | 0.75 | 0.90 | 0.82 | 0.58–0.96 | 0.92 ± 0.11 |
| logreg | 0.47 | 0.90 | 0.62 | 0.35–0.81 | 0.81 ± 0.21 |

57 пар, из них 10 производных; доля неопределённых результатов 33% (пары со сдачей «только шаблон» и с незакрытой скобкой). Корпус учебный и маленький: интервалы широкие, выводы о точности на реальных студентах из этих чисел не следуют. Разбор ошибок и замеры — в [reports/lab2.md](reports/lab2.md).

### Ограничения

- Нормализация имён скрывает переименование, но сближает независимые решения с одной идиомой: короткие задачи дают много общих n-грамм без всякого копирования.
- Перестановка операторов, вынос кода в функцию и замена конструкции (цикл ↔ включение) заметно снижают score.
- Шаблон распознаётся построчно: строка шаблона, разбитая на две, не распознаётся.
- TF-IDF не видит n-граммы, которых нет в словаре набора настройки; пара из таких сдач получает `insufficient_data`.
- Индекс признаков хранится целиком в памяти (около 6 КиБ на сдачу) и сравнивается полным перебором внутри задания.
- Корпус синтетический и маленький: 35 сдач, 168 пар.

---

## ЛР 3 — Конкурентная обработка и состояние системы

FastAPI принимает сдачу, сохраняет её в SQLite и по отдельному запросу ставит анализ в очередь. Студент получает доступ к своим сдачам, преподаватель — к сдачам назначенных ему заданий. Сервис запускает `requirements` (проверку требований) или `model-stub` (локальный модельный адаптер с числовыми признаками из `configs/ml.toml`). Оба возвращают отчёт ЛР 1. Учебный корпус для замеров взят из ЛР 2.

### Запуск

Из корня проекта в активированном окружении:

```powershell
python -m pip install -e ".[dev,mlops]"
python scripts/init_lab3.py
python -m uvicorn school_lab.api:create_app --factory --host 127.0.0.1 --port 8000
```

Инициализация однократно создаёт случайные учебные токены в `out/lab3-access.json`. База сервиса — `out/lab3.sqlite`, история MLflow — `out/mlflow.db`. Сервис работает с одним процессом Uvicorn. Параметры исполнителя лежат в `configs/lab3.toml`: 3 активных задания, до 20 ожидающих, 15 секунд на выполнение. Переполнение возвращает HTTP 429, сдача остаётся в базе.

### Первая сдача и отчёт

Во втором окне PowerShell из корня проекта:

```powershell
$base = 'http://127.0.0.1:8000'
$access = Get-Content -Raw -Encoding UTF8 out/lab3-access.json | ConvertFrom-Json
$token = ($access.PSObject.Properties | Where-Object { $_.Value.subject -eq 'student-001' }).Name
$headers = @{ Authorization = "Bearer $token"; 'Idempotency-Key' = [guid]::NewGuid().ToString() }
$record = Get-Content -Encoding UTF8 data/submissions.jsonl -TotalCount 1
Invoke-RestMethod "$base/submissions" -Method Post -Headers $headers -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($record))
$job = Invoke-RestMethod "$base/submissions/sub-001/analysis" -Method Post -Headers $headers -ContentType 'application/json' -Body '{"analyzer_id":"model-stub"}'
do {
    $state = Invoke-RestMethod "$base/jobs/$($job.job_id)" -Headers $headers
    if ($state.status -in 'pending','running') { Start-Sleep -Milliseconds 100 }
} while ($state.status -in 'pending','running')
$state | Select-Object status, attempt_no, error_code, cache_hit, mlflow_run
Invoke-RestMethod "$base/submissions/sub-001/reports" -Headers $headers | ConvertTo-Json -Depth 8
```

После перезапуска сервера последний запрос вернёт сохранённый отчёт. Повтор запроса анализа с прежним ключом вернёт тот же `job_id`. Для запуска `requirements` задайте новый ключ. Swagger UI доступен по адресу [localhost:8000/docs](http://127.0.0.1:8000/docs).

| Маршрут | Результат |
|---|---|
| `POST /submissions` | Приём, дубликат или конфликт содержимого |
| `POST /submissions/{id}/analysis` | 202 и попытка анализа. Заголовок `Idempotency-Key` обязателен, конфликт ключа даёт 409 |
| `GET /jobs/{id}` | Статус, версия анализатора, хеши, время, ссылка на MLflow |
| `POST /jobs/{id}/cancel` | Отмена в очереди или во время исполнения, возврат итогового состояния |
| `GET /submissions/{id}/jobs` | История попыток, включая ошибки и отмены |
| `GET /submissions/{id}/reports` | Сохранённые отчёты по сдаче |

**Углублённый уровень.** Кеш учитывает хеш сдачи, идентификатор и версию анализатора, конфигурацию и рубрику задания. Новый ключ при попадании в кеш создаёт попытку со ссылкой на исходный отчёт и его MLflow run. Пакетный замер сравнивает размеры пакета, wall time, throughput, задержки p50/p95 и число ошибок. Параметр `batch_size` задаёт размер группы в пакетном запуске. [Отчёт ЛР 3](reports/lab3.md) · [Результаты замеров](reports/lab3_bench.json)

---

## ЛР 4 — Надёжность интеллектуального сервиса и релиз

### Запуск релиза

Команды выполняются из корня проекта в PowerShell. Для чистой установки на Windows с Python 3.14 создайте окружение внутри проекта. Зависимости устанавливаются один раз, последующий запуск baseline и stub работает автономно.

```powershell
py -3.14 -m venv out/release-env
.\out\release-env\Scripts\python -m pip install -c requirements-lab4-win.txt -e ".[dev,mlops]"
.\out\release-env\Scripts\python scripts/init_lab3.py --out out/lab4/access.json
```

Запустите два процесса в отдельных терминалах из корня проекта. При использовании уже установленного окружения замените `out\release-env` на `.venv` во всех командах.

```powershell
# Терминал 1
.\out\release-env\Scripts\python -m uvicorn school_lab.api:create_release --factory --workers 1 --host 127.0.0.1 --port 8000
```

```powershell
# Терминал 2
.\out\release-env\Scripts\mlflow server --backend-store-uri sqlite:///out/lab4/mlflow.db --host 127.0.0.1 --port 5000
```

В третьем терминале выполните сценарий. Он создаёт учебные сдачи с декларацией, запускает оба анализатора, читает основания с правами преподавателя, сохраняет учебное решение и получает отчёт и публичный комментарий с правами студента. Код выхода 0 означает, что проверки сценария прошли. В интерфейсе MLflow на порту 5000 откройте эксперимент `lab4-service`.

```powershell
.\out\release-env\Scripts\python scripts/demo_lab4.py --repeats 3 --out out/lab4/demo.json
.\out\release-env\Scripts\python scripts/diagnose_lab4.py --db out/lab4/jobs.sqlite
.\out\release-env\Scripts\python scripts/canary_lab4.py --out out/lab4/canary.json
```

Для проверки без HTTP-порта остановите Uvicorn и добавьте к первой команде `--in-process`. Параметр `--transient-once` в этом режиме воспроизводит один временный отказ на задание. Для просмотра журнала добавьте к команде диагностики `--job <job_id>`. Скрипт диагностики предназначен для владельца локальной базы.

### Контракты и конфигурация

| Операция | Доступ и результат |
|---|---|
| `POST /reports/{id}/decisions` | Преподаватель назначенного задания передаёт `outcome`, внутреннее `rationale` и публичный `feedback`. Автор берётся из токена |
| `GET /reports/{id}/decisions` | Преподаватель читает полную историю решений |
| `GET /reports/{id}/feedback` | Студент читает публичные комментарии к своему отчёту, преподаватель — к отчёту назначенного задания |
| `GET /submissions/{id}/reports` | Проверенные отчёты, включая направление на ручной разбор при ошибке обработки |

В `configs/lab4.toml` заданы число попыток, бюджет вызовов на запуск, задержка повтора, ограничение входа и тайм-ауты. `SCHOOL_STATE` задаёт каталог состояния (по умолчанию `out/lab4`), `SCHOOL_CONFIG` — путь к TOML. Токены создаются локально. Для переноса состояния остановите процессы и скопируйте каталог состояния целиком, сохранив права доступа к нему.

Для внешней ML-модели укажите URL и версию артефакта в секции `[provider]`, затем передайте `{"analyzer_id":"model-http"}` при постановке задания. Провайдер получает JSON с идентификатором сдачи, идентификаторами критериев и признаками `features-v1`; ожидаются поля `artifact_version`, `feature_schema_version` и `feedback` формата `ModelFeedback` v1. При замене весов измените версию артефакта. По умолчанию используется локальный `model-stub` версии 1.0.

[Отчёт, сценарии отказов и ограничения](reports/lab4.md) · [Canary парного классификатора](reports/lab4_canary.json) · [Замеры HTTP](reports/lab4_http.json) · [HTTP с временным отказом](reports/lab4_http_retry.json)

---

## Проверки качества

```powershell
python -m pytest                 # 291 тест с extra mlops
python -m pytest -v -k contract  # только контрактные тесты
mypy                             # строгая проверка типов (src, tests, scripts)
ruff check .                     # линтер
ruff format --check .            # форматирование
```

Замеры и эксперимент (результаты — в `reports/`):

```powershell
python scripts/bench_lab1.py --out reports/lab1_bench.json
python scripts/bench_lab2.py --out reports/lab2_bench.json
python scripts/experiment_lab2.py --out reports/lab2_experiment.json
python scripts/bench_lab3.py --out reports/lab3_bench.json
```

Проверка установки в чистое окружение (без `-e`, вне каталога проекта):

```powershell
py -3.14 -m venv $env:TEMP\clean
& $env:TEMP\clean\Scripts\python.exe -m pip install .
cd $env:TEMP
& $env:TEMP\clean\Scripts\school-lab.exe import <путь-к-проекту>\data\submissions.jsonl
```

---

## Структура проекта

```
├── configs/                  # режимы анализа: llm.toml, ml.toml; сходство: similarity.toml
├── data/                     # учебный корпус, проблемные строки, задания
│   └── lab2/                 # корпус ЛР 2: tune/eval, происхождение, размеченные пары
├── reports/                  # отчёты по лабораторным и результаты замеров
├── scripts/                  # скрипты замеров и эксперимента
├── src/school_lab/
│   ├── errors.py             # SubmissionError, AnalysisFailure, ConfigError
│   ├── models.py             # Submission, Assignment, Evidence, Finding, AnalysisReport
│   ├── parsing.py            # строгий JSON, валидация сдачи, загрузка заданий
│   ├── hashing.py            # канонический JSON, SHA-256
│   ├── lines.py              # номера строк, поиск блоков шаблона
│   ├── repositories.py       # протоколы и in-memory хранилища
│   ├── sources.py            # JSONLSource, InMemorySource
│   ├── services.py           # приём, импорт, запуск анализа
│   ├── contracts.py          # Analyzer, AnalysisContext, реестр, validate_report
│   ├── analyzers.py          # length, template, declaration
│   ├── config.py             # LLMConfig / MLConfig
│   ├── preparation.py        # подготовка входа модели (prompt / features)
│   ├── feedback.py           # baseline требований, stub модели, проверка ответа
│   ├── manifest.py           # manifest корпуса
│   ├── features.py           # признаки кода через tokenize, строки шаблона
│   ├── pipeline.py           # ленивый конвейер read -> validate -> features
│   ├── similarity.py         # token_jaccard, tfidf_cosine, сравнение пар, top-k
│   ├── corpus.py             # происхождение, размеченные пары, проверка разбиения
│   ├── evaluation.py         # порог, матрица ошибок, бутстреп, фолды по семействам
│   ├── pair_model.py         # признаки пары и классификатор
│   ├── experiment.py         # эксперимент ЛР 2 и запись в MLflow
│   ├── jobs.py               # попытка анализа и лимиты
│   ├── executor.py           # очередь, выполнение, тайм-аут и отмена
│   ├── job_worker.py         # синхронный анализатор в дочернем процессе
│   ├── job_store.py          # транзакции, история и кеш SQLite
│   ├── api.py                # FastAPI, контроль доступа и ссылка на MLflow run
│   ├── app.py                # сборка зависимостей
│   └── cli.py                # команды import, analyze и similarity
├── tests/                    # unit, контрактные и интеграционные тесты
└── pyproject.toml
```

---

## Технологический стек

| Слой | Технологии |
|---|---|
| Язык | Python 3.12+ |
| Модели и валидация | Pydantic 2 (strict, frozen, extra=forbid) |
| Сходство и ML | tokenize, scikit-learn (TF-IDF, логистическая регрессия) |
| Эксперименты | MLflow (extra `mlops`) |
| Сервис анализа | FastAPI, Uvicorn, asyncio, sqlite3 |
| Тесты | pytest |
| Качество кода | mypy (strict), ruff |
| Сборка | setuptools, pyproject.toml, console script |
