# JSON vs Parquet Performance

Небольшой локальный бенчмарк на PySpark для сравнения `JSON` и `Parquet` по времени чтения и агрегации.

## Запуск

1. Сгенерировать данные и выполнить бенчмарк:

```bash
python benchmark.py --rows 1000000 --attrs 20 --runs 3 --clean
```

2. Повторный прогон без генерации данных:

```bash
python benchmark.py --skip-generate --runs 3
```

## Где смотреть результат

- В терминале: блок `=== Benchmark Results ===` после выполнения скрипта.
- В терминале и логе также пишется блок `=== Run Context ===`:
  - точная команда запуска;
  - все параметры, с которыми запускался бенчмарк.
- В логе: `benchmark_logs/history.log` (если запускать через `tee`):

```bash
mkdir -p benchmark_logs && python benchmark.py --skip-generate --runs 3 | tee -a benchmark_logs/history.log
```

## Основные параметры

- `--rows` - сколько строк генерировать.
- `--attrs` - сколько доп. колонок `attr_1..attr_N`.
- `--runs` - сколько измеряемых прогонов делать на формат.
- `--skip-generate` - не пересоздавать данные, только запускать бенч.
- `--clean` - удалить старые данные перед новой генерацией.
- `--partitions` - число партиций для генерации/shuffle.
- `--write-partitions` - число выходных партиций при записи JSON/Parquet.
- `--local-cores` - сколько CPU отдать Spark (`local[N]`).
- `--driver-memory` - память драйвера Spark (например `2g`, `4g`).
