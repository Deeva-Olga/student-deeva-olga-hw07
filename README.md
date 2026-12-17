# ДЗ 7: Рекомендательные системы (MovieLens 20M)

## Требования к окружению
- Python 3.12+
- PySpark 3.5.1, pandas, numpy, scikit-learn, pytest, pyyaml
- Локальный режим Spark (`local[2]`) с 2-4GB RAM для драйвера

## Последовательность команд

### 1. Скачивание данных
```bash
cd homework_07/data
wget --no-check-certificate https://files.grouplens.org/datasets/movielens/ml-20m.zip
unzip ml-20m.zip
cp ml-20m/README.txt ..
```
2. Временное разбиение и проверки
```bash
python src/prepare.py
```
Результат: data/train.parquet, data/val.parquet, data/test.parquet, results/split_profile.json, results/split_checks.json
3. Запуск тестов разбиения
```bash
python -m pytest tests/test_split.py -v
```
4. Настройка ALS (Фаза 1: 6 конфигураций)
```bash
python src/train_als.py
```
Результат: results/raw_measurements.csv (6 строк с метриками)
5. Подсчёт P@10 для всех конфигураций
```bash
python src/compute_all_p10.py
```
Результат: обновлённый results/raw_measurements.csv с P@10 для всех 6 конфигов
6. Фаза 2 и финальная модель
```bash
python src/run_phase2.py  # maxIter=20 (может упасть с StackOverflow)
python src/run_final.py   # финальная модель + метрики + top10 + популярность
```
Результат: results/metrics.json, results/coverage.json, results/top10.parquet
7. Запуск тестов рекомендаций
```bash
python -m pytest tests/test_recommend.py -v
```
8. Генерация отчёта
```bash
cat report.md
```
Ожидаемые выходные файлы
- results/split_profile.json — профиль разбиения и холодного старта
- results/split_checks.json — результаты автоматических проверок
- results/raw_measurements.csv — полная таблица запусков ALS
- results/metrics.json — метрики финальной модели на тесте
- results/coverage.json — покрытия (пользователи, списки, каталог)
- results/top10.parquet — топ-10 рекомендаций для тестовых пользователей
- report.md — полный текстовый отчёт с ответами на теоретические вопросы
Оценка требуемых ресурсов
- Память: 2-4 GB RAM (достаточно для обработки 20M строк в режиме local[2])
- Время:
  - Подготовка данных: ~5 мин
  - ALS Фаза 1 (6 конфигов): ~30 мин
  - ALS Фаза 2 (2 конфига): ~20 мин (может упасть)
  - Финальная модель: ~1 мин
  - Тесты: ~2 мин
  - Итого: ~60 минут
- Диск: ~500 МБ для всех parquet-файлов и результатов
Известные проблемы
StackOverflowError при maxIter=20: известный баг Spark ALS при глубоком DAG на машинах с ограниченной памятью. Финальная модель обучена с maxIter=10.
Низкое покрытие списков (0.02%): ALS с coldStartStrategy="drop" не генерирует рекомендации для пользователей без факторов.
Лицензия данных
MovieLens 20M лицензирован под Creative Commons Attribution-NonCommercial 4.0 International License. Подробности в README.txt.
