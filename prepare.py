"""
Инкрементальное временное разбиение MovieLens 20M.
Сохраняет промежуточные результаты, поддерживает флаги пропуска этапов.

Использование:
  python src/prepare.py                  # полный запуск
  python src/prepare.py --from-parquet   # пропустить парсинг CSV
  python src/prepare.py --skip-split     # пропустить разбиение
  python src/prepare.py --skip-checks    # пропустить проверки
  python src/prepare.py --force          # пересчитать всё
"""
import os
import sys
import yaml
import json
import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--from-parquet', action='store_true',
                        help='Читать ratings из parquet вместо CSV')
    parser.add_argument('--skip-split', action='store_true',
                        help='Пропустить разбиение (использовать существующие parquet)')
    parser.add_argument('--skip-checks', action='store_true',
                        help='Пропустить проверки (использовать существующий split_checks.json)')
    parser.add_argument('--force', action='store_true',
                        help='Пересчитать всё с нуля')
    return parser.parse_args()

def main():
    args = parse_args()
    config = load_config()
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    results_dir = os.path.join(base_dir, 'results')
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    
    spark = SparkSession.builder \
        .appName("DZ7_Prepare") \
        .master("local[1]") \
        .config("spark.driver.memory", "1500m") \
        .config("spark.sql.shuffle.partitions", "2") \
        .config("spark.memory.fraction", "0.5") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    
    ratings_path_csv = os.path.join(base_dir, config['ratings_file'])
    ratings_path_parquet = os.path.join(data_dir, 'ratings.parquet')
    
    # ============================================================
    # ЭТАП 0: Чтение данных (с кэшированием в parquet)
    # ============================================================
    print("=" * 60)
    print("ЭТАП 0: Чтение данных")
    print("=" * 60)
    
    if args.from_parquet and os.path.exists(ratings_path_parquet) and not args.force:
        print(f"   Чтение из кэша: {ratings_path_parquet}")
        ratings = spark.read.parquet(ratings_path_parquet)
    else:
        print(f"   Чтение CSV: {ratings_path_csv}")
        ratings = spark.read.csv(ratings_path_csv, header=True, inferSchema=True)
        print("   Сохранение в parquet для будущих запусков...")
        ratings.write.parquet(ratings_path_parquet, mode='overwrite')
    
    total_rows = ratings.count()
    n_users = ratings.select("userId").distinct().count()
    n_movies = ratings.select("movieId").distinct().count()
    print(f"   Всего строк: {total_rows:,}")
    print(f"   Пользователей: {n_users:,}")
    print(f"   Фильмов: {n_movies:,}")
    
    # ============================================================
    # ЭТАП 1: Разбиение
    # ============================================================
    print("\n" + "=" * 60)
    print("ЭТАП 1: Персональное временное разбиение (70/15/15)")
    print("=" * 60)
    
    train_path = os.path.join(data_dir, 'train.parquet')
    val_path = os.path.join(data_dir, 'val.parquet')
    test_path = os.path.join(data_dir, 'test.parquet')
    
    if args.skip_split and all(os.path.exists(p) for p in [train_path, val_path, test_path]) and not args.force:
        print("   Пропускаем разбиение (файлы уже есть)")
        train = spark.read.parquet(train_path)
        val = spark.read.parquet(val_path)
        test = spark.read.parquet(test_path)
        n_train, n_val, n_test = train.count(), val.count(), test.count()
    else:
        print("   Выполняем разбиение...")
        
        # Сортировка внутри каждого пользователя по (timestamp, movieId)
        window_user = Window.partitionBy("userId").orderBy("timestamp", "movieId")
        
        rated = ratings.withColumn("row_num", F.row_number().over(window_user))
        user_counts = ratings.groupBy("userId").agg(F.count("*").alias("user_total"))
        rated = rated.join(user_counts, on="userId")
        
        # Границы
        rated = rated.withColumn(
            "train_boundary",
            F.when(F.col("user_total") == 1, 1).otherwise(F.floor(F.col("user_total") * 0.70).cast("int"))
        ).withColumn(
            "val_boundary",
            F.floor(F.col("user_total") * 0.85).cast("int")
        )
        rated = rated.withColumn(
            "val_boundary",
            F.when(F.col("val_boundary") <= F.col("train_boundary"), F.col("train_boundary") + 1)
             .otherwise(F.col("val_boundary"))
        )
        
        train = rated.filter(F.col("row_num") <= F.col("train_boundary")) \
            .select("userId", "movieId", "rating", "timestamp")
        val = rated.filter(
            (F.col("row_num") > F.col("train_boundary")) & 
            (F.col("row_num") <= F.col("val_boundary"))
        ).select("userId", "movieId", "rating", "timestamp")
        test = rated.filter(F.col("row_num") > F.col("val_boundary")) \
            .select("userId", "movieId", "rating", "timestamp")
        
        print("   Сохранение train...")
        train.write.parquet(train_path, mode='overwrite')
        n_train = train.count()
        print(f"   Train: {n_train:,}")
        
        print("   Сохранение val...")
        val.write.parquet(val_path, mode='overwrite')
        n_val = val.count()
        print(f"   Val: {n_val:,}")
        
        print("   Сохранение test...")
        test.write.parquet(test_path, mode='overwrite')
        n_test = test.count()
        print(f"   Test: {n_test:,}")
    
    print(f"\n   Итого: Train={n_train/total_rows*100:.1f}%, Val={n_val/total_rows*100:.1f}%, Test={n_test/total_rows*100:.1f}%")
    print(f"   Сумма: {n_train + n_val + n_test:,} / {total_rows:,}")
    
    # ============================================================
    # ЭТАП 2: Проверки
    # ============================================================
    print("\n" + "=" * 60)
    print("ЭТАП 2: Автоматические проверки")
    print("=" * 60)
    
    checks_path = os.path.join(results_dir, 'split_checks.json')
    
    if args.skip_checks and os.path.exists(checks_path) and not args.force:
        print("   Пропускаем проверки (результаты уже есть)")
        with open(checks_path) as f:
            checks = json.load(f)
        print(f"   Загружены результаты: {checks}")
    else:
        checks = {}
        
        # 2.1. Части не пересекаются
        print("   2.1. Проверка непересечения...")
        train_set = train.select("userId", "movieId", "timestamp")
        val_set = val.select("userId", "movieId", "timestamp")
        test_set = test.select("userId", "movieId", "timestamp")
        
        overlap_tv = train_set.intersect(val_set).count()
        overlap_tt = train_set.intersect(test_set).count()
        overlap_vt = val_set.intersect(test_set).count()
        
        checks['no_overlap'] = (overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0)
        checks['overlap_tv'] = overlap_tv
        checks['overlap_tt'] = overlap_tt
        checks['overlap_vt'] = overlap_vt
        print(f"   ✅ Пересечений: train∩val={overlap_tv}, train∩test={overlap_tt}, val∩test={overlap_vt}")
        
        # 2.2. Временной порядок внутри каждого пользователя
        print("   2.2. Проверка временного порядка внутри пользователей...")
        all_parts = (
            train.withColumn("part", F.lit("train"))
            .union(val.withColumn("part", F.lit("val")))
            .union(test.withColumn("part", F.lit("test")))
        )
        
        user_ts = all_parts.groupBy("userId", "part").agg(
            F.min("timestamp").alias("min_ts"),
            F.max("timestamp").alias("max_ts")
        )
        
        # Для каждого пользователя проверяем порядок
        # train_max <= val_min (если val существует)
        # val_max <= test_min (если test существует)
        train_ts = user_ts.filter(F.col("part") == "train").select("userId", F.col("max_ts").alias("train_max"))
        val_ts = user_ts.filter(F.col("part") == "val").select("userId", 
            F.col("min_ts").alias("val_min"), F.col("max_ts").alias("val_max"))
        test_ts = user_ts.filter(F.col("part") == "test").select("userId", F.col("min_ts").alias("test_min"))
        
        # Join train + val
        tv_check = train_ts.join(val_ts, on="userId", how="inner")
        tv_violations = tv_check.filter(F.col("train_max") > F.col("val_min")).count()
        
        # Join val + test
        vt_check = val_ts.join(test_ts, on="userId", how="inner")
        vt_violations = vt_check.filter(F.col("val_max") > F.col("test_min")).count()
        
        checks['time_order_ok'] = (tv_violations == 0 and vt_violations == 0)
        checks['train_val_violations'] = tv_violations
        checks['val_test_violations'] = vt_violations
        print(f"   ✅ Нарушений порядка: train→val={tv_violations}, val→test={vt_violations}")
        
        # 2.3. Число строк
        checks['row_count_ok'] = (n_train + n_val + n_test == total_rows)
        checks['total_rows'] = total_rows
        checks['sum_parts'] = n_train + n_val + n_test
        print(f"   ✅ Сумма строк: {n_train + n_val + n_test} == {total_rows}")
        
        # Сохраняем результаты проверок
        with open(checks_path, 'w') as f:
            json.dump(checks, f, indent=2)
        print(f"   Результаты сохранены: {checks_path}")
    
    # Финальные ассерты
    assert checks['no_overlap'], "❌ Части пересекаются!"
    assert checks['time_order_ok'], "❌ Нарушен временной порядок!"
    assert checks['row_count_ok'], "❌ Число строк не совпадает!"
    print("\n   ✅ ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    
    # ============================================================
    # ЭТАП 3: Холодный старт
    # ============================================================
    print("\n" + "=" * 60)
    print("ЭТАП 3: Анализ холодного старта")
    print("=" * 60)
    
    profile_path = os.path.join(results_dir, 'split_profile.json')
    
    if os.path.exists(profile_path) and not args.force:
        print("   Загрузка существующего профиля...")
        with open(profile_path) as f:
            profile = json.load(f)
    else:
        print("   Вычисление...")
        
        train_users = train.select("userId").distinct()
        val_users = val.select("userId").distinct()
        test_users = test.select("userId").distinct()
        train_movies = train.select("movieId").distinct()
        all_movies_df = ratings.select("movieId").distinct()
        
        all_users_df = ratings.select("userId").distinct()
        users_without_val = all_users_df.subtract(val_users).count()
        users_without_test = all_users_df.select("userId").distinct().subtract(test_users).count()
        users_cold_start = all_users_df.select("userId").distinct().subtract(train_users).count()
        movies_cold_start = all_movies_df.subtract(train_movies).count()
        
        profile = {
            "total_rows": int(total_rows),
            "n_train": int(n_train), "n_val": int(n_val), "n_test": int(n_test),
            "n_users": int(n_users), "n_movies": int(n_movies),
            "users_without_val": int(users_without_val),
            "users_without_test": int(users_without_test),
            "users_cold_start": int(users_cold_start),
            "movies_cold_start": int(movies_cold_start),
            "split_ratios": {
                "train": round(n_train / total_rows, 4),
                "val": round(n_val / total_rows, 4),
                "test": round(n_test / total_rows, 4)
            }
        }
        
        with open(profile_path, 'w') as f:
            json.dump(profile, f, indent=2)
    
    print(f"   Пользователей без val: {profile['users_without_val']:,} ({profile['users_without_val']/profile['n_users']*100:.2f}%)")
    print(f"   Пользователей без test: {profile['users_without_test']:,} ({profile['users_without_test']/profile['n_users']*100:.2f}%)")
    print(f"   Пользователей холодного старта: {profile['users_cold_start']:,} ({profile['users_cold_start']/profile['n_users']*100:.2f}%)")
    print(f"   Фильмов холодного старта: {profile['movies_cold_start']:,} ({profile['movies_cold_start']/profile['n_movies']*100:.2f}%)")
    
    print(f"\n✅ РАЗБИЕНИЕ ЗАВЕРШЕНО!")
    print(f"   Артефакты:")
    print(f"   - data/ratings.parquet (кэш сырых данных)")
    print(f"   - data/train.parquet, val.parquet, test.parquet")
    print(f"   - results/split_checks.json")
    print(f"   - results/split_profile.json")
    
    spark.stop()

if __name__ == '__main__':
    main()
