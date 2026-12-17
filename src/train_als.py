"""
Простая версия ALS: RMSE на всех конфигах, P@10 только для лучшей.
"""
import os, time, yaml, pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

def main():
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    results_dir = os.path.join(base_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    spark = SparkSession.builder \
        .appName("DZ7_ALS_Simple") \
        .master("local[2]") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.shuffle.partitions", "4") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    
    print("1. Чтение данных...")
    train_full = spark.read.parquet(os.path.join(base_dir, 'data', 'train.parquet'))
    val_full = spark.read.parquet(os.path.join(base_dir, 'data', 'val.parquet'))
    
    # Сэмплы для быстрого подбора
    train_df = train_full.sample(False, 0.3, seed=42)
    val_df = val_full.sample(False, 0.1, seed=42)  # ← ВАЖНО: только 10% val!
    
    print(f"   Train sample: {train_df.count():,}")
    print(f"   Val sample: {val_df.count():,}")
    
    n_users = train_df.select("userId").distinct().count()
    n_movies = train_df.select("movieId").distinct().count()
    
    # 2. Сетка: 3 rank × 2 reg = 6 конфигов
    ranks = [32, 64, 128]
    regs = [0.05, 0.1]
    max_iter = 10
    seed = 42
    
    print(f"\n2. Запуск 6 конфигураций (только RMSE)...")
    results = []
    
    for rank in ranks:
        for reg in regs:
            print(f"\n   rank={rank}, reg={reg}...", end=" ", flush=True)
            
            als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating",
                      rank=rank, maxIter=max_iter, regParam=reg,
                      implicitPrefs=False, coldStartStrategy="drop", seed=seed)
            
            t0 = time.time()
            model = als.fit(train_df)
            fit_time = time.time() - t0
            
            t1 = time.time()
            preds = model.transform(val_df)
            transform_time = time.time() - t1
            
            rmse = RegressionEvaluator(metricName="rmse", labelCol="rating", 
                                       predictionCol="prediction").evaluate(preds)
            
            print(f"RMSE={rmse:.4f}, fit={fit_time:.0f}s, transform={transform_time:.0f}s")
            
            results.append({
                "rank": rank, "regParam": reg, "maxIter": max_iter,
                "fit_seconds": round(fit_time, 2),
                "transform_seconds": round(transform_time, 2),
                "RMSE": round(float(rmse), 4),
                "P@10": 0.0, "R@10": 0.0, "MAP@10": 0.0,
                "user_coverage": 0.0, "list_coverage": 0.0, "catalog_coverage": 0.0,
                "factor_size_user_MB": round(rank * n_users * 4 / 1048576, 2),
                "factor_size_item_MB": round(rank * n_movies * 4 / 1048576, 2)
            })
    
    # 3. Выбираем лучшую по RMSE
    df_res = pd.DataFrame(results)
    best_idx = df_res["RMSE"].idxmin()
    best = df_res.loc[best_idx]
    print(f"\n🏆 Лучшая по RMSE: rank={int(best['rank'])}, reg={best['regParam']}, RMSE={best['RMSE']}")
    
    # 4. Считаем P@10 только для лучшей на ПОЛНОМ val
    print("\n3. Считаем P@10 для лучшей модели на полном val...")
    best_als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating",
                   rank=int(best['rank']), maxIter=max_iter, regParam=best['regParam'],
                   implicitPrefs=False, coldStartStrategy="drop", seed=seed)
    best_model = best_als.fit(train_df)
    
    # Top-10 через transform + window (быстро)
    preds_full = best_model.transform(val_full)
    from pyspark.sql.window import Window
    w = Window.partitionBy("userId").orderBy(F.col("prediction").desc())
    top10 = preds_full.withColumn("rank", F.row_number().over(w)).filter(F.col("rank") <= 10)
    
    relevant = val_full.filter(F.col("rating") >= 4.0).select("userId", "movieId")
    hits = top10.join(relevant, on=["userId", "movieId"], how="inner")
    user_hits = hits.groupBy("userId").agg(F.count("*").alias("hits"))
    
    all_users = val_full.select("userId").distinct()
    um = all_users.join(user_hits, on="userId", how="left").fillna(0)
    um = um.withColumn("P@10", F.col("hits") / 10)
    
    rel_count = relevant.groupBy("userId").agg(F.count("*").alias("total_rel"))
    um = um.join(rel_count, on="userId", how="left").fillna(0)
    um = um.withColumn("R@10", F.when(F.col("total_rel")>0, F.col("hits")/F.col("total_rel")).otherwise(0))
    um = um.withColumn("MAP@10", F.when(F.col("total_rel")>0, F.col("hits")/F.least(F.lit(10), F.col("total_rel"))).otherwise(0))
    
    p10 = float(um.agg(F.mean("P@10")).collect()[0][0])
    r10 = float(um.filter(F.col("total_rel")>0).agg(F.mean("R@10")).collect()[0][0])
    map10 = float(um.filter(F.col("total_rel")>0).agg(F.mean("MAP@10")).collect()[0][0])
    
    n_val_users = all_users.count()
    u_cov = float(um.filter(F.col("hits")>0).count()) / n_val_users
    l_cov = float(um.filter(F.col("hits")==10).count()) / n_val_users
    
    all_movies = train_full.select("movieId").union(val_full.select("movieId")).distinct().count()
    movies_in_recs = top10.select("movieId").distinct().count()
    cat_cov = float(movies_in_recs) / all_movies
    
    # Обновляем лучшую строку
    df_res.loc[best_idx, "P@10"] = round(p10, 4)
    df_res.loc[best_idx, "R@10"] = round(r10, 4)
    df_res.loc[best_idx, "MAP@10"] = round(map10, 4)
    df_res.loc[best_idx, "user_coverage"] = round(u_cov, 4)
    df_res.loc[best_idx, "list_coverage"] = round(l_cov, 4)
    df_res.loc[best_idx, "catalog_coverage"] = round(cat_cov, 4)
    
    df_res.to_csv(os.path.join(results_dir, 'raw_measurements.csv'), index=False)
    print(f"\n✅ Результаты сохранены: results/raw_measurements.csv")
    print(df_res.to_string(index=False))
    
    spark.stop()

if __name__ == '__main__':
    main()
