"""
Быстрый подсчёт P@10 для всех 6 конфигураций.
"""
import os, time, yaml, pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.recommendation import ALS
from pyspark.sql.window import Window

def main():
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    results_dir = os.path.join(base_dir, 'results')
    
    spark = SparkSession.builder \
        .appName("DZ7_Compute_P10") \
        .master("local[2]") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.shuffle.partitions", "4") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    
    print("1. Чтение данных...")
    train_full = spark.read.parquet(os.path.join(base_dir, 'data', 'train.parquet'))
    val_full = spark.read.parquet(os.path.join(base_dir, 'data', 'val.parquet'))
    
    train_df = train_full.sample(False, 0.3, seed=42)
    n_users = train_df.select("userId").distinct().count()
    n_movies = train_df.select("movieId").distinct().count()
    
    # 2. Загружаем результаты
    df_res = pd.read_csv(os.path.join(results_dir, 'raw_measurements.csv'))
    
    print("\n2. Считаем P@10 для всех конфигураций...")
    
    for idx, row in df_res.iterrows():
        rank = int(row['rank'])
        reg = row['regParam']
        max_iter = int(row['maxIter'])
        
        print(f"\n   rank={rank}, reg={reg}...", end=" ", flush=True)
        
        als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating",
                  rank=rank, maxIter=max_iter, regParam=reg,
                  implicitPrefs=False, coldStartStrategy="drop", seed=42)
        
        t0 = time.time()
        model = als.fit(train_df)
        fit_time = time.time() - t0
        
        # Top-10 на полном val
        preds = model.transform(val_full)
        w = Window.partitionBy("userId").orderBy(F.col("prediction").desc())
        top10 = preds.withColumn("rank", F.row_number().over(w)).filter(F.col("rank") <= 10)
        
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
        
        print(f"P@10={p10:.4f}, R@10={r10:.4f}, MAP@10={map10:.4f}, time={fit_time:.0f}s")
        
        df_res.loc[idx, "P@10"] = round(p10, 4)
        df_res.loc[idx, "R@10"] = round(r10, 4)
        df_res.loc[idx, "MAP@10"] = round(map10, 4)
        df_res.loc[idx, "user_coverage"] = round(u_cov, 4)
        df_res.loc[idx, "list_coverage"] = round(l_cov, 4)
        df_res.loc[idx, "catalog_coverage"] = round(cat_cov, 4)
        df_res.loc[idx, "fit_seconds"] = round(fit_time, 2)
    
    df_res.to_csv(os.path.join(results_dir, 'raw_measurements.csv'), index=False)
    print(f"\n✅ Обновлённая таблица сохранена: results/raw_measurements.csv")
    print(df_res.to_string(index=False))
    
    spark.stop()

if __name__ == '__main__':
    main()
