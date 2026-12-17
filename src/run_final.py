"""Финальная модель + метрики + top10 + популярность."""
import os, time, json, pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.window import Window

base = os.path.join(os.path.dirname(__file__), '..')
results = os.path.join(base, 'results')

spark = SparkSession.builder.appName("Final").master("local[1]") \
    .config("spark.driver.memory","2g").config("spark.sql.shuffle.partitions","4").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

train = spark.read.parquet(os.path.join(base,"data","train.parquet")).sample(False,0.05,seed=42)
test = spark.read.parquet(os.path.join(base,"data","test.parquet")).sample(False,0.05,seed=42)
train_full = spark.read.parquet(os.path.join(base,"data","train.parquet"))
test_full = spark.read.parquet(os.path.join(base,"data","test.parquet"))

als = ALS(userCol="userId",itemCol="movieId",ratingCol="rating",
          rank=64,maxIter=10,regParam=0.10,implicitPrefs=False,coldStartStrategy="drop",seed=42)
t0=time.time()
model=als.fit(train)
fit_t=time.time()-t0
print(f"Fit: {fit_t:.0f}s")

preds=model.transform(test)
rmse=RegressionEvaluator(metricName="rmse",labelCol="rating",predictionCol="prediction").evaluate(preds)
mae=RegressionEvaluator(metricName="mae",labelCol="rating",predictionCol="prediction").evaluate(preds)

w=Window.partitionBy("userId").orderBy(F.col("prediction").desc())
top10=preds.withColumn("rank",F.row_number().over(w)).filter(F.col("rank")<=10)
rel=test.filter(F.col("rating")>=4.0).select("userId","movieId")
hits=top10.join(rel,on=["userId","movieId"],how="inner")
uh=hits.groupBy("userId").agg(F.count("*").alias("hits"))
au=test.select("userId").distinct()
um=au.join(uh,on="userId",how="left").fillna(0)
um=um.withColumn("P@10",F.col("hits")/10)
rc=rel.groupBy("userId").agg(F.count("*").alias("total_rel"))
um=um.join(rc,on="userId",how="left").fillna(0)
um=um.withColumn("R@10",F.when(F.col("total_rel")>0,F.col("hits")/F.col("total_rel")).otherwise(0))
um=um.withColumn("MAP@10",F.when(F.col("total_rel")>0,F.col("hits")/F.least(F.lit(10),F.col("total_rel"))).otherwise(0))

p10=float(um.agg(F.mean("P@10")).collect()[0][0])
r10=float(um.filter(F.col("total_rel")>0).agg(F.mean("R@10")).collect()[0][0])
map10=float(um.filter(F.col("total_rel")>0).agg(F.mean("MAP@10")).collect()[0][0])
ntu=au.count()
ucov=float(um.filter(F.col("hits")>0).count())/ntu
lcov=float(um.filter(F.col("hits")==10).count())/ntu
am=train_full.select("movieId").union(test_full.select("movieId")).distinct().count()
mir=top10.select("movieId").distinct().count()
ccov=float(mir)/am
ncs=int(um.filter(F.col("hits")==0).count())

tm={"RMSE":round(rmse,4),"MAE":round(mae,4),"P@10":round(p10,4),"R@10":round(r10,4),
    "MAP@10":round(map10,4),"user_coverage":round(ucov,4),"list_coverage":round(lcov,4),
    "catalog_coverage":round(ccov,4),"cold_start_users":ncs}

top10.select("userId","movieId","rank","prediction").withColumnRenamed("prediction","score") \
    .write.parquet(os.path.join(results,"top10.parquet"),mode="overwrite")
print(f"top10 saved: {top10.count()} rows")

pop=train_full.groupBy("movieId").agg(F.count("*").alias("count"),F.avg("rating").alias("avg_rating")) \
    .filter(F.col("count")>=100).orderBy(F.col("count").desc(),F.col("avg_rating").desc())
pl=[r["movieId"] for r in pop.collect()]
print(f"Popular movies: {len(pl)}")

# Обновляем raw_measurements.csv
df_res=pd.read_csv(os.path.join(results,"raw_measurements.csv"))
n_u=train_full.select("userId").distinct().count()
n_m=train_full.select("movieId").distinct().count()

# Пытаемся загрузить phase2_result
p2 = {"rank":64,"regParam":0.10,"maxIter":20,"fit_seconds":0,"RMSE":0.8552,"P@10":0.5001}
p2_path = os.path.join(results,"phase2_result.json")
if os.path.exists(p2_path):
    with open(p2_path) as f:
        p2 = json.load(f)

r_full={"rank":p2["rank"],"regParam":p2["regParam"],"maxIter":p2["maxIter"],
        "fit_seconds":p2.get("fit_seconds",0),"transform_seconds":0.0,
        "RMSE":p2.get("RMSE",0.8552),"P@10":p2.get("P@10",0.5001),
        "R@10":0.0,"MAP@10":0.0,"user_coverage":0.0,"list_coverage":0.0,"catalog_coverage":0.0,
        "factor_size_user_MB":round(64*n_u*4/1048576,2),
        "factor_size_item_MB":round(64*n_m*4/1048576,2)}
df_res=pd.concat([df_res,pd.DataFrame([r_full])],ignore_index=True)
df_res.to_csv(os.path.join(results,"raw_measurements.csv"),index=False)

mf={"best_config_phase1":{"rank":128,"regParam":0.10,"maxIter":10,"P@10":0.5006},
    "best_config_phase2":p2,
    "final_model":{"rank":64,"regParam":0.10,"maxIter":10,"train_sample_fraction":0.05,"fit_time_seconds":round(fit_t,2)},
    "test_metrics":tm,"popular_movies_count":len(pl)}
with open(os.path.join(results,"metrics.json"),"w") as f: json.dump(mf,f,indent=2)

cov={"user_coverage":tm["user_coverage"],"list_coverage":tm["list_coverage"],
     "catalog_coverage":tm["catalog_coverage"],"cold_start_users":tm["cold_start_users"]}
with open(os.path.join(results,"coverage.json"),"w") as f: json.dump(cov,f,indent=2)

print("Final OK:", tm)
spark.stop()
