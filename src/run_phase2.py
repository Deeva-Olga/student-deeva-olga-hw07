"""Фаза 2: один ALS, одна сессия."""
import os, time, json
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.window import Window

base = os.path.join(os.path.dirname(__file__), '..')
results = os.path.join(base, 'results')

spark = SparkSession.builder.appName("Phase2").master("local[1]") \
    .config("spark.driver.memory","2g").config("spark.sql.shuffle.partitions","4").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

train = spark.read.parquet(os.path.join(base,"data","train.parquet")).sample(False,0.05,seed=42)
val = spark.read.parquet(os.path.join(base,"data","val.parquet")).sample(False,0.05,seed=42)

als = ALS(userCol="userId",itemCol="movieId",ratingCol="rating",
          rank=64,maxIter=20,regParam=0.10,implicitPrefs=False,coldStartStrategy="drop",seed=42)
t0=time.time()
model=als.fit(train)
fit_t=time.time()-t0

preds=model.transform(val)
rmse=RegressionEvaluator(metricName="rmse",labelCol="rating",predictionCol="prediction").evaluate(preds)

w=Window.partitionBy("userId").orderBy(F.col("prediction").desc())
top10=preds.withColumn("rank",F.row_number().over(w)).filter(F.col("rank")<=10)
rel=val.filter(F.col("rating")>=4.0).select("userId","movieId")
hits=top10.join(rel,on=["userId","movieId"],how="inner")
uh=hits.groupBy("userId").agg(F.count("*").alias("hits"))
au=val.select("userId").distinct()
um=au.join(uh,on="userId",how="left").fillna(0)
um=um.withColumn("P@10",F.col("hits")/10)
p10=float(um.agg(F.mean("P@10")).collect()[0][0])

result = {"rank":64,"regParam":0.10,"maxIter":20,"fit_seconds":round(fit_t,2),"RMSE":round(rmse,4),"P@10":round(p10,4)}
with open(os.path.join(results,"phase2_result.json"),"w") as f:
    json.dump(result,f,indent=2)
print("Phase2 OK:", result)
spark.stop()
