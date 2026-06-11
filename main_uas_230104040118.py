from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from datetime import datetime, timedelta
import random

spark = SparkSession.builder \
    .appName("SmartHospitalMonitoring") \
    .getOrCreate()

# ==================================================
# Generate Dummy Data
# ==================================================

rooms = ["ICU", "Emergency", "Pharmacy"]

start_time = datetime.now()

data = []

for i in range(120):
    current_time = start_time + timedelta(minutes=i)

    for room in rooms:
        patient_count = random.randint(5, 80)

        data.append(
            (
                current_time.strftime("%Y-%m-%d %H:%M:%S"),
                room,
                patient_count
            )
        )

columns = ["timestamp", "room", "patient_count"]

df = spark.createDataFrame(data, columns)

df = df.withColumn(
    "timestamp",
    to_timestamp("timestamp")
)

# ==================================================
# 1. Total pasien per ruangan
# ==================================================

patient_total = df.groupBy("room") \
    .agg(sum("patient_count").alias("total_patient"))

# ==================================================
# 2. Tren pasien per 15 menit
# ==================================================

patient_time = df.withColumn(
    "interval_15",
    floor(minute("timestamp") / 15) * 15
)

patient_time = patient_time.groupBy(
    "room",
    hour("timestamp").alias("hour"),
    "interval_15"
).agg(
    avg("patient_count").alias("avg_patient")
)

# ==================================================
# 3. Dataset AI
# ==================================================

ml_data = df.withColumn(
    "hour",
    hour("timestamp")
)

ml_data = ml_data.select(
    "hour",
    "patient_count",
    "room"
)

# ==================================================
# Save Parquet
# ==================================================

base_path = "output"

patient_total.write.mode("overwrite").parquet(
    f"{base_path}/patient_total"
)

patient_time.write.mode("overwrite").parquet(
    f"{base_path}/patient_time"
)

ml_data.write.mode("overwrite").parquet(
    f"{base_path}/ml_data"
)

print("PARQUET BERHASIL DISIMPAN")

spark.stop()