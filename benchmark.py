#!/usr/bin/env python3
"""
Local PySpark benchmark: JSON vs Parquet for read + aggregation.

Run:
  spark-submit benchmark.py
or:
  python benchmark.py

Examples:
  python benchmark.py --rows 10000000 --attrs 95 --runs 5 --local-cores 8
  python benchmark.py --rows 200000 --attrs 10 --runs 2 --local-cores 2
  python benchmark.py --skip-generate
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, List, Tuple

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def parse_args() -> argparse.Namespace:
    # Conservative defaults so the script is usable on laptops/desktops.
    default_local_cores = min(4, max(1, (os.cpu_count() or 2) // 2))

    parser = argparse.ArgumentParser(
        description="Benchmark JSON vs Parquet read + aggregation in local PySpark."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=1_000_000,
        help="Number of synthetic rows to generate (default: 1_000_000).",
    )
    parser.add_argument(
        "--attrs",
        type=int,
        default=20,
        help="Number of extra attr columns attr_1..attr_N (default: 20).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Measured runs per format after warmup (default: 3).",
    )
    parser.add_argument(
        "--partitions",
        type=int,
        default=32,
        help="Shuffle partitions and initial generation partitions (default: 32).",
    )
    parser.add_argument(
        "--local-cores",
        type=int,
        default=default_local_cores,
        help=(
            "CPU cores for local Spark master local[N]. "
            f"Default: {default_local_cores} (about half of available cores, max 4)."
        ),
    )
    parser.add_argument(
        "--driver-memory",
        type=str,
        default="2g",
        help="Spark driver memory (default: 2g).",
    )
    parser.add_argument(
        "--max-result-size",
        type=str,
        default="1g",
        help="spark.driver.maxResultSize (default: 1g).",
    )
    parser.add_argument(
        "--write-partitions",
        type=int,
        default=16,
        help=(
            "Target number of output file partitions before writes "
            "(default: 16, lower = less write pressure)."
        ),
    )
    parser.add_argument(
        "--base-path",
        type=str,
        default="data",
        help="Base directory for benchmark data (default: data).",
    )
    parser.add_argument(
        "--json-subdir",
        type=str,
        default="json_bench",
        help="Subdirectory under base path for JSON files.",
    )
    parser.add_argument(
        "--parquet-subdir",
        type=str,
        default="parquet_bench",
        help="Subdirectory under base path for Parquet files.",
    )
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Skip data generation and writing if data already exists.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing benchmark directories before writing new data.",
    )
    return parser.parse_args()


def create_spark_limited(
    partitions: int,
    local_cores: int,
    driver_memory: str,
    max_result_size: str,
) -> SparkSession:
    master = f"local[{max(1, local_cores)}]"
    spark = (
        SparkSession.builder.appName("json-vs-parquet-benchmark")
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", max_result_size)
        .config("spark.sql.shuffle.partitions", str(partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def generate_df(spark: SparkSession, rows: int, attrs: int, partitions: int) -> DataFrame:
    # Start with an ID-only DataFrame and then add synthetic columns.
    # numPartitions on range avoids an extra full shuffle from repartition().
    df = spark.range(rows, numPartitions=partitions)

    countries = F.array(
        F.lit("US"),
        F.lit("GB"),
        F.lit("DE"),
        F.lit("FR"),
        F.lit("IN"),
    )

    df = (
        df.withColumn("app_id", (F.floor(F.rand(seed=7) * 100) + 1).cast("int"))
        .withColumn(
            "country_code",
            F.element_at(countries, (F.floor(F.rand(seed=11) * 5) + 1).cast("int")),
        )
        .withColumn("impressions", F.floor(F.rand(seed=13) * 1000).cast("long"))
        .withColumn(
            "clicks",
            F.floor(F.rand(seed=17) * (F.col("impressions") + F.lit(1))).cast("long"),
        )
        .withColumn("revenue", (F.rand(seed=19) * 10.0).cast("double"))
    )

    # Add attr_1..attr_N so that total columns are around 100.
    for i in range(1, attrs + 1):
        name = f"attr_{i}"
        if i % 2 == 0:
            df = df.withColumn(name, (F.floor(F.rand(seed=100 + i) * 10_000)).cast("int"))
        else:
            df = df.withColumn(name, F.concat(F.lit("v_"), (F.col("id") % 1000).cast("string")))

    return df.drop("id")


def aggregate_query(df: DataFrame) -> DataFrame:
    # Critical for Parquet column pruning: select only required 5 columns.
    selected = df.select("app_id", "country_code", "impressions", "clicks", "revenue")
    return selected.groupBy("app_id", "country_code").agg(
        F.sum("impressions").alias("impressions"),
        F.sum("clicks").alias("clicks"),
        F.sum("revenue").alias("revenue"),
    )


def time_one_run(read_fn: Callable[[], DataFrame]) -> float:
    start = time.perf_counter()
    result = aggregate_query(read_fn())
    # collect() is the action that materializes the whole query.
    result.collect()
    end = time.perf_counter()
    return end - start


def benchmark_format(
    name: str,
    read_fn: Callable[[], DataFrame],
    runs: int,
) -> Tuple[List[float], float, float]:
    # Warmup run to reduce one-time effects.
    _ = time_one_run(read_fn)

    times: List[float] = []
    for run_idx in range(1, runs + 1):
        elapsed = time_one_run(read_fn)
        times.append(elapsed)
        print(f"{name:8s} run {run_idx}/{runs}: {elapsed:.3f} sec")

    median_t = statistics.median(times)
    mean_t = statistics.mean(times)
    return times, median_t, mean_t


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for filename in files:
            fp = Path(root) / filename
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def human_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    unit = 0
    while size >= 1024.0 and unit < len(units) - 1:
        size /= 1024.0
        unit += 1
    return f"{size:.2f} {units[unit]}"


def print_run_context(args: argparse.Namespace) -> None:
    command = " ".join([shlex.quote(Path(sys.argv[0]).name), *map(shlex.quote, sys.argv[1:])])

    print("=== Run Context ===")
    print(f"Command: {command}")
    print("Parameters:")
    print(f"  rows={args.rows}")
    print(f"  attrs={args.attrs}")
    print(f"  runs={args.runs}")
    print(f"  partitions={args.partitions}")
    print(f"  local_cores={max(1, args.local_cores)}")
    print(f"  driver_memory={args.driver_memory}")
    print(f"  max_result_size={args.max_result_size}")
    print(f"  write_partitions={max(1, args.write_partitions)}")
    print(f"  base_path={args.base_path}")
    print(f"  json_subdir={args.json_subdir}")
    print(f"  parquet_subdir={args.parquet_subdir}")
    print(f"  skip_generate={args.skip_generate}")
    print(f"  clean={args.clean}")
    print()


def main() -> None:
    args = parse_args()
    base_path = Path(args.base_path)
    json_path = base_path / args.json_subdir
    parquet_path = base_path / args.parquet_subdir
    print_run_context(args)

    if args.clean:
        for p in [json_path, parquet_path]:
            if p.exists():
                print(f"Removing existing directory: {p}")
                shutil.rmtree(p)

    spark = create_spark_limited(
        partitions=args.partitions,
        local_cores=args.local_cores,
        driver_memory=args.driver_memory,
        max_result_size=args.max_result_size,
    )
    try:
        if not args.skip_generate:
            print("Generating synthetic DataFrame...")
            df = generate_df(
                spark=spark,
                rows=args.rows,
                attrs=args.attrs,
                partitions=args.partitions,
            )
            df_to_write = df.coalesce(max(1, args.write_partitions))

            print(f"Writing JSON to: {json_path}")
            df_to_write.write.mode("overwrite").json(str(json_path))

            print(f"Writing Parquet to: {parquet_path}")
            df_to_write.write.mode("overwrite").parquet(str(parquet_path))
        else:
            print("Skipping generation step (--skip-generate).")

        if not json_path.exists() or not parquet_path.exists():
            raise FileNotFoundError(
                "Input directories do not exist. Generate data first or fix paths."
            )

        print("\nStarting benchmark...")

        json_read_fn = lambda: spark.read.json(str(json_path))
        parquet_read_fn = lambda: spark.read.parquet(str(parquet_path))

        _, json_median, json_mean = benchmark_format("JSON", json_read_fn, args.runs)
        _, parquet_median, parquet_mean = benchmark_format(
            "Parquet", parquet_read_fn, args.runs
        )

        speedup_median = json_median / parquet_median if parquet_median > 0 else float("inf")
        speedup_mean = json_mean / parquet_mean if parquet_mean > 0 else float("inf")

        json_size = dir_size_bytes(json_path)
        parquet_size = dir_size_bytes(parquet_path)

        print("\n=== Benchmark Results ===")
        print(f"Rows: {args.rows:,}")
        print(f"Extra attr columns: {args.attrs}")
        print(f"Measured runs: {args.runs}")
        print(f"Local cores: {max(1, args.local_cores)}")
        print(f"Driver memory: {args.driver_memory}")
        print(f"Write partitions: {max(1, args.write_partitions)}")
        print()
        print(f"JSON:    {json_median:.3f} sec (median over {args.runs} runs)")
        print(f"Parquet: {parquet_median:.3f} sec (median over {args.runs} runs)")
        print(f"Speedup (median): {speedup_median:.2f}x (JSON / Parquet)")
        print()
        print(f"JSON mean:    {json_mean:.3f} sec")
        print(f"Parquet mean: {parquet_mean:.3f} sec")
        print(f"Speedup (mean): {speedup_mean:.2f}x")
        print()
        print(f"JSON on-disk size:    {human_size(json_size)} ({json_size} bytes)")
        print(f"Parquet on-disk size: {human_size(parquet_size)} ({parquet_size} bytes)")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
