#!/bin/bash

SPARK_HOME="${SPARK_HOME:-/opt/spark-2.4.8-bin-hadoop2.7}"

"${SPARK_HOME}/bin/spark-submit" --master local[*] --class org.apache.spark.run.runHS_FkNN ./target/HS_FkNN-1.0.jar ./dataset/page-blocks.header ./dataset/page-blocks-tra.data ./dataset/page-blocks-tst.data 3 10 LHS-Memb ./LHS-Memb

"${SPARK_HOME}/bin/spark-submit" --master local[*] --class org.apache.spark.run.runHS_FkNN ./target/HS_FkNN-1.0.jar ./dataset/page-blocks.header ./dataset/page-blocks-tra-LHS-Memb-map10k3.data/part-00000 ./dataset/page-blocks-tst.data 3 10 classification ./LHS-Class

"${SPARK_HOME}/bin/spark-submit" --master local[*] --class org.apache.spark.run.runHS_FkNN ./target/HS_FkNN-1.0.jar ./dataset/page-blocks.header ./dataset/page-blocks-tra.data ./dataset/page-blocks-tst.data 3 10 GAHS-Memb ./GAHS-Memb

"${SPARK_HOME}/bin/spark-submit" --master local[*] --class org.apache.spark.run.runHS_FkNN ./target/HS_FkNN-1.0.jar ./dataset/page-blocks.header ./dataset/page-blocks-tra-GAHS-Memb-map10k3.data/part-00000 ./dataset/page-blocks-tst.data 3 10 classification ./GAHS-Class
