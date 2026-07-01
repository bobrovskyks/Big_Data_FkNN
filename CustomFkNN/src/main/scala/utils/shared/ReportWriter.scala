package utils.shared

import org.apache.spark.SparkContext
import scala.collection.mutable.ListBuffer

/**
 * Shared utility for writing stage reports to HDFS/filesystem.
 */
object ReportWriter {

  /**
   * Write a membership-stage report containing runtime information.
   *
   * @param sc            SparkContext
   * @param pathOutput    output directory path
   * @param runtimeNanos  membership computation runtime in nanoseconds
   */
  def writeMembershipReport(sc: SparkContext, pathOutput: String, runtimeNanos: Long): Unit = {
    val writerReport = new ListBuffer[String]
    writerReport += "***Report.txt ==> Contain: Confusion Matrix; Precision; Total Runtime***\n"
    writerReport += "@MembershipRuntime\n" + runtimeNanos / 1e9
    val report = sc.parallelize(writerReport, 1)
    report.saveAsTextFile(pathOutput + "/Report.txt")
  }

  /**
   * Write a classification-stage report containing metrics and runtime.
   *
   * @param sc               SparkContext
   * @param pathOutput       output directory path
   * @param confusionMatrix  confusion matrix (toString representation)
   * @param accuracy         classification accuracy
   * @param auc              area under ROC
   * @param runtimeNanos     prediction runtime in nanoseconds
   */
  def writeClassificationReport(
    sc: SparkContext,
    pathOutput: String,
    confusionMatrix: String,
    accuracy: Double,
    auc: String,
    runtimeNanos: Long): Unit = {
    val writerReport = new ListBuffer[String]
    writerReport += "***Report.txt ==> Contain: Confusion Matrix; Precision; Total Runtime***\n"
    writerReport += "@ConfusionMatrix\n" + confusionMatrix
    writerReport += "\n@Accuracy\n" + accuracy
    writerReport += "\n@AUC\n" + auc
    writerReport += "\n@PredictionRuntime\n" + runtimeNanos / 1e9
    val report = sc.parallelize(writerReport, 1)
    report.saveAsTextFile(pathOutput + "/Report.txt")
  }
}
