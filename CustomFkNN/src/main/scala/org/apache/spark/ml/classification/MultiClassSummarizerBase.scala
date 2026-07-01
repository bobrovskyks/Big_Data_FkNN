package org.apache.spark.ml.classification

import scala.collection.mutable

/**
 * Base class extracting the shared logic of MultiClassSummarizer and
 * MultiClassSummarizerMod. Both use the same distinctMap, merge algorithm,
 * countInvalid, numClasses, and histogram implementations — only the `add`
 * method differs (Double label vs Vector label).
 *
 * @tparam T concrete subtype for the return type of merge
 */
private[classification] abstract class MultiClassSummarizerBase[T <: MultiClassSummarizerBase[T]]
    extends Serializable { self: T =>

  protected val distinctMap = new mutable.HashMap[Int, (Long, Double)]
  protected var totalInvalidCnt: Long = 0L

  /**
   * Merge another summarizer of the same type, returning the larger one.
   */
  def merge(other: T): T = {
    val (largeMap, smallMap) = if (this.distinctMap.size > other.distinctMap.size) {
      (this, other)
    } else {
      (other, this)
    }
    smallMap.distinctMap.foreach {
      case (key, value) =>
        val (counts: Long, weightSum: Double) = largeMap.distinctMap.getOrElse(key, (0L, 0.0))
        largeMap.distinctMap.put(key, (counts + value._1, weightSum + value._2))
    }
    largeMap.totalInvalidCnt += smallMap.totalInvalidCnt
    largeMap
  }

  /** @return The total invalid input counts. */
  def countInvalid: Long = totalInvalidCnt

  /** @return The number of distinct labels in the input dataset. */
  def numClasses: Int = if (distinctMap.isEmpty) 0 else distinctMap.keySet.max + 1

  /** @return The weightSum of each label in the input dataset. */
  def histogram: Array[Double] = {
    val result = Array.ofDim[Double](numClasses)
    var i = 0
    val len = result.length
    while (i < len) {
      result(i) = distinctMap.getOrElse(i, (0L, 0.0))._2
      i += 1
    }
    result
  }
}
