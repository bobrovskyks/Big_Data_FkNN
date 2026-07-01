package org.apache.spark.mllib.classification.LHS_FkNN

import org.apache.spark.ml.linalg.Vector
import org.apache.spark.ml.feature.LabeledPoint
import scala.collection.mutable.ArrayBuffer


class KNN(val train: ArrayBuffer[LabeledPoint], val k: Int, val distanceType: Distance.Value, val numClass: Int) {

  require(train != null && train.nonEmpty,
    "Training set must be non-null and non-empty.")
  require(k > 0,
    s"k must be positive, got: $k.")
  require(k <= train.length,
    s"k ($k) cannot exceed training set size (${train.length}).")
  require(numClass > 0,
    s"numClass must be positive, got: $numClass.")

  def neighbors(x: Vector): Array[Array[Float]] = {
    if (x == null) {
      throw new IllegalArgumentException("Input vector x must not be null.")
    }
    var nearest = Array.fill(k)(-1)
    var distA = Array.fill(k)(0.0f)
    val size = train.length

    for (i <- 0 until size) { //for instance of the training set
      var dist: Float = Distance(x, train(i).features, distanceType)
      if (dist > 0d) {
        var stop = false
        var j = 0
        while (j < k && !stop) { //Check if it can be inserted as NN
          if (nearest(j) == (-1) || dist <= distA(j)) {
            for (l <- ((j + 1) until k).reverse) {
              nearest(l) = nearest(l - 1)
              distA(l) = distA(l - 1)
            }
            nearest(j) = i
            distA(j) = dist
            stop = true
          }
          j += 1
        }
      }
    }

    var out: Array[Array[Float]] = new Array[Array[Float]](k)
    for (i <- 0 until k) {
      out(i) = new Array[Float](2)
      out(i)(0) = distA(i)
      if (nearest(i) == -1) {
        throw new RuntimeException(
          s"Could not find $k neighbors for the given instance. " +
          s"Only ${nearest.count(_ >= 0)} non-zero-distance neighbors found. " +
          "This may occur when the training set contains many duplicate points.")
      }
      out(i)(1) = train(nearest(i)).label.toFloat
    }

    out
  }

}


/**
 * Factory to compute the distance between two instances.
 */
object Distance extends Enumeration {
  val Euclidean, Manhattan = Value

  /**
   * @brief Computes the distance between instance x and instance y. The type of the distance used is determined by the value of distanceType.
   *
   * @param x instance x
   * @param y instance y
   * @param distanceType type of the distance used (Distance.Euclidean or Distance.Manhattan)
   */
  def apply(x: Vector, y: Vector, distanceType: Distance.Value): Float = {
    if (x.size != y.size) {
      throw new IllegalArgumentException(
        s"Vector dimensions do not match: x.size=${x.size}, y.size=${y.size}.")
    }
    distanceType match {
      case Euclidean => euclidean(x, y)
      case Manhattan => manhattan(x, y)
      case _         => euclidean(x, y)
    }
  }

  private def euclidean(x: Vector, y: Vector) = {
    var sum = 0.0
    val size = x.size

    for (i <- 0 until size) sum += (x(i) - y(i)) * (x(i) - y(i))

    Math.sqrt(sum).toFloat

  }

  private def manhattan(x: Vector, y: Vector) = {
    var sum = 0.0
    val size = x.size

    for (i <- 0 until size) sum += Math.abs(x(i) - y(i))

    sum.toFloat
  }

}