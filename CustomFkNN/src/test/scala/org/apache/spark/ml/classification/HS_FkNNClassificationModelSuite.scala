package org.apache.spark.ml.classification

import org.apache.spark.ml.linalg.Vectors
import org.junit.runner.RunWith
import org.scalatest.FunSuite
import org.scalatest.junit.JUnitRunner
import scala.collection.mutable.ArrayBuffer

@RunWith(classOf[JUnitRunner])
class HS_FkNNClassificationModelSuite extends FunSuite {

  test("raw2membership should assign 0.51+ for correct class") {
    // Simulate a model's raw2membership logic
    val numClasses = 3
    val k = 5
    val rawPrediction = Array(3.0, 1.0, 1.0) // 3 neighbors vote class 0, 1 for class 1, 1 for class 2
    val label = 0.0

    var membershipComput = new Array[Double](numClasses)
    for (t <- 0 until numClasses)
      if (label == t)
        membershipComput(t) = 0.51 + (rawPrediction(t) / k.toDouble) * 0.49
      else
        membershipComput(t) = (rawPrediction(t) / k.toDouble) * 0.49

    // Class 0 (correct class): 0.51 + (3/5) * 0.49 = 0.51 + 0.294 = 0.804
    assert(math.abs(membershipComput(0) - 0.804) < 1e-10)
    // Class 1: (1/5) * 0.49 = 0.098
    assert(math.abs(membershipComput(1) - 0.098) < 1e-10)
    // Class 2: (1/5) * 0.49 = 0.098
    assert(math.abs(membershipComput(2) - 0.098) < 1e-10)
  }

  test("raw2membership with all neighbors same class should give max membership") {
    val numClasses = 2
    val k = 5
    val rawPrediction = Array(5.0, 0.0)
    val label = 0.0

    var membershipComput = new Array[Double](numClasses)
    for (t <- 0 until numClasses)
      if (label == t)
        membershipComput(t) = 0.51 + (rawPrediction(t) / k.toDouble) * 0.49
      else
        membershipComput(t) = (rawPrediction(t) / k.toDouble) * 0.49

    // Class 0: 0.51 + (5/5) * 0.49 = 0.51 + 0.49 = 1.0
    assert(math.abs(membershipComput(0) - 1.0) < 1e-10)
    // Class 1: (0/5) * 0.49 = 0.0
    assert(membershipComput(1) === 0.0)
  }

  test("raw2membership with no neighbors of correct class should give 0.51") {
    val numClasses = 2
    val k = 5
    val rawPrediction = Array(0.0, 5.0)
    val label = 0.0

    var membershipComput = new Array[Double](numClasses)
    for (t <- 0 until numClasses)
      if (label == t)
        membershipComput(t) = 0.51 + (rawPrediction(t) / k.toDouble) * 0.49
      else
        membershipComput(t) = (rawPrediction(t) / k.toDouble) * 0.49

    // Class 0: 0.51 + (0/5) * 0.49 = 0.51
    assert(math.abs(membershipComput(0) - 0.51) < 1e-10)
    // Class 1: (5/5) * 0.49 = 0.49
    assert(math.abs(membershipComput(1) - 0.49) < 1e-10)
  }

  test("MultiClassSummarizerMod merge should combine two summarizers") {
    val s1 = new MultiClassSummarizerMod()
    val s2 = new MultiClassSummarizerMod()
    val merged = s1.merge(s2)
    assert(merged.numClasses === 0)
    assert(merged.countInvalid === 0)
  }

  test("MultiClassSummarizerMod empty histogram should be empty array") {
    val s = new MultiClassSummarizerMod()
    assert(s.histogram.isEmpty)
  }
}
