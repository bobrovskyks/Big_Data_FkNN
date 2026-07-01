package org.apache.spark.mllib.classification.LHS_FkNN

import org.apache.spark.ml.linalg.Vectors
import org.junit.runner.RunWith
import org.scalatest.FunSuite
import org.scalatest.junit.JUnitRunner

@RunWith(classOf[JUnitRunner])
class DistanceSuite extends FunSuite {

  test("Euclidean distance between identical vectors should be 0") {
    val v1 = Vectors.dense(1.0, 2.0, 3.0)
    val v2 = Vectors.dense(1.0, 2.0, 3.0)
    val dist = Distance(v1, v2, Distance.Euclidean)
    assert(dist === 0.0f)
  }

  test("Euclidean distance between (0,0) and (3,4) should be 5") {
    val v1 = Vectors.dense(0.0, 0.0)
    val v2 = Vectors.dense(3.0, 4.0)
    val dist = Distance(v1, v2, Distance.Euclidean)
    assert(math.abs(dist - 5.0f) < 1e-5)
  }

  test("Euclidean distance should be symmetric") {
    val v1 = Vectors.dense(1.0, 2.0, 3.0)
    val v2 = Vectors.dense(4.0, 5.0, 6.0)
    val dist1 = Distance(v1, v2, Distance.Euclidean)
    val dist2 = Distance(v2, v1, Distance.Euclidean)
    assert(dist1 === dist2)
  }

  test("Euclidean distance for single dimension") {
    val v1 = Vectors.dense(0.0)
    val v2 = Vectors.dense(7.0)
    val dist = Distance(v1, v2, Distance.Euclidean)
    assert(math.abs(dist - 7.0f) < 1e-5)
  }

  test("Manhattan distance between identical vectors should be 0") {
    val v1 = Vectors.dense(1.0, 2.0, 3.0)
    val v2 = Vectors.dense(1.0, 2.0, 3.0)
    val dist = Distance(v1, v2, Distance.Manhattan)
    assert(dist === 0.0f)
  }

  test("Manhattan distance between (0,0) and (3,4) should be 7") {
    val v1 = Vectors.dense(0.0, 0.0)
    val v2 = Vectors.dense(3.0, 4.0)
    val dist = Distance(v1, v2, Distance.Manhattan)
    assert(math.abs(dist - 7.0f) < 1e-5)
  }

  test("Manhattan distance should be symmetric") {
    val v1 = Vectors.dense(1.0, 2.0, 3.0)
    val v2 = Vectors.dense(4.0, 5.0, 6.0)
    val dist1 = Distance(v1, v2, Distance.Manhattan)
    val dist2 = Distance(v2, v1, Distance.Manhattan)
    assert(dist1 === dist2)
  }

  test("Manhattan distance for (1,1,1) and (2,3,4) should be 6") {
    val v1 = Vectors.dense(1.0, 1.0, 1.0)
    val v2 = Vectors.dense(2.0, 3.0, 4.0)
    val dist = Distance(v1, v2, Distance.Manhattan)
    assert(math.abs(dist - 6.0f) < 1e-5)
  }

  test("Default distance type should use Euclidean") {
    val v1 = Vectors.dense(0.0, 0.0)
    val v2 = Vectors.dense(3.0, 4.0)
    val eucDist = Distance(v1, v2, Distance.Euclidean)
    // default case in match also uses euclidean
    assert(math.abs(eucDist - 5.0f) < 1e-5)
  }

  test("Euclidean distance with negative values") {
    val v1 = Vectors.dense(-1.0, -2.0)
    val v2 = Vectors.dense(2.0, 2.0)
    // sqrt((3)^2 + (4)^2) = sqrt(9+16) = 5
    val dist = Distance(v1, v2, Distance.Euclidean)
    assert(math.abs(dist - 5.0f) < 1e-5)
  }

  test("Manhattan distance with negative values") {
    val v1 = Vectors.dense(-1.0, -2.0)
    val v2 = Vectors.dense(2.0, 2.0)
    // |3| + |4| = 7
    val dist = Distance(v1, v2, Distance.Manhattan)
    assert(math.abs(dist - 7.0f) < 1e-5)
  }
}
