package org.apache.spark.mllib.classification.LHS_FkNN

import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.ml.feature.LabeledPoint
import org.junit.runner.RunWith
import org.scalatest.FunSuite
import org.scalatest.junit.JUnitRunner
import scala.collection.mutable.ArrayBuffer

@RunWith(classOf[JUnitRunner])
class KNNSuite extends FunSuite {

  private def createTrainSet(): ArrayBuffer[LabeledPoint] = {
    val train = new ArrayBuffer[LabeledPoint]()
    train += LabeledPoint(0.0, Vectors.dense(0.0, 0.0))
    train += LabeledPoint(0.0, Vectors.dense(1.0, 0.0))
    train += LabeledPoint(1.0, Vectors.dense(5.0, 5.0))
    train += LabeledPoint(1.0, Vectors.dense(6.0, 5.0))
    train
  }

  test("KNN neighbors should return k nearest neighbors") {
    val train = createTrainSet()
    val knn = new KNN(train, k = 2, distanceType = Distance.Euclidean, numClass = 2)
    val query = Vectors.dense(0.5, 0.0)

    val result = knn.neighbors(query)
    assert(result.length === 2)
    // Two closest are (0,0) and (1,0)
    assert(result(0)(1) === 0.0f) // class 0
    assert(result(1)(1) === 0.0f) // class 0
  }

  test("KNN neighbors should return correct distances") {
    val train = createTrainSet()
    val knn = new KNN(train, k = 2, distanceType = Distance.Euclidean, numClass = 2)
    val query = Vectors.dense(0.0, 0.0)

    val result = knn.neighbors(query)
    // Closest non-self should be (1,0) at distance 1.0
    // Since (0,0) has dist=0 and is skipped (dist > 0d check)
    assert(result(0)(0) > 0.0f) // distance should be positive
  }

  test("KNN with Manhattan distance should compute correctly") {
    val train = new ArrayBuffer[LabeledPoint]()
    train += LabeledPoint(0.0, Vectors.dense(0.0, 0.0))
    train += LabeledPoint(1.0, Vectors.dense(3.0, 4.0))
    train += LabeledPoint(0.0, Vectors.dense(1.0, 1.0))

    val knn = new KNN(train, k = 1, distanceType = Distance.Manhattan, numClass = 2)
    val query = Vectors.dense(1.0, 0.0)

    val result = knn.neighbors(query)
    // Manhattan distances: (0,0)->1, (3,4)->6, (1,1)->1
    // Closest with dist > 0 is (0,0) or (1,1) with dist=1
    assert(result.length === 1)
    assert(math.abs(result(0)(0) - 1.0f) < 1e-5)
  }

  test("KNN with k=1 should return single nearest neighbor") {
    val train = createTrainSet()
    val knn = new KNN(train, k = 1, distanceType = Distance.Euclidean, numClass = 2)
    val query = Vectors.dense(5.5, 5.0)

    val result = knn.neighbors(query)
    assert(result.length === 1)
    assert(result(0)(1) === 1.0f) // class 1 (closest is (5,5) or (6,5))
  }

  test("KNN with k=4 should return all training points") {
    val train = createTrainSet()
    val knn = new KNN(train, k = 4, distanceType = Distance.Euclidean, numClass = 2)
    val query = Vectors.dense(3.0, 3.0)

    val result = knn.neighbors(query)
    assert(result.length === 4)
    // All distances should be positive since query != any train point
    result.foreach(r => assert(r(0) > 0.0f))
  }

  test("KNN neighbors distances should be sorted ascending") {
    val train = createTrainSet()
    val knn = new KNN(train, k = 3, distanceType = Distance.Euclidean, numClass = 2)
    val query = Vectors.dense(2.0, 2.0)

    val result = knn.neighbors(query)
    for (i <- 0 until result.length - 1) {
      assert(result(i)(0) <= result(i + 1)(0))
    }
  }
}
