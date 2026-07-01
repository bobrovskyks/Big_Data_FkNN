package org.apache.spark.ml.HS_FkNN

import org.apache.spark.ml.HS_FkNN.HS_FkNN.{VectorWithNorm, RowWithVector}
import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.sql.Row
import org.junit.runner.RunWith
import org.scalatest.FunSuite
import org.scalatest.junit.JUnitRunner

@RunWith(classOf[JUnitRunner])
class VectorWithNormSuite extends FunSuite {

  test("VectorWithNorm should compute correct norm") {
    val v = new VectorWithNorm(Vectors.dense(3.0, 4.0))
    assert(math.abs(v.norm - 5.0) < 1e-10)
  }

  test("VectorWithNorm of zero vector should have norm 0") {
    val v = new VectorWithNorm(Vectors.dense(0.0, 0.0, 0.0))
    assert(v.norm === 0.0)
  }

  test("VectorWithNorm of unit vector should have norm 1") {
    val v = new VectorWithNorm(Vectors.dense(1.0, 0.0, 0.0))
    assert(math.abs(v.norm - 1.0) < 1e-10)
  }

  test("fastSquaredDistance between identical vectors should be 0") {
    val v1 = new VectorWithNorm(Vectors.dense(1.0, 2.0, 3.0))
    val v2 = new VectorWithNorm(Vectors.dense(1.0, 2.0, 3.0))
    assert(v1.fastSquaredDistance(v2) < 1e-10)
  }

  test("fastSquaredDistance between (0,0) and (3,4) should be 25") {
    val v1 = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val v2 = new VectorWithNorm(Vectors.dense(3.0, 4.0))
    assert(math.abs(v1.fastSquaredDistance(v2) - 25.0) < 1e-10)
  }

  test("fastSquaredDistance should be symmetric") {
    val v1 = new VectorWithNorm(Vectors.dense(1.0, 2.0, 3.0))
    val v2 = new VectorWithNorm(Vectors.dense(4.0, 5.0, 6.0))
    assert(math.abs(v1.fastSquaredDistance(v2) - v2.fastSquaredDistance(v1)) < 1e-10)
  }

  test("fastDistance between (0,0) and (3,4) should be 5") {
    val v1 = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val v2 = new VectorWithNorm(Vectors.dense(3.0, 4.0))
    assert(math.abs(v1.fastDistance(v2) - 5.0) < 1e-10)
  }

  test("VectorWithNorm can be created with explicit norm") {
    val v = VectorWithNorm(Vectors.dense(3.0, 4.0), 5.0)
    assert(v.norm === 5.0)
    assert(v.vector === Vectors.dense(3.0, 4.0))
  }

  test("RowWithVector should store both vector and row") {
    val vec = Vectors.dense(1.0, 2.0)
    val row = Row(1.0)
    val rwv = new RowWithVector(vec, row)
    assert(rwv.vector.vector === vec)
    assert(rwv.row === row)
  }
}
