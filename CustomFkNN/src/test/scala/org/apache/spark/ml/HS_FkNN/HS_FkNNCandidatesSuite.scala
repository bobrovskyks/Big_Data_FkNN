package org.apache.spark.ml.HS_FkNN

import org.apache.spark.ml.HS_FkNN.HS_FkNN.{VectorWithNorm, RowWithVector}
import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.sql.Row
import org.junit.runner.RunWith
import org.scalatest.FunSuite
import org.scalatest.junit.JUnitRunner

@RunWith(classOf[JUnitRunner])
class HS_FkNNCandidatesSuite extends FunSuite {

  private def makeRowWithVector(values: Double*): RowWithVector = {
    val vec = Vectors.dense(values.toArray)
    new RowWithVector(vec, Row(0.0))
  }

  test("empty candidates should be notFull") {
    val query = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val candidates = new HS_FkNNCandidates(query, 3)
    assert(candidates.notFull === true)
  }

  test("candidates should be full after k insertions") {
    val query = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val candidates = new HS_FkNNCandidates(query, 2)

    val v1 = makeRowWithVector(1.0, 0.0)
    val v2 = makeRowWithVector(2.0, 0.0)

    candidates.insert(v1, 1.0)
    candidates.insert(v2, 2.0)

    assert(candidates.notFull === false)
  }

  test("maxDistance should return the farthest distance in candidates") {
    val query = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val candidates = new HS_FkNNCandidates(query, 3)

    candidates.insert(makeRowWithVector(1.0, 0.0), 1.0)
    candidates.insert(makeRowWithVector(3.0, 0.0), 3.0)
    candidates.insert(makeRowWithVector(2.0, 0.0), 2.0)

    assert(candidates.maxDistance === 3.0)
  }

  test("maxDistance of empty candidates should be 0") {
    val query = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val candidates = new HS_FkNNCandidates(query, 3)
    assert(candidates.maxDistance === 0.0)
  }

  test("insert should evict farthest when full") {
    val query = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val candidates = new HS_FkNNCandidates(query, 2)

    candidates.insert(makeRowWithVector(5.0, 0.0), 5.0)
    candidates.insert(makeRowWithVector(3.0, 0.0), 3.0)
    candidates.insert(makeRowWithVector(1.0, 0.0), 1.0)

    // After inserting 3 items into k=2, should have kept closest 2
    val results = candidates.toIterable.toSeq.map(_._2).sorted
    assert(results.length === 2)
    assert(results(0) === 1.0)
    assert(results(1) === 3.0)
  }

  test("tryInsert should not insert if full and distance >= maxDistance") {
    val query = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val candidates = new HS_FkNNCandidates(query, 2)

    candidates.insert(makeRowWithVector(1.0, 0.0), 1.0)
    candidates.insert(makeRowWithVector(2.0, 0.0), 2.0)

    val farPoint = makeRowWithVector(10.0, 0.0)
    candidates.tryInsert(farPoint)

    val results = candidates.toIterable.toSeq.map(_._2).sorted
    assert(results.length === 2)
    assert(results(1) === 2.0)
  }

  test("tryInsert should insert if distance < maxDistance") {
    val query = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val candidates = new HS_FkNNCandidates(query, 2)

    candidates.insert(makeRowWithVector(5.0, 0.0), 5.0)
    candidates.insert(makeRowWithVector(3.0, 0.0), 3.0)

    val closePoint = makeRowWithVector(1.0, 0.0)
    candidates.tryInsert(closePoint)

    val results = candidates.toIterable.toSeq.map(_._2).sorted
    assert(results.length === 2)
    assert(results(0) === 1.0)
  }

  test("toIterable should return all inserted candidates") {
    val query = new VectorWithNorm(Vectors.dense(0.0, 0.0))
    val candidates = new HS_FkNNCandidates(query, 5)

    candidates.insert(makeRowWithVector(1.0, 0.0), 1.0)
    candidates.insert(makeRowWithVector(2.0, 0.0), 2.0)
    candidates.insert(makeRowWithVector(3.0, 0.0), 3.0)

    assert(candidates.toIterable.size === 3)
  }
}
