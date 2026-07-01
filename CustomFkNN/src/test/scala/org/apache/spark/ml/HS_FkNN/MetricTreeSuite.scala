package org.apache.spark.ml.HS_FkNN

import org.apache.spark.ml.HS_FkNN.HS_FkNN.{VectorWithNorm, RowWithVector}
import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.sql.Row
import org.junit.runner.RunWith
import org.scalatest.FunSuite
import org.scalatest.junit.JUnitRunner

@RunWith(classOf[JUnitRunner])
class MetricTreeSuite extends FunSuite {

  private def makeRowWithVector(values: Double*): RowWithVector = {
    val vec = Vectors.dense(values.toArray)
    new RowWithVector(vec, Row(0.0))
  }

  test("Empty tree should have size 0") {
    assert(Empty.size === 0)
  }

  test("Empty tree should have leafCount 0") {
    assert(Empty.leafCount === 0)
  }

  test("Empty tree iterator should be empty") {
    assert(Empty.iterator.isEmpty)
  }

  test("Empty tree query should return empty candidates") {
    val query = Vectors.dense(1.0, 2.0)
    val result = Empty.query(query, 3)
    assert(result.isEmpty)
  }

  test("MetricTree.build with empty data should return Empty") {
    val tree = MetricTree.build(IndexedSeq.empty)
    assert(tree === Empty)
  }

  test("MetricTree.build with single point should return Leaf") {
    val data = IndexedSeq(makeRowWithVector(1.0, 2.0))
    val tree = MetricTree.build(data)
    assert(tree.isInstanceOf[Leaf])
    assert(tree.size === 1)
  }

  test("MetricTree.build with multiple points should create a tree") {
    val data = IndexedSeq(
      makeRowWithVector(0.0, 0.0),
      makeRowWithVector(1.0, 0.0),
      makeRowWithVector(0.0, 1.0),
      makeRowWithVector(1.0, 1.0),
      makeRowWithVector(5.0, 5.0)
    )
    val tree = MetricTree.build(data, leafSize = 2)
    assert(tree.size === 5)
  }

  test("MetricTree query should find nearest neighbor") {
    val data = IndexedSeq(
      makeRowWithVector(0.0, 0.0),
      makeRowWithVector(1.0, 0.0),
      makeRowWithVector(5.0, 5.0),
      makeRowWithVector(10.0, 10.0)
    )
    val tree = MetricTree.build(data, leafSize = 1)
    val query = Vectors.dense(0.5, 0.0)
    val result = tree.query(query, 1)

    assert(result.nonEmpty)
    val nearest = result.minBy(_._2)
    // Closest point to (0.5, 0) is either (0,0) at dist 0.5 or (1,0) at dist 0.5
    assert(nearest._2 <= 0.5 + 1e-10)
  }

  test("MetricTree query with k=3 should return 3 nearest neighbors") {
    val data = IndexedSeq(
      makeRowWithVector(0.0, 0.0),
      makeRowWithVector(1.0, 0.0),
      makeRowWithVector(2.0, 0.0),
      makeRowWithVector(3.0, 0.0),
      makeRowWithVector(100.0, 100.0)
    )
    val tree = MetricTree.build(data, leafSize = 1)
    val query = Vectors.dense(0.0, 0.0)
    val result = tree.query(query, 3)

    assert(result.size === 3)
    val distances = result.map(_._2).toSeq.sorted
    assert(distances(0) < 1e-10) // (0,0) itself
    assert(math.abs(distances(1) - 1.0) < 1e-10) // (1,0)
    assert(math.abs(distances(2) - 2.0) < 1e-10) // (2,0)
  }

  test("Leaf should contain all its data points") {
    val data = IndexedSeq(
      makeRowWithVector(1.0, 2.0),
      makeRowWithVector(3.0, 4.0)
    )
    val leaf = Leaf(data)
    assert(leaf.size === 2)
    assert(leaf.leafCount === 1)
    assert(leaf.iterator.toSeq.length === 2)
  }

  test("Leaf query should find nearest point by brute force") {
    val data = IndexedSeq(
      makeRowWithVector(0.0, 0.0),
      makeRowWithVector(10.0, 10.0)
    )
    val leaf = Leaf(data)
    val query = Vectors.dense(1.0, 1.0)
    val result = leaf.query(query, 1)
    val nearest = result.minBy(_._2)
    // (0,0) is closer to (1,1) than (10,10)
    assert(nearest._1.vector.vector === Vectors.dense(0.0, 0.0))
  }

  test("SpillTree.build with empty data should return Empty") {
    val tree = SpillTree.build(IndexedSeq.empty, tau = 0.5)
    assert(tree === Empty)
  }

  test("SpillTree.build with single point should return Leaf") {
    val data = IndexedSeq(makeRowWithVector(1.0, 2.0))
    val tree = SpillTree.build(data, tau = 0.5)
    assert(tree.isInstanceOf[Leaf])
  }

  test("SpillTree.build should create tree with overlap") {
    val data = IndexedSeq(
      makeRowWithVector(0.0, 0.0),
      makeRowWithVector(1.0, 1.0),
      makeRowWithVector(5.0, 5.0),
      makeRowWithVector(6.0, 6.0),
      makeRowWithVector(10.0, 10.0)
    )
    val tree = SpillTree.build(data, leafSize = 2, tau = 0.1)
    assert(tree.size >= 5)
  }

  test("HybridTree.build with empty data should return Empty") {
    val tree = HybridTree.build(IndexedSeq.empty, tau = 0.5)
    assert(tree === Empty)
  }

  test("HybridTree.build with single point should return Leaf") {
    val data = IndexedSeq(makeRowWithVector(1.0, 2.0))
    val tree = HybridTree.build(data, tau = 0.5)
    assert(tree.isInstanceOf[Leaf])
  }

  test("HybridTree.build with rho=0 should always use MetricTree") {
    val data = IndexedSeq(
      makeRowWithVector(0.0, 0.0),
      makeRowWithVector(1.0, 0.0),
      makeRowWithVector(2.0, 0.0),
      makeRowWithVector(3.0, 0.0)
    )
    val tree = HybridTree.build(data, leafSize = 1, tau = 100.0, rho = 0.0)
    // with rho=0, it should always build MetricTree nodes
    assert(tree.size === 4)
  }

  test("tree iterator should contain all data points") {
    val data = IndexedSeq(
      makeRowWithVector(0.0, 0.0),
      makeRowWithVector(1.0, 1.0),
      makeRowWithVector(2.0, 2.0),
      makeRowWithVector(3.0, 3.0)
    )
    val tree = MetricTree.build(data, leafSize = 2)
    assert(tree.iterator.toSeq.length === 4)
  }
}
