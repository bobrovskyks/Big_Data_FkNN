package org.apache.spark.ml.HS_FkNN

import org.apache.spark.ml.HS_FkNN.HS_FkNN.{ RowWithVector, VectorWithNorm }
import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.util.random.XORShiftRandom

/**
 * Holds the pivot-selection and radius-computation results shared by
 * MetricTree, SpillTree, and HybridTree builders.
 */
private[HS_FkNN] case class TreeBuildContext(
  leftPivot: VectorWithNorm,
  rightPivot: VectorWithNorm,
  pivot: VectorWithNorm,
  radius: Double,
  rand: XORShiftRandom
)

/**
 * Shared tree-building helpers that factor out the common pivot-selection
 * and radius-computation logic duplicated across MetricTree.build,
 * SpillTree.build, and HybridTree.build.
 */
private[HS_FkNN] object TreeBuilder {

  /**
   * Select pivots and compute radius from data.
   *
   * Returns None when all points are identical (caller should create a Leaf).
   * Returns Some(TreeBuildContext) otherwise.
   */
  def selectPivots(data: IndexedSeq[RowWithVector], seed: Long): Option[TreeBuildContext] = {
    val size = data.size
    val rand = new XORShiftRandom(seed)
    val randomPivot = data(rand.nextInt(size)).vector
    val leftPivot = data.maxBy(v => randomPivot.fastSquaredDistance(v.vector)).vector

    if (leftPivot == randomPivot) {
      None
    } else {
      val rightPivot = data.maxBy(v => leftPivot.fastSquaredDistance(v.vector)).vector
      val pivot = new VectorWithNorm(
        Vectors.fromBreeze((leftPivot.vector.asBreeze + rightPivot.vector.asBreeze) / 2.0)
      )
      val radius = math.sqrt(data.map(v => pivot.fastSquaredDistance(v.vector)).max)
      Some(TreeBuildContext(leftPivot, rightPivot, pivot, radius, rand))
    }
  }

  /**
   * Create a Leaf for the degenerate case where all points coincide.
   */
  def degenerateLeaf(data: IndexedSeq[RowWithVector], seed: Long): Leaf = {
    val rand = new XORShiftRandom(seed)
    val randomPivot = data(rand.nextInt(data.size)).vector
    Leaf(data, randomPivot, 0.0)
  }
}
