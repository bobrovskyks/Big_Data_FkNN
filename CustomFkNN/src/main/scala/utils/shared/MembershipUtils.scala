package utils.shared

/**
 * Shared utilities for fuzzy membership calculation used by both
 * the global (GAHS) and local (LHS) approaches.
 */
object MembershipUtils {

  /**
   * Compute fuzzy membership vector for a sample given its class label
   * and the neighbor-count vector (how many of k neighbors belong to each class).
   *
   * Formula per class t:
   *   if label == t: 0.51 + (neighborCount(t) / k) * 0.49
   *   else:          (neighborCount(t) / k) * 0.49
   *
   * @param neighborCounts array where element t = number of k-NN neighbors with class t
   * @param label          the true class label of the sample
   * @param k              number of neighbors
   * @param numClasses     number of classes
   * @return membership vector of length numClasses
   */
  def computeMembership(neighborCounts: Array[Double], label: Double, k: Int, numClasses: Int): Array[Double] = {
    val membership = new Array[Double](numClasses)
    var t = 0
    while (t < numClasses) {
      if (label == t)
        membership(t) = 0.51 + (neighborCounts(t) / k.toDouble) * 0.49
      else
        membership(t) = (neighborCounts(t) / k.toDouble) * 0.49
      t += 1
    }
    membership
  }
}
