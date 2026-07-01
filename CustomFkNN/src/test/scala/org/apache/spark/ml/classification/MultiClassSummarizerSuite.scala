package org.apache.spark.ml.classification

import org.junit.runner.RunWith
import org.scalatest.FunSuite
import org.scalatest.junit.JUnitRunner

@RunWith(classOf[JUnitRunner])
class MultiClassSummarizerSuite extends FunSuite {

  test("empty summarizer should have 0 classes") {
    val summarizer = new MultiClassSummarizer()
    assert(summarizer.numClasses === 0)
  }

  test("empty summarizer should have 0 invalid count") {
    val summarizer = new MultiClassSummarizer()
    assert(summarizer.countInvalid === 0)
  }

  test("adding valid labels should increase numClasses") {
    val summarizer = new MultiClassSummarizer()
    summarizer.add(0.0)
    summarizer.add(1.0)
    summarizer.add(2.0)
    assert(summarizer.numClasses === 3)
  }

  test("adding same label multiple times should not increase numClasses") {
    val summarizer = new MultiClassSummarizer()
    summarizer.add(0.0)
    summarizer.add(0.0)
    summarizer.add(0.0)
    assert(summarizer.numClasses === 1)
  }

  test("negative labels should be counted as invalid") {
    val summarizer = new MultiClassSummarizer()
    summarizer.add(-1.0)
    assert(summarizer.countInvalid === 1)
    assert(summarizer.numClasses === 0)
  }

  test("fractional labels should be counted as invalid") {
    val summarizer = new MultiClassSummarizer()
    summarizer.add(0.5)
    assert(summarizer.countInvalid === 1)
    assert(summarizer.numClasses === 0)
  }

  test("histogram should reflect label weights") {
    val summarizer = new MultiClassSummarizer()
    summarizer.add(0.0, 1.0)
    summarizer.add(0.0, 2.0)
    summarizer.add(1.0, 3.0)
    val hist = summarizer.histogram
    assert(hist.length === 2)
    assert(hist(0) === 3.0)  // weight sum for class 0
    assert(hist(1) === 3.0)  // weight sum for class 1
  }

  test("histogram should have zeros for missing intermediate classes") {
    val summarizer = new MultiClassSummarizer()
    summarizer.add(0.0)
    summarizer.add(3.0)
    val hist = summarizer.histogram
    assert(hist.length === 4)
    assert(hist(0) === 1.0)
    assert(hist(1) === 0.0)
    assert(hist(2) === 0.0)
    assert(hist(3) === 1.0)
  }

  test("merge should combine two summarizers") {
    val s1 = new MultiClassSummarizer()
    s1.add(0.0, 1.0)
    s1.add(1.0, 2.0)

    val s2 = new MultiClassSummarizer()
    s2.add(0.0, 3.0)
    s2.add(2.0, 4.0)

    val merged = s1.merge(s2)
    assert(merged.numClasses === 3)
    val hist = merged.histogram
    assert(hist(0) === 4.0)
    assert(hist(1) === 2.0)
    assert(hist(2) === 4.0)
  }

  test("merge should combine invalid counts") {
    val s1 = new MultiClassSummarizer()
    s1.add(-1.0)

    val s2 = new MultiClassSummarizer()
    s2.add(-2.0)
    s2.add(0.5)

    val merged = s1.merge(s2)
    assert(merged.countInvalid === 3)
  }

  test("zero weight should not add to summarizer") {
    val summarizer = new MultiClassSummarizer()
    summarizer.add(0.0, 0.0)
    assert(summarizer.numClasses === 0)
  }

  test("default weight should be 1.0") {
    val summarizer = new MultiClassSummarizer()
    summarizer.add(0.0)
    val hist = summarizer.histogram
    assert(hist(0) === 1.0)
  }
}
