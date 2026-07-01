package utils.keel

import org.junit.runner.RunWith
import org.scalatest.FunSuite
import org.scalatest.junit.JUnitRunner

@RunWith(classOf[JUnitRunner])
class KeelParserSuite extends FunSuite {

  test("getLabels should extract labels from a string with curly braces") {
    val parser = new KeelParser()
    val result = parser.getLabels("@attribute class {positive, negative}")
    assert(result.length === 2)
    assert(result(0) === "positive")
    assert(result(1) === "negative")
  }

  test("getLabels should handle multiple labels") {
    val parser = new KeelParser()
    val result = parser.getLabels("@attribute class {class1, class2, class3, class4}")
    assert(result.length === 4)
    assert(result(0) === "class1")
    assert(result(1) === "class2")
    assert(result(2) === "class3")
    assert(result(3) === "class4")
  }

  test("getLabels should trim spaces from labels") {
    val parser = new KeelParser()
    val result = parser.getLabels("@attribute class { a , b , c }")
    assert(result.length === 3)
    assert(result(0) === "a")
    assert(result(1) === "b")
    assert(result(2) === "c")
  }

  test("getRange should extract min and max from a string with brackets") {
    val parser = new KeelParser()
    val result = parser.getRange("@attribute feature1 real [0.0, 1.0]")
    assert(result.length === 2)
    assert(result(0) === 0.0)
    assert(result(1) === 1.0)
  }

  test("getRange should handle negative values") {
    val parser = new KeelParser()
    val result = parser.getRange("@attribute feature2 real [-10.5, 100.5]")
    assert(result.length === 2)
    assert(result(0) === -10.5)
    assert(result(1) === 100.5)
  }

  test("parserToDouble should normalize a numeric value") {
    val parser = new KeelParser()
    parser.conv = Array(
      Map("min" -> 0.0, "max" -> 10.0),
      Map("min" -> 0.0, "max" -> 100.0),
      Map("positive" -> 0.0, "negative" -> 1.0)
    )
    parser.numFeatures = 3

    val result = parser.parserToDouble("5.0,50.0,positive")
    assert(result.length === 3)
    assert(result(0) === 0.5)
    assert(result(1) === 0.5)
    assert(result(2) === 0.0)
  }

  test("parserToDouble should handle missing values with ?") {
    val parser = new KeelParser()
    parser.conv = Array(
      Map("min" -> 0.0, "max" -> 10.0),
      Map("min" -> 0.0, "max" -> 100.0)
    )
    parser.numFeatures = 2

    val result = parser.parserToDouble("?,50.0")
    assert(result(0) === -1.0)
    assert(result(1) === 0.5)
  }

  test("parserToDouble should handle no-bound values") {
    val parser = new KeelParser()
    parser.conv = Array(
      Map("no-bound" -> 0.0),
      Map("min" -> 0.0, "max" -> 10.0)
    )
    parser.numFeatures = 2

    val result = parser.parserToDouble("3.14,5.0")
    assert(result(0) === 3.14)
    assert(result(1) === 0.5)
  }

  test("denormalizeReal should reverse normalization for bounded values") {
    val parser = new KeelParser()
    parser.conv = Array(
      Map("min" -> 0.0, "max" -> 10.0),
      Map("min" -> -5.0, "max" -> 5.0)
    )

    val result0 = parser.denormalizeReal(0, 0.5)
    assert(result0 === "5.0")

    val result1 = parser.denormalizeReal(1, 0.0)
    assert(result1 === "-5.0")

    val result2 = parser.denormalizeReal(1, 1.0)
    assert(result2 === "5.0")
  }

  test("denormalizeReal should handle no-bound values") {
    val parser = new KeelParser()
    parser.conv = Array(Map("no-bound" -> 0.0))

    val result = parser.denormalizeReal(0, 42.0)
    assert(result === "42.0")
  }

  test("getNumClassFromHeader should return numClass") {
    val parser = new KeelParser()
    parser.numClass = 3
    assert(parser.getNumClassFromHeader() === 3)
  }

  test("getNumFeaturesFromHeader should return numFeatures - 1") {
    val parser = new KeelParser()
    parser.numFeatures = 5
    assert(parser.getNumFeaturesFromHeader() === 4)
  }

  test("getIfCategorical should return isCategorical array") {
    val parser = new KeelParser()
    parser.isCategorical = Array(true, false, true)
    val result = parser.getIfCategorical()
    assert(result.length === 3)
    assert(result(0) === true)
    assert(result(1) === false)
    assert(result(2) === true)
  }

  test("getIfCategoricalJava should convert to Java Boolean array") {
    val parser = new KeelParser()
    parser.isCategorical = Array(true, false, true)
    val result = parser.getIfCategoricalJava()
    assert(result.length === 3)
    assert(result(0) === java.lang.Boolean.TRUE)
    assert(result(1) === java.lang.Boolean.FALSE)
    assert(result(2) === java.lang.Boolean.TRUE)
  }

  test("parserToDouble should handle categorical features correctly") {
    val parser = new KeelParser()
    parser.conv = Array(
      Map("low" -> 0.0, "medium" -> 0.5, "high" -> 1.0),
      Map("min" -> 0.0, "max" -> 100.0),
      Map("yes" -> 0.0, "no" -> 1.0)
    )
    parser.numFeatures = 3

    val result = parser.parserToDouble("medium,75.0,no")
    assert(result(0) === 0.5)
    assert(result(1) === 0.75)
    assert(result(2) === 1.0)
  }
}
