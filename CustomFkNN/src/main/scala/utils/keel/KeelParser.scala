package utils.keel

import org.apache.spark.SparkContext
import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.ml.linalg.VectorUDT
import org.apache.spark.ml.feature.LabeledPoint

/**
 * Gets the information from the header in order to normalize or parser to LabeledPoint or Array[Double] a data set.
 */
class KeelParser extends Serializable {

  var conv: Array[Map[String, Double]] = null
  var isCategorical: Array[Boolean] = null
  var numClass: Int = 0
  var numFeatures: Int = 0

  /**
   * Constructor.
   *
   * @param sc SparkContext
   * @param file Path to the file. String.
   */
  def this(sc: SparkContext, file: String) {
    this()
    calculateParserFromHeader(sc, file)
  }

  /**
   * Get the labels of a feature or the main class as Array[String].
   *
   * @param str string to parser
   */
  def getLabels(str: String): Array[String] = {
    val openBrace = str.indexOf("{")
    val closeBrace = str.indexOf("}")
    if (openBrace < 0 || closeBrace < 0 || closeBrace <= openBrace) {
      throw new IllegalArgumentException(
        s"Cannot parse labels from line: '$str'. Expected format containing '{label1, label2, ...}'.")
    }
    val result = str.substring(openBrace + 1, closeBrace).replaceAll(" ", "").split(",")
    if (result.isEmpty || (result.length == 1 && result(0).isEmpty)) {
      throw new IllegalArgumentException(
        s"No labels found in line: '$str'. Braces are empty.")
    }
    result
  }

  /**
   * Get the min and max of a feature as a Array[Double].
   *
   * @param str string to parser
   */
  def getRange(str: String): Array[Double] = {
    val openBracket = str.indexOf("[")
    val closeBracket = str.indexOf("]")
    if (openBracket < 0 || closeBracket < 0 || closeBracket <= openBracket) {
      throw new IllegalArgumentException(
        s"Cannot parse range from line: '$str'. Expected format containing '[min, max]'.")
    }
    val aux = str.substring(openBracket + 1, closeBracket).replaceAll(" ", "").split(",")
    if (aux.length < 2) {
      throw new IllegalArgumentException(
        s"Range must contain two values [min, max], but found ${aux.length} value(s) in line: '$str'.")
    }
    val result = new Array[Double](2)
    try {
      result(0) = aux(0).toDouble
      result(1) = aux(1).toDouble
    } catch {
      case e: NumberFormatException =>
        throw new IllegalArgumentException(
          s"Cannot parse numeric range values from '${aux(0)}' and '${aux(1)}' in line: '$str'.", e)
    }
    result
  }

  /**
   * Calculate the information necessary for parser with function parserToDouble.
   *
   * @param sc The SparkContext
   * @param file path of the header
   */
  def calculateParserFromHeader(sc: SparkContext, file: String) = {
    //Reading header. Each element is a line
    val header = sc.textFile(file)
    var linesHeader = header.collect
    var className = "CLASS"

    //Calculate number of featires + 1 for the class
    numFeatures = 0
    for (i <- 0 to (linesHeader.length - 1)) {
      if (linesHeader(i).toUpperCase().contains("@INPUTS")) {
        numFeatures = linesHeader(i).length - linesHeader(i).replaceAllLiterally(",", "").length + 2
      } else if (linesHeader(i).toUpperCase().contains("@OUTPUTS")) {
        className = linesHeader(i).split(" ")(1).toUpperCase()
      }
    } //end for

    if (numFeatures == 0) {
      throw new IllegalArgumentException(
        s"Could not determine number of features from header file '$file'. " +
        "No @INPUTS line found in the header.")
    }

    //Calculate transformation to normalize and erase categorical features
    conv = new Array[Map[String, Double]](numFeatures)
    isCategorical = new Array[Boolean](numFeatures)

    for (i <- 0 to numFeatures - 1) {
      conv(i) = Map()
      isCategorical(i) = false
    }

    var auxParserClasses = 0.0
    var auxNumFeature = 0
    for (i <- 0 to (linesHeader.length - 1)) {
      if (linesHeader(i).toUpperCase().contains("@ATTRIBUTE " + className)) {
        numClass = linesHeader(i).length - linesHeader(i).replaceAllLiterally(",", "").length + 1
        val labelsClasses = getLabels(linesHeader(i)) //Array of String with the labels of the objective variable
        for (key <- labelsClasses) { //Calculate map for parser label classes
          conv(numFeatures - 1) += (key -> auxParserClasses)
          isCategorical(auxNumFeature) = true
          auxParserClasses = auxParserClasses + 1
        }
      } else if (linesHeader(i).toUpperCase().contains("[")) { //Real or integer feature
        val range = getRange(linesHeader(i)) //Min and max of the feature
        conv(auxNumFeature) += ("min" -> range(0), "max" -> range(1)) //Do the parser for this feature
        isCategorical(auxNumFeature) = false
        auxNumFeature = auxNumFeature + 1 //Increase for the next feature
      } else if (linesHeader(i).toUpperCase().contains("{") && !(linesHeader(i).toUpperCase().contains("@ATTRIBUTE CLASS"))) {
        val labelsClasses = getLabels(linesHeader(i)) //Array String with the labels of the feature
        val size = labelsClasses.length

        //Calculate the increase. If categorical variable only have a value (WTF) it must do 0 and the increase 1. Dont /0
        var inc: Double = 0.0
        if (size == 1) {
          inc = 1.0
        } else {
          inc = 1.0 / (size - 1.0)
        }

        for (i <- 0 to labelsClasses.length - 1) { //Map to parser the label class
          conv(auxNumFeature) += (labelsClasses(i) -> i * inc)
        }
        isCategorical(auxNumFeature) = true

        auxNumFeature = auxNumFeature + 1
      } else if (linesHeader(i).toUpperCase().contains("REAL") && !(linesHeader(i).toUpperCase().contains("@ATTRIBUTE CLASS"))) {
        conv(auxNumFeature) += ("no-bound" -> 0, "no-bound" -> 0) //Do the parser for this feature
        isCategorical(auxNumFeature) = false
        auxNumFeature = auxNumFeature + 1 //Increase for the next feature
      }
    } //end for

  }

  /**
   * Parser a line(String) to a Array[Double].
   *
   * @param conv Array[Map] with the information to parser
   * @param line The string to be parsed
   */
  def parserToDouble(line: String): Array[Double] = {
    if (conv == null) {
      throw new IllegalStateException(
        "Parser has not been initialized. Call calculateParserFromHeader before parsing data.")
    }
    val size = conv.length
    var result: Array[Double] = new Array[Double](size)

    //Change the line to Array[String]
    val auxArray = line.split(",")
    if (auxArray.length < size) {
      throw new IllegalArgumentException(
        s"Data line has ${auxArray.length} fields but expected at least $size. Line: '${line.take(100)}'.")
    }

    //Iterate over the array parsing to double each element with the knowlegde of the header
    for (i <- 0 to size - 1) {
      if (auxArray(i).trim == "?") {
        result(i) = -1
      } else if (conv(i).contains("min") && conv(i).contains("max") && (conv(i).size == 2)) {
        val minVal = conv(i).getOrElse("min", throw new IllegalStateException(
          s"Missing 'min' key in conversion map for feature $i."))
        val maxVal = conv(i).getOrElse("max", throw new IllegalStateException(
          s"Missing 'max' key in conversion map for feature $i."))
        val range = maxVal - minVal
        if (range == 0.0) {
          result(i) = 0.0
        } else {
          try {
            result(i) = (auxArray(i).trim.toDouble - minVal) / range
          } catch {
            case e: NumberFormatException =>
              throw new IllegalArgumentException(
                s"Cannot parse numeric value '${auxArray(i).trim}' for feature $i in line: '${line.take(100)}'.", e)
          }
        }
      } else if (conv(i).contains("no-bound")) {
        try {
          result(i) = auxArray(i).trim.toDouble
        } catch {
          case e: NumberFormatException =>
            throw new IllegalArgumentException(
              s"Cannot parse numeric value '${auxArray(i).trim}' for feature $i in line: '${line.take(100)}'.", e)
        }
      } else {
        result(i) = conv(i).getOrElse(auxArray(i).trim,
          throw new IllegalArgumentException(
            s"Unknown categorical value '${auxArray(i).trim}' for feature $i. " +
            s"Known values: ${conv(i).keys.mkString(", ")}. Line: '${line.take(100)}'."))
      }
    }

    result
  }

  /**
   * Denormalize a double to String.
   *
   * @param pos Position of the Array
   * @param value Value to be parsed
   */
  def denormalizeReal(pos: Int, value: Double): String = {
    var result: String = ""

    if (conv(pos).contains("min") && conv(pos).contains("max") && (conv(pos).size == 2)) { //If dictionary have like key (only) min and max is real or integer, else, categorical
      result = (value * (conv(pos).get("max").get - conv(pos).get("min").get) + conv(pos).get("min").get).toString()
    } else if (conv(pos).contains("no-bound")) {
      result = value.toString()
    }

    result
  }

  /**
   * Parser a line(String) to a LabeledPoint.
   *
   * @param conv Array[Map] with the information to parser
   * @param line The string to be parsed
   */
  def parserToLabeledPoint(line: String): LabeledPoint = {
    var parsed = parserToDouble(line)
    val featureVector = Vectors.dense(parsed.init)
    val label = parsed.last
    val result = LabeledPoint(label, featureVector)

    result
  }

  /**
   * Parser a line(String) to a Vectors.
   *
   * @param conv Array[Map] with the information to parser
   * @param line The string to be parsed
   */
  def parserToVectors(line: String) = {
    var parsed = parserToDouble(line)
    val result = Vectors.dense(parsed)

    result
  }

  /**
   * Return the number of label from the objective class.
   *
   * @param conv Array[Map] with the information to parser
   * @param line The string to be parsed
   */
  def getNumClassFromHeader(): Int = {
    numClass
  }

  /**
   * Return the number of features.
   */
  def getNumFeaturesFromHeader(): Int = {
    numFeatures - 1
  }

  /**
   * Return structure necessary for parser.
   */
  def getParserFromHeader(): Array[Map[String, Double]] = {
    conv
  }

  /**
   * Return Array[Boolean]. True is a categorical feature. False is not.
   */
  def getIfCategoricalJava(): Array[java.lang.Boolean] = {
    var categoricalJava: Array[java.lang.Boolean] = new Array[java.lang.Boolean](isCategorical.length)
    for (i <- 0 until isCategorical.length) {
      categoricalJava(i) = isCategorical(i)
    }
    categoricalJava
  }

  /**
   * Return Array[Boolean]. True is a categorical feature. False is not.
   */
  def getIfCategorical(): Array[Boolean] = {
    isCategorical
  }

}