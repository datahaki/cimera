// code by gemini
package ch.alpine.cimera;

import ch.alpine.bridge.math.SI;
import ch.alpine.extern.Integers;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.io.MathematicaFormat;

public record BitMetrics(int tp, int fp, int fn, Scalar precision, Scalar recall, Scalar f1) {
  public static BitMetrics ofSingle(Tensor prediction, Tensor target) {
    int width = Integers.requireEquals(prediction.length(), target.length());
    int tp = 0;
    int fp = 0;
    int fn = 0;
    for (int j = 0; j < width; ++j) {
      int p = Scalars.intValueExact(prediction.Get(j));
      int t = Scalars.intValueExact(target.Get(j));
      if (p == 1 && t == 1)
        ++tp;
      else if (p == 1)
        ++fp;
      else if (t == 1)
        ++fn;
    }
    return fromCounts(tp, fp, fn);
  }

  public static BitMetrics of(Tensor predictions, Tensor targets) {
    int count = Integers.requireEquals(predictions.length(), targets.length());
    int tp = 0;
    int fp = 0;
    int fn = 0;
    for (int i = 0; i < count; ++i) {
      BitMetrics single = ofSingle(predictions.get(i), targets.get(i));
      tp += single.tp();
      fp += single.fp();
      fn += single.fn();
    }
    return fromCounts(tp, fp, fn);
  }

  private static BitMetrics fromCounts(int tp, int fp, int fn) {
    Scalar precision = tp + fp == 0 ? RealScalar.ZERO : Rational.of(tp, tp + fp);
    Scalar recall = tp + fn == 0 ? RealScalar.ZERO : Rational.of(tp, tp + fn);
    int f1Denom = 2 * tp + fp + fn;
    Scalar f1 = f1Denom == 0 ? RealScalar.ZERO : Rational.of(2 * tp, f1Denom);
    return new BitMetrics(tp, fp, fn, precision, recall, f1);
  }

  @Override
  public final String toString() {
    return MathematicaFormat.concise("BitMetrics", //
        "tp=" + tp, //
        "fp=" + fp, //
        "fn=" + fn, //
        "prec=" + SI.PERCENT.unitConvert(precision).maps(DecimalForm._1), //
        "recall=" + SI.PERCENT.unitConvert(recall).maps(DecimalForm._1), //
        "f1=" + SI.PERCENT.unitConvert(f1).maps(DecimalForm._1));
  }
}
