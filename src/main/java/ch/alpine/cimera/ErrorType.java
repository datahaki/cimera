// code by jph
package ch.alpine.cimera;

import ch.alpine.cicada.los.LossFunction;
import ch.alpine.cicada.los.MeanAbsoluteError;
import ch.alpine.cicada.los.SquaredErrorLoss;

public enum ErrorType {
  SQUARED(SquaredErrorLoss.INSTANCE),
  MEAN_ABSOLUTE(MeanAbsoluteError.INSTANCE);

  public final LossFunction lossFunction;

  ErrorType(LossFunction lossFunction) {
    this.lossFunction = lossFunction;
  }
}
