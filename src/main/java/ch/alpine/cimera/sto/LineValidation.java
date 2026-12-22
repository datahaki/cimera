// code by jph
package ch.alpine.cimera.sto;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

@FunctionalInterface
interface LineValidation {
  boolean check(Tensor xdata, Scalar y);
}
