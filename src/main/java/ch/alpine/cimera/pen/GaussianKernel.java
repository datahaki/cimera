// code by jph
package ch.alpine.cimera.pen;

import java.util.Objects;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.api.ScalarTensorFunction;
import ch.alpine.tensor.nrm.NormalizeTotal;
import ch.alpine.tensor.pdf.PDF;
import ch.alpine.tensor.pdf.c.NormalDistribution;

public record GaussianKernel(int n, Scalar sigma) implements ScalarTensorFunction {
  @Override
  public Tensor apply(Scalar k) {
    return at(Scalars.intValueExact(k));
  }

  /** @param k between 0 (inclusive) and n (exclusive)
   * @return vector of length + 1 */
  public Tensor at(int k) {
    Objects.checkIndex(k, n);
    PDF pdf = PDF.of(NormalDistribution.of(RealScalar.of(k), sigma));
    return NormalizeTotal.FUNCTION.apply(Range.of(0, n).maps(pdf::at));
  }
}
