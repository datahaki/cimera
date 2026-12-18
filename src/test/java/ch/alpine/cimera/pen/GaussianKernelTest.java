// code by jph
package ch.alpine.cimera.pen;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.RepeatedTest;
import org.junit.jupiter.api.RepetitionInfo;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.red.Total;

class GaussianKernelTest {
  @RepeatedTest(10)
  void test(RepetitionInfo repetitionInfo) {
    int n = 3 + repetitionInfo.getCurrentRepetition();
    GaussianKernel gaussianKernel = new GaussianKernel(n, RealScalar.ONE);
    Tensor vector = gaussianKernel.at(3);
    Tolerance.CHOP.requireClose(Total.of(vector), RealScalar.ONE);
    assertEquals(vector.length(), n);
  }
}
