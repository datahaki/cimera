// code by jph
package ch.alpine.cimera.sat;

import org.junit.jupiter.api.Test;

import ch.alpine.bridge.math.SI;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.Round;

class EquiMaxTest {
  @Test
  void test10_7() {
    Tensor prob = EquiMax.prob(10, 7);
    Scalar total = Total.ofVector(prob);
    Tolerance.CHOP.requireClose(total, RealScalar.ONE);
    IO.println(prob.maps(SI.PERCENT.unitConvert()).maps(Round._2));
  }

  @Test
  void test() {
    Tensor prob = EquiMax.prob(10, 1);
    IO.println(prob.maps(SI.PERCENT.unitConvert()).maps(Round._2));
  }
}
