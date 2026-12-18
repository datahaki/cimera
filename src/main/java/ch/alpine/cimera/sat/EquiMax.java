// code by jph
package ch.alpine.cimera.sat;

import java.util.stream.IntStream;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.sca.pow.Power;

/** helps to setup CategoricalDistribution so that the distrib of max of random variates[len] is uniform
 * Tensor pdf = EquiMax.prob(length - 1, v - 1);
 * Distribution distribution = CategoricalDistribution.fromUnscaledPDF(pdf); */
public class EquiMax {
  public static Tensor prob(int L, int K) {
    ScalarUnaryOperator suo = Power.withExponent(Rational.of(1, L));
    return Tensor.of(IntStream.rangeClosed(0, K - 1) //
        .mapToObj(k -> suo.apply(Rational.of(k + 1, K)).subtract(suo.apply(Rational.of(k, K)))));
  }
}
