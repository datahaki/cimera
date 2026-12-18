// code by jph
package ch.alpine.cimera;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.opt.NetOptimizerFactory;
import ch.alpine.cicada.opt.NetOptimizers;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
public class OptParam {
  public NetOptimizers netOptimizers = NetOptimizers.ADAM_W;
  /** CAREFUL: modifying values here might affect tests
   * for instance:
   * learning rate eta == 0.001 and beta2 == 0.999
   * is not sufficiently aggressive for the tests */
  public Scalar eta = RealScalar.of(0.003);
  public Scalar beta1 = RealScalar.of(0.9);
  public Scalar beta2 = RealScalar.of(0.99);

  public NetOptimizerFactory create() {
    return netOptimizers.with(eta, beta1, beta2);
  }
}
