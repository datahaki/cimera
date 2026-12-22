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
  public Scalar _eta = RealScalar.of(0.001);
  public Scalar _beta1 = RealScalar.of(0.9);
  public Scalar _beta2 = RealScalar.of(0.999);

  public NetOptimizerFactory create() {
    return netOptimizers.with(_eta, _beta1, _beta2);
  }
}
