// code by jph
package ch.alpine.cimera.img;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.Import;

enum GrayscaleImage {
  wa,
  ma,
  ec,
  sr,
  zu;

  public static final Scalar xFF = RealScalar.of(255.0);

  public Tensor load_unitize() {
    return Import.of("ch/alpine/subfit/img/gray_" + name() + ".png").divide(xFF);
  }
}
