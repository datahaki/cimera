// code by jph
package ch.alpine.cimera.img;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.Import;

enum ColorImage {
  ib,
  it,
  jm,
  jp,
  my,
  th;

  public static final Scalar xFF = RealScalar.of(255.0);

  public Tensor load_unitize() {
    return Import.of("ch/alpine/subfit/img/rgba_" + name() + ".jpg").divide(xFF);
  }
}
