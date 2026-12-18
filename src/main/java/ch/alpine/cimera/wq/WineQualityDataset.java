// code by jph
package ch.alpine.cimera.wq;

import ch.alpine.cimera.DatasetBuilder;
import ch.alpine.extern.Integers;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.Import;

enum WineQualityDataset {
  RED,
  WHITE;

  public final DatasetBuilder builder;
  public static final int QUALITY_INDEX = 11;
  public static final int QUALITY_NUMEL = 11;

  private WineQualityDataset() {
    Tensor tensor = Import.of("ch/alpine/cimera/wq/winequality-" + name().toLowerCase() + ".csv");
    builder = DatasetBuilder.of(tensor);
    int last = Integers.requireEquals(builder.columns() - 1, QUALITY_INDEX);
    for (int i = 0; i < last; ++i)
      builder.histoEq(i);
  }
}
