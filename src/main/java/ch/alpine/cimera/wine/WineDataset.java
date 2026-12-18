// code by jph
package ch.alpine.cimera.wine;

import ch.alpine.cimera.DatasetBuilder;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.Import;

enum WineDataset {
  INSTANCE;

  public static final int CULTIVAR_INDEX = 0;
  public final DatasetBuilder builder;

  // Wine cultivar,Alcohol,Malic acid,Ash,Alcalinity of ash,Magnesium,Total phenols,
  // Flavanoids,Nonflavanoid phenols,Proanthocyanins,Color intensity,Hue,OD280/OD315 of diluted wines,Proline
  private WineDataset() {
    Tensor tensor = Import.of("ch/alpine/cimera/wine/wines.csv");
    builder = DatasetBuilder.of(tensor);
    builder.encode(CULTIVAR_INDEX);
    for (int i = CULTIVAR_INDEX + 1; i < builder.columns(); ++i) {
      // builder.rescale(i);
      builder.histoEq(i); // basically does not make a difference
    }
  }
}
