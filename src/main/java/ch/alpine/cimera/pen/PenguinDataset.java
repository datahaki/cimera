// code by jph
package ch.alpine.cimera.pen;

import ch.alpine.cimera.ColumnMarker;
import ch.alpine.cimera.DatasetBuilder;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.Import;
import ch.alpine.tensor.qty.Unit;

enum PenguinDataset {
  INSTANCE;

  public enum Column implements ColumnMarker {
    species,
    island,
    bill_length,
    bill_depth,
    flipper_length,
    body_mass,
    sex,
    year
  }

  public final DatasetBuilder builder;

  private PenguinDataset() {
    Tensor tensor = Import.of("ch/alpine/subfit/pen/penguins.csv");
    builder = DatasetBuilder.of(tensor);
    builder.encode(Column.species);
    builder.encode(Column.island);
    builder.setUnit(Column.bill_length, Unit.of("mm"));
    builder.histoEq(Column.bill_length);
    builder.setUnit(Column.bill_depth, Unit.of("mm"));
    builder.histoEq(Column.bill_depth); // bill_depth_mm
    builder.setUnit(Column.flipper_length, Unit.of("mm"));
    builder.histoEq(Column.flipper_length); // flipper_length_mm
    builder.setUnit(Column.body_mass, Unit.of("g"));
    builder.histoEq(Column.body_mass); // body_mass_g
    builder.encode(Column.sex); // sex
    builder.histoEq(Column.year); // year
  }
}
