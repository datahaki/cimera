// code by jph
package ch.alpine.cimera.wq;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Map;

import org.junit.jupiter.api.Test;

import ch.alpine.cimera.DatasetBuilder;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.red.Tally;

class RedDatasetTest {
  @Test
  void testRed() {
    DatasetBuilder builder = WineQualityDataset.RED.builder;
    int columns = builder.columns();
    assertEquals(columns, 12);
    int distinctCount = builder.distinctCount(WineQualityDataset.QUALITY_INDEX);
    assertEquals(distinctCount, 6);
    Map<Tensor, Long> map = Tally.of(builder.single(WineQualityDataset.QUALITY_INDEX));
    assertEquals(map.get(RealScalar.of(4)), 53);
  }

  @Test
  void testWhite() {
    DatasetBuilder builder = WineQualityDataset.WHITE.builder;
    int columns = builder.columns();
    assertEquals(columns, 12);
    int distinctCount = builder.distinctCount(WineQualityDataset.QUALITY_INDEX);
    assertEquals(distinctCount, 7);
    Map<Tensor, Long> map = Tally.of(builder.single(WineQualityDataset.QUALITY_INDEX));
    assertEquals(map.get(RealScalar.of(4)), 163);
  }
}
