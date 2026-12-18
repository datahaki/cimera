// code by jph
package ch.alpine.cimera.img;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Dimensions;

class ColorImageTest {
  @ParameterizedTest
  @EnumSource
  void test(ColorImage colorImage) {
    Tensor tensor = colorImage.load_unitize();
    List<Integer> dims = Dimensions.of(tensor);
    assertEquals(dims.size(), 3);
  }
}
