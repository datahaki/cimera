// code by jph
package ch.alpine.cimera.img;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Dimensions;

class GrayscaleImageTest {
  @ParameterizedTest
  @EnumSource
  void test(GrayscaleImage imageName) {
    Tensor image = imageName.load_unitize();
    assertEquals(Dimensions.of(image), List.of(100, 133));
  }
}
