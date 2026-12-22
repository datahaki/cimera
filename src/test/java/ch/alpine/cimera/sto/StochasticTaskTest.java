// code by jph
package ch.alpine.cimera.sto;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.concurrent.ThreadLocalRandom;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.sto.StochasticTask.TrainingEntry;
import ch.alpine.tensor.Scalar;

class StochasticTaskTest {
  @ParameterizedTest
  @EnumSource
  void test(StochasticTask stochasticTask) {
    ThreadLocalRandom threadLocalRandom = ThreadLocalRandom.current();
    int v = 5;
    TrainingEntry trainingEntry = stochasticTask.next(10, v, threadLocalRandom);
    boolean valid = stochasticTask.valid(v, trainingEntry.x(), (Scalar) trainingEntry.y());
    assertTrue(valid);
  }

  @ParameterizedTest
  @EnumSource
  void testBulk(StochasticTask stochasticTask) {
    ThreadLocalRandom threadLocalRandom = ThreadLocalRandom.current();
    int v = 15;
    int samples = 100;
    TrainingData trainingData = stochasticTask.next(20, v, threadLocalRandom, samples);
    for (int i = 0; i < samples; ++i) {
      boolean valid = stochasticTask.valid(v, trainingData.xdata().ref(i), trainingData.ydata().Get(i));
      assertTrue(valid);
    }
  }
}
