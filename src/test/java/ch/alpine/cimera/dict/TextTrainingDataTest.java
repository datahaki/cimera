// code by jph
package ch.alpine.cimera.dict;

import java.util.Random;

import org.junit.jupiter.api.Test;

import ch.alpine.cicada.run.TrainingData;

class TextTrainingDataTest {
  @Test
  void test() {
    TrainingData trainingData = TextTrainingData.create(5, new Random(3), 10, 5);
    for (int i = 0; i < trainingData.xdata().length(); ++i) {
      IO.println(trainingData.xdata().ref(i) + " -> " + trainingData.ydata().ref(i));
    }
  }
}
