// code by jph
package ch.alpine.cimera.sto;

import java.util.random.RandomGenerator;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.TrainingDataCreator;

@ReflectionMarker
class OptTask implements TrainingDataCreator {
  public StochasticTask stochasticTask = StochasticTask.HALF_CAT_CHOICES_Q;
  public Integer samples = 100;
  public Integer v = 9;
  public Integer length = 8;

  public int numClasses() {
    return stochasticTask.numClasses(length, v);
  }

  @Override
  public TrainingData createTrainingData(RandomGenerator randomGenerator) {
    return stochasticTask.next(length, v, randomGenerator, samples);
  }

  public LineValidation lineValidation() {
    return (x, y) -> stochasticTask.valid(v, x, y);
  }
}
