// code by jph
package ch.alpine.cimera.sat;

import java.util.random.RandomGenerator;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.TrainingDataCreator;

@ReflectionMarker
class OptTask implements TrainingDataCreator {
  public AttentionTask attentionTask = AttentionTask.FOLLOWING;
  public Integer samples = 100;
  public Integer v = 9;
  public Integer length = 8;

  public int queryIndex() {
    return attentionTask.queryIndex(length);
  }

  public int numClasses() {
    return attentionTask.numClasses(length, v);
  }

  @Override
  public TrainingData createTrainingData(RandomGenerator randomGenerator) {
    return attentionTask.next(length, v, randomGenerator, samples);
  }
}
