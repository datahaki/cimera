// code by jph
package ch.alpine.cimera;

import java.util.random.RandomGenerator;

import ch.alpine.cicada.run.TrainingData;

public interface TrainingDataCreator {
  TrainingData createTrainingData(RandomGenerator randomGenerator);
}
