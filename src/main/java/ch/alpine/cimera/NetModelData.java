// code by jph
package ch.alpine.cimera;

import java.util.function.Supplier;
import java.util.random.RandomGenerator;

import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.run.TrainingData;

public record NetModelData(NetModel netModel, Supplier<TrainingData> supplier_trainingData) {
  public void init(RandomGenerator randomGenerator) {
    NetLayers.initialize(netModel.netLayer(), randomGenerator);
  }

  public void init() {
    NetLayers.initialize(netModel.netLayer());
  }
}
