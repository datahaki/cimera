// code by jph
package ch.alpine.cimera.demo;

import java.util.function.Supplier;

import org.junit.jupiter.api.Test;

import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.VectorQ;

class EmbedDemoTest {
  @Test
  void test() {
    EmbedDemo embedDemo = new EmbedDemo();
    NetTrainComponent netTrainComponent = embedDemo.createNetTrainComponent();
    NetModelData netModelData = netTrainComponent.createNetModelData();
    Supplier<TrainingData> supplier_trainingData = netModelData.supplier_trainingData();
    TrainingData trainingData = supplier_trainingData.get();
    Tensor input = trainingData.xdata().ref(7);
    VectorQ.require(input);
  }
}
