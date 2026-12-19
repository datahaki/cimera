// code by jph
package ch.alpine.cimera;

import java.util.stream.Stream;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import ch.alpine.bridge.cgr.InstanceDiscovery;
import ch.alpine.bridge.cgr.InstanceRecord;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.extern.Serialization;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.mat.Tolerance;

class TrainingDataCreatorTest {
  @TestFactory
  Stream<DynamicTest> forwardConsistency() throws Exception {
    return InstanceDiscovery.of(getClass().getPackageName(), BaseNetDemo.class).stream() //
        .map(instanceRecord -> DynamicTest.dynamicTest(instanceRecord.toString(), //
            () -> acceptForwardConsistency(instanceRecord)));
  }

  private static void acceptForwardConsistency(InstanceRecord<BaseNetDemo> instanceRecord) {
    BaseNetDemo baseNetDemo = instanceRecord.supplier().get();
    NetTrainComponent netTrainComponent = baseNetDemo.createNetTrainComponent();
    netTrainComponent.setSize(200, 200);
    NetModelData netTrainDataBatch = netTrainComponent.createNetModelData();
    NetModel netModel = netTrainDataBatch.netModel();
    NetModels.toString(netModel);
    netTrainDataBatch.init(netTrainComponent.randomGenerator);
    NetModels.toString(netModel);
    NetLayer netLayer = netModel.netLayer();
    Serialization.copy(netLayer);
    TrainingData trainingData = netTrainDataBatch.supplier_trainingData().get();
    Tensor YB = netLayer.forwardBatch(trainingData.xdata());
    Tensor YE = TensorMap.of(netLayer::forward, trainingData.xdata());
    Tolerance.CHOP.requireClose(YB, YE);
  }
}
