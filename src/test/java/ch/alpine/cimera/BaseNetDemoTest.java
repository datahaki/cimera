// code by jph
package ch.alpine.cimera;

import java.util.stream.Stream;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import ch.alpine.bridge.cgr.InstanceDiscovery;
import ch.alpine.bridge.cgr.InstanceRecord;
import ch.alpine.bridge.io.ConsoleLogger;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.opt.NetOptimizers;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.mat.Tolerance;

class BaseNetDemoTest {
  @TestFactory
  Stream<DynamicTest> batch() throws Exception {
    return InstanceDiscovery.of(getClass().getPackageName(), BaseNetDemo.class).stream() //
        .map(instanceRecord -> DynamicTest.dynamicTest(instanceRecord.toString(), //
            () -> ConsoleLogger.wrap(BaseNetDemoTest::acceptBatch, instanceRecord)));
  }

  private static void acceptBatch(InstanceRecord<BaseNetDemo> instanceRecord) {
    BaseNetDemo baseNetDemo = instanceRecord.supplier().get();
    for (NetOptimizers netOptimizers : NetOptimizers.values()) {
      NetTrainComponent netTrainComponent = baseNetDemo.createNetTrainComponent();
      netTrainComponent.setSize(200, 200);
      OptParam optParam = baseNetDemo.optParam;
      optParam.netOptimizers = netOptimizers;
      NetModelData netModelData = netTrainComponent.createNetModelData();
      NetTrain netTrain = new NetTrain(netModelData.netModel(), optParam.create());
      netTrain.setMaxEpochs(2);
      netModelData.init(netTrainComponent.randomGenerator);
      netTrain.runAsBatches(netModelData.supplier_trainingData(), baseNetDemo._batch_size);
      NetLayer netLayer = netModelData.netModel().netLayer();
      Tensor X = netModelData.supplier_trainingData().get().xdata();
      Tensor Y1 = netLayer.forwardBatch(X);
      Tensor Y2 = TensorMap.of(netLayer::forward, X);
      Tolerance.CHOP.requireClose(Y1, Y2);
    }
  }
}
