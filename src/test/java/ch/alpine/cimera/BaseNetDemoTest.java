// code by jph
package ch.alpine.cimera;

import java.util.stream.Stream;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import ch.alpine.bridge.cgr.InstanceDiscovery;
import ch.alpine.bridge.cgr.InstanceRecord;
import ch.alpine.bridge.io.GitHubCI;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.los.LossFunction;
import ch.alpine.cicada.los.NetLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.opt.NetOptimizers;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.extern.Serialization;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.chq.DeterminateTensorQ;
import ch.alpine.tensor.mat.Tolerance;

class BaseNetDemoTest {
  @TestFactory
  Stream<DynamicTest> batch() throws Exception {
    return InstanceDiscovery.of(getClass().getPackageName(), BaseNetDemo.class).stream() //
        .map(instanceRecord -> DynamicTest.dynamicTest(instanceRecord.toString(), //
            () -> acceptBatch(instanceRecord)));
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
      netTrain.runAsBatches(netModelData.supplier_trainingData(), baseNetDemo.batch_size);
      NetLayer netLayer = netModelData.netModel().netLayer();
      Tensor X = netModelData.supplier_trainingData().get().xdata();
      Tensor Y1 = netLayer.forwardBatch(X);
      Tensor Y2 = TensorMap.of(netLayer::forward, X);
      Tolerance.CHOP.requireClose(Y1, Y2);
    }
  }

  @TestFactory
  Stream<DynamicTest> single() throws Exception {
    return InstanceDiscovery.of(getClass().getPackageName(), BaseNetDemo.class).stream() //
        .map(instanceRecord -> DynamicTest.dynamicTest(instanceRecord.toString(), //
            () -> acceptSingle(instanceRecord)));
  }

  private static void acceptSingle(InstanceRecord<BaseNetDemo> instanceRecord) {
    try {
    BaseNetDemo baseNetDemo = instanceRecord.supplier().get();
    for (NetOptimizers netOptimizers : NetOptimizers.values()) {
      NetTrainComponent netTrainComponent = baseNetDemo.createNetTrainComponent();
      netTrainComponent.setSize(200, 200);
      OptParam optParam = baseNetDemo.optParam;
      optParam.netOptimizers = netOptimizers;
      NetModelData netTrainDataBatch = netTrainComponent.createNetModelData();
      NetModel netModel = netTrainDataBatch.netModel();
      NetModels.toString(netModel);
      netTrainDataBatch.init(netTrainComponent.randomGenerator);
      NetTrain netTrain = new NetTrain(netModel, optParam.create());
      NetModels.toString(netModel);
      NetLayer netLayer = netModel.netLayer();
      Serialization.copy(netLayer);
      LossFunction lossFunction = netModel.lossFunction();
      TrainingData trainingData = netTrainDataBatch.supplier_trainingData().get();
      for (int i = 0; i < trainingData.xdata().length(); ++i) {
        Tensor x = trainingData.xdata().get(i);
        DeterminateTensorQ.require(x);
        Tensor prediction = netLayer.forward(x);
        DeterminateTensorQ.require(prediction);
        // 2. Calculate error: Compare the prediction with the actual output.
        Tensor target = trainingData.ydata().get(i);
        // IO.println("T="+Dimensions.of(target));
        NetLoss netError = lossFunction.compute(prediction, target);
        // 3. Calculate loss: Apply a loss function to quantify the error.
        /** Loss:
         * A scalar value computed by a loss function (e.g., Mean
         * Squared Error, Cross-Entropy) that aggregates the errors
         * across a sample or batch. It quantifies overall model
         * performance and serves as the objective function to
         * minimize. */
        // 4. Backpropagation: Calculate gradients of the loss with respect to network weights.
        netLayer.back(netError.gradOutput());
        // 5. Weight update: The optimizer adjusts weights to reduce the loss.
        netTrain.netOptimizer().update();
      }
      NetLayers.parametersAsMatrix(netLayer);
    }
    } catch (Exception e) {
      GitHubCI.SEVERE.force_println(instanceRecord);

      throw e;
    }
  }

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
