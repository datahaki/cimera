// code by jph
package ch.alpine.cimera;

import java.util.stream.Stream;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import ch.alpine.bridge.cgr.InstanceDiscovery;
import ch.alpine.bridge.cgr.InstanceRecord;
import ch.alpine.bridge.io.ConsoleLogger;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.los.LossFunction;
import ch.alpine.cicada.los.NetLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.opt.NetOptimizers;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.DeterminateTensorQ;

class NetModelDataTest {
  @TestFactory
  Stream<DynamicTest> single() throws Exception {
    return InstanceDiscovery.of(getClass().getPackageName(), BaseNetDemo.class).stream() //
        .map(instanceRecord -> DynamicTest.dynamicTest(instanceRecord.toString(), //
            () -> ConsoleLogger.wrap(NetModelDataTest::acceptSingle, instanceRecord)));
  }

  private static void acceptSingle(InstanceRecord<BaseNetDemo> instanceRecord) {
    BaseNetDemo baseNetDemo = instanceRecord.supplier().get();
    for (NetOptimizers netOptimizers : NetOptimizers.values()) {
      NetTrainComponent netTrainComponent = baseNetDemo.createNetTrainComponent();
      netTrainComponent.setSize(200, 200);
      OptParam optParam = baseNetDemo.optParam;
      optParam._eta = RealScalar.of(1e-8); // otherwise unstable!
      optParam.netOptimizers = netOptimizers;
      NetModelData netModelData = netTrainComponent.createNetModelData();
      NetModel netModel = netModelData.netModel();
      NetModels.toString(netModel);
      netModelData.init(netTrainComponent.randomGenerator);
      NetLayer netLayer = netModel.netLayer();
      NetLayers.parameters(netLayer).forEach(DeterminateTensorQ::require);
      NetTrain netTrain = new NetTrain(netModel, optParam.create());
      NetLayers.parameters(netLayer).forEach(DeterminateTensorQ::require);
      LossFunction lossFunction = netModel.lossFunction();
      TrainingData trainingData = netModelData.supplier_trainingData().get();
      for (int i = 0; i < trainingData.xdata().length(); ++i) {
        Tensor x = trainingData.xdata().get(i);
        DeterminateTensorQ.require(x);
        Tensor prediction = null;
        try {
          prediction = netLayer.forward(x);
        } catch (Exception exception) {
          System.err.println("i=" + i);
          System.err.println("x=" + x);
          throw exception;
        }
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
  }
}
