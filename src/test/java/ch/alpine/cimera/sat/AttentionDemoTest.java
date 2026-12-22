// code by jph
package ch.alpine.cimera.sat;

import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptParam;
import ch.alpine.cimera.sat.AttentionDemo.Mode;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.red.Mean;

class AttentionDemoTest {
  @ParameterizedTest
  @EnumSource
  void test(Mode mode) {
    AttentionDemo attentionDemo = new AttentionDemo();
    attentionDemo.mode = mode;
    attentionDemo.optTask.attentionTask = AttentionTask.MAXIMUM;
    attentionDemo.optTask.samples = 1000;
    attentionDemo.optTask.length = 6;
    attentionDemo.optTask.v = 4;
    NetTrainComponent netTrainComponent = attentionDemo.createNetTrainComponent();
    NetModelData netModelData = netTrainComponent.createNetModelData();
    OptParam optParam = attentionDemo.optParam;
    optParam._eta = RealScalar.of(0.003);
    NetTrain netTrain = new NetTrain(netModelData.netModel(), optParam.create());
    netTrain.setMaxEpochs(10);
    netModelData.init();
    netTrain.runAsBatches(netModelData.supplier_trainingData(), 100);
    NetLayer netLayer = netModelData.netModel().netLayer();
    TrainingData trainingData = netModelData.supplier_trainingData().get();
    Tensor X = trainingData.xdata();
    Tensor Y = trainingData.ydata();
    Tensor P = netLayer.forwardBatch(X);
    Scalar score = Mean.ofVector(Entrywise.eq().apply(P, Y));
    IO.println(score);
    assertTrue(Scalars.lessThan(Rational.HALF, score));
  }
}
