// code by jph
package ch.alpine.cimera.synth;

import java.util.function.Supplier;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.lay.cnv.Convolution1DLayer;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.reg.NoRegularization;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;

@ReflectionMarker
class Conv1SynthDemo extends BaseNetDemo {
  public Integer samples = 200;
  public Integer kernelSize = 3;
  public Integer d_in = 2;
  public Integer d_out = 4;
  public Boolean bias = false;
  public Integer length = 6;

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  private NetLayer create() {
    Convolution1DLayer convolutionLayer = Convolution1DLayer.of(bias, kernelSize, d_in, d_out);
    convolutionLayer.setRegularization(NoRegularization.INSTANCE);
    return convolutionLayer;
  }

  class InnerComponent extends NetTrainComponent implements Supplier<TrainingData> {
    final NetLayer creatorNet;

    public InnerComponent() {
      super(seed);
      creatorNet = create();
      NetLayers.initialize(creatorNet, randomGenerator);
    }

    @Override
    public TrainingData get() {
      Tensor xdata = RandomVariate.of(NormalDistribution.standard(), randomGenerator, samples, length, d_in);
      Tensor ydata = creatorNet.forwardBatch(xdata);
      return new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelData() {
      NetLayer netLayer = create();
      NetModel netModel = new NetModel(netLayer, SquaredErrorLoss.INSTANCE);
      return new NetModelData(netModel, this);
    }
  }

  static void main() {
    new Conv1SynthDemo().runStandalone();
  }
}
