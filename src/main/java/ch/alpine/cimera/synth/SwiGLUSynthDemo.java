// code by jph
package ch.alpine.cimera.synth;

import java.util.function.Supplier;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.lay.lin.SwiGLULayer;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.reg.NoRegularization;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.UniformDistribution;

@ReflectionMarker
class SwiGLUSynthDemo extends BaseNetDemo {
  public Integer samples = 200;
  public Integer dim0 = 3;
  public Integer dim1 = 5;
  public Integer dim2 = 2;

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  private NetLayer create() {
    SwiGLULayer n1 = new SwiGLULayer(dim0, dim1, dim2);
    n1.setRegularization(NoRegularization.INSTANCE);
    return n1;
  }

  class InnerComponent extends NetTrainComponent implements Supplier<TrainingData> {
    private final NetLayer createLayer;

    public InnerComponent() {
      super(seed);
      createLayer = create();
      NetLayers.initialize(createLayer, randomGenerator);
    }

    @Override
    public TrainingData get() {
      Tensor xdata = RandomVariate.of(UniformDistribution.of(-1, 1), randomGenerator, samples, dim0);
      Tensor ydata = createLayer.forwardBatch(xdata);
      return new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelData() {
      NetLayer netLayer = create();
      return new NetModelData(new NetModel(netLayer, SquaredErrorLoss.INSTANCE), this);
    }
  }

  static void main() {
    new SwiGLUSynthDemo().runStandalone();
  }
}
