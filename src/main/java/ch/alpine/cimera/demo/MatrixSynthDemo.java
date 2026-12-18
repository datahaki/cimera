// code by jph
package ch.alpine.cimera.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.lay.lin.MatrixLayer;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.reg.NoRegularization;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.pdf.c.UniformDistribution;

@ReflectionMarker
class MatrixSynthDemo extends BaseNetDemo {
  public Integer samples = 200;
  public Integer dim0 = 3;
  public Integer dim1 = 5;
  public Integer dim2 = 2;
  public Scalar noise_sigma = RealScalar.of(0.0001);

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  private NetLayer create() {
    MatrixLayer n1 = new MatrixLayer(dim0, dim1);
    n1.setRegularization(NoRegularization.INSTANCE);
    MatrixLayer n2 = new MatrixLayer(dim1, dim2);
    n2.setRegularization(NoRegularization.INSTANCE);
    MatrixLayer n3 = new MatrixLayer(dim2, 1);
    n3.setRegularization(NoRegularization.INSTANCE);
    return NetChain.join(n1, n2, n3);
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      NetLayer netLayer = create();
      NetLayers.initialize(netLayer, randomGenerator);
      Tensor xdata = RandomVariate.of(UniformDistribution.of(-1, 1), randomGenerator, samples, dim0);
      Tensor noise = RandomVariate.of(NormalDistribution.of(noise_sigma.zero(), noise_sigma), randomGenerator, samples, 1);
      Tensor ydata = netLayer.forwardBatch(xdata).add(noise);
      trainingData = new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelData() {
      NetLayer netLayer = create();
      return new NetModelData(new NetModel(netLayer, SquaredErrorLoss.INSTANCE), () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(1);
      Show show = new Show("error");
      Tensor Y = netLayer.forwardBatch(trainingData.xdata());
      Tensor d = Y.subtract(trainingData.ydata());
      show.add(ListDiscretePlot.of(Range.of(0, d.length()), Flatten.of(d)));
      show.render_autoIndent(graphics, list.get(0));
    };
  }

  static void main() {
    new MatrixSynthDemo().runStandalone();
  }
}
