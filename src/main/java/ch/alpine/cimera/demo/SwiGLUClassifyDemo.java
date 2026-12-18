// code by jph
package ch.alpine.cimera.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.UniformDistribution;

@ReflectionMarker
class SwiGLUClassifyDemo extends BaseNetDemo {
  public Integer samples = 30;
  public final OptLinearChain optLinear = new OptLinearChain(20);

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  static boolean labelFunc(int label) {
    return label % 2 == 0;
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;
    final Tensor X1 = Tensors.reserve(samples / 2);
    final Tensor X2 = Tensors.reserve(samples / 2);

    public InnerComponent() {
      super(seed);
      // assignment of random labels to points
      Distribution radiusClass0 = UniformDistribution.of(0.0, 0.7);
      Distribution radiusClass1 = UniformDistribution.of(1.0, 1.7);
      Distribution angleDist = UniformDistribution.of(0.0, 2.0 * Math.PI);
      Tensor Y = Tensors.reserve(samples);
      for (int i = 0; i < samples; ++i) {
        boolean label = labelFunc(i);
        double r = RandomVariate.of(label ? radiusClass0 : radiusClass1, randomGenerator).number().doubleValue();
        double theta = RandomVariate.of(angleDist, randomGenerator).number().doubleValue();
        double x0 = r * Math.cos(theta);
        double x1 = r * Math.sin(theta);
        if (label) {
          X1.append(Tensors.vector(x0, x1));
        } else {
          X2.append(Tensors.vector(x0, x1));
        }
        // Two-output target vector: [1, 0] for class 0, [0, 1] for class 1
        Y.append(label ? Tensors.vector(1.0, 0.0) : Tensors.vector(0.0, 1.0));
        // Y.append(Boole.of(label == 0));
      }
      trainingData = new TrainingData(Join.of(X1, X2), Y);
    }

    @Override
    public NetModelData createNetModelData() {
      NetModel netModel = new NetModel(optLinear.swiGLU(2, 2), SquaredErrorLoss.INSTANCE);
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(2);
      {
        Show show = new Show("training samples");
        show.add(ListPlot.of(X1));
        show.add(ListPlot.of(X2));
        show.setAspectRatioOne();
        show.render_autoIndent(graphics, list.get(0));
      }
      {
        Show show = new Show("net foward of training samples");
        show.add(ListPlot.of(TensorMap.of(netLayer::forward, X1)));
        show.add(ListPlot.of(TensorMap.of(netLayer::forward, X2)));
        show.setAspectRatioOne();
        show.render_autoIndent(graphics, list.get(1));
      }
    };
  }

  static void main() {
    new SwiGLUClassifyDemo().runStandalone();
  }
}
