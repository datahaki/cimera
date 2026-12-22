// code by jph
package ch.alpine.cimera.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ArrayPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.sca.ElementwiseLayers;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.Partition;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.alg.Tuples;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.Mod;

/** the smallest network is 2->Linear[2,1]->Tanh/Sigmoid->1 */
@ReflectionMarker
class XorDemo extends BaseNetDemo {
  public final OptLinearChain optLinearChain = new OptLinearChain(ElementwiseLayers.TANH, 2);

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  public static Scalar xor(Tensor xy) {
    return Mod.function(2).apply(Total.ofVector(xy));
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      Tensor X = Tuples.of(Range.of(0, 2), 2);
      Tensor Y = TensorMap.of(XorDemo::xor, X);
      trainingData = new TrainingData(X, Y);
    }

    @Override
    public NetModelData createNetModelData() {
      NetModel netModel = NetModels.logits(optLinearChain.create(2, 1), SingletonLayer.VectorToScalar);
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel copy) {
      NetLayer netLayer = copy.netLayer();
      Tensor pred = TensorMap.of(netLayer::forward, trainingData.xdata());
      Tensor array = Partition.of(pred, 2);
      List<Rectangle> rectangles = rectangles(1);
      Show show = new Show();
      show.add(ArrayPlot.of(array));
      show.render_autoIndent(graphics, rectangles.get(0));
    }
  }

  static void main() {
    new XorDemo().runStandalone();
  }
}
