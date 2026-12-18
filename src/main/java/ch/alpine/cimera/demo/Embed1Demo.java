// code by jph
package ch.alpine.cimera.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.emb.EmbeddingLayer;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.num.Boole;

@ReflectionMarker
class Embed1Demo extends BaseNetDemo {
  public Integer max = 30;
  public Integer D = 3;
  public final OptLinearChain optLinearChain = new OptLinearChain();

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      Tensor xdata = Range.of(0, max);
      Tensor ydata = xdata.maps(v -> Boole.of(v.number().intValue() % 2 == 0));
      // assignment of random labels to points
      trainingData = new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelData() {
      NetModel netModel = NetModels.logits( //
          new EmbeddingLayer(max, D), //
          optLinearChain.create(D, 1), //
          SingletonLayer.VectorToScalar);
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(1);
      Show show = new Show("even");
      Tensor X = trainingData.xdata();
      Tensor Y = netLayer.forwardBatch(X);
      show.add(ListDiscretePlot.of(Flatten.of(X), Y));
      show.render_autoIndent(graphics, list.get(0));
    }
  }

  static void main() {
    new Embed1Demo().runStandalone();
  }
}
