// code by jph
package ch.alpine.cimera.pen;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.SlicedLayer;
import ch.alpine.cicada.lay.emb.IdentityLayer;
import ch.alpine.cicada.lay.emb.UnitVectorLayer;
import ch.alpine.cicada.lay.str.Flatten1Layer;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.lay.str.TakeListLayer;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.DatasetBuilder;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.cimera.pen.PenguinDataset.Column;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.nrm.Vector2Norm;

/** purpose of demo:
 * from mixed type data (island, ..., sex)
 * to predict both: penguin species (category 0, 1, or 2) and weight */
@ReflectionMarker
class PenguinSpxDemo extends BaseNetDemo {
  private final DatasetBuilder datasetBuilder = PenguinDataset.INSTANCE.builder;
  public final OptLinearChain optLinearChain = new OptLinearChain(16, 8);

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      // assignment of random labels to points
      trainingData = new TrainingData( //
          datasetBuilder.extract(1, 2, 3, 4, 6), //
          datasetBuilder.extract(Column.species, Column.body_mass)); // species and mass
    }

    @Override
    public NetModelData createNetModelData() {
      int vi = datasetBuilder.distinctCount(Column.island); // island
      NetLayer fi = NetChain.join(SingletonLayer.VectorToScalar, new UnitVectorLayer(vi));
      NetLayer fn = IdentityLayer.INSTANCE;
      NetLayer netLayer = NetChain.join( //
          new TakeListLayer(1, 4), //
          SlicedLayer.of(fi, fn), //
          new Flatten1Layer(), //
          optLinearChain.create(vi + 4, 4), //
          new TakeListLayer(3, 1));
      // TODO bad API design
      NetModel m1 = NetModels.softmax_argMax(IdentityLayer.INSTANCE);
      NetModel m2 = new NetModel(SingletonLayer.VectorToScalar, SquaredErrorLoss.INSTANCE);
      NetModel netModel = NetModels.output(netLayer, List.of(m1, m2));
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(1);
      Tensor xdata = trainingData.xdata();
      Tensor ydata = trainingData.ydata();
      Tensor ypred = TensorMap.of(netLayer::forward, xdata);
      Tensor x = Range.of(0, xdata.length());
      Tensor y = TensorMap.of(Vector2Norm::of, ypred.subtract(ydata));
      Show show = new Show("error");
      show.add(ListDiscretePlot.of(x, y));
      show.render_autoIndent(graphics, list.get(0));
    };
  }

  static void main() {
    new PenguinSpxDemo().runStandalone();
  }
}
