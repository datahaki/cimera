// code by jph
package ch.alpine.cimera.pen;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.SlicedLayer;
import ch.alpine.cicada.lay.emb.IdentityLayer;
import ch.alpine.cicada.lay.emb.UnitVectorLayer;
import ch.alpine.cicada.lay.str.Flatten1Layer;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.lay.str.TakeListLayer;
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
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.red.Mean;

/** purpose of demo:
 * from mixed type data (species, island, ..., body mass)
 * to predict penguin sex, i.e. binary prediction */
@ReflectionMarker
class PenguinSexDemo extends BaseNetDemo {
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
          datasetBuilder.extract(0, 1, 2, 3, 4, 5), //
          datasetBuilder.single(Column.sex));
    }

    @Override
    public NetModelData createNetModelData() {
      int vs = datasetBuilder.distinctCount(Column.species);
      int vi = datasetBuilder.distinctCount(Column.island);
      NetLayer fs = NetChain.join(SingletonLayer.VectorToScalar, new UnitVectorLayer(vs));
      NetLayer fi = NetChain.join(SingletonLayer.VectorToScalar, new UnitVectorLayer(vi));
      NetLayer fn = IdentityLayer.INSTANCE;
      NetModel netModel = NetModels.logits( //
          new TakeListLayer(1, 1, 4), //
          SlicedLayer.of(fs, fi, fn), //
          new Flatten1Layer(), //
          optLinearChain.create(vs + vi + 4, 1), //
          SingletonLayer.VectorToScalar);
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
      Tensor y = Entrywise.neq().apply(ypred, ydata);
      Tensor eperc = SI.PERCENT.unitConvert(Mean.ofVector(y)).maps(DecimalForm._1);
      Show show = new Show("error " + eperc);
      show.add(ListDiscretePlot.of(x, y));
      show.render_autoIndent(graphics, list.get(0));
    };
  }

  static void main() {
    new PenguinSexDemo().runStandalone();
  }
}
