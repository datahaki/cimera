// code by jph
package ch.alpine.cimera.wine;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.DatasetBuilder;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.red.Mean;

/** purpose of demo:
 * from all columns
 * to predict cultivar (category 0, 1, or 2) */
@ReflectionMarker
class WineDemo extends BaseNetDemo {
  private final DatasetBuilder datasetBuilder = WineDataset.INSTANCE.builder;
  public final OptLinearChain optLinearChain = new OptLinearChain();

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
          datasetBuilder.extractRange(1, datasetBuilder.columns()), //
          datasetBuilder.single(WineDataset.CULTIVAR_INDEX)); // cultivar 0,1,2
    }

    @Override
    public NetModelData createNetModelData() {
      int d_in = datasetBuilder.columns() - 1;
      int d_out = datasetBuilder.distinctCount(0);
      NetModel netModel = //
          NetModels.softmax_argMax(optLinearChain.create(d_in, d_out));
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(1);
      Tensor xdata = trainingData.xdata();
      Tensor ydata = trainingData.ydata();
      Tensor ypred = netLayer.forwardBatch(xdata);
      Tensor x = Range.of(0, xdata.length());
      Tensor y = Entrywise.neq().apply(ypred, ydata);
      Tensor eperc = SI.PERCENT.unitConvert(Mean.ofVector(y)).maps(DecimalForm._1);
      Show show = new Show("error " + eperc);
      show.add(ListDiscretePlot.of(x, y));
      show.render_autoIndent(graphics, list.get(0));
    };
  }

  static void main() {
    new WineDemo().runStandalone();
  }
}
