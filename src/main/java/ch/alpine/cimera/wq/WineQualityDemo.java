// code by jph
package ch.alpine.cimera.wq;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.MatrixPlot;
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
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Array;

/** purpose of demo:
 * from all columns
 * to predict cultivar (category 0, 1, or 2) */
@ReflectionMarker
class WineQualityDemo extends BaseNetDemo {
  public WineQualityDataset wineQualityDataset = WineQualityDataset.RED;
  public final OptLinearChain optLinearChain = new OptLinearChain();
  public Scalar sigma = RealScalar.ONE;

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;
    final TrainingData validateData;

    public InnerComponent() {
      super(seed);
      // assignment of random labels to points
      DatasetBuilder datasetBuilder = wineQualityDataset.builder;
      TrainingData allData = new TrainingData( //
          datasetBuilder.extractRange(0, WineQualityDataset.QUALITY_INDEX), //
          datasetBuilder.single(WineQualityDataset.QUALITY_INDEX)) // quality 0,1,...10
              .permute(randomGenerator); //
      TrainingData[] split = allData.split(0.8);
      trainingData = split[0];
      validateData = split[1];
    }

    @Override
    public NetModelData createNetModelData() {
      DatasetBuilder datasetBuilder = wineQualityDataset.builder;
      int d_in = datasetBuilder.columns() - 1;
      int d_out = WineQualityDataset.QUALITY_NUMEL;
      NetModel netModel = NetModels.softmax_argMax(optLinearChain.create(d_in, d_out));
      return new NetModelData(netModel, () -> trainingData);
    }

    private static Tensor score(NetLayer netLayer, TrainingData trainingData) {
      int d_out = WineQualityDataset.QUALITY_NUMEL;
      Tensor score = Array.same(RealScalar.ZERO, d_out, d_out);
      Tensor eTp = netLayer.forwardBatch(trainingData.xdata());
      Tensor eTt = trainingData.ydata();
      int correct = 0;
      for (int sample = 0; sample < eTp.length(); sample++) {
        int ip = eTp.Get(sample).number().intValue();
        int it = eTt.Get(sample).number().intValue();
        if (ip == it) {
          ++correct;
        } else
          score.set(RealScalar.ONE::add, ip, it);
      }
      return score.divide(RealScalar.of((double) correct)).maps(SI.PERCENT.unitConvert());
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(2);
      {
        Show show = new Show("Misses Training [%]");
        show.add(MatrixPlot.of(score(netLayer, trainingData), false));
        show.render_autoIndent(graphics, list.get(0));
      }
      {
        Show show = new Show("Misses Validation [%]");
        show.add(MatrixPlot.of(score(netLayer, validateData), false));
        show.render_autoIndent(graphics, list.get(1));
      }
    };
  }

  static void main() {
    new WineQualityDemo().runStandalone();
  }
}
