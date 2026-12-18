// code by jph
package ch.alpine.cimera.wq;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListLinePlot;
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
import ch.alpine.cimera.pen.GaussianKernel;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.red.Mean;
import ch.alpine.tensor.sca.Abs;

/** purpose of demo:
 * from all columns
 * to predict cultivar (category 0, 1, or 2) */
@ReflectionMarker
class SoftQualityDemo extends BaseNetDemo {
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
      int d_out = WineQualityDataset.QUALITY_NUMEL;
      GaussianKernel gaussianKernel = new GaussianKernel(d_out, sigma);
      // assignment of random labels to points
      DatasetBuilder datasetBuilder = wineQualityDataset.builder;
      TrainingData allData = new TrainingData( //
          datasetBuilder.extractRange(0, WineQualityDataset.QUALITY_INDEX), //
          datasetBuilder.single(WineQualityDataset.QUALITY_INDEX).maps(gaussianKernel)) // quality 0,1,...10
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
      NetModel netModel = NetModels.softTarget(optLinearChain.create(d_in, d_out));
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      Tensor eT = netLayer.forwardBatch(trainingData.xdata()).subtract(trainingData.ydata());
      Tensor eV = netLayer.forwardBatch(validateData.xdata()).subtract(validateData.ydata());
      Tensor mT = Mean.of(eT.maps(Abs.FUNCTION));
      Tensor mV = Mean.of(eV.maps(Abs.FUNCTION));
      List<Rectangle> list = rectangles(1);
      Show show = new Show("Mean [ |prediction-target| ]");
      show.add(ListLinePlot.of(Range.of(0, mT.length()), mT)).setLabel("training data");
      show.add(ListLinePlot.of(Range.of(0, mV.length()), mV)).setLabel("validation data");
      show.render_autoIndent(graphics, list.get(0));
    };
  }

  static void main() {
    new SoftQualityDemo().runStandalone();
  }
}
