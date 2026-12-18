// code by jph
package ch.alpine.cimera.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;
import java.util.stream.IntStream;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.Showable;
import ch.alpine.bridge.fig.plt.DensityPlot;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.fig.plt.PolygonPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.ForeAndBackPalettes;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptColor;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.opt.nd.BoxRandomSample;
import ch.alpine.tensor.opt.nd.CoordinateBoundingBox;
import ch.alpine.tensor.pdf.RandomSample;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class ClassifyDemo extends BaseNetDemo {
  public static final Clip DOMAIN = Clips.absoluteOne();
  public Integer samples = 30;
  public Integer labels = 3;
  public final OptLinearChain optLinearChain = new OptLinearChain(16, 8);
  public final OptColor optColor = new OptColor();

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final CoordinateBoundingBox cbb = CoordinateBoundingBox.of(DOMAIN, DOMAIN);
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      // assignment of random labels to points
      trainingData = new TrainingData( //
          RandomSample.of(new BoxRandomSample(cbb), randomGenerator, samples), //
          RandomVariate.of(DiscreteUniformDistribution.forArray(labels), randomGenerator, samples));
    }

    @Override
    public NetModelData createNetModelData() {
      NetModel netModel = NetModels.softmax_argMax(optLinearChain.create(2, labels));
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(1);
      ForeAndBackPalettes foreAndBackPalettes = optColor.create();
      Clip eval = Clips.operator(RealScalar.of(1.2)::multiply).apply(DOMAIN);
      CoordinateBoundingBox ext = CoordinateBoundingBox.of(eval, eval);
      Show show = new Show();
      show.add(DensityPlot.of((x, y) -> (Scalar) netLayer.forward(Tensors.of(x, y)), ext, foreAndBackPalettes.cdb()));
      Tensor xdata = trainingData.xdata();
      Tensor ydata = trainingData.ydata();
      for (int k = 0; k < labels; ++k) {
        Scalar label = RealScalar.of(k);
        Tensor p0 = Tensor.of(IntStream.range(0, xdata.length()) //
            .filter(i -> ydata.Get(i).equals(label)).mapToObj(xdata::get));
        Showable showable = show.add(ListPlot.of(p0));
        showable.setColor(foreAndBackPalettes.cdi().getColor(k));
      }
      show.add(PolygonPlot.of(cbb)).setAlpha(64);
      show.render_autoIndent(graphics, list.get(0));
    };
  }

  static void main() {
    new ClassifyDemo().runStandalone();
  }
}
