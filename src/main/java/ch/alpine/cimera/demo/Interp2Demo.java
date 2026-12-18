// code by jph
package ch.alpine.cimera.demo;

import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.Rectangle;
import java.awt.image.BufferedImage;
import java.util.List;

import ch.alpine.bridge.fig.PlotOption;
import ch.alpine.bridge.fig.Rasterize;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.DensityPlot;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.fig.plt.PolygonPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.emb.FourierLayer;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.extern.Cache;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.api.ScalarBinaryOperator;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.api.TensorUnaryOperator;
import ch.alpine.tensor.col.ColorDataGradients;
import ch.alpine.tensor.itp.BSplineInterpolation;
import ch.alpine.tensor.itp.Interpolation;
import ch.alpine.tensor.itp.LinearInterpolation;
import ch.alpine.tensor.opt.nd.CoordinateBoundingBox;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.pdf.c.UniformDistribution;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class Interp2Demo extends BaseNetDemo {
  private static final Clip DOMAIN = Clips.absoluteOne();
  public Integer variability = 5;
  public Integer samples = 50;
  public Integer numFreq = 40;
  public Scalar sigma = RealScalar.of(10);
  public final OptLinearChain optLinearChain = new OptLinearChain();
  public Integer plotPoints = 20;

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TensorUnaryOperator truth;
    final TrainingData trainingData;
    private final Cache<Dimension, BufferedImage> cache = Cache.of(this::compute, 1);

    BufferedImage compute(Dimension dimension) {
      CoordinateBoundingBox cbb = CoordinateBoundingBox.of(DOMAIN, DOMAIN);
      Clip clip = Clips.operator(RealScalar.of(1.05)::multiply).apply(DOMAIN);
      CoordinateBoundingBox ext = CoordinateBoundingBox.of(clip, clip);
      ColorDataGradients cdg = ColorDataGradients.COPPER;
      Show show = new Show("function");
      ScalarBinaryOperator sbo = (x, y) -> (Scalar) truth.apply(Tensors.of(x, y));
      DensityPlot densityPlot = DensityPlot.of(sbo, ext, cdg);
      densityPlot.set(PlotOption.SEQUENTIAL, true);
      densityPlot.setPlotPoints(plotPoints);
      show.add(densityPlot);
      show.add(ListPlot.of(trainingData.xdata()));
      show.add(PolygonPlot.of(cbb));
      return new Rasterize(show, dimension).image();
    }

    public InnerComponent() {
      super(seed);
      Tensor disY = RandomVariate.of(NormalDistribution.standard(), randomGenerator, variability, variability);
      Interpolation interpolation = BSplineInterpolation.of(3, disY);
      ScalarUnaryOperator lin = LinearInterpolation.of(Clips.positive(variability - 1));
      Tensor xdata = RandomVariate.of(UniformDistribution.of(DOMAIN), randomGenerator, samples, 2);
      truth = xy -> interpolation.get(xy.maps(s -> lin.apply(DOMAIN.rescale(s))));
      Tensor ydata = TensorMap.of(truth, xdata);
      trainingData = new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelData() {
      FourierLayer fourierLayer = new FourierLayer(2, numFreq, sigma);
      NetLayer netLayer = NetChain.join(fourierLayer, optLinearChain.create(2 * numFreq, 1), SingletonLayer.VectorToScalar);
      return new NetModelData(new NetModel(netLayer, SquaredErrorLoss.INSTANCE), () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      CoordinateBoundingBox cbb = CoordinateBoundingBox.of(DOMAIN, DOMAIN);
      Clip clip = Clips.operator(RealScalar.of(1.05)::multiply).apply(DOMAIN);
      CoordinateBoundingBox ext = CoordinateBoundingBox.of(clip, clip);
      List<Rectangle> list = rectangles(2);
      ColorDataGradients cdg = ColorDataGradients.COPPER;
      {
        Rectangle rectangle = list.get(0);
        BufferedImage bufferedImage = cache.apply(rectangle.getSize());
        graphics.drawImage(bufferedImage, rectangle.x, rectangle.y, null);
      }
      {
        Show show = new Show("error");
        ScalarBinaryOperator sbo = (x, y) -> {
          Tensor p = Tensor.wrap(List.of(x, y));
          return (Scalar) netLayer.forward(p).subtract(truth.apply(p));
        };
        DensityPlot densityPlot = DensityPlot.of(sbo, ext, cdg);
        densityPlot.set(PlotOption.SEQUENTIAL, true);
        densityPlot.setPlotPoints(plotPoints);
        show.add(densityPlot);
        show.add(ListPlot.of(trainingData.xdata()));
        show.add(PolygonPlot.of(cbb));
        show.render_autoIndent(graphics, list.get(1));
      }
    };
  }

  static void main() {
    new Interp2Demo().runStandalone();
  }
}
