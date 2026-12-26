// code by jph
package ch.alpine.cimera.conv;

import java.awt.BasicStroke;
import java.awt.Graphics;
import java.awt.Rectangle;
import java.awt.Stroke;
import java.util.List;
import java.util.stream.Collectors;

import ch.alpine.bridge.awt.VerticalTextDrawer;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.Showable;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.lay.cnv.Convolution1DLayer;
import ch.alpine.cicada.los.LossType;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.reg.NetRegularizations;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Drop;
import ch.alpine.tensor.alg.Subdivide;
import ch.alpine.tensor.api.ScalarTensorFunction;
import ch.alpine.tensor.col.ColorDataIndexed;
import ch.alpine.tensor.col.ColorDataLists;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.Clips;
import ch.alpine.tensor.sca.ply.Polynomial;

@ReflectionMarker
class Conv1Demo extends BaseNetDemo {
  public final Integer samples = 1;
  public Integer kernelSize = 3;
  public final Integer d_in = 1;
  public Integer d_out = 2;
  public Boolean bias = false;
  public Integer length = 30;
  public Scalar l2 = RealScalar.of(0.01);
  public LossType errorType = LossType.SQUARED;

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  private static final Stroke STROKE = //
      new BasicStroke(1.5f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_BEVEL, 0, new float[] { 3 }, 0);

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;
    final Tensor domout;

    public InnerComponent() {
      super(seed);
      Tensor coeffs = RandomVariate.of(NormalDistribution.of(0, .01), randomGenerator, 4);
      Polynomial polynomial = Polynomial.of(coeffs);
      Tensor domain = Subdivide.increasing(Clips.absolute(1), length - 1);
      final Tensor xdata = Tensors.of(domain.maps(polynomial).maps(Tensors::of));
      // IO.println(Dimensions.of(xdata));
      // Tensor xdata = RandomVariate.of(NormalDistribution.standard(), randomGenerator, samples, length, d_in);
      Polynomial[] array = new Polynomial[d_out];
      array[0] = polynomial;
      for (int i = 1; i < d_out; ++i)
        array[i] = array[i - 1].derivative();
      ScalarTensorFunction stf = x -> Tensors.vector(i -> array[i].apply(x), array.length);
      domout = Drop.H__T.of(domain, kernelSize - 1);
      final Tensor ydata = Tensors.of(domout.maps(stf));
      trainingData = new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelData() {
      Convolution1DLayer convolutionLayer = Convolution1DLayer.of(bias, kernelSize, d_in, d_out);
      convolutionLayer.setRegularization(NetRegularizations.l2(l2));
      NetModel netModel = new NetModel(convolutionLayer, errorType.lossFunction);
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(3);
      {
        Tensor allP = NetLayers.parameters(netLayer).findFirst().orElseThrow().maps(DecimalForm._3);
        List<String> list2 = allP //
            .stream() //
            .map(Object::toString) //
            .collect(Collectors.toList());
        list2.add(0, "Kernel " + Dimensions.of(allP));
        VerticalTextDrawer.draw(graphics, list2, list.get(0), 14f);
      }
      {
        Show show = new Show("polynom and derivatives");
        for (int i = 0; i < d_out; ++i) {
          Showable showable = show.add(ListPlot.of(domout, trainingData.ydata().get(0, Tensor.ALL, i)));
          showable.setLabel(i == 0 ? "polynom" : i + "-th derivative");
        }
        show.render_autoIndent(graphics, list.get(1));
      }
      {
        Show show = new Show("learned");
        Tensor xdata = trainingData.xdata();
        Tensor pdata = netLayer.forwardBatch(xdata);
        ColorDataIndexed cdi = ColorDataLists._097.strict();
        for (int i = 0; i < d_out; ++i) {
          Showable showable = show.add(ListLinePlot.of(domout, trainingData.ydata().get(0, Tensor.ALL, i)));
          // showable.setLabel(i == 0 ? "polynom" : i + "-th derivative");
          showable.setStroke(STROKE);
        }
        for (int i = 0; i < d_out; ++i) {
          Showable showable = show.add(ListPlot.of(domout, pdata.get(0, Tensor.ALL, i)));
          showable.setColor(cdi.getColor(i));
          showable.setLabel(i == 0 ? "polynom" : i + "-th derivative");
        }
        show.render_autoIndent(graphics, list.get(2));
      }
    };
  }

  static void main() {
    new Conv1Demo().runStandalone();
  }
}
