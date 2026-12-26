// code by jph
package ch.alpine.cimera.img;

import java.awt.Color;
import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;
import java.util.stream.Collectors;

import ch.alpine.bridge.awt.TextFitter;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ImagePlot;
import ch.alpine.bridge.fig.plt.MatrixPlot;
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
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Drop;
import ch.alpine.tensor.alg.Subdivide;
import ch.alpine.tensor.fft.ListCorrelate;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.io.ImageFormat;
import ch.alpine.tensor.nrm.NormalizeTotal;
import ch.alpine.tensor.sca.Clips;
import ch.alpine.tensor.sca.win.WindowFunctions;

@ReflectionMarker
class ColorConv1Demo extends BaseNetDemo {
  public ColorImage imageName = ColorImage.th;
  public WindowFunctions wf = WindowFunctions.DIRICHLET;
  public Integer blur_width = 5;
  public Integer kernelSize = 3;
  public Boolean bias = false;
  public Tensor redux = Tensors.vector(.2, .3, .4, .0);
  public Scalar l2 = RealScalar.of(0.001);
  public LossType errorType = LossType.SQUARED;
  public Boolean clip_xFF = false;

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      final Tensor image = imageName.load_unitize();
      Tensor mask = NormalizeTotal.FUNCTION.apply( //
          Subdivide.intermediate_increasing(Clips.absolute(Rational.HALF), blur_width).maps(wf.get()));
      Tensor xdata = TensorMap.of(v -> ListCorrelate.of(mask, v), image);
      Tensor ydata = TensorMap.of(v -> Drop.H__T.of(v, mask.length() - 1 + kernelSize - 1), image);
      ydata = TensorMap.of(redux::dot, ydata, 2);
      Convolution1DLayer convolutionLayer = Convolution1DLayer.toScalar(bias, kernelSize, 4);
      NetLayers.initialize(convolutionLayer);
      convolutionLayer.forwardBatch(xdata).subtract(ydata);
      trainingData = new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelData() {
      Convolution1DLayer convolutionLayer = Convolution1DLayer.toScalar(bias, kernelSize, 4);
      convolutionLayer.setRegularization(NetRegularizations.l2(l2));
      NetModel netModel = new NetModel(convolutionLayer, errorType.lossFunction);
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(4);
      {
        Tensor allP = NetLayers.parameters(netLayer).findFirst().orElseThrow().maps(DecimalForm._3);
        List<String> list2 = allP //
            .stream() //
            .map(Object::toString) //
            .collect(Collectors.toList());
        list2.add(0, "Kernel " + Dimensions.of(allP));
        String collect = list2.stream().collect(Collectors.joining(" "));
        graphics.setColor(Color.BLACK);
        TextFitter.draw(graphics, collect, list.get(0), 14);
      }
      {
        Show show = new Show("horz. blurred image");
        Tensor image = trainingData.xdata();
        show.add(ImagePlot.of(ImageFormat.of(image.multiply(GrayscaleImage.xFF))));
        show.render_autoIndent(graphics, list.get(1));
      }
      final Tensor pdata = netLayer.forwardBatch(trainingData.xdata());
      final Tensor image = pdata;
      {
        Show show = new Show("network output");
        Tensor preim = image;
        if (clip_xFF)
          preim = preim.maps(Clips.unit());
        show.add(ImagePlot.of(ImageFormat.of(preim.multiply(GrayscaleImage.xFF))));
        show.render_autoIndent(graphics, list.get(3));
      }
      {
        Show show = new Show("error");
        Tensor preim = image.subtract(trainingData.ydata());
        show.add(MatrixPlot.of(preim, true));
        show.render_autoIndent(graphics, list.get(2));
      }
    };
  }

  static void main() {
    new ColorConv1Demo().runStandalone();
  }
}
