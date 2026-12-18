// code by jph
package ch.alpine.cimera.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;
import java.util.function.Supplier;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.Showable;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.fig.plt.Plot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.SlicedLayer;
import ch.alpine.cicada.lay.emb.EmbeddingLayer;
import ch.alpine.cicada.lay.emb.UnitVectorLayer;
import ch.alpine.cicada.lay.str.Flatten1Layer;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.UniformDistribution;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;
import ch.alpine.tensor.sca.bes.BesselJ;
import ch.alpine.tensor.sca.ply.Chebyshev;

@ReflectionMarker
class FeatureDemo extends BaseNetDemo {
  enum FeatureFunc {
    Chebyshev_T {
      @Override
      ScalarUnaryOperator create(int i) {
        return Chebyshev.T.of(i);
      }
    },
    Bessel_J {
      @Override
      ScalarUnaryOperator create(int i) {
        return x -> BesselJ.of(i, x);
      }
    };

    abstract ScalarUnaryOperator create(int i);
  }

  public static final Clip DOMAIN = Clips.absoluteOne();
  public Integer samples = 500;
  public FeatureFunc featureFunc = FeatureFunc.Chebyshev_T;
  public Integer V = 4;
  public Integer D = 3;
  public Boolean oneHot = false;
  public final OptLinearChain optLinearChain = new OptLinearChain(16, 8);

  private int d_emb() {
    return 1 + (oneHot ? V : D);
  }

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent implements Supplier<TrainingData> {
    final TrainingData validateData;

    public InnerComponent() {
      super(seed);
      validateData = get();
    }

    @Override
    public TrainingData get() {
      Tensor X = RandomVariate.of(UniformDistribution.of(DOMAIN), randomGenerator, samples, 1);
      Tensor I = RandomVariate.of(DiscreteUniformDistribution.forArray(V), randomGenerator, samples, 1);
      Tensor xdata = Join.of(1, X, I);
      Tensor ydata = TensorMap.of(xi -> featureFunc.create(xi.Get(1).number().intValue()).apply(xi.Get(0)), //
          xdata);
      // assignment of random labels to points
      return new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelData() {
      NetLayer netLayer = NetChain.join( //
          SlicedLayer.of( //
              SingletonLayer.ScalarToVector, //
              oneHot //
                  ? new UnitVectorLayer(V)
                  : new EmbeddingLayer(V, D)), //
          new Flatten1Layer(), //
          optLinearChain.create(d_emb(), 1), //
          SingletonLayer.VectorToScalar);
      NetModel netModel = new NetModel(netLayer, SquaredErrorLoss.INSTANCE);
      return new NetModelData(netModel, this);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(1);
      Clip clip = Clips.operator(RealScalar.of(1.2)::multiply).apply(DOMAIN);
      Show show = new Show("approximation");
      show.add(ListPlot.of( //
          validateData.xdata().get(Tensor.ALL, 0), //
          validateData.ydata())).setAlpha(64);
      for (int i = 0; i < V; ++i) {
        Scalar si = RealScalar.of(i);
        Showable showable = show.add(Plot.of(x -> (Scalar) netLayer.forward(Tensors.of(x, si)), clip));
        showable.setLabel(featureFunc + "_" + i);
      }
      show.render_autoIndent(graphics, list.get(0));
    }
  }

  static void main() {
    new FeatureDemo().runStandalone();
  }
}
