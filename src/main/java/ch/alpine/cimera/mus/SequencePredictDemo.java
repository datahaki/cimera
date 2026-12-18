// code by jph
package ch.alpine.cimera.mus;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.DropoutLayer;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.lin.GRULayer;
import ch.alpine.cicada.lay.lin.LinearLayer;
import ch.alpine.cicada.lay.red.ExtractLayer;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.reg.NetRegularizations;
import ch.alpine.cimera.AttentionTrainComponent;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptConv1DChain;
import ch.alpine.cimera.TrainingDataCreator;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
class SequencePredictDemo extends BaseNetDemo {
  public final SequencesDataCreator sequencesDataCreator = new SequencesDataCreator();
  public Integer samples = 200;
  public Integer d_hidden = 64;
  public Scalar dropout_p = RealScalar.of(0.03);
  public Scalar l2 = RealScalar.of(0.03);
  public final OptConv1DChain optConv1DChain = new OptConv1DChain();

  enum Mode {
    GRU,
    CNV_GRU,
    //
    ;
  }

  public Mode mode = Mode.GRU;

  @Override
  protected NetTrainComponent createNetTrainComponent() {
    return new InnerComponent(sequencesDataCreator);
  }

  class InnerComponent extends AttentionTrainComponent {
    public InnerComponent(TrainingDataCreator trainingDataCreator) {
      super(seed, trainingDataCreator);
    }

    @Override
    public NetModelData createNetModelData() {
      int v = sequencesDataCreator.sequencesData.v;
      LinearLayer linearLayer = new LinearLayer(d_hidden, v);
      linearLayer.setRegularization(NetRegularizations.l2(l2));
      NetLayer netLayer = null;
      switch (mode) {
      case GRU: {
        netLayer = NetChain.join( //
            new GRULayer(v, d_hidden), //
            new ExtractLayer(sequencesDataCreator.length - 1), //
            DropoutLayer.of(dropout_p), //
            linearLayer);
        break;
      }
      case CNV_GRU:
        netLayer = NetChain.join( //
            optConv1DChain.create(v, v), //
            new GRULayer(v, d_hidden), //
            new ExtractLayer(sequencesDataCreator.length - 1), //
            DropoutLayer.of(dropout_p), //
            linearLayer);
        break;
      default:
        break;
      }
      NetModel netModel = NetModels.logits(netLayer);
      return new NetModelData(netModel, this);
    }
  }

  static void main() {
    new SequencePredictDemo().runStandalone();
  }
}
