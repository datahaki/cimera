// code by jph
package ch.alpine.cimera.sto;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.DropoutLayer;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.TrainableNetLayer;
import ch.alpine.cicada.lay.att.CutSelfAttentionLayer;
import ch.alpine.cicada.lay.att.GroupedQueryAttentionLayer;
import ch.alpine.cicada.lay.att.MultiHeadSelfAttentionLayer;
import ch.alpine.cicada.lay.att.SelfAttentionLayer;
import ch.alpine.cicada.lay.cnv.Convolution1DLayer;
import ch.alpine.cicada.lay.emb.UnitVectorLayer;
import ch.alpine.cicada.lay.lin.GRULayer;
import ch.alpine.cicada.lay.red.ExtractLayer;
import ch.alpine.cicada.lay.red.MaxPoolingLayer;
import ch.alpine.cicada.lay.red.MeanPoolingLayer;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.reg.NetRegularizations;
import ch.alpine.cimera.BaseNetDemo;
import ch.alpine.cimera.NetModelData;
import ch.alpine.cimera.NetTrainComponent;
import ch.alpine.cimera.OptLinearChain;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
class StochasticDemo extends BaseNetDemo {
  public enum Mode {
    SelfAttention,
    _2x_SelfAttention,
    Conv_SelfAttention,
    MultiHead,
    GroupedQuery,
    Gru,
  }

  public enum Pool {
    Extract {
      @Override
      NetLayer layer(int queryIndex) {
        return new ExtractLayer(queryIndex);
      }
    },
    Mean {
      @Override
      NetLayer layer(int queryIndex) {
        return new MeanPoolingLayer();
      }
    },
    Max {
      @Override
      NetLayer layer(int queryIndex) {
        return new MaxPoolingLayer();
      }
    };

    abstract NetLayer layer(int queryIndex);
  }

  public Integer d_emb = 3;
  public Integer d_k = 24;
  public Integer numHeads = 2;
  public Integer numKvHeads = 1;
  public Integer d_head = 8;
  public Mode mode = Mode.Conv_SelfAttention;
  public Pool pool = Pool.Extract;
  public Boolean convBias = true;
  public Boolean rope = true;
  public Boolean causal = false;
  public Scalar l2 = RealScalar.of(0.001);
  public final OptLinearChain optLinearChain = new OptLinearChain(24);
  public final OptTask optTask = new OptTask();

  @Override
  public NetTrainComponent createNetTrainComponent() {
    return new InnerComponent();
  }

  class InnerComponent extends StochasticTrainComponent {
    public InnerComponent() {
      super(seed, optTask, optTask.lineValidation());
    }

    @Override
    public NetModelData createNetModelData() {
      final NetLayer netLayer;
      final int extract = optTask.length - 1;
      switch (mode) {
      case SelfAttention: {
        TrainableNetLayer ropeAttentionLayer = SelfAttentionLayer.of(optTask.v, d_k, causal, rope);
        ropeAttentionLayer.setRegularization(NetRegularizations.l2(l2));
        NetLayer linearLayer = optLinearChain.create(optTask.v, optTask.numClasses());
        netLayer = NetChain.join( //
            new UnitVectorLayer(optTask.v), //
            ropeAttentionLayer, //
            pool.layer(extract), //
            linearLayer);
        break;
      }
      case _2x_SelfAttention: {
        int dHidden = d_k;
        TrainableNetLayer attn1 = CutSelfAttentionLayer.of(optTask.v, dHidden, causal, rope);
        attn1.setRegularization(NetRegularizations.l2(l2));
        TrainableNetLayer attn2 = SelfAttentionLayer.of(dHidden, dHidden, causal, rope);
        attn2.setRegularization(NetRegularizations.l2(l2));
        NetLayer linearLayer = optLinearChain.create(dHidden, optTask.numClasses());
        netLayer = NetChain.join( //
            new UnitVectorLayer(optTask.v), //
            attn1, //
            attn2, //
            pool.layer(extract), //
            linearLayer);
        break;
      }
      case Conv_SelfAttention: {
        int kernelSize = 2;
        // adjust to length - 1 if Convolution1DLayer pads to preserve length
        int extractIndex = extract - kernelSize + 1;
        Convolution1DLayer conv1D = Convolution1DLayer.of(convBias, kernelSize, optTask.v, d_k);
        conv1D.setRegularization(NetRegularizations.l2(l2));
        TrainableNetLayer trainableNetLayer = SelfAttentionLayer.of(d_k, d_k, causal, rope);
        trainableNetLayer.setRegularization(NetRegularizations.l2(l2));
        NetLayer linearLayer = optLinearChain.create(d_k, optTask.numClasses());
        netLayer = NetChain.join( //
            new UnitVectorLayer(optTask.v), //
            conv1D, //
            trainableNetLayer, //
            pool.layer(extractIndex), //
            linearLayer);
        break;
      }
      case MultiHead:
      case GroupedQuery: {
        int numClasses = optTask.numClasses();
        TrainableNetLayer trainableNetLayer = mode == Mode.MultiHead
            ? MultiHeadSelfAttentionLayer.of(optTask.v, numHeads, d_head, causal, rope)
            : GroupedQueryAttentionLayer.of(optTask.v, numHeads, numKvHeads, d_head, causal, rope);
        trainableNetLayer.setRegularization(NetRegularizations.l2(l2));
        NetLayer linearLayer = optLinearChain.create(optTask.v, numClasses);
        netLayer = NetChain.join( //
            new UnitVectorLayer(optTask.v), //
            trainableNetLayer, //
            pool.layer(extract), //
            linearLayer);
        break;
      }
      case Gru: {
        GRULayer gruLayer = new GRULayer(optTask.v, d_k);
        gruLayer.setRegularization(NetRegularizations.l2(l2));
        netLayer = NetChain.join( //
            // new VectorEmbeddingLayer(optTask.v, d_emb), //
            new UnitVectorLayer(optTask.v), //
            gruLayer, //
            // extraction in last element is intentional, as GRU has most deduction power in final output
            pool.layer(optTask.length - 1), //
            DropoutLayer.of(optLinearChain.dropout_p), //
            optLinearChain.create(d_k, optTask.v));
        break;
      }
      default:
        throw new IllegalArgumentException("Unexpected value: " + mode);
      }
      NetModel netModel = NetModels.softmax_argMax(netLayer);
      return new NetModelData(netModel, this);
    }
  }

  static void main() {
    new StochasticDemo().runStandalone();
  }
}
