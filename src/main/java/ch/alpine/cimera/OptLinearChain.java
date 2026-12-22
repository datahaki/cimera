// code by jph
package ch.alpine.cimera;

import java.util.ArrayList;
import java.util.List;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetChains;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.lin.SwiGLULayer;
import ch.alpine.cicada.lay.sca.ElementwiseLayers;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.reg.NetRegularizations;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

@ReflectionMarker
public class OptLinearChain {
  public Tensor hidden = Tensors.empty();
  public Scalar l2 = RealScalar.of(1e-3);
  public ElementwiseLayers between = ElementwiseLayers.RELU;
  public Scalar dropout_p = RealScalar.ZERO;

  public OptLinearChain(int... dims) {
    hidden = Tensors.vectorInt(dims);
  }

  public OptLinearChain(ElementwiseLayers between, int... dims) {
    this.between = between;
    hidden = Tensors.vectorInt(dims);
  }

  public NetLayer create(int d_in, int d_out) {
    List<Integer> list = new ArrayList<>();
    list.add(d_in);
    int depth = hidden.length();
    for (int i = 0; i < depth; ++i)
      list.add(Scalars.intValueExact(hidden.Get(i)));
    list.add(d_out);
    return NetChains.linearWithDropout(list, between, NetRegularizations.l2(l2), dropout_p);
  }

  public NetLayer swiGLU(int d_in, int d_out) {
    int depth = hidden.Get(0).number().intValue();
    return new SwiGLULayer(d_in, depth, d_out);
  }

  public NetLayer asSUO() {
    return NetChain.join( //
        SingletonLayer.ScalarToVector, //
        create(1, 1), //
        SingletonLayer.VectorToScalar);
  }
}
