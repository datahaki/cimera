// code by jph
package ch.alpine.cimera;

import java.util.ArrayList;
import java.util.List;

import ch.alpine.bridge.ref.ann.FieldSelectionArray;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.ZeroPad1DLayer;
import ch.alpine.cicada.lay.cnv.Convolution1DLayer;
import ch.alpine.cicada.lay.sca.ElementwiseLayers;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

@ReflectionMarker
public class OptConv1DChain {
  public Boolean bias = false;
  @FieldSelectionArray({ "3", "5", "7" })
  public Integer kernelSize = 5;
  public Tensor hidden = Tensors.empty();
  public ElementwiseLayers between = ElementwiseLayers.TANH;

  public OptConv1DChain(int... dims) {
    hidden = Tensors.vectorInt(dims);
  }

  public NetLayer create(int d_in, int d_out) {
    List<NetLayer> list = new ArrayList<>();
    int prev = d_in;
    for (Tensor _x : hidden) {
      Scalar x = (Scalar) _x;
      int d = Scalars.intValueExact(x);
      list.add(new ZeroPad1DLayer((kernelSize - 1) / 2));
      list.add(Convolution1DLayer.of(bias, kernelSize, prev, d));
      list.add(between.get());
      prev = d;
    }
    list.add(new ZeroPad1DLayer((kernelSize - 1) / 2));
    list.add(Convolution1DLayer.of(true, kernelSize, prev, d_out));
    return new NetChain(list);
  }

  public NetLayer toScalar(int d_in) {
    List<NetLayer> list = new ArrayList<>();
    int prev = d_in;
    for (Tensor _x : hidden) {
      Scalar x = (Scalar) _x;
      int d = Scalars.intValueExact(x);
      list.add(new ZeroPad1DLayer((kernelSize - 1) / 2));
      list.add(Convolution1DLayer.of(bias, kernelSize, prev, d));
      list.add(between.get());
      prev = d;
    }
    list.add(new ZeroPad1DLayer((kernelSize - 1) / 2));
    list.add(Convolution1DLayer.toScalar(true, kernelSize, prev));
    return new NetChain(list);
  }
}
