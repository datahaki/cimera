// code by jph
package ch.alpine.cimera.dict;

import java.util.stream.IntStream;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.BarChart;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

@ReflectionMarker
class ReducedWordlistShow extends ShowManipulate {
  public String filter = "eng-";

  @Override
  protected Show getShow() {
    Show show = new Show();
    Tensor series = Tensors.of(Tensor.of(IntStream.range(0, StaticHelper.PRIORITY.length()) //
        .map(i -> StaticHelper.wordlist(filter, i + 1).size()) //
        .mapToObj(RealScalar::of)));
    show.add(BarChart.of(series));
    return show;
  }

  static void main() {
    new ReducedWordlistShow().runStandalone();
  }
}
