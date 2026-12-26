// code by jph
package ch.alpine.cimera.usr;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.Plot;
import ch.alpine.cicada.los.HuberLoss;
import ch.alpine.cicada.los.LossFunction;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

class HuberPlot extends ShowManipulate {
  public Scalar delta = RealScalar.of(1.0);

  @Override
  protected Show getShow() {
    LossFunction lossFunction = HuberLoss.of(delta);
    ScalarUnaryOperator suo1 = x -> lossFunction.compute(x, RealScalar.ZERO).loss();
    ScalarUnaryOperator suo2 = x -> SquaredErrorLoss.INSTANCE.compute(x, RealScalar.ZERO).loss();
    Show show = new Show();
    Clip domain = Clips.absolute(2);
    show.add(Plot.of(suo1, domain)).setLabel("huber");
    show.add(Plot.of(suo2, domain)).setLabel("SEL");
    return show;
  }

  static void main() {
    new HuberPlot().runStandalone();
  }
}
