// code by jph
package ch.alpine.cimera;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.Showable;
import ch.alpine.bridge.fig.plt.Plot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.sca.ElementwiseLayers;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class ElementwiseLayersPlot extends ShowManipulate {
  @Override
  public Show getShow() {
    Show show = new Show();
    Clip clip = Clips.absolute(2);
    for (var e : ElementwiseLayers.values()) {
      NetLayer netLayer = e.get();
      Showable showable = show.add(Plot.of(s -> (Scalar) netLayer.forward(s), clip));
      showable.setLabel(netLayer.toString());
    }
    return show;
  }

  static void main() {
    new ElementwiseLayersPlot().runStandalone();
  }
}
