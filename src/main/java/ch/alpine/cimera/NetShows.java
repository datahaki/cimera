// code by jph
package ch.alpine.cimera;

import java.util.Optional;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.grd.AxisMaps;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.fig.plt.MatrixPlot;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.run.NetParamDeltaTracker;
import ch.alpine.cicada.run.NetParamStatTracker;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.col.ColorDataGradients;
import ch.alpine.tensor.io.TableBuilder;
import ch.alpine.tensor.sca.Sign;

public enum NetShows {
  ;
  public static Show loss(TableBuilder tloss) {
    Show show = new Show("loss");
    Tensor[] tensors = tloss.oneToMany();
    for (int i = 0; i < tensors.length; ++i) {
      Tensor XY = Tensor.of(tensors[i].stream().filter(xy -> Sign.isPositive(xy.Get(1))));
      if (!Tensors.isEmpty(XY)) {
        // IO.println("plotting: " + XY);
        show.add(ListLinePlot.of(XY)).setLabel(NetTrain.LOSS_LABELS[i]);
      }
    }
    show.showOptions.axisOptionsY.axisMap = AxisMaps.LOG10;
    return show;
  }

  public static Show pMatrix(NetLayer netLayer) {
    Show show = new Show("parameter matrix");
    Tensor matrix = NetLayers.parametersAsMatrix(netLayer);
    show.add(MatrixPlot.of(matrix, ColorDataGradients.THERMOMETER, true));
    return show;
  }

  public static Show delta(NetParamDeltaTracker netParamDeltaTracker) {
    Show show = new Show("parameter change");
    Optional<Tensor> optional = netParamDeltaTracker.getDelta();
    if (optional.isPresent()) {
      Tensor matrix = NetLayers.parametersAsMatrix(optional.get());
      show.add(MatrixPlot.of(matrix, ColorDataGradients.THERMOMETER, true));
    }
    return show;
  }

  public static Show delta2(NetParamDeltaTracker netParamDeltaTracker) {
    Show show = new Show("delta");
    Optional<Tensor> optional = netParamDeltaTracker.getDelta2nd();
    if (optional.isPresent()) {
      Tensor matrix = NetLayers.parametersAsMatrix(optional.get());
      show.add(MatrixPlot.of(matrix, ColorDataGradients.THERMOMETER, true));
    }
    return show;
  }

  public static Show param(NetParamStatTracker netParamStatTracker) {
    Show show = new Show("parameter stats");
    Tensor[] tensors = netParamStatTracker.tableBuilder().oneToMany();
    for (int i = 0; i < tensors.length; ++i)
      show.add(ListLinePlot.of(tensors[i])).setLabel(NetParamStatTracker.LABELS[i]);
    return show;
  }

  public static Show paramLog(NetParamStatTracker netParamStatTracker) {
    Show show = new Show("parameter stats");
    Tensor[] tensors = netParamStatTracker.tableBuilder().oneToMany();
    for (int i = 0; i < tensors.length; ++i)
      show.add(ListLinePlot.of(tensors[i])).setLabel(NetParamStatTracker.LABELS[i]);
    return show;
  }
}
