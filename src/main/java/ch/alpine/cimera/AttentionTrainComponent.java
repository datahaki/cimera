// code by jph
package ch.alpine.cimera;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.los.BitMetrics;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorSum;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.red.KroneckerDelta;

public abstract class AttentionTrainComponent extends AbstractTrainComponent {
  public AttentionTrainComponent(int seed, TrainingDataCreator trainingDataCreator) {
    super(seed, trainingDataCreator);
  }

  @Override
  protected Show getValidationShow() {
    Show show = new Show("Network accuracy");
    String[] LABELS = { "validation", "precision", "recall", "f1" };
    for (int col : new int[] { 0, 1, 2, 3 }) {
      Tensor points = tableBuilder.getColumns(0, 1 + col);
      show.add(ListLinePlot.of(points)).setLabel(LABELS[col]);
    }
    return show;
  }

  @Override
  public final boolean epoch(NetTrain netTrain) {
    NetLayer netLayer = netTrain.netModel().netLayer();
    Tensor xdata = validateData.xdata();
    Tensor ydata = validateData.ydata();
    Tensor ypred = netLayer.forwardBatch(xdata);
    BitMetrics bitMetrics = BitMetrics.of(ypred, ydata);
    Scalar sum = (Scalar) TensorSum.sum(KroneckerDelta::of, ypred, ydata);
    Scalar val = sum.divide(RealScalar.of(ydata.length()));
    Tensor eval = Tensors.of(val, bitMetrics.precision(), bitMetrics.recall(), bitMetrics.f1());
    tableBuilder.appendRow(RealScalar.of(netTrain.getTotalEpochs()), eval.maps(SI.PERCENT.unitConvert()));
    return true;
  }
}
