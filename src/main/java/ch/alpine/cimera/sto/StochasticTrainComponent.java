// code by jph
package ch.alpine.cimera.sto;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.cimera.AbstractTrainComponent;
import ch.alpine.cimera.TrainingDataCreator;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.num.Boole;

public abstract class StochasticTrainComponent extends AbstractTrainComponent {
  final LineValidation lineValidation;

  public StochasticTrainComponent(int seed, TrainingDataCreator trainingDataCreator, LineValidation lineValidation) {
    super(seed, trainingDataCreator);
    this.lineValidation = lineValidation;
  }

  @Override
  protected Show getValidationShow() {
    Show show = new Show("Network accuracy");
    String[] LABELS = { "validation" };
    for (int col : new int[] { 0 }) {
      Tensor points = tableBuilder.getColumns(0, 1 + col);
      show.add(ListLinePlot.of(points)).setLabel(LABELS[col]);
    }
    return show;
  }

  @Override
  public final boolean epoch(NetTrain netTrain) {
    NetLayer netLayer = netTrain.netModel().netLayer();
    Tensor xdata = validateData.xdata();
    Tensor ypred = netLayer.forwardBatch(xdata);
    int length = xdata.length();
    Scalar sum = RealScalar.ZERO;
    for (int i = 0; i < length; ++i) {
      boolean check = lineValidation.check(xdata.ref(i), ypred.Get(i));
      sum = sum.add(Boole.of(check));
    }
    Scalar val = sum.divide(RealScalar.of(length));
    tableBuilder.appendRow(RealScalar.of(netTrain.getTotalEpochs()), val.maps(SI.PERCENT.unitConvert()));
    // {
    // Tensor tensor = Tuples.of(Range.of(0, 6), 3);
    // Tensor forwardBatch = netLayer.forwardBatch(tensor);
    // Map<Tensor, Long> map = Tally.sorted(forwardBatch);
    // IO.println(map);
    // }
    return true;
  }
}
