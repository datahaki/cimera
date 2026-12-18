// code by jph
package ch.alpine.cimera;

import java.awt.Font;
import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.function.Supplier;

import ch.alpine.bridge.awt.VerticalTextDrawer;
import ch.alpine.bridge.fig.GraphicsGrid;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorSum;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Last;
import ch.alpine.tensor.alg.TensorRank;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.io.MatrixForm;
import ch.alpine.tensor.io.TableBuilder;
import ch.alpine.tensor.red.KroneckerDelta;

public abstract class AttentionTrainComponent extends NetTrainComponent implements Supplier<TrainingData> {
  private static final int EXAMPLES_SIZE = 15;
  // ---
  final TrainingDataCreator trainingDataCreator;
  public final TrainingData validateData;
  private final TableBuilder tableBuilder = new TableBuilder();
  private BitMetrics _bitMetrics = null;

  public AttentionTrainComponent(int seed, TrainingDataCreator trainingDataCreator) {
    super(seed);
    this.trainingDataCreator = trainingDataCreator;
    validateData = get();
  }

  @Override
  public final TrainingData get() {
    return trainingDataCreator.createTrainingData(randomGenerator);
  }

  @Override
  protected final void paintComponent(Graphics graphics, NetModel netModel) {
    List<Rectangle> list = GraphicsGrid.row(3, rectangles(1).get(0));
    {
      Tensor xdata = validateData.xdata();
      Tensor ydata = validateData.ydata();
      List<String> text = new ArrayList<>();
      text.add("Training Data Examples:");
      Tensor probe = xdata.ref(0);
      boolean isRankLow = TensorRank.of(probe) <= 1;
      if (isRankLow)
        for (int c = 0; c < Math.min(EXAMPLES_SIZE, xdata.length()); ++c)
          text.add(xdata.ref(c) + " \u2192 " + ydata.ref(c)); // left arrow
      else {
        MatrixForm.stream(probe).forEach(text::add);
        text.add(" \u2193 "); // down arrow
        text.add(ydata.ref(0).toString());
      }
      Rectangle rectangle = list.get(0);
      rectangle.width *= 2;
      VerticalTextDrawer.draw(graphics, text, rectangle, 14);
    }
    Tensor points = tableBuilder.getColumns(0, 1);
    if (!Tensors.isEmpty(points)) {
      String string = Last.of(points).Get(1).maps(DecimalForm._1).toString();
      Show show = new Show("Network accuracy validation: " + string);
      show.add(ListLinePlot.of(points));
      show.render_autoIndent(graphics, list.get(2));
    }
    BitMetrics bitMetrics = _bitMetrics;
    if (Objects.nonNull(bitMetrics)) {
      graphics.setFont(new Font(Font.DIALOG, Font.PLAIN, 14));
      Rectangle rectangle = list.get(0);
      graphics.drawString("" + bitMetrics, rectangle.x, rectangle.y + rectangle.height - 20);
    }
  };

  @Override
  public boolean epoch(NetTrain netTrain) {
    NetLayer netLayer = netTrain.netModel().netLayer();
    Scalar eval = eval(netLayer, validateData);
    tableBuilder.appendRow(RealScalar.of(netTrain.getTotalEpochs()), SI.PERCENT.unitConvert(eval));
    return true;
  }

  private Scalar eval(NetLayer netLayer, TrainingData trainingData) {
    Tensor xdata = trainingData.xdata();
    Tensor ydata = trainingData.ydata();
    Tensor ypred = netLayer.forwardBatch(xdata);
    _bitMetrics = BitMetrics.of(ypred, ydata);
    Scalar sum2 = (Scalar) TensorSum.sum(KroneckerDelta::of, ypred, ydata);
    return sum2.divide(RealScalar.of(ydata.length()));
  }
}
