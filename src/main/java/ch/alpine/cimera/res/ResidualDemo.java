// code by jph
package ch.alpine.cimera.res;

import java.awt.Container;
import java.util.Random;
import java.util.random.RandomGenerator;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowGridComponent;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.pro.ManipulateProvider;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetChains;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.lay.ResidualLayer;
import ch.alpine.cicada.lay.sca.ElementwiseLayers;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.mod.NetModels;
import ch.alpine.cicada.run.NetTrain;
import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.NetShows;
import ch.alpine.cimera.OptParam;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.TableBuilder;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;

@ReflectionMarker
class ResidualDemo implements ManipulateProvider {
  public Integer seed = 0;
  public Integer dinout = 4;
  public Integer hidden = 10;
  public Integer samples = 20;
  public Integer batch_size = 5;
  public Integer maxEpoch = 200;
  public final OptParam optParam = new OptParam();

  @Override
  public Container getContainer() {
    NetModel netModel = NetModels.softmax_argMax( //
        new ResidualLayer(NetChains.linear(ElementwiseLayers.GELU, dinout, hidden, dinout)));
    NetLayer netLayer = netModel.netLayer();
    RandomGenerator randomGenerator = new Random(seed);
    NetLayers.initialize(netLayer, randomGenerator);
    Tensor xdata = RandomVariate.of(NormalDistribution.standard(), randomGenerator, samples, dinout);
    Tensor ydata = netLayer.forwardBatch(xdata);
    // ---
    NetLayers.initialize(netLayer);
    NetTrain netTrain = new NetTrain(netModel, optParam.create());
    NetParamTracker netParamTracker = new NetParamTracker();
    netTrain.addListener(netParamTracker);
    TrainingData trainingData = new TrainingData(xdata, ydata);
    netTrain.setMaxEpochs(maxEpoch);
    netTrain.runAsBatches(trainingData, batch_size);
    Show show0 = new Show();
    {
      show0.setShowLabel("net param");
      TableBuilder table = netParamTracker.tparam;
      int n = table.getRow(0).length();
      for (int i = 1; i < n; ++i)
        show0.add(ListLinePlot.of(table.getColumns(0, i)));
    }
    Show show1 = NetShows.loss(netTrain.tloss);
    return ShowGridComponent.of(show0, show1);
  }

  static void main() {
    new ResidualDemo().runStandalone();
  }
}
