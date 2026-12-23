// code by jph
package ch.alpine.cimera.dql;

import java.util.concurrent.ThreadLocalRandom;

import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetChains;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.lay.sca.ElementwiseLayers;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.los.NetLoss;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.cicada.opt.NetOptimizerFactory;
import ch.alpine.cicada.opt.NetOptimizers;
import ch.alpine.extern.ArgMax;
import ch.alpine.extern.Serialization;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.alg.UnitVector;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.BernoulliDistribution;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

public class Gridworld {
  private static final int MAX_S = 9;
  private static final Clip CLIP_STATE = Clips.positive(9);
  private static final Scalar TERMINAL = RealScalar.of(8);
  final Scalar p_explore = RealScalar.of(0.2);
  final Scalar gamma = RealScalar.of(0.9);
  final Tensor states = Range.of(0, MAX_S + 1);
  final Scalar eta = RealScalar.of(0.01);
  final NetLayer netPredic;
  NetLayer netTarget;
  final NetOptimizer netOptimizer;

  public Gridworld() {
    // input: {pos}
    // output:
    netPredic = NetChain.join( //
        SingletonLayer.ScalarToVector, //
        NetChains.linear(ElementwiseLayers.RELU, 1, 16, 2));
    NetLayers.initialize(netPredic);
    NetOptimizerFactory netOptimizerFactory = NetOptimizers.SIMPLE.with(eta);
    netOptimizer = netOptimizerFactory.apply(netPredic);
    transfer();
  }

  private void transfer() {
    netTarget = Serialization.copy(netPredic);
  }

  public void episode(int start) {
    Scalar s_prev = RealScalar.of(start);
    for (int i = 0; i < 20; ++i) {
      if (s_prev.equals(TERMINAL))
        break;
      Tensor Qs = NN(s_prev, true);
      Scalar coin = RandomVariate.of(BernoulliDistribution.of(p_explore));
      int action = Scalars.isZero(coin) //
          ? ArgMax.of(Qs)
          : ThreadLocalRandom.current().nextInt(2);
      Scalar s_next = move(s_prev, action);
      Scalar target = reward(s_next);
      boolean done = s_next.equals(TERMINAL);
      if (!done)
        target = target.add(Max.of(NN(s_next, false)).multiply(gamma));
      NetLoss netLoss = SquaredErrorLoss.INSTANCE.compute(Qs.Get(action), target);
      Scalar factor = (Scalar) netLoss.gradOutput();
      Tensor gradOutput = UnitVector.of(2, action).multiply(factor);
      netPredic.back(gradOutput);
      netOptimizer.update();
      s_prev = s_next;
    }
  }

  public Tensor NN(Scalar s, boolean predict) {
    NetLayer netLayer = predict ? netPredic : netTarget;
    return netLayer.forward(s.divide(RealScalar.of(MAX_S)));
  }

  public Scalar move(Scalar s, int a) {
    Scalar d = RealScalar.of(a == 0 ? -1 : 1);
    return CLIP_STATE.apply(s.add(d));
  }

  public Scalar reward(Scalar s_next) {
    return RealScalar.of(s_next.equals(RealScalar.of(8)) ? 10 : -1);
  }

  static void main() {
    Gridworld gridworld = new Gridworld();
    for (int ep = 0; ep < 100; ++ep) {
      int start = ThreadLocalRandom.current().nextInt(MAX_S + 10);
      start = Math.min(start, MAX_S);
      gridworld.episode(start);
      if (ep % 10 == 0)
        gridworld.transfer();
    }
    for (int s = 0; s < 10; ++s)
      IO.println(s + " -> " + gridworld.NN(RealScalar.of(s), false).maps(DecimalForm._2));
  }
}
