// code by jph
package ch.alpine.cimera.dql;

import java.util.concurrent.ThreadLocalRandom;
import java.util.random.RandomGenerator;

import ch.alpine.bridge.util.RingBuffer;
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
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.alg.UnitVector;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.BernoulliDistribution;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

public class GridworldRep {
  record Step(Tensor s_prev, Tensor action, Scalar reward, Tensor s_next, boolean done) {
  }

  private static final int MAX_S = 9;
  private static final Clip CLIP_STATE = Clips.positive(9);
  private static final Scalar TERMINAL = RealScalar.of(8);
  final int episodeMaxLen = 20;
  final Scalar p_explore = RealScalar.of(0.2);
  final Scalar gamma = RealScalar.of(0.9);
  final Tensor states = Range.of(0, MAX_S + 1);
  final Scalar eta = RealScalar.of(0.01);
  final NetLayer netLayer;
  final NetOptimizer netOptimizer;
  final RingBuffer<Step> ringBuffer = new RingBuffer<>(50);
  final int batch_size = 20;

  public GridworldRep() {
    // input: {pos}
    // output:
    netLayer = NetChain.join( //
        SingletonLayer.ScalarToVector, //
        NetChains.linear(ElementwiseLayers.RELU, 1, 16, 2));
    NetLayers.initialize(netLayer);
    NetOptimizerFactory netOptimizerFactory = NetOptimizers.SIMPLE.with(eta);
    netOptimizer = netOptimizerFactory.apply(netLayer);
  }

  public void episode(int start) {
    Scalar s_prev = RealScalar.of(start);
    for (int i = 0; i < episodeMaxLen; ++i) {
      if (s_prev.equals(TERMINAL))
        break;
      Tensor Qs = evalNN(s_prev, true);
      Scalar coin = RandomVariate.of(BernoulliDistribution.of(p_explore));
      int action = Scalars.isZero(coin) //
          ? ArgMax.of(Qs)
          : ThreadLocalRandom.current().nextInt(2);
      Scalar s_next = move(s_prev, action);
      // ---
      Scalar reward = reward(s_next);
      Step step = new Step(s_prev, RealScalar.of(action), reward, s_next, s_next.equals(TERMINAL));
      ringBuffer.append(step);
      s_prev = s_next;
    }
  }

  public Tensor evalNN(Scalar s, boolean predict) {
    CLIP_STATE.requireInside(s);
    return netLayer.forward(s.divide(RealScalar.of(MAX_S)));
  }
  // private static final Scalar SCALE_S = RealScalar.of(MAX_S);
  // final NetLayer netLayer;
  // final NetLayer netTarget;
  // final NetOptimizer netOptimizer;
  // int replayUpdates = 0;
  // int targetSyncInterval = 20;
  //
  // record Step(Scalar s_prev, int action, Scalar reward, Scalar s_next, boolean done) {
  // }
  //
  // public Tensor evalNN(Scalar s, boolean predict) {
  // CLIP_STATE.requireInside(s);
  // return netLayer.forward(s.divide(SCALE_S));
  // }
  //
  // public Tensor evalTargetNN(Scalar s) {
  // CLIP_STATE.requireInside(s);
  // return netTarget.forward(s.divide(SCALE_S));
  // }
  //
  // public void syncTarget() {
  // // Replace with your library's exact parameter-copy/transfer call if Serialization.copy isn't used.
  // NetLayers.copyParameters(netLayer, netTarget);
  // }

  public Scalar move(Scalar s, int a) {
    Scalar d = RealScalar.of(a == 0 ? -1 : 1);
    return CLIP_STATE.apply(s.add(d));
  }

  public Scalar reward(Scalar s_next) {
    return RealScalar.of(s_next.equals(TERMINAL) ? 10 : -1);
  }

  public void replay() {
    RandomGenerator randomGenerator = ThreadLocalRandom.current();
    for (int b = 0; b < 2; ++b) {
      Tensor xdata = Tensors.reserve(batch_size);
      Tensor targets = Tensors.reserve(batch_size);
      int[] actions = new int[batch_size];
      for (int c = 0; c < batch_size; ++c) {
        int index = randomGenerator.nextInt(ringBuffer.size());
        Step step = ringBuffer.get(index);
        xdata.append(step.s_prev);
        // TODO
        // if (!s_next.equals(TERMINAL))
        // reward = reward.add(Max.of(evalNN(s_next, false)).multiply(gamma));
        targets.append(step.reward);
        actions[c] = ((Scalar) step.action).number().intValue();
      }
      Tensor Y = netLayer.forwardBatch(xdata);
      Tensor predict = Tensors.vector(c -> Y.Get(c, actions[c]), batch_size);
      NetLoss netLoss = SquaredErrorLoss.INSTANCE.computeBatch(predict, targets);
      Tensor factors = netLoss.gradOutput();
      Tensor gradOutput = Tensors.vector(c -> UnitVector.of(2, actions[c]).multiply(factors.Get(c)), batch_size);
      netLayer.backBatch(gradOutput);
      netOptimizer.update();
    }
  }
  // MINIMAL FIX:
  // record Step(Scalar s_prev, int action, Scalar reward, Scalar s_next, boolean done) {
  // }
  //
  // public void replay() {
  // if (ringBuffer.size() < batch_size)
  // return;
  // RandomGenerator rng = ThreadLocalRandom.current();
  // for (int b = 0; b < 2; ++b) {
  // Tensor xdata = Tensors.reserve(batch_size);
  // Tensor targets = Tensors.reserve(batch_size);
  // int[] actions = new int[batch_size];
  // for (int c = 0; c < batch_size; ++c) {
  // Step step = ringBuffer.get(rng.nextInt(ringBuffer.size()));
  // xdata.append(step.s_prev.divide(SCALE_S));
  // actions[c] = step.action;
  // Scalar target = step.reward;
  // if (!step.done) {
  // int bestNext = Scalars.intValueExact(ArgMax.of(evalNN(step.s_next, true)));
  // Scalar nextQ = evalTargetNN(step.s_next).Get(bestNext);
  // target = target.add(nextQ.multiply(gamma));
  // }
  // targets.append(target);
  // }
  // Tensor Y = netLayer.forwardBatch(xdata);
  // Tensor predict = Tensors.vector(c -> Y.Get(c, actions[c]), batch_size);
  // NetLoss netLoss = SquaredErrorLoss.INSTANCE.computeBatch(predict, targets);
  // Tensor factors = netLoss.gradOutput();
  // Tensor gradOutput = Tensors.vector(c -> UnitVector.of(2, actions[c]).multiply(factors.Get(c)), batch_size);
  // netLayer.backBatch(gradOutput);
  // netOptimizer.update();
  // }
  // }
  // MORE ADVANCE FIX
  // public void replay() {
  // if (ringBuffer.size() < batch_size)
  // return;
  // RandomGenerator rng = ThreadLocalRandom.current();
  // for (int b = 0; b < 2; ++b) {
  // Tensor xdata = Tensors.reserve(batch_size);
  // Tensor targets = Tensors.reserve(batch_size);
  // int[] actions = new int[batch_size];
  // Step[] batchSteps = new Step[batch_size];
  //
  // // Phase 1: Sample batch and compute all targets BEFORE priming netLayer's batch cache.
  // for (int c = 0; c < batch_size; ++c) {
  // Step step = ringBuffer.get(rng.nextInt(ringBuffer.size()));
  // batchSteps[c] = step;
  // xdata.append(step.s_prev.divide(SCALE_S));
  // actions[c] = step.action;
  //
  // Scalar target = step.reward;
  // if (!step.done) {
  // // Double DQN: action selection via netLayer, value evaluation via netTarget.
  // int bestNext = Scalars.intValueExact(ArgMax.of(evalNN(step.s_next, true)));
  // Scalar nextQ = evalTargetNN(step.s_next).Get(bestNext);
  // target = target.add(nextQ.multiply(gamma));
  // }
  // targets.append(target);
  // }
  //
  // // Phase 2: Prime netLayer's forward cache strictly with xdata (s_prev), then backBatch.
  // Tensor Y = netLayer.forwardBatch(xdata);
  // Tensor predict = Tensors.vector(c -> Y.Get(c, actions[c]), batch_size);
  // NetLoss netLoss = SquaredErrorLoss.INSTANCE.computeBatch(predict, targets);
  // Tensor factors = netLoss.gradOutput();
  // Tensor gradOutput = Tensors.vector(
  // c -> UnitVector.of(2, actions[c]).multiply(factors.Get(c)), batch_size);
  // netLayer.backBatch(gradOutput);
  // netOptimizer.update();
  //
  // if (++replayUpdates % targetSyncInterval == 0)
  // syncTarget();
  // }
  // }

  static void main() {
    GridworldRep gridworld = new GridworldRep();
    for (int ep = 1; ep <= 100; ++ep) {
      int start = ThreadLocalRandom.current().nextInt(MAX_S + 10);
      start = Math.min(start, MAX_S);
      gridworld.episode(start);
      if (ep % 5 == 0) {
        gridworld.replay();
      }
    }
    for (int s = 0; s < 10; ++s)
      IO.println(s + " -> " + gridworld.evalNN(RealScalar.of(s), true).maps(DecimalForm._2));
  }
}
