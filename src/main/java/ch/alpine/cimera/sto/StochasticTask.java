// code by gemini, jph
package ch.alpine.cimera.sto;

import java.util.Map;
import java.util.Map.Entry;
import java.util.random.RandomGenerator;

import ch.alpine.cicada.run.TrainingData;
import ch.alpine.extern.Integers;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Drop;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.CategoricalDistribution;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.red.Tally;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.Mod;
import ch.alpine.tensor.sca.ply.Polynomial;

enum StochasticTask {
  HALF_CAT_CHOICES {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Distribution distribution = DiscreteUniformDistribution.forArray(v);
      Tensor vector = RandomVariate.of(distribution, length);
      Scalar sum = Total.ofVector(vector);
      int index = sum.number().intValue() % 2;
      return new TrainingEntry(vector, RealScalar.of(index == 0 //
          ? randomGenerator.nextInt(0, v / 2)
          : randomGenerator.nextInt(v / 2, v)));
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v;
    }

    @Override
    boolean valid(int v, Tensor x, Scalar y) {
      Scalar sum = Total.ofVector(x);
      int index = sum.number().intValue() % 2;
      int y_int = Scalars.intValueExact(y);
      return index == 0 //
          ? y_int < v / 2
          : v / 2 <= y_int;
    }
  },
  HALF_CAT_CHOICES_Q {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      Tensor vector = RandomVariate.of(distribution, length - 1);
      Scalar sum = Total.ofVector(vector);
      vector.append(QUERY);
      int index = sum.number().intValue() % 2;
      return new TrainingEntry(vector, RealScalar.of(index == 0 //
          ? randomGenerator.nextInt(0, v / 2)
          : randomGenerator.nextInt(v / 2, v - 1)));
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean valid(int v, Tensor x, Scalar y) {
      Scalar sum = Total.ofVector(Drop.TAIL.of(x, 1));
      int index = sum.number().intValue() % 2;
      int y_int = Scalars.intValueExact(y);
      return index == 0 //
          ? y_int < v / 2
          : v / 2 <= y_int;
    }
  },
  TRIPLE_CAT_CHOICES {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Distribution distribution = DiscreteUniformDistribution.forArray(v);
      Tensor vector = RandomVariate.of(distribution, length);
      Scalar sum = Total.ofVector(vector);
      int index = sum.number().intValue() % 3;
      int bnd = v / 3;
      int res = bnd * index + randomGenerator.nextInt(0, bnd);
      return new TrainingEntry(vector, RealScalar.of(res));
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v;
    }

    @Override
    boolean valid(int v, Tensor x, Scalar y) {
      Scalar sum = Total.ofVector(x);
      int index = sum.number().intValue() % 3;
      int y_int = Scalars.intValueExact(y);
      int bnd = v / 3;
      return index == y_int / bnd;
    }
  },
  TALLY_BASED {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Distribution distribution = DiscreteUniformDistribution.forArray(v);
      while (true) {
        Tensor x = RandomVariate.of(distribution, length);
        Map<Tensor, Long> map = Tally.of(x);
        Tensor unscaledPdf = Array.same(RealScalar.ONE, v);
        for (Entry<Tensor, Long> entry : map.entrySet()) {
          if (entry.getValue() % 2 == 1) {
            Scalar s = (Scalar) entry.getKey();
            unscaledPdf.set(RealScalar.ZERO, s.number().intValue());
          }
        }
        if (Scalars.isZero(Total.ofVector(unscaledPdf)))
          continue;
        CategoricalDistribution categoricalDistribution = //
            CategoricalDistribution.fromUnscaledPDF(unscaledPdf);
        Scalar y = RandomVariate.of(categoricalDistribution);
        return new TrainingEntry(x, y);
      }
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v;
    }

    @Override
    boolean valid(int v, Tensor x, Scalar y) {
      Map<Tensor, Long> map = Tally.of(x);
      long count = map.getOrDefault(y, 0L) % 2;
      return count == 0;
    }
  },
  PRIME_POLY {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Distribution distribution = DiscreteUniformDistribution.forArray(v);
      while (true) {
        Tensor x = RandomVariate.of(distribution, length);
        Scalar y = RandomVariate.of(distribution);
        Scalar t = Polynomial.of(x.add(Range.of(0, length))).apply(y);
        if (Scalars.isZero(Mod.function(RealScalar.TWO).apply(t)))
          return new TrainingEntry(x, y);
      }
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v;
    }

    @Override
    boolean valid(int v, Tensor x, Scalar y) {
      Scalar t = Polynomial.of(x.add(Range.of(0, x.length()))).apply(y);
      return Scalars.isZero(Mod.function(RealScalar.TWO).apply(t));
    }
  }
  //
  ;

  record TrainingEntry(Tensor x, Tensor y) {
  }

  abstract TrainingEntry next(int length, int v, RandomGenerator randomGenerator);

  /** @param length
   * @param v
   * @return number of possible prediction results {0,1,...,numClasses-1} */
  abstract int numClasses(Integer length, Integer v);

  abstract boolean valid(int v, Tensor x, Scalar y);

  public final TrainingData next(int length, int v, RandomGenerator randomGenerator, int samples) {
    Tensor xdata = Tensors.reserve(samples);
    Tensor ydata = Tensors.reserve(samples);
    for (int k = 0; k < samples; ++k) {
      TrainingEntry trainingEntry = next(length, v, randomGenerator);
      Integers.requireEquals(trainingEntry.x().length(), length);
      xdata.append(trainingEntry.x());
      ydata.append(trainingEntry.y());
    }
    return new TrainingData(xdata, ydata);
  }
}
