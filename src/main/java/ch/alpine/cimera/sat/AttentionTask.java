// code by gemini, jph
package ch.alpine.cimera.sat;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.OptionalInt;
import java.util.Random;
import java.util.random.RandomGenerator;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import ch.alpine.cicada.run.TrainingData;
import ch.alpine.extern.Integers;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.alg.Insert;
import ch.alpine.tensor.alg.Last;
import ch.alpine.tensor.num.Boole;
import ch.alpine.tensor.num.Cycles;
import ch.alpine.tensor.num.RandomPermutation;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.CategoricalDistribution;
import ch.alpine.tensor.pdf.d.DiscreteUniformDistribution;
import ch.alpine.tensor.red.FirstPosition;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.red.Tally;
import ch.alpine.tensor.red.Total;

enum AttentionTask {
  /** "Find the token following B"
   * What should the model learn?
   * 
   * It needs to identify B, look at the next position, and retrieve that token.
   * 
   * Even though the sequence is long, the answer depends on just two adjacent tokens. */
  NEXT {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Scalar INSERT = RealScalar.of(v - 2);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 2);
      Tensor vector = RandomVariate.of(distribution, length - 2);
      vector.append(QUERY);
      int index = randomGenerator.nextInt(length - 2);
      vector = Insert.of(vector, INSERT, index);
      return new TrainingEntry(vector, vector.Get(index + 1));
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** "Find the token immediately before QUERY"
   * What should the model learn?
   * 
   * The answer is always the token immediately before QUERY.
   * 
   * This is a simple positional retrieval task.
   * 
   * You can make it more interesting by inserting a random number
   * of tokens between the target and QUERY. */
  BEFORE {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      Tensor vector = RandomVariate.of(distribution, length - 1);
      vector.append(QUERY);
      return new TrainingEntry(vector, vector.Get(length - 2));
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** "Find the matching key-value pair"
   * What should the model learn?
   * 
   * For example:
   * 
   * A 1 F 3 B 2 E 5 C 4 QUERY B
   * 
   * The model needs to:
   * 1. Read the query: B.
   * 2. Search through the sequence for B.
   * 3. Find the value immediately following B.
   * 4. Predict 2.
   * This is called associative recall. */
  FOLLOWING {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      do {
        Tensor vector = null;
        List<Tensor> list = List.of();
        do {
          vector = RandomVariate.of(distribution, randomGenerator, length - 2);
          Map<Tensor, Long> map = Tally.of(vector.stream().limit(vector.length() - 1));
          list = map.entrySet().stream() //
              .filter(e -> e.getValue().equals(1L)) //
              .map(e -> e.getKey()) //
              .collect(Collectors.toList());
        } while (list.isEmpty());
        Tensor single = list.get(randomGenerator.nextInt(list.size()));
        Tensor ulp = vector;
        int index = IntStream.range(0, vector.length() - 1) //
            .filter(i -> ulp.Get(i).equals(single)) //
            .findFirst() //
            .getAsInt();
        Tensor uni = vector.get(index);
        if (!Last.of(vector).equals(uni)) {
          vector.append(QUERY);
          vector.append(uni);
          return new TrainingEntry(vector, vector.Get(index + 1));
        }
      } while (true);
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** "Count how many times a token appears"
   * What should the model learn?
   * 
   * For example:
   * 
   * A B C A D B E A F QUERY A
   * 
   * The model needs to:
   * 1. Read the query: A.
   * 2. Look through the entire sequence.
   * 3. Count every occurrence of A.
   * 4. Predict 3.
   * Unlike the previous tasks, the model needs to combine information from
   * several positions. */
  COUNTING {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 2);
      Map<Tensor, Long> map = Tally.of(vector);
      Scalar uni = RealScalar.of(randomGenerator.nextInt(v - 1));
      long count = map.getOrDefault(uni, 0L);
      vector.append(QUERY);
      vector.append(uni);
      return new TrainingEntry(vector, RealScalar.of(count));
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return length - 1;
    }

    @Override
    boolean isSameType() {
      return false;
    }
  },
  /** "Find the first occurrence of a token"
   * What should the model learn?
   * 
   * Consider:
   * 
   * A B C D A F E QUERY A
   * 
   * The model must:
   * 1. Read the query: A.
   * 2. Find the first occurrence of A.
   * 3. Retrieve the token immediately after it.
   * 4. Predict B.
   * Notice that there are two occurrences of A, but only the first one matters. */
  FIRST_OCCURRENCE {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      do {
        Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 2);
        // Select a random query token
        Scalar query = vector.Get(randomGenerator.nextInt(vector.length()));
        // Find its first occurrence
        OptionalInt optionalInt = FirstPosition.of(vector, query);
        if (optionalInt.isPresent()) {
          int index = optionalInt.getAsInt();
          if (index < length - 3) {
            Scalar target = vector.Get(index + 1);
            vector.append(QUERY);
            vector.append(query);
            return new TrainingEntry(vector, target);
          }
        }
      } while (true);
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** "Find the maximum number"
   * What should the model learn?
   * 
   * The model must:
   * 1. Examine all numbers.
   * 2. Compare their values.
   * 3. Identify the largest.
   * 4. Predict that number.
   * This is a global sequence-processing task. */
  MAXIMUM {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      // v-1 is reserved for "query"
      Tensor pdf = EquiMax.prob(length - 1, v - 1);
      Distribution distribution = CategoricalDistribution.fromUnscaledPDF(pdf);
      Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 1);
      Scalar max = (Scalar) vector.stream().reduce(Max::of).get();
      vector.append(QUERY);
      return new TrainingEntry(vector, max);
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** "Find the token associated with a transformation"
   * What should the model learn?
   * 
   * The model needs to understand that the query token determines the output,
   * regardless of the other tokens in the sequence.
   * 
   * For example, whenever the query is C, the answer is D.
   * 
   * This is a simple content-based transformation task. */
  ASSOCIATION {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Random random = new Random(length + v * 31);
      Cycles cycles = RandomPermutation.cycles(v - 1, random);
      // v-1 is reserved for "query"
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 2);
      Scalar ori = RandomVariate.of(distribution, randomGenerator);
      vector.append(QUERY);
      vector.append(ori);
      return new TrainingEntry(vector, cycles.replace(ori));
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** "Find the value associated with the most frequent token"
   * What should the model learn?
   * 
   * For example:
   * 
   * A B C A D A B A QUERY
   * 
   * The model must:
   * 1. Count the occurrences of each token.
   * 2. Identify the most frequent token (A).
   * 3. Retrieve its associated value (1).
   * 4. Predict 1.
   * This combines counting and associative retrieval. */
  MAX_ASSOC {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Scalar QUERY = RealScalar.of(v - 1);
      Random random = new Random(length + v * 31);
      Cycles cycles = RandomPermutation.cycles(v - 1, random);
      do {
        // v-1 is reserved for "query"
        Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
        Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 1);
        Map<Scalar, Long> map = Tally.of(Flatten.scalars(vector));
        Scalar maxKey = null;
        long maxValue = Long.MIN_VALUE;
        int count = 0;
        for (Entry<Scalar, Long> entry : map.entrySet()) {
          long value = entry.getValue();
          if (value > maxValue) {
            maxValue = value;
            maxKey = entry.getKey();
            count = 1;
          } else if (value == maxValue) {
            count++;
          }
        }
        if (count == 1) {
          vector.append(QUERY);
          return new TrainingEntry(vector, cycles.replace(maxKey));
        }
      } while (true);
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** Looks up the value two positions after a uniquely occurring key in the prefix.
   *
   * <p>Generates a random sequence of {@code length - 2} tokens from {@code [0, v - 2]}, picks a
   * key occurring once within the first {@code vector.length() - 2} positions, and appends a
   * delimiter token {@code v - 1} followed by that key. The target label is the element at
   * {@code index + 2}, requiring the model to jump two steps past the matched key. */
  DUAL_VALUE_LOOKUP {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(3, length);
      Integers.requireLessThan(2, v);
      Scalar QUERY = RealScalar.of(v - 1);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      while (true) {
        Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 2);
        int index = singleKeyIndexIn(vector, vector.length() - 2, randomGenerator);
        if (index >= 0) {
          Tensor key = vector.get(index);
          Scalar target = vector.Get(index + 2);
          vector.append(QUERY);
          vector.append(key);
          return new TrainingEntry(vector, target);
        }
      }
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return false;
    }
  },
  /** Tests associative recall across varying sequence lengths by matching a unique key followed by a
   * distinct token.
   *
   * <p>Builds a prefix of {@code length - 2} tokens using {@code randomPrefix(..., 2)}, selects an
   * index with a unique key within {@code vector.length() - 1} that does not match the final prefix
   * element, and appends {@code v - 1} plus the key. The target label is the element immediately
   * after the matched key ({@code index + 1}). */
  LENGTH_EXTRAPOLATION_RECALL {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(2, length);
      Scalar QUERY = RealScalar.of(v - 1);
      while (true) {
        Tensor vector = randomPrefix(length, v, randomGenerator, 2);
        int index = singleKeyIndexIn(vector, vector.length() - 1, randomGenerator);
        if (index >= 0) {
          Tensor uni = vector.get(index);
          if (!Last.of(vector).equals(uni)) {
            vector.append(QUERY);
            vector.append(uni);
            return new TrainingEntry(vector, vector.Get(index + 1));
          }
        }
      }
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return false;
    }
  },
  /** Forces disambiguation among repeated keys when querying the most recent occurrence in the valid
   * prefix.
   *
   * <p>Generates {@code length - 2} tokens from {@code [0, v - 2]}, finds keys appearing at least
   * twice within indices {@code [0, length - 4]}, randomly picks one candidate key, and scans
   * backward from {@code length - 4} to find its latest occurrence. Appends {@code v - 1} and the
   * chosen key, with the element immediately following that latest occurrence ({@code i + 1}) as the
   * target. */
  COMPETING_QUERIES {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(4, length);
      Integers.requireLessThan(1, v);
      Scalar QUERY = RealScalar.of(v - 1);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      int validPrefixEnd = length - 4;
      while (true) {
        Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 2);
        List<Tensor> candidates = Tally.of(vector.stream().limit(validPrefixEnd + 1L)).entrySet().stream() //
            .filter(e -> e.getValue() >= 2L) //
            .map(Map.Entry::getKey) //
            .toList();
        if (!candidates.isEmpty()) {
          Tensor targetKey = candidates.get(randomGenerator.nextInt(candidates.size()));
          for (int i = validPrefixEnd; i >= 0; i--) {
            if (vector.get(i).equals(targetKey)) {
              Scalar target = vector.Get(i + 1);
              vector.append(QUERY);
              vector.append(targetKey);
              return new TrainingEntry(vector, target);
            }
          }
        }
      }
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return false;
    }
  },
  /** target is: count of zeros mod 2 */
  PARITY {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(1, length);
      Integers.requireLessThan(1, v);
      Tensor vector = prefixWithQuery(length, v, randomGenerator);
      long count = countPrefixSymbol(vector, RealScalar.ZERO);
      return new TrainingEntry(vector, RealScalar.of(count & 1L));
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return 2;
    }

    @Override
    boolean isSameType() {
      return false;
    }
  },
  /** target: letter after prior unknown marker */
  AFTER_MARKER {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(2, length);
      Integers.requireLessThan(2, v);
      Scalar query = RealScalar.of(v - 1);
      Scalar marker = RealScalar.of(v - 2);
      Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
      while (true) {
        Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 1);
        for (int i = 0; i < length - 2; ++i) {
          if (vector.Get(i).equals(marker)) {
            Scalar target = vector.Get(i + 1);
            vector.append(query);
            return new TrainingEntry(vector, target);
          }
        }
      }
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** Tests whether symbol {@code 0} occurs at least {@code min(3, length - 1)} times in the
   * prefix.
   *
   * <p>Constructs an input sequence of {@code length} elements with a query suffix via
   * {@code prefixWithQuery(length, v, randomGenerator)}, counts occurrences of {@code RealScalar.ZERO}
   * in the prefix, and produces a binary target ({@code Boole.of(count >= threshold)}) across two
   * output classes. */
  AT_LEAST_K {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(1, length);
      Integers.requireLessThan(1, v);
      int threshold = Math.min(3, length - 1);
      Tensor vector = prefixWithQuery(length, v, randomGenerator);
      long count = countPrefixSymbol(vector, RealScalar.ZERO);
      return new TrainingEntry(vector, Boole.of(count >= threshold));
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return 2;
    }

    @Override
    boolean isSameType() {
      return false;
    }
  },
  /** Finds the uniquely most frequent token {@code m} in the prefix, appends {@code QUERY} and
   * {@code m}, and predicts the token immediately following the last occurrence of {@code m} inside
   * the prefix. */
  MAJORITY_NEXT {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(3, length);
      Integers.requireLessThan(2, v);
      int prefixLen = length - 2;
      int vocab = v - 1;
      Scalar QUERY = RealScalar.of(v - 1);
      Distribution distribution = DiscreteUniformDistribution.forArray(vocab);
      Scalar mode = RealScalar.of(randomGenerator.nextInt(vocab));
      int maxOtherCount = Math.max(0, (prefixLen - 2) / Math.max(1, vocab - 1));
      int modeCount = Math.min(prefixLen, Math.max(2, maxOtherCount + 1));
      List<Scalar> slots = new ArrayList<>(Collections.nCopies(prefixLen, null));
      int anchor = randomGenerator.nextInt(prefixLen - 1);
      slots.set(anchor, mode);
      int remainingMode = modeCount - 1;
      for (int i = 0; i < prefixLen && remainingMode > 0; ++i)
        if (slots.get(i) == null && i != anchor + 1) {
          slots.set(i, mode);
          --remainingMode;
        }
      int[] otherCounts = new int[vocab];
      for (int i = 0; i < prefixLen; ++i)
        if (slots.get(i) == null)
          while (true) {
            Scalar candidate = RandomVariate.of(distribution, randomGenerator);
            int idx = candidate.number().intValue();
            if (!candidate.equals(mode) && otherCounts[idx] < modeCount - 1) {
              slots.set(i, candidate);
              ++otherCounts[idx];
              break;
            }
          }
      Tensor vector = Tensor.of(slots.stream());
      Scalar target = vector.Get(anchor + 1);
      vector.append(QUERY);
      vector.append(mode);
      return new TrainingEntry(vector, target);
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  /** Adds the first two prefix tokens modulo {@code v - 1} after appending {@code QUERY}. */
  PAIR_SUM_MOD {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      Integers.requireLessThan(3, length);
      Integers.requireLessThan(2, v);
      int mod = v - 1;
      Tensor vector = prefixWithQuery(length, v, randomGenerator);
      int a = vector.Get(0).number().intValue();
      int b = vector.Get(1).number().intValue();
      int sumMod = Math.floorMod(a + b, mod);
      return new TrainingEntry(vector, RealScalar.of(sumMod));
    }

    @Override
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return false;
    }
  },
  HALF_CAT_CHOICES {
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
    int queryIndex(int length) {
      return length - 1;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },
  CHAMELEON_ASSOC {
    @Override
    TrainingEntry next(int length, int v, RandomGenerator randomGenerator) {
      int keyCount = Math.max(2, Math.min(4, (v - 2) / 3));
      int valBase = keyCount;
      int valCount = Math.max(2, (v - 1) - valBase);
      Scalar queryToken = RealScalar.of(v - 1);
      Tensor vector = RandomVariate.of(DiscreteUniformDistribution.forArray(v - 1), randomGenerator, length);
      int poolSize = Math.max(2, length - 2);
      java.util.List<Integer> slots = new java.util.ArrayList<>(poolSize);
      for (int i = 0; i < poolSize; i++)
        slots.add(i);
      java.util.Collections.shuffle(slots, new java.util.Random(randomGenerator.nextLong()));
      int targetKeyIdx = randomGenerator.nextInt(keyCount);
      int decoyKeyIdx = (targetKeyIdx + 1) % keyCount;
      Scalar targetKey = RealScalar.of(targetKeyIdx);
      Scalar decoyKey = RealScalar.of(decoyKeyIdx);
      // Pair 0: earlier binding for targetKey; Pair 1: decoy; Pair 2: latest overwrite for targetKey
      int p0 = slots.get(0);
      int p1 = slots.get(1);
      int p2 = slots.get(2);
      if (p0 > p2) {
        int tmp = p0;
        p0 = p2;
        p2 = tmp;
      }
      Scalar oldVal = RealScalar.of(valBase + randomGenerator.nextInt(valCount));
      Scalar decoyVal = RealScalar.of(valBase + randomGenerator.nextInt(valCount));
      Scalar winningVal = RealScalar.of(valBase + randomGenerator.nextInt(valCount));
      vector.set(targetKey, p0);
      vector.set(oldVal, (p0 + 1) % poolSize);
      vector.set(decoyKey, p1);
      vector.set(decoyVal, (p1 + 1) % poolSize);
      vector.set(targetKey, p2);
      vector.set(winningVal, (p2 + 1) % poolSize);
      vector.set(queryToken, length - 2);
      vector.set(targetKey, length - 1);
      return new TrainingEntry(vector, winningVal);
    }

    @Override
    int queryIndex(int length) {
      return length - 2;
    }

    @Override
    int numClasses(Integer length, Integer v) {
      return v - 1;
    }

    @Override
    boolean isSameType() {
      return true;
    }
  },;

  private static Tensor prefixWithQuery(int length, int v, RandomGenerator randomGenerator) {
    Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
    Tensor vector = RandomVariate.of(distribution, randomGenerator, length - 1);
    vector.append(RealScalar.of(v - 1));
    return vector;
  }

  private static long countPrefixSymbol(Tensor vectorWithQuery, Scalar symbol) {
    return vectorWithQuery.stream() //
        .limit(vectorWithQuery.length() - 1L) //
        .filter(symbol::equals) //
        .count();
  }

  private static Tensor randomPrefix(int length, int v, RandomGenerator randomGenerator, int reservedTail) {
    Distribution distribution = DiscreteUniformDistribution.forArray(v - 1);
    return RandomVariate.of(distribution, randomGenerator, length - reservedTail);
  }

  private static int singleKeyIndexIn(Tensor rnd, int searchLimit, RandomGenerator randomGenerator) {
    Map<Tensor, Long> counts = Tally.of(rnd.stream().limit(searchLimit));
    List<Tensor> singles = counts.entrySet().stream() //
        .filter(e -> e.getValue() == 1L) //
        .map(Map.Entry::getKey) //
        .toList();
    if (singles.isEmpty()) {
      return -1;
    }
    Tensor chosen = singles.get(randomGenerator.nextInt(singles.size()));
    return IntStream.range(0, searchLimit) //
        .filter(i -> rnd.get(i).equals(chosen)) //
        .findFirst() //
        .orElse(-1);
  }

  record TrainingEntry(Tensor x, Tensor y) {
  }

  abstract TrainingEntry next(int length, int v, RandomGenerator randomGenerator);

  /** @param length
   * @return index of QUERY in xdata entry */
  abstract int queryIndex(int length);

  /** @param length
   * @param v
   * @return number of possible prediction results {0,1,...,numClasses-1} */
  abstract int numClasses(Integer length, Integer v);

  /** Indicates whether all generated {@link TrainingEntry} instances for this task share a single
   * target or sequence type across calls.
   *
   * @return {@code true} if instances have the same type, {@code false} otherwise */
  abstract boolean isSameType();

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
