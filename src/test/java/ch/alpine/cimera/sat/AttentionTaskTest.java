// code by jph
package ch.alpine.cimera.sat;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.SplittableRandom;
import java.util.concurrent.ThreadLocalRandom;
import java.util.random.RandomGenerator;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.cicada.run.TrainingData;
import ch.alpine.cimera.sat.AttentionTask.TrainingEntry;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Last;

class AttentionTaskTest {
  @ParameterizedTest
  @EnumSource
  void test(AttentionTask attentionTask) {
    attentionTask.next(10, 8, new Random(3), 100);
    int samples = 123;
    int length = 8;
    int v = 6;
    TrainingData trainingData = attentionTask.next(length, v, ThreadLocalRandom.current(), samples);
    int index = attentionTask.queryIndex(length);
    Scalar QUERY = RealScalar.of(v - 1);
    Scalar query = trainingData.xdata().Get(0, index);
    assertEquals(QUERY, query);
    int numClasses = attentionTask.numClasses(length, v);
    switch (attentionTask) {
    case AttentionTask.COUNTING: {
      assertEquals(numClasses, length - 1);
      break;
    }
    default:
    }
    assumeTrue(attentionTask.isSameType());
    assertEquals(numClasses, v - 1);
  }

  @Test
  void testDualValueLookup() {
    int length = 12;
    int v = 6;
    Scalar queryToken = RealScalar.of(v - 1);
    RandomGenerator rng = new SplittableRandom(42L);
    for (int sample = 0; sample < 50; sample++) {
      TrainingEntry entry = AttentionTask.DUAL_VALUE_LOOKUP.next(length, v, rng);
      Tensor x = entry.x();
      Scalar y = (Scalar) entry.y();
      assertEquals(length, x.length());
      assertEquals(queryToken, x.Get(AttentionTask.DUAL_VALUE_LOOKUP.queryIndex(length)));
      Scalar queriedKey = Last.of(x);
      List<Integer> matches = indicesOf(x, 0, length - 5, queriedKey);
      assertEquals(1, matches.size());
      assertEquals(x.Get(matches.get(0) + 2), y);
    }
  }

  @Test
  void testLengthExtrapolationRecall() {
    int v = 7;
    Scalar queryToken = RealScalar.of(v - 1);
    for (int length : new int[] { 5, 16, 48 }) {
      RandomGenerator rng = new SplittableRandom(100L + length);
      for (int sample = 0; sample < 30; sample++) {
        TrainingEntry entry = AttentionTask.LENGTH_EXTRAPOLATION_RECALL.next(length, v, rng);
        Tensor x = entry.x();
        Scalar y = (Scalar) entry.y();
        assertEquals(length, x.length());
        assertEquals(queryToken, x.Get(AttentionTask.LENGTH_EXTRAPOLATION_RECALL.queryIndex(length)));
        Scalar queriedKey = Last.of(x);
        List<Integer> matches = indicesOf(x, 0, length - 4, queriedKey);
        assertEquals(1, matches.size());
        assertEquals(x.Get(matches.get(0) + 1), y);
      }
    }
  }

  @Test
  void testCompetingQueries() {
    int length = 14;
    int v = 5;
    Scalar queryToken = RealScalar.of(v - 1);
    RandomGenerator rng = new SplittableRandom(777L);
    for (int sample = 0; sample < 50; sample++) {
      TrainingEntry entry = AttentionTask.COMPETING_QUERIES.next(length, v, rng);
      Tensor x = entry.x();
      Scalar y = (Scalar) entry.y();
      assertEquals(length, x.length());
      assertEquals(queryToken, x.Get(AttentionTask.COMPETING_QUERIES.queryIndex(length)));
      Scalar queriedKey = Last.of(x);
      int count = 0;
      int lastIndex = -1;
      for (int i = length - 4; i >= 0; i--) {
        if (x.Get(i).equals(queriedKey)) {
          if (lastIndex < 0) {
            lastIndex = i;
          }
          count++;
        }
      }
      assertTrue(count >= 2);
      assertEquals(x.Get(lastIndex + 1), y);
    }
  }

  @Test
  void testInvalidBoundsThrow() {
    RandomGenerator rng = new SplittableRandom(123L);
    assertThrows(IllegalArgumentException.class, () -> AttentionTask.DUAL_VALUE_LOOKUP.next(3, 5, rng));
    assertThrows(IllegalArgumentException.class, () -> AttentionTask.LENGTH_EXTRAPOLATION_RECALL.next(2, 5, rng));
    assertThrows(IllegalArgumentException.class, () -> AttentionTask.COMPETING_QUERIES.next(4, 5, rng));
  }

  private static List<Integer> indicesOf(Tensor x, int startInclusive, int endInclusive, Scalar target) {
    List<Integer> indices = new ArrayList<>();
    for (int i = startInclusive; i <= endInclusive; i++) {
      if (x.Get(i).equals(target)) {
        indices.add(i);
      }
    }
    return indices;
  }
}
