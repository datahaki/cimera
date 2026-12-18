// code by jph
package ch.alpine.cimera.dict;

import java.util.List;
import java.util.Map;
import java.util.random.RandomGenerator;

import ch.alpine.cicada.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

class TextTrainingData {
  public static TrainingData create(int samples, RandomGenerator randomGenerator, int length, int v) {
    int n = v - 1;
    List<String> list = StaticHelper.wordlist("eng-", n);
    Tensor xdata = Tensors.reserve(samples);
    Tensor ydata = Tensors.reserve(samples);
    StringBuilder stringBuilder = new StringBuilder();
    Map<Integer, Integer> map = StaticHelper.map(n);
    for (int i = 0; i < samples; i++) {
      while (stringBuilder.length() < length + 1)
        stringBuilder.append(" " + list.get(randomGenerator.nextInt(list.size())));
      Tensor x = Tensor.wrap(stringBuilder.substring(0, length).chars() //
          .mapToObj(map::get) //
          .map(RealScalar::of) //
          .map(Tensor.class::cast) //
          .toList());
      xdata.append(x);
      Scalar y = RealScalar.of(map.get((int) stringBuilder.charAt(length)));
      ydata.append(y);
      stringBuilder.deleteCharAt(0);
    }
    return new TrainingData(xdata, ydata);
  }
}
